import heapq
import math
import os
import time
from collections import Counter
from itertools import cycle

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer

#
# 0. Environment
#
MODEL_NAME = os.getenv("QWEN_MODEL", "Qwen/Qwen2-0.5B")
BLOCK_SIZE = 512
TRAIN_SAMPLES = int(os.getenv("TASK2_TRAIN_SAMPLES", "256"))
EVAL_SAMPLES = int(os.getenv("TASK2_EVAL_SAMPLES", "192"))
TRAIN_BATCH_SIZE = 1
EVAL_BATCH_SIZE = 1
PRUNING_ROUNDS = int(os.getenv("TASK2_PRUNE_ROUNDS", "50"))
PRUNING_REMOVE_RATIO = 0.30
MIN_SURVIVOR_WEIGHTS = 2048
QUANT_CLUSTERS = int(os.getenv("TASK2_QUANT_CLUSTERS", "16"))
MAX_KMEANS_POINTS = 25000
CHUNK_ASSIGNMENT = 500000
TASK2_QUICK_TEST = os.getenv("TASK2_QUICK_TEST", "0") == "1"

if TASK2_QUICK_TEST:
    print(
        ">>> Running TASK2 in quick-test mode "
        "(few samples / 1 prune round / 4 clusters)"
    )
    TRAIN_SAMPLES = min(TRAIN_SAMPLES, 8)
    EVAL_SAMPLES = min(EVAL_SAMPLES, 4)
    PRUNING_ROUNDS = 1
    QUANT_CLUSTERS = min(QUANT_CLUSTERS, 4)
    MAX_KMEANS_POINTS = min(MAX_KMEANS_POINTS, 4096)
    CHUNK_ASSIGNMENT = min(CHUNK_ASSIGNMENT, 131072)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = True
print(f"Using device: {device}")

#
# 1. Data
#
print("=== Loading tokenizer & dataset ===")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

dataset = load_dataset("wikitext", "wikitext-2-raw-v1")


def build_loader(split, max_sequences, batch_size):
    texts = dataset[split]["text"]
    sequences = []
    for text in texts:
        if not text.strip():
            continue
        tokens = tokenizer(
            text,
            truncation=True,
            max_length=BLOCK_SIZE + 1,
            padding="max_length",
            return_tensors="pt",
        )["input_ids"][0]
        if tokens.size(0) < BLOCK_SIZE + 1:
            continue
        sequences.append(tokens[: BLOCK_SIZE + 1])
        if len(sequences) >= max_sequences:
            break

    if not sequences:
        raise RuntimeError(f"No sequences could be built for split={split}")

    stacked = torch.stack(sequences)
    inputs = stacked[:, :-1]
    labels = stacked[:, 1:]
    tensor_ds = TensorDataset(inputs, labels)
    return DataLoader(
        tensor_ds,
        batch_size=batch_size,
        shuffle=split == "train",
        drop_last=True,
    )


train_loader = build_loader("train", TRAIN_SAMPLES, TRAIN_BATCH_SIZE)
eval_loader = build_loader("validation", EVAL_SAMPLES, EVAL_BATCH_SIZE)

#
# 2. Model
#
print("=== Loading Qwen2 model (1.5B) ===")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
)
model.resize_token_embeddings(len(tokenizer))
model.to(device)
model.eval()

parameter_meta = {
    name: {
        "shape": tuple(param.shape),
        "element_size": param.element_size(),
    }
    for name, param in model.named_parameters()
}

#
# 3. Helpers
#
metric_label = "Perplexity"


def bytes_to_mb(num_bytes):
    return num_bytes / (1024 * 1024)


def format_seconds(seconds):
    if seconds >= 3600:
        return f"{seconds / 3600:.2f} h"
    if seconds >= 60:
        return f"{seconds / 60:.2f} min"
    return f"{seconds:.2f} s"


def print_stage_table(stages):
    headers = (
        "Stage",
        metric_label,
        "Model Size",
        "Compression Ratio",
        "Sparsity",
        "Time",
    )

    def maybe(value, formatter):
        return "—" if value is None else formatter(value)

    rows = [
        (
            stage["stage"],
            maybe(stage.get("metric"), lambda v: f"{v:.2f}"),
            maybe(stage.get("size_mb"), lambda v: f"{v:.3f} MB"),
            maybe(stage.get("compression"), lambda v: f"{v:.2f}×"),
            maybe(stage.get("sparsity"), lambda v: f"{v:.1f} %"),
            maybe(stage.get("time_sec"), format_seconds),
        )
        for stage in stages
    ]

    table = [headers] + rows
    widths = [max(len(row[i]) for row in table) for i in range(len(headers))]

    print("\n=== Stage Summary ===")
    for idx, row in enumerate(table):
        line = " | ".join(
            cell.ljust(widths[i]) for i, cell in enumerate(row)
        )
        print(line)
        if idx == 0:
            print("-+-".join("-" * widths[i] for i in range(len(headers))))


def model_size_mb():
    total = 0
    for param in model.parameters():
        total += param.numel() * param.element_size()
    return bytes_to_mb(total)


def evaluate_perplexity(target_model, dataloader):
    target_model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for input_ids, labels in dataloader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            outputs = target_model(input_ids=input_ids, labels=labels)
            loss = outputs.loss
            total_loss += loss.item() * labels.numel()
            total_tokens += labels.numel()

    mean_loss = total_loss / max(total_tokens, 1)
    return float(math.exp(mean_loss))


def fine_tune(target_model, dataloader, max_steps=400, lr=1e-5):
    target_model.train()
    optimizer = torch.optim.AdamW(
        target_model.parameters(), lr=lr, betas=(0.9, 0.95)
    )
    data_iter = cycle(dataloader)
    effective_steps = max_steps
    if TASK2_QUICK_TEST:
        effective_steps = min(max_steps, 5)
    for step in range(effective_steps):
        input_ids, labels = next(data_iter)
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        outputs = target_model(input_ids=input_ids, labels=labels)
        loss = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(target_model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    target_model.eval()

#
# 4. Baseline
#
print("=== Baseline evaluation ===")
stage_results = []
baseline_start = time.perf_counter()
baseline_perplexity = evaluate_perplexity(model, eval_loader)
baseline_time = time.perf_counter() - baseline_start
baseline_size_mb = model_size_mb()
print(
    f"Baseline perplexity: {baseline_perplexity:.2f} | "
    f"Size: {baseline_size_mb:.1f} MB"
)
stage_results.append(
    {
        "stage": "FP32 Baseline",
        "metric": baseline_perplexity,
        "size_mb": baseline_size_mb,
        "compression": 1.0,
        "sparsity": 0.0,
        "time_sec": baseline_time,
    }
)

#
# 5. Pruning (Deep Compression recipe)
#
print("=== Pruning (50 rounds, 30% removal each) ===")
pruning_start = time.perf_counter()
masks = {
    name: torch.ones_like(param, dtype=torch.bool, device=device)
    for name, param in model.named_parameters()
    if param.dim() == 2
}

total_weights = sum(mask.numel() for mask in masks.values())

for rnd in range(1, PRUNING_ROUNDS + 1):
    for name, param in model.named_parameters():
        if name not in masks:
            continue
        alive_mask = masks[name]
        alive_weights = param.data[alive_mask]
        if alive_weights.numel() < MIN_SURVIVOR_WEIGHTS:
            continue

        remove_count = max(
            int(PRUNING_REMOVE_RATIO * alive_weights.numel()), 1
        )
        threshold = torch.topk(
            alive_weights.abs(), k=remove_count, largest=False
        ).values.max()
        keep = param.abs() >= threshold
        masks[name] = alive_mask & keep
        param.data[~keep] = 0.0

    fine_tune(model, train_loader, max_steps=20, lr=5e-6)

    remaining = sum(mask.sum().item() for mask in masks.values())
    sparsity = 100 * (1 - remaining / total_weights)
    ppl = evaluate_perplexity(model, eval_loader)
    print(
        f"Round {rnd:02d} | Remaining weights {remaining:>10d}/{total_weights} | "
        f"Sparsity {sparsity:5.2f}% | PPL {ppl:.2f}"
    )

print("Pruning finished.\n")
pruning_time = time.perf_counter() - pruning_start
remaining = sum(mask.sum().item() for mask in masks.values())
pruned_ppl = evaluate_perplexity(model, eval_loader)
pruned_size_bytes = sum(
    masks[name].sum().item() * parameter_meta[name]["element_size"]
    for name in masks
)
bias_bytes = sum(
    param.numel() * param.element_size()
    for name, param in model.named_parameters()
    if name.endswith("bias")
)
pruned_size_mb = bytes_to_mb(pruned_size_bytes + bias_bytes)
pruned_sparsity = 100 * (1 - remaining / total_weights)
stage_results.append(
    {
        "stage": "+ 50-round pruning + retraining",
        "metric": pruned_ppl,
        "size_mb": pruned_size_mb,
        "compression": baseline_size_mb / pruned_size_mb
        if pruned_size_mb
        else None,
        "sparsity": pruned_sparsity,
        "time_sec": pruning_time,
    }
)

#
# 6. Trained Quantization (4-bit K-means)
#
print("=== Trained Quantization (4-bit per weight) ===")
quant_start = time.perf_counter()
codebooks = {}
indexes = {}

for name, param in model.named_parameters():
    if name not in masks:
        continue
    alive_mask = masks[name]
    alive_positions = torch.nonzero(
        alive_mask.view(-1), as_tuple=False
    ).squeeze(1)
    if alive_positions.numel() == 0:
        continue

    flat_param = param.data.view(-1)
    weights = flat_param[alive_positions]
    weights_cpu = weights.detach().to(torch.float32).cpu()
    if weights_cpu.numel() > MAX_KMEANS_POINTS:
        rand_idx = torch.randperm(weights_cpu.numel())[:MAX_KMEANS_POINTS]
        sample = weights_cpu[rand_idx]
    else:
        sample = weights_cpu

    sample_np = sample.numpy().reshape(-1, 1)
    clusters = min(QUANT_CLUSTERS, sample_np.shape[0])
    kmeans = KMeans(
        n_clusters=clusters,
        n_init=10,
        max_iter=50,
        random_state=0,
        verbose=0,
    )
    kmeans.fit(sample_np)
    centroids = (
        torch.from_numpy(
            kmeans.cluster_centers_.astype(np.float32).reshape(-1)
        )
        .to(device)
        .to(param.dtype)
    )

    labels = []
    for chunk in torch.split(alive_positions, CHUNK_ASSIGNMENT):
        chunk_values = flat_param[chunk].to(torch.float32)
        centroid_fp32 = centroids.to(torch.float32)
        distances = (
            chunk_values.unsqueeze(1) - centroid_fp32.unsqueeze(0)
        ).abs()
        assignment = torch.argmin(distances, dim=1)
        quantized = centroids[assignment].to(param.dtype)
        flat_param[chunk] = quantized
        labels.append(assignment.cpu())

    labels_tensor = torch.cat(labels)
    indexes[name] = labels_tensor
    codebooks[name] = centroids.detach().cpu()
    masks[name] = alive_mask

print("Quantization finished, starting fine-tuning...")
fine_tune(model, train_loader, max_steps=400, lr=8e-6)
quant_time = time.perf_counter() - quant_start
quant_ppl = evaluate_perplexity(model, eval_loader)
print(f"After quantization fine-tune PPL: {quant_ppl:.2f}")

quant_index_bits = sum(
    int(math.ceil(math.log2(max(1, codebooks[name].numel()))))
    * indexes[name].numel()
    for name in indexes
)
quant_index_bytes = (quant_index_bits + 7) // 8
centroid_bytes = sum(cb.numel() * 4 for cb in codebooks.values())
bias_bytes_after_quant = sum(
    param.numel() * param.element_size()
    for name, param in model.named_parameters()
    if name.endswith("bias")
)
quant_size_mb = bytes_to_mb(
    quant_index_bytes + centroid_bytes + bias_bytes_after_quant
)
stage_results.append(
    {
        "stage": "+ 4-bit K-means + fine-tune",
        "metric": quant_ppl,
        "size_mb": quant_size_mb,
        "compression": baseline_size_mb / quant_size_mb
        if quant_size_mb
        else None,
        "sparsity": None,
        "time_sec": quant_time,
    }
)

# Replace linear layers with lookup-table forward pass


class QuantLinear(nn.Module):
    def __init__(self, codebook, indices, positions, weight_shape, bias):
        super().__init__()
        self.codebook = nn.Parameter(codebook.clone())
        self.register_buffer("indices", indices.clone().long())
        self.register_buffer("positions", positions.clone().long())
        self.weight_shape = tuple(weight_shape)
        self.weight_numel = 1
        for dim in self.weight_shape:
            self.weight_numel *= dim
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone())
        else:
            self.bias = None

    def forward(self, x):
        flat = self.codebook.new_zeros(self.weight_numel)
        if self.positions.numel() > 0:
            gathered = self.codebook[self.indices]
            flat.scatter_(0, self.positions, gathered)
        weight = flat.view(self.weight_shape)
        return nn.functional.linear(x, weight, self.bias)


def replace_linear_layers(module, prefix=""):
    for name, child in module.named_children():
        full_name = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear):
            weight_name = f"{full_name}.weight"
            if (
                weight_name in codebooks
                and weight_name in indexes
                and weight_name in masks
            ):
                mask = masks[weight_name]
                positions = torch.nonzero(
                    mask.view(-1), as_tuple=False
                ).squeeze(1)
                new_layer = QuantLinear(
                    codebooks[weight_name],
                    indexes[weight_name],
                    positions.cpu(),
                    parameter_meta[weight_name]["shape"],
                    child.bias,
                ).to(device)
                setattr(module, name, new_layer)
        else:
            replace_linear_layers(child, full_name)


replace_linear_layers(model)


#
# 7. Huffman Coding
#
print("=== Huffman Coding ===")
huffman_start = time.perf_counter()
from collections import Counter
import heapq

all_indices = np.concatenate(
    [indexes[name].numpy().flatten() for name in indexes]
)
freq = Counter(all_indices)

heap = [[weight, [sym, ""]] for sym, weight in freq.items()]
heapq.heapify(heap)

while len(heap) > 1:
    lo = heapq.heappop(heap)
    hi = heapq.heappop(heap)
    for pair in lo[1:]:
        pair[1] = "0" + pair[1]
    for pair in hi[1:]:
        pair[1] = "1" + pair[1]
    heapq.heappush(heap, [lo[0] + hi[0]] + lo[1:] + hi[1:])

huffman_dict = {sym: code for sym, code in heap[0][1:]}
total_bits = sum(len(huffman_dict[i]) * c for i, c in freq.items())

compressed_bytes = (total_bits + 7) // 8
final_size_mb = bytes_to_mb(
    compressed_bytes + centroid_bytes + bias_bytes_after_quant + 4096
)
huffman_time = time.perf_counter() - huffman_start
final_ppl = evaluate_perplexity(model, eval_loader)
print(f"Avg bits per weight: {total_bits / len(all_indices):.2f}")
print(f"Final perplexity after Huffman coding: {final_ppl:.2f}")
stage_results.append(
    {
        "stage": "+ Huffman coding (final)",
        "metric": final_ppl,
        "size_mb": final_size_mb,
        "compression": baseline_size_mb / final_size_mb
        if final_size_mb
        else None,
        "sparsity": None,
        "time_sec": huffman_time,
    }
)

print("\n=== FINAL RESULT Deep Compression vs Qwen2-1.5B ===")
print(
    f"Baseline perplexity : {baseline_perplexity:.2f} | "
    f"Size: {baseline_size_mb:.1f} MB"
)
print(
    f"Final perplexity : {final_ppl:.2f} (lower is better; "
    "note the severe degradation)"
)
print(f"Final size : {final_size_mb:.3f} MB")
print(
    f"Compression ratio : {baseline_size_mb / final_size_mb:.2f} X"
)
print(
    f"Final sparsity : {100 * (1 - remaining / total_weights):.1f}%"
)
print_stage_table(stage_results)
