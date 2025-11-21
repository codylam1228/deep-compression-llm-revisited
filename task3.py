import heapq
import math
import os
import time
import warnings
from collections import Counter, defaultdict
from itertools import cycle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer

# Suppress sklearn convergence warnings for cluster count mismatches.
# After heavy pruning (99%+ sparsity), channels may have fewer unique values than
# the entropy-based cluster estimate. This is expected and harmless - per-channel
# quantization automatically adapts to actual unique counts (Improvement #2).
warnings.filterwarnings("ignore", category=ConvergenceWarning)

#
# 0. Environment
#
MODEL_NAME = os.getenv("QWEN_MODEL", "Qwen/Qwen2-0.5B")
BLOCK_SIZE = 512
TRAIN_SAMPLES = int(os.getenv("TASK3_TRAIN_SAMPLES", "256"))
EVAL_SAMPLES = int(os.getenv("TASK3_EVAL_SAMPLES", "192"))
TRAIN_BATCH_SIZE = 1
EVAL_BATCH_SIZE = 1
PRUNING_ROUNDS = int(os.getenv("TASK3_PRUNE_ROUNDS", "50"))
PRUNING_REMOVE_RATIO = float(os.getenv("TASK3_PRUNE_RATIO", "0.3"))
MIN_SURVIVOR_WEIGHTS = 2048
TASK3_QUICK_TEST = os.getenv("TASK3_QUICK_TEST", "0") == "1"
TASK3_LIGHT_MODE = os.getenv("TASK3_LIGHT_MODE", "0") == "1"

# Enhanced quantization hyperparameters
ACTIVATION_BATCHES = int(os.getenv("TASK3_ACTIVATION_BATCHES", "8"))
HYBRID_LAYER_FRACTION = float(os.getenv("TASK3_HYBRID_FRACTION", "0.12"))
TARGET_BITS = float(os.getenv("TASK3_TARGET_BITS", "3.5"))
ENTROPY_SLOPE = float(os.getenv("TASK3_ENTROPY_SLOPE", "1.25"))
MIN_LAYER_BITS = float(os.getenv("TASK3_MIN_BITS", "2.5"))
MAX_LAYER_BITS = float(os.getenv("TASK3_MAX_BITS", "5.0"))
MIN_CLUSTERS = int(os.getenv("TASK3_MIN_CLUSTERS", "8"))
MAX_CLUSTERS = int(os.getenv("TASK3_MAX_CLUSTERS", "64"))
INT8_BITS = int(os.getenv("TASK3_LINEAR_BITS", "8"))
MAX_KMEANS_POINTS = int(os.getenv("TASK3_MAX_KMEANS_POINTS", "4096"))

layer_budget_env = os.getenv("TASK3_LAYER_BUDGET")
layer_budget = int(layer_budget_env) if layer_budget_env else None

if TASK3_QUICK_TEST:
    print(
        ">>> Running TASK3 in quick-test mode "
        "(few samples / 1 prune round / reduced clusters)"
    )
    TRAIN_SAMPLES = min(TRAIN_SAMPLES, 8)
    EVAL_SAMPLES = min(EVAL_SAMPLES, 4)
    PRUNING_ROUNDS = 1
    ACTIVATION_BATCHES = 2
    MAX_CLUSTERS = min(MAX_CLUSTERS, 16)
    MAX_KMEANS_POINTS = min(MAX_KMEANS_POINTS, 4096)
    layer_budget = 6 if layer_budget is None else min(layer_budget, 6)
elif TASK3_LIGHT_MODE:
    print(
        ">>> Running TASK3 in light mode "
        "(reduced samples / fewer rounds / smaller clusters)"
    )
    TRAIN_SAMPLES = min(TRAIN_SAMPLES, 64)
    EVAL_SAMPLES = min(EVAL_SAMPLES, 32)
    PRUNING_ROUNDS = min(PRUNING_ROUNDS, 10)
    ACTIVATION_BATCHES = min(ACTIVATION_BATCHES, 3)
    MAX_CLUSTERS = min(MAX_CLUSTERS, 32)
    MAX_KMEANS_POINTS = min(MAX_KMEANS_POINTS, 2048)
    if layer_budget is None:
        layer_budget = 48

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
print("=== Loading Qwen2 model (0.5B) ===")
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
    if TASK3_QUICK_TEST:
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


def map_linear_modules(target_model, allowed_weights):
    mapping = {}
    for name, module in target_model.named_modules():
        if isinstance(module, nn.Linear):
            weight_name = f"{name}.weight" if name else "weight"
            if weight_name in allowed_weights:
                mapping[module] = weight_name
    return mapping


def collect_activation_importance(
    target_model, dataloader, max_batches, target_weights
):
    if max_batches <= 0:
        return {}
    importance = {}
    counts = defaultdict(int)
    module_map = map_linear_modules(target_model, target_weights)
    handles = []

    def make_hook(weight_name):
        def hook(module, inputs, outputs):
            inp = inputs[0].detach()
            last_dim = inp.shape[-1]
            flat = inp.reshape(-1, last_dim).to(torch.float32)
            stat = flat.pow(2).mean(dim=0).cpu()
            if weight_name not in importance:
                importance[weight_name] = torch.zeros_like(stat)
            importance[weight_name] += stat
            counts[weight_name] += 1

        return hook

    for module, weight_name in module_map.items():
        handles.append(module.register_forward_hook(make_hook(weight_name)))

    with torch.no_grad():
        for idx, (input_ids, labels) in enumerate(dataloader):
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            target_model(input_ids=input_ids, labels=labels)
            if idx + 1 >= max_batches:
                break

    for handle in handles:
        handle.remove()

    for name in list(importance.keys()):
        importance[name] /= max(counts[name], 1)

    return importance


def choose_hybrid_layers(masks, activation_stats, fraction):
    candidates = []
    for name in masks:
        stats = activation_stats.get(name)
        if stats is None or stats.numel() == 0:
            continue
        ratio = float(
            (stats.max() + 1e-9).item() / (stats.mean() + 1e-9).item()
        )
        candidates.append((ratio, name))
    if not candidates:
        return set()
    keep = max(1, int(math.ceil(len(candidates) * fraction)))
    candidates.sort(reverse=True)
    return {name for _, name in candidates[:keep]}


def entropy_based_clusters(param, mask):
    """
    Entropy-constrained automatic cluster count selection (Improvement #4).
    Adapts to actual weight distribution, accounting for sparsity after pruning.
    """
    weight_cpu = param.detach().to(torch.float32).cpu()
    mask_cpu = mask.detach().cpu()
    alive = weight_cpu[mask_cpu]
    if alive.numel() == 0:
        return MIN_CLUSTERS
    
    # Sample for entropy estimation
    sample = alive
    if sample.numel() > MAX_KMEANS_POINTS:
        idx = torch.randperm(sample.numel())[:MAX_KMEANS_POINTS]
        sample = sample[idx]
    
    # Compute entropy from histogram
    hist = torch.histc(sample.abs(), bins=32)
    probs = hist / hist.sum().clamp(min=1e-9)
    entropy = float(
        -(probs * probs.clamp(min=1e-9).log2()).sum().item()
    )
    max_entropy = math.log2(32)
    
    # Estimate bits based on entropy (flat distribution → fewer bits)
    bits = TARGET_BITS + ENTROPY_SLOPE * (
        (max_entropy - entropy) / max(max_entropy, 1e-9)
    )
    bits = min(MAX_LAYER_BITS, max(MIN_LAYER_BITS, bits))
    clusters = 2 ** int(round(bits))
    
    # Account for sparsity: heavily pruned layers may have fewer unique values
    # Check actual unique values in the sample
    unique_count = len(torch.unique(sample))
    # Be conservative: don't request more clusters than we have unique values
    # (per-channel quantization will further limit this, but this gives better estimate)
    clusters = min(clusters, max(unique_count, MIN_CLUSTERS))
    
    clusters = max(MIN_CLUSTERS, min(MAX_CLUSTERS, clusters))
    return clusters


def quantize_int8_layer(param):
    with torch.no_grad():
        weight = param.detach().to(torch.float32)
        qmin = -(2 ** (INT8_BITS - 1))
        qmax = 2 ** (INT8_BITS - 1) - 1
        max_abs = weight.abs().amax(dim=1, keepdim=True)
        scales = (max_abs / qmax).clamp(min=1e-8)
        qweight = torch.clamp(
            torch.round(weight / scales), qmin, qmax
        ).to(torch.int8)
    return qweight.cpu(), scales.squeeze(1).cpu()


def per_channel_kmeans_quantize(
    name, param, mask, activation_stats, clusters
):
    """
    Per-channel K-means quantization with activation-aware weighting (Improvements #1 & #2).
    
    - Per-channel: Each output channel gets its own codebook, solving dynamic range variance
    - Activation-aware: K-means weighted by activation importance (AWQ-inspired)
    - Adaptive: Automatically limits clusters to actual unique values per channel
    """
    with torch.no_grad():
        weight_cpu = param.detach().to(torch.float32).cpu()
        mask_cpu = mask.detach().cpu()
        out_features, in_features = weight_cpu.shape
        indices = torch.full(
            (out_features, in_features), -1, dtype=torch.long
        )
        codebooks = torch.zeros(
            (out_features, clusters), dtype=torch.float32
        )
        act = activation_stats.get(name)
        if act is None:
            act = torch.ones(in_features, dtype=torch.float32)
        else:
            act = act.to(torch.float32)
        act = act / act.mean().clamp(min=1e-9)

        for out_idx in range(out_features):
            channel_mask = mask_cpu[out_idx].view(-1)
            alive_pos = torch.nonzero(
                channel_mask, as_tuple=False
            ).squeeze(1)
            if alive_pos.numel() == 0:
                continue
            channel_values = (
                weight_cpu[out_idx]
                .view(-1)[alive_pos]
                .clone()
                .unsqueeze(-1)
                .numpy()
            )
            sample_weight = act[alive_pos].clone().numpy()
            sample_weight = np.clip(sample_weight, 0.0, None)
            if (
                np.isnan(sample_weight).any()
                or sample_weight.sum() <= 0
            ):
                sample_weight = np.ones_like(sample_weight)
            
            # Compute unique values more robustly
            unique_vals = np.unique(channel_values.flatten())
            unique_count = len(unique_vals)
            
            # Ensure k never exceeds unique count or available samples
            k = min(clusters, channel_values.shape[0], unique_count)
            k = max(1, k)  # At least 1 cluster
            
            if k <= 1 or unique_count <= 1:
                # Single value or single cluster case
                centroid = torch.tensor(
                    [float(channel_values.mean())], dtype=torch.float32
                )
                labels = torch.zeros(
                    channel_values.shape[0], dtype=torch.long
                )
            else:
                # Ensure k doesn't exceed unique count (safety check)
                k = min(k, unique_count)
                try:
                    kmeans = KMeans(
                        n_clusters=k,
                        n_init=min(10, unique_count),
                        max_iter=50,
                        random_state=0,
                        verbose=0,
                    )
                    kmeans.fit(channel_values, sample_weight=sample_weight)
                    centroid = torch.from_numpy(
                        kmeans.cluster_centers_.astype(np.float32).reshape(-1)
                    )
                    labels = torch.from_numpy(kmeans.labels_.astype(np.int64))
                except Exception:
                    # Fallback to mean if KMeans fails
                    centroid = torch.tensor(
                        [float(channel_values.mean())], dtype=torch.float32
                    )
                    labels = torch.zeros(
                        channel_values.shape[0], dtype=torch.long
                    )

            # Store centroids (may be fewer than clusters if unique_count < clusters)
            actual_clusters = len(centroid)
            codebooks[out_idx, :actual_clusters] = centroid
            indices[out_idx, alive_pos] = labels
            reconstructed = centroid[labels]
            weight_cpu[out_idx].view(-1)[alive_pos] = reconstructed

        param.copy_(weight_cpu.to(param.device).to(param.dtype))

    return codebooks, indices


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
# 6. Activation-aware Hybrid Quantization (per-channel K-means + INT8)
#
print("=== Activation-aware Hybrid Quantization ===")
print("=== Collecting activation importance statistics ===")
activation_stats = collect_activation_importance(
    model, train_loader, ACTIVATION_BATCHES, set(masks.keys())
)

hybrid_layers = choose_hybrid_layers(
    masks, activation_stats, HYBRID_LAYER_FRACTION
)
print(
    f"Hybrid linear fraction: {len(hybrid_layers)} / {len(masks)} layers "
    f"({100 * len(hybrid_layers) / max(1, len(masks)):.1f} %)"
)

quant_start = time.perf_counter()
channel_codebooks = {}
channel_indices = {}
int8_layers = {}

processed_layers = 0
for name, param in model.named_parameters():
    if name not in masks:
        continue
    if layer_budget is not None and processed_layers >= layer_budget:
        print(
            f"Layer budget reached ({processed_layers} layers); "
            "leaving remaining layers unquantized."
        )
        break
    if name in hybrid_layers:
        qweight, scales = quantize_int8_layer(param)
        int8_layers[name] = (qweight, scales)
        processed_layers += 1
        continue

    clusters = entropy_based_clusters(param, masks[name])
    codebooks, indices = per_channel_kmeans_quantize(
        name, param, masks[name], activation_stats, clusters
    )
    channel_codebooks[name] = codebooks
    channel_indices[name] = indices
    processed_layers += 1

print("Quantization finished, starting fine-tuning...")
fine_tune(model, train_loader, max_steps=300, lr=8e-6)
quant_time = time.perf_counter() - quant_start
quant_ppl = evaluate_perplexity(model, eval_loader)
print(f"After quantization fine-tune PPL: {quant_ppl:.2f}")

# Calculate quantized model size
channel_index_bits = 0
channel_codebook_bytes = 0
channel_positions = 0
for name, indices in channel_indices.items():
    codebook = channel_codebooks[name]
    # Find max cluster index actually used across all channels
    valid_indices = indices[indices >= 0]
    if valid_indices.numel() > 0:
        max_cluster_idx = valid_indices.max().item()
        # Bits needed is log2 of (max_cluster_idx + 1) since indices are 0-based
        actual_clusters = max_cluster_idx + 1
        bits = math.ceil(math.log2(max(actual_clusters, 1)))
    else:
        bits = 1  # At least 1 bit
    
    valid = (indices >= 0).sum().item()
    channel_positions += valid
    channel_index_bits += bits * valid
    # Codebook size: allocated size (may have unused entries but is conservative)
    channel_codebook_bytes += codebook.numel() * 4

int8_weight_bytes = sum(
    layer[0].numel() for layer in int8_layers.values()
)
int8_scale_bytes = sum(layer[1].numel() * 4 for layer in int8_layers.values())
bias_bytes_after_quant = sum(
    param.numel() * param.element_size()
    for name, param in model.named_parameters()
    if name.endswith("bias")
)
quant_index_bytes = (channel_index_bits + 7) // 8
quant_size_mb = bytes_to_mb(
    quant_index_bytes
    + channel_codebook_bytes
    + int8_weight_bytes
    + int8_scale_bytes
    + bias_bytes_after_quant
)
stage_results.append(
    {
        "stage": "+ Activation-aware hybrid quantization",
        "metric": quant_ppl,
        "size_mb": quant_size_mb,
        "compression": baseline_size_mb / quant_size_mb
        if quant_size_mb
        else None,
        "sparsity": None,
        "time_sec": quant_time,
    }
)

# Replace linear layers with quantized modules

class Int8Linear(nn.Module):
    def __init__(self, qweight, scales, bias):
        super().__init__()
        self.register_buffer("qweight", qweight.clone())
        self.scale = nn.Parameter(scales.clone())
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone())
        else:
            self.bias = None

    def forward(self, x):
        weight = (
            self.qweight.float() * self.scale.unsqueeze(1)
        ).to(x.dtype)
        return F.linear(x, weight, self.bias)


class ChannelQuantLinear(nn.Module):
    def __init__(self, codebooks, indices, bias):
        super().__init__()
        self.out_features, self.clusters = codebooks.shape
        self.in_features = indices.shape[1]
        self.codebooks = nn.Parameter(codebooks.clone())
        self.register_buffer("indices", indices.clone().long())
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone())
        else:
            self.bias = None

    def forward(self, x):
        idx = self.indices
        expanded = self.codebooks.unsqueeze(1).expand(
            -1, self.in_features, -1
        )
        gathered = torch.gather(
            expanded, 2, idx.clamp(min=0).unsqueeze(-1)
        ).squeeze(-1)
        mask = (idx >= 0).to(x.dtype)
        weight = (gathered * mask).to(x.dtype)
        return F.linear(x, weight, self.bias)


def replace_linear_layers(module, prefix=""):
    for name, child in module.named_children():
        full_name = f"{prefix}.{name}" if prefix else name
        weight_name = f"{full_name}.weight"
        if isinstance(child, nn.Linear):
            if weight_name in int8_layers:
                qweight, scales = int8_layers[weight_name]
                new_layer = Int8Linear(qweight, scales, child.bias).to(device)
                setattr(module, name, new_layer)
            elif weight_name in channel_codebooks:
                codebook = channel_codebooks[weight_name]
                indices = channel_indices[weight_name]
                new_layer = ChannelQuantLinear(codebook, indices, child.bias).to(
                    device
                )
                setattr(module, name, new_layer)
        else:
            replace_linear_layers(child, full_name)


replace_linear_layers(model)


#
# 7. Huffman Coding
#
print("=== Huffman Coding ===")
huffman_start = time.perf_counter()

all_indices = []
for indices in channel_indices.values():
    mask = indices >= 0
    if mask.any():
        all_indices.append(indices[mask].view(-1).numpy())

if all_indices:
    all_indices = np.concatenate(all_indices)
    freq = Counter(all_indices.tolist())
else:
    freq = Counter()

if freq:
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
else:
    total_bits = 0

compressed_bytes = (total_bits + 7) // 8
centroid_bytes = channel_codebook_bytes
final_size_mb = bytes_to_mb(
    compressed_bytes
    + centroid_bytes
    + int8_weight_bytes
    + int8_scale_bytes
    + bias_bytes_after_quant
    + 4096
)
huffman_time = time.perf_counter() - huffman_start
final_ppl = evaluate_perplexity(model, eval_loader)
if channel_positions > 0:
    print(f"Avg bits per channel weight: {total_bits / channel_positions:.2f}")
else:
    print("Avg bits per channel weight: 0.00")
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

print("\n=== FINAL RESULT Activation-aware Deep Compression vs Qwen2-0.5B ===")
print(
    f"Baseline perplexity : {baseline_perplexity:.2f} | "
    f"Size: {baseline_size_mb:.1f} MB"
)
print(
    f"Final perplexity : {final_ppl:.2f} (lower is better; "
    "activation-aware hybrid quantization)"
)
print(f"Final size : {final_size_mb:.3f} MB")
print(
    f"Compression ratio : {baseline_size_mb / final_size_mb:.2f} X"
)
print(
    f"Final sparsity : {100 * (1 - remaining / total_weights):.1f}%"
)
print_stage_table(stage_results)
