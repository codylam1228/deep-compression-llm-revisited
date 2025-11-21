import math
import os
import time
from collections import defaultdict
from itertools import cycle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer

#
# 0. Environment
#
MODEL_NAME = os.getenv("QWEN_MODEL", "Qwen/Qwen2-0.5B")
BLOCK_SIZE = 512
TRAIN_SAMPLES = int(os.getenv("TASK4_TRAIN_SAMPLES", "256"))
EVAL_SAMPLES = int(os.getenv("TASK4_EVAL_SAMPLES", "192"))
TRAIN_BATCH_SIZE = 1
EVAL_BATCH_SIZE = 1

PRUNING_ROUNDS = int(os.getenv("TASK4_PRUNE_ROUNDS", "20"))
PRUNING_REMOVE_RATIO = float(os.getenv("TASK4_PRUNE_RATIO", "0.2"))
TARGET_SPARSITY = float(os.getenv("TASK4_TARGET_SPARSITY", "0.9"))
MIN_SURVIVOR_WEIGHTS = 65536

ACTIVATION_BATCHES = int(os.getenv("TASK4_ACTIVATION_BATCHES", "8"))
OUTLIER_CHANNEL_FRACTION = float(os.getenv("TASK4_OUTLIER_FRACTION", "0.08"))
QUANT_BITS = int(os.getenv("TASK4_QUANT_BITS", "4"))

TASK4_QUICK_TEST = os.getenv("TASK4_QUICK_TEST", "0") == "1"
TASK4_LIGHT_MODE = os.getenv("TASK4_LIGHT_MODE", "0") == "1"

if TASK4_QUICK_TEST:
    print(
        ">>> Running TASK4 in quick-test mode "
        "(few samples / 2 prune rounds / small calibration)"
    )
    TRAIN_SAMPLES = min(TRAIN_SAMPLES, 8)
    EVAL_SAMPLES = min(EVAL_SAMPLES, 4)
    PRUNING_ROUNDS = min(PRUNING_ROUNDS, 2)
    ACTIVATION_BATCHES = min(ACTIVATION_BATCHES, 2)
    TARGET_SPARSITY = min(TARGET_SPARSITY, 0.5)
elif TASK4_LIGHT_MODE:
    print(
        ">>> Running TASK4 in light mode "
        "(reduced samples / limited pruning / limited calibration)"
    )
    TRAIN_SAMPLES = min(TRAIN_SAMPLES, 64)
    EVAL_SAMPLES = min(EVAL_SAMPLES, 32)
    PRUNING_ROUNDS = min(PRUNING_ROUNDS, 8)
    ACTIVATION_BATCHES = min(ACTIVATION_BATCHES, 4)
    TARGET_SPARSITY = min(TARGET_SPARSITY, 0.92)

if QUANT_BITS < 3 or QUANT_BITS > 6:
    raise ValueError("TASK4_QUANT_BITS must be between 3 and 6 bits.")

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


def fine_tune(target_model, dataloader, max_steps=200, lr=1e-5):
    target_model.train()
    optimizer = torch.optim.AdamW(
        target_model.parameters(), lr=lr, betas=(0.9, 0.95)
    )
    data_iter = cycle(dataloader)
    effective_steps = max_steps
    if TASK4_QUICK_TEST:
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
        def hook(module, inputs, _outputs):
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


def select_outlier_channels(weight_cpu, activation_stats, fraction):
    out_features = weight_cpu.shape[0]
    if out_features == 0:
        return torch.empty(0, dtype=torch.long)
    act = activation_stats
    if act is None:
        act = torch.ones(weight_cpu.shape[1], dtype=torch.float32)
    else:
        act = act.to(torch.float32)
        act = act / act.mean().clamp(min=1e-9)
    scores = (weight_cpu.abs() * act.unsqueeze(0)).sum(dim=1)
    keep = max(1, int(round(out_features * fraction)))
    keep = min(keep, out_features)
    return torch.topk(scores, keep).indices


def quantize_linear_weight(param, activation_stats):
    weight_cpu = param.detach().to(torch.float32).cpu()
    out_features, _ = weight_cpu.shape
    outlier_idx = select_outlier_channels(
        weight_cpu, activation_stats, OUTLIER_CHANNEL_FRACTION
    )
    outlier_mask = torch.zeros(out_features, dtype=torch.bool)
    outlier_mask[outlier_idx] = True

    qmin = -(2 ** (QUANT_BITS - 1))
    qmax = 2 ** (QUANT_BITS - 1) - 1
    qweight = torch.zeros_like(weight_cpu, dtype=torch.int8)
    scales = torch.ones(out_features, dtype=torch.float32)

    for row in range(out_features):
        row_tensor = weight_cpu[row]
        if outlier_mask[row]:
            continue
        max_abs = row_tensor.abs().max()
        if max_abs < 1e-8:
            scale = torch.tensor(1e-8)
            q_row = torch.zeros_like(row_tensor)
        else:
            scale = max_abs / qmax
            q_row = torch.clamp(
                torch.round(row_tensor / scale), qmin, qmax
            )
        scales[row] = scale.item()
        qweight[row] = q_row.to(torch.int8)

    outlier_weights = weight_cpu[outlier_mask].to(torch.float16)

    return {
        "qweight": qweight,
        "scales": scales,
        "outlier_indices": outlier_idx,
        "outlier_weights": outlier_weights,
        "weight_shape": tuple(weight_cpu.shape),
    }


class OutlierQuantLinear(nn.Module):
    def __init__(
        self,
        qweight,
        scales,
        outlier_indices,
        outlier_weights,
        bias,
    ):
        super().__init__()
        self.register_buffer("qweight", qweight.clone())
        self.register_buffer("scales", scales.clone())
        self.register_buffer("outlier_indices", outlier_indices.clone())
        self.register_buffer(
            "outlier_weights", outlier_weights.clone()
        )
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone())
        else:
            self.bias = None

    def forward(self, x):
        weight = (
            self.qweight.to(torch.float32)
            * self.scales.unsqueeze(1)
        ).to(x.dtype)
        if self.outlier_indices.numel() > 0:
            weight[self.outlier_indices] = self.outlier_weights.to(
                x.dtype
            )
        return F.linear(x, weight, self.bias)


def replace_linear_layers(module, quant_layers, prefix=""):
    for name, child in module.named_children():
        full_name = f"{prefix}.{name}" if prefix else name
        weight_name = f"{full_name}.weight"
        if isinstance(child, nn.Linear) and weight_name in quant_layers:
            info = quant_layers[weight_name]
            new_layer = OutlierQuantLinear(
                info["qweight"],
                info["scales"],
                info["outlier_indices"],
                info["outlier_weights"],
                child.bias,
            ).to(device)
            setattr(module, name, new_layer)
        else:
            replace_linear_layers(child, quant_layers, full_name)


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
# 5. Adaptive pruning (early-stop at target sparsity)
#
print("=== Adaptive pruning ===")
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
    if sparsity / 100 >= TARGET_SPARSITY:
        print(
            f"Reached target sparsity ({sparsity:.2f}%). "
            "Stopping additional prune rounds."
        )
        break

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
        "stage": "+ Adaptive pruning + retraining",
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
# 6. Activation-aware outlier-aware quantization (PTQ only)
#
print("=== Outlier-aware post-training quantization ===")
quant_start = time.perf_counter()
weight_names = {name for name, param in model.named_parameters() if param.dim() == 2}
activation_stats = collect_activation_importance(
    model, train_loader, ACTIVATION_BATCHES, weight_names
)

quant_layers = {}
quant_weight_bytes = 0
quant_scale_bytes = 0
outlier_bytes = 0

for name, param in model.named_parameters():
    if name not in weight_names:
        continue
    stats = activation_stats.get(name)
    quant_layers[name] = quantize_linear_weight(param, stats)
    q_tensor = quant_layers[name]["qweight"]
    quant_weight_bytes += math.ceil(q_tensor.numel() * QUANT_BITS / 8)
    quant_scale_bytes += quant_layers[name]["scales"].numel() * 4
    outlier_bytes += quant_layers[name]["outlier_weights"].numel() * 2

replace_linear_layers(model, quant_layers)
quant_time = time.perf_counter() - quant_start
quant_ppl = evaluate_perplexity(model, eval_loader)
print(f"Perplexity after PTQ: {quant_ppl:.2f}")

quant_size_mb = bytes_to_mb(
    quant_weight_bytes + quant_scale_bytes + outlier_bytes + bias_bytes
)
stage_results.append(
    {
        "stage": "+ Outlier-aware PTQ (final)",
        "metric": quant_ppl,
        "size_mb": quant_size_mb,
        "compression": baseline_size_mb / quant_size_mb
        if quant_size_mb
        else None,
        "sparsity": None,
        "time_sec": quant_time,
    }
)

#
# Final report
#
print("\n=== FINAL RESULT: Outlier-aware PTQ vs Qwen2-0.5B ===")
print(
    f"Baseline perplexity : {baseline_perplexity:.2f} | "
    f"Size: {baseline_size_mb:.1f} MB"
)
print(
    f"Final perplexity : {quant_ppl:.2f} "
    "(post-training, activation-aware, no Huffman)"
)
print(f"Final size : {quant_size_mb:.3f} MB")
print(
    f"Compression ratio : {baseline_size_mb / quant_size_mb:.2f}×"
)
print(
    f"Final sparsity (pruned stage) : {pruned_sparsity:.1f}%"
)
print_stage_table(stage_results)

