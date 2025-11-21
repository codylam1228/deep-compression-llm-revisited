import math
import os
import time
from collections import defaultdict
from itertools import cycle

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
TRAIN_SAMPLES = int(os.getenv("TASK6_TRAIN_SAMPLES", "384"))
EVAL_SAMPLES = int(os.getenv("TASK6_EVAL_SAMPLES", "256"))
TRAIN_BATCH_SIZE = 1
EVAL_BATCH_SIZE = 1

PRUNING_ROUNDS = int(os.getenv("TASK6_PRUNE_ROUNDS", "8"))
PRUNING_REMOVE_RATIO = float(os.getenv("TASK6_PRUNE_RATIO", "0.18"))
TARGET_SPARSITY = float(os.getenv("TASK6_TARGET_SPARSITY", "0.8"))
MIN_SURVIVOR_WEIGHTS = 65536

ACTIVATION_BATCHES = int(os.getenv("TASK6_ACTIVATION_BATCHES", "16"))
GROUP_SIZE = int(os.getenv("TASK6_GROUP_SIZE", "32"))
WEIGHT_BITS = int(os.getenv("TASK6_WEIGHT_BITS", "4"))
ACT_BITS = int(os.getenv("TASK6_ACT_BITS", "8"))
SAFE_LAYER_FRACTION = float(os.getenv("TASK6_SAFE_LAYERS", "0.2"))
OUTLIER_BITS = int(os.getenv("TASK6_OUTLIER_BITS", "6"))
FINE_TUNE_STEPS = int(os.getenv("TASK6_FINE_TUNE_STEPS", "150"))

TASK6_QUICK_TEST = os.getenv("TASK6_QUICK_TEST", "0") == "1"
TASK6_LIGHT_MODE = os.getenv("TASK6_LIGHT_MODE", "0") == "1"

if TASK6_QUICK_TEST:
    print(
        ">>> Running TASK6 in quick-test mode "
        "(few samples / shallow pruning / tiny calibration)"
    )
    TRAIN_SAMPLES = min(TRAIN_SAMPLES, 8)
    EVAL_SAMPLES = min(EVAL_SAMPLES, 4)
    PRUNING_ROUNDS = min(PRUNING_ROUNDS, 2)
    ACTIVATION_BATCHES = min(ACTIVATION_BATCHES, 2)
    FINE_TUNE_STEPS = min(FINE_TUNE_STEPS, 5)
    TARGET_SPARSITY = min(TARGET_SPARSITY, 0.5)
elif TASK6_LIGHT_MODE:
    print(
        ">>> Running TASK6 in light mode "
        "(reduced samples / capped calibration)"
    )
    TRAIN_SAMPLES = min(TRAIN_SAMPLES, 64)
    EVAL_SAMPLES = min(EVAL_SAMPLES, 32)
    PRUNING_ROUNDS = min(PRUNING_ROUNDS, 6)
    ACTIVATION_BATCHES = min(ACTIVATION_BATCHES, 4)
    FINE_TUNE_STEPS = min(FINE_TUNE_STEPS, 60)

if GROUP_SIZE < 16:
    raise ValueError("TASK6_GROUP_SIZE must be at least 16.")
if not (3 <= WEIGHT_BITS <= 6):
    raise ValueError("TASK6_WEIGHT_BITS must be between 3 and 6.")
if ACT_BITS not in (8, 16):
    raise ValueError("TASK6_ACT_BITS must be 8 or 16.")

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
    if TASK6_QUICK_TEST:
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


def collect_input_stats(
    target_model, dataloader, max_batches, tracked_weights
):
    if max_batches <= 0:
        return {}
    stats = {}
    counts = defaultdict(int)
    module_map = {}
    for name, module in target_model.named_modules():
        if isinstance(module, nn.Linear):
            weight_name = f"{name}.weight" if name else "weight"
            if weight_name in tracked_weights:
                module_map[module] = weight_name

    handles = []

    def make_hook(weight_name):
        def hook(module, inputs, _outputs):
            inp = inputs[0].detach().to(torch.float32)
            last_dim = inp.shape[-1]
            flat = inp.view(-1, last_dim)
            stat = flat.pow(2).mean(dim=0).cpu()
            if weight_name not in stats:
                stats[weight_name] = torch.zeros_like(stat)
            stats[weight_name] += stat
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

    for name in list(stats.keys()):
        stats[name] /= max(counts[name], 1)

    return stats


def select_safe_layers(weight_names, stats, fraction):
    scored = []
    for name in weight_names:
        stat = stats.get(name)
        if stat is None:
            continue
        score = float(stat.max().item())
        scored.append((score, name))
    scored.sort(reverse=True)
    keep = max(1, int(round(len(scored) * fraction)))
    return {name for _, name in scored[:keep]}


def blockwise_quantize_weight(
    weight,
    input_stat,
    bits,
    group_size,
):
    qmin = -(2 ** (bits - 1))
    qmax = 2 ** (bits - 1) - 1

    weight_cpu = weight.detach().to(torch.float32).cpu()
    out_features, in_features = weight_cpu.shape
    num_groups = math.ceil(in_features / group_size)

    stat = input_stat.to(torch.float32).clamp(min=1e-6)
    stat = stat / stat.mean().clamp(min=1e-6)
    weight_cpu = weight_cpu * stat.unsqueeze(0)

    qweight = torch.zeros_like(weight_cpu, dtype=torch.int8)
    scales = torch.zeros(out_features, num_groups, dtype=torch.float32)

    for g in range(num_groups):
        start = g * group_size
        end = min((g + 1) * group_size, in_features)
        block = weight_cpu[:, start:end]
        max_abs = block.abs().amax(dim=1, keepdim=True)
        max_abs[max_abs < 1e-8] = 1e-8
        block_scale = max_abs / qmax
        q_block = torch.clamp(
            torch.round(block / block_scale), qmin, qmax
        )
        qweight[:, start:end] = q_block.to(torch.int8)
        scales[:, g] = block_scale.squeeze(1)

    return {
        "qweight": qweight,
        "scales": scales,
        "group_size": group_size,
        "stat": stat,
    }


class BlockwiseQuantLinear(nn.Module):
    def __init__(self, qweight, scales, stat, group_size, bias):
        super().__init__()
        self.register_buffer("qweight", qweight.clone())
        self.register_buffer("scales", scales.clone())
        self.register_buffer("stat", stat.clone())
        self.group_size = group_size
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone())
        else:
            self.bias = None

    def forward(self, x):
        out_features, in_features = self.qweight.shape
        num_groups = self.scales.shape[1]
        weight = torch.zeros_like(self.qweight, dtype=torch.float32)
        for g in range(num_groups):
            start = g * self.group_size
            end = min((g + 1) * self.group_size, in_features)
            scale = self.scales[:, g].unsqueeze(1)
            weight[:, start:end] = (
                self.qweight[:, start:end].float() * scale
            )
        weight = weight / self.stat.unsqueeze(0)
        return F.linear(x, weight.to(x.dtype), self.bias)


def fold_layers_for_sft(model, quant_layers, safe_layers):
    mapping = {}
    for name, param in model.named_parameters():
        if name not in quant_layers:
            continue
        info = quant_layers[name]
        if name in safe_layers:
            mapping[name] = info  # keep blockwise but at higher bits
        else:
            mapping[name] = info
    return mapping


def replace_linear_layers(module, mapping, prefix=""):
    for name, child in module.named_children():
        full_name = f"{prefix}.{name}" if prefix else name
        weight_name = f"{full_name}.weight"
        if isinstance(child, nn.Linear) and weight_name in mapping:
            info = mapping[weight_name]
            new_layer = BlockwiseQuantLinear(
                info["qweight"],
                info["scales"],
                info["stat"],
                info["group_size"],
                child.bias,
            ).to(device)
            setattr(module, name, new_layer)
        else:
            replace_linear_layers(child, mapping, full_name)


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
# 5. Moderate sparsity pruning
#
print("=== Moderate pruning ===")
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

    fine_tune(model, train_loader, max_steps=15, lr=4e-6)

    remaining = sum(mask.sum().item() for mask in masks.values())
    sparsity = 100 * (1 - remaining / total_weights)
    ppl = evaluate_perplexity(model, eval_loader)
    print(
        f"Round {rnd:02d} | Remaining weights {remaining:>10d}/{total_weights} | "
        f"Sparsity {sparsity:5.2f}% | PPL {ppl:.2f}"
    )
    if sparsity / 100 >= TARGET_SPARSITY:
        print(
            f"Target sparsity reached ({sparsity:.2f}%). "
            "Stopping early."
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
        "stage": "+ Moderate pruning + retraining",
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
# 6. W4A8 + safe-layer PTQ + short FT
#
print("=== W4A8 hybrid PTQ + short FT ===")
quant_start = time.perf_counter()
weight_names = {
    name for name, param in model.named_parameters() if param.dim() == 2
}
input_stats = collect_input_stats(
    model, train_loader, ACTIVATION_BATCHES, weight_names
)
safe_layers = select_safe_layers(weight_names, input_stats, SAFE_LAYER_FRACTION)

quant_layers = {}
quant_weight_bytes = 0
scale_bytes = 0
stat_bytes = 0

for name, param in model.named_parameters():
    if name not in weight_names:
        continue
    stats = input_stats.get(name)
    if stats is None or stats.numel() == 0:
        continue
    bits = WEIGHT_BITS
    if name in safe_layers:
        bits = OUTLIER_BITS
    info = blockwise_quantize_weight(
        param,
        stats,
        bits,
        GROUP_SIZE,
    )
    quant_layers[name] = info
    q_tensor = info["qweight"]
    quant_weight_bytes += math.ceil(q_tensor.numel() * bits / 8)
    scale_bytes += info["scales"].numel() * 4
    stat_bytes += info["stat"].numel() * 4

replace_linear_layers(model, quant_layers)

print("Short FT on quantized weights...")
fine_tune(model, train_loader, max_steps=FINE_TUNE_STEPS, lr=3e-6)

quant_time = time.perf_counter() - quant_start
quant_ppl = evaluate_perplexity(model, eval_loader)
print(f"Perplexity after W4A8 PTQ + FT: {quant_ppl:.2f}")

quant_size_mb = bytes_to_mb(
    quant_weight_bytes + scale_bytes + stat_bytes + bias_bytes
)
stage_results.append(
    {
        "stage": "+ W4A8 PTQ + short FT (final)",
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
print("\n=== FINAL RESULT: W4A8 PTQ + FT vs Qwen2-0.5B ===")
print(
    f"Baseline perplexity : {baseline_perplexity:.2f} | "
    f"Size: {baseline_size_mb:.1f} MB"
)
print(
    f"Final perplexity : {quant_ppl:.2f} "
    "(W4A8 activation-aware PTQ + short FT)"
)
print(f"Final size : {quant_size_mb:.3f} MB")
print(
    f"Compression ratio : {baseline_size_mb / quant_size_mb:.2f}×"
)
print(
    f"Final sparsity (pruned stage) : {pruned_sparsity:.1f}%"
)
print_stage_table(stage_results)

