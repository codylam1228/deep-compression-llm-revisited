import heapq
import math
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

#
# Deep Compression hyper-parameters (aligned with Han et al. 2016)
#
BASELINE_EPOCHS = 30
BASELINE_LR = 0.1
BASELINE_MILESTONES = [20, 25]
PRUNE_ITERATIONS = 10
PRUNE_FINE_TUNE_EPOCHS = 3
PRUNE_FINE_TUNE_LR = 1e-3
TARGET_KEEP = {
    "fcl.weight": 0.12,  # ~88 % sparsity
    "fc2.weight": 0.10,
    "fc3.weight": 0.20,
}
QUANT_BITS = 5  # 5-bit weight sharing (32 centroids)
QUANT_FINE_TUNE_EPOCHS = 10
QUANT_FINE_TUNE_LR = 2e-4
BATCH_SIZE = 128

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")

#
# 1. Data
#
transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
)
train_loader = DataLoader(
    datasets.MNIST("./data", train=True, download=True, transform=transform),
    batch_size=BATCH_SIZE,
    shuffle=True,
)
test_loader = DataLoader(
    datasets.MNIST("./data", train=False, transform=transform),
    batch_size=1000,
    shuffle=False,
)

#
# 2. Model
#


class LeNet300(nn.Module):
    def __init__(self):
        super().__init__()
        self.fcl = nn.Linear(784, 300)
        self.fc2 = nn.Linear(300, 100)
        self.fc3 = nn.Linear(100, 10)

    def forward(self, x):
        x = x.view(-1, 784)
        x = torch.relu(self.fcl(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


model = LeNet300().to(device)
criterion = nn.CrossEntropyLoss()

#
# 3. Helper utilities
#


def train_sgd(
    target_model,
    epochs,
    lr,
    milestones=None,
    weight_decay=1e-4,
    description="",
):
    optimizer = optim.SGD(
        target_model.parameters(),
        lr=lr,
        momentum=0.9,
        weight_decay=weight_decay,
        nesterov=True,
    )
    scheduler = None
    if milestones:
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=milestones, gamma=0.1
        )

    target_model.train()
    for epoch in range(epochs):
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            out = target_model(data)
            loss = criterion(out, target)
            loss.backward()
            optimizer.step()
        if scheduler:
            scheduler.step()
        if description:
            print(
                f"{description} | Epoch {epoch + 1:02d}/{epochs:02d} "
                f"| Acc {evaluate(target_model):.4f}"
            )


def evaluate(target_model):
    target_model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            logits = target_model(data)
            correct += logits.argmax(dim=1).eq(target).sum().item()
    return correct / len(test_loader.dataset)


def bytes_to_mb(num_bytes):
    return num_bytes / (1024 * 1024)


def total_model_bytes(target_model):
    return sum(p.numel() * 4 for p in target_model.parameters())


def format_seconds(seconds):
    if seconds >= 3600:
        return f"{seconds / 3600:.2f} h"
    if seconds >= 60:
        return f"{seconds / 60:.2f} min"
    return f"{seconds:.2f} s"


def print_stage_table(stages):
    headers = (
        "Stage",
        "Accuracy",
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
            f"{stage['accuracy'] * 100:.2f} %",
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


def scheduled_keep(final_keep, iteration, total_iterations):
    t = iteration / total_iterations
    return final_keep + (1 - final_keep) * (1 - t) ** 3


def magnitude_mask(param, keep_ratio):
    flat = param.data.abs().view(-1)
    k = max(int(round(keep_ratio * flat.numel())), 1)
    if k >= flat.numel():
        return torch.ones_like(param, dtype=torch.bool)
    threshold = flat.topk(k, largest=True).values.min()
    return param.data.abs() >= threshold


#
# 4. Baseline training
#
stage_results = []
print("=== Training FP32 baseline (SGD schedule) ===")
base_start = time.perf_counter()
train_sgd(
    model,
    epochs=BASELINE_EPOCHS,
    lr=BASELINE_LR,
    milestones=BASELINE_MILESTONES,
    description="Baseline",
)
baseline_time = time.perf_counter() - base_start
baseline_acc = evaluate(model)
baseline_size_mb = bytes_to_mb(total_model_bytes(model))
torch.save(model.state_dict(), "baseline.pth")
print(
    f"Baseline accuracy: {baseline_acc:.4f} | "
    f"Size: {baseline_size_mb:.3f} MB\n"
)
stage_results.append(
    {
        "stage": "FP32 Baseline",
        "accuracy": baseline_acc,
        "size_mb": baseline_size_mb,
        "compression": 1.0,
        "sparsity": 0.0,
        "time_sec": baseline_time,
    }
)

#
# 5. Iterative pruning (Han et al. schedule)
#
print("=== Pruning (Han et al. 2016 recipe) ===")
prune_start = time.perf_counter()
masks = {
    name: torch.ones_like(param, dtype=torch.bool, device=device)
    for name, param in model.named_parameters()
    if name in TARGET_KEEP
}

for iteration in range(1, PRUNE_ITERATIONS + 1):
    for name, param in model.named_parameters():
        if name not in TARGET_KEEP:
            continue
        keep_ratio = scheduled_keep(
            TARGET_KEEP[name], iteration, PRUNE_ITERATIONS
        )
        keep_mask = magnitude_mask(param, keep_ratio).to(device)
        masks[name] = keep_mask
        param.data.mul_(keep_mask)

    train_sgd(
        model,
        epochs=PRUNE_FINE_TUNE_EPOCHS,
        lr=PRUNE_FINE_TUNE_LR,
        milestones=None,
        weight_decay=0,
        description=f"Prune round {iteration}",
    )

remaining_weights = sum(mask.sum().item() for mask in masks.values())
total_weights = sum(mask.numel() for mask in masks.values())
pruned_acc = evaluate(model)
prune_time = time.perf_counter() - prune_start
sparsity = 100 * (1 - remaining_weights / total_weights)

# storage estimate (4 bytes weight + 2 bytes index)
sparse_weight_bytes = remaining_weights * (4 + 2)
bias_bytes = sum(
    param.numel() * 4
    for name, param in model.named_parameters()
    if name.endswith("bias")
)
pruned_size_mb = bytes_to_mb(sparse_weight_bytes + bias_bytes)

stage_results.append(
    {
        "stage": "+ Pruning + retraining",
        "accuracy": pruned_acc,
        "size_mb": pruned_size_mb,
        "compression": baseline_size_mb / pruned_size_mb
        if pruned_size_mb
        else None,
        "sparsity": sparsity,
        "time_sec": prune_time,
    }
)
print(
    f"Pruned accuracy: {pruned_acc:.4f} | "
    f"Sparsity: {sparsity:.2f}% | Size: {pruned_size_mb:.3f} MB\n"
)

#
# 6. Trained quantization (32 centroids / layer)
#
print("=== 5-bit trained quantization ===")
quant_start = time.perf_counter()
codebooks = {}
assignments = {}
positions = {}

for name, param in model.named_parameters():
    if name not in masks:
        continue
    alive_mask = masks[name]
    alive_positions = torch.nonzero(
        alive_mask.view(-1), as_tuple=False
    ).squeeze(1)
    if alive_positions.numel() == 0:
        continue

    weights = param.data.view(-1)[alive_positions].detach().cpu().numpy()
    weights = weights.reshape(-1, 1)
    clusters = min(2 ** QUANT_BITS, len(weights))
    kmeans = KMeans(
        n_clusters=clusters,
        n_init=10,
        max_iter=100,
        random_state=0,
    )
    kmeans.fit(weights)
    centroids = torch.from_numpy(
        kmeans.cluster_centers_.astype(np.float32).reshape(-1)
    ).to(device)
    labels = torch.from_numpy(kmeans.labels_.astype(np.int64)).to(device)

    # apply shared weights
    flat = param.data.view(-1)
    flat[alive_positions] = centroids[labels]
    positions[name] = alive_positions
    assignments[name] = labels
    codebooks[name] = centroids


class SharedLinear(nn.Module):
    def __init__(self, original, weight_name):
        super().__init__()
        self.weight_shape = tuple(original.weight.shape)
        self.weight_numel = original.weight.numel()
        self.register_buffer("positions", positions[weight_name].clone())
        self.register_buffer("assignment", assignments[weight_name].clone())
        self.codebook = nn.Parameter(codebooks[weight_name].clone())
        if original.bias is not None:
            self.bias = nn.Parameter(original.bias.detach().clone())
        else:
            self.bias = None

    def forward(self, x):
        flat = self.codebook.new_zeros(self.weight_numel)
        if self.positions.numel() > 0:
            gathered = self.codebook.index_select(0, self.assignment)
            flat.scatter_(0, self.positions, gathered)
        weight = flat.view(self.weight_shape)
        return nn.functional.linear(x, weight, self.bias)


def replace_linear(layer_name):
    weight_name = f"{layer_name}.weight"
    if weight_name not in codebooks:
        return
    layer = getattr(model, layer_name)
    shared = SharedLinear(layer, weight_name)
    setattr(model, layer_name, shared)


replace_linear("fcl")
replace_linear("fc2")
replace_linear("fc3")

train_sgd(
    model,
    epochs=QUANT_FINE_TUNE_EPOCHS,
    lr=QUANT_FINE_TUNE_LR,
    milestones=None,
    weight_decay=0,
    description="Quant fine-tune",
)
quant_time = time.perf_counter() - quant_start
quant_acc = evaluate(model)

centroid_bytes = sum(cb.numel() * 4 for cb in codebooks.values())
assign_bits = sum(
    QUANT_BITS * assignments[name].numel() for name in assignments
)
assign_bytes = (assign_bits + 7) // 8
quant_size_mb = bytes_to_mb(centroid_bytes + assign_bytes + bias_bytes)

stage_results.append(
    {
        "stage": "+ 5-bit K-means + fine-tune",
        "accuracy": quant_acc,
        "size_mb": quant_size_mb,
        "compression": baseline_size_mb / quant_size_mb
        if quant_size_mb
        else None,
        "sparsity": None,
        "time_sec": quant_time,
    }
)
print(
    f"Quantized accuracy: {quant_acc:.4f} | "
    f"Size: {quant_size_mb:.3f} MB\n"
)

#
# 7. Huffman coding
#
print("=== Huffman coding ===")
huff_start = time.perf_counter()
all_indices = np.concatenate(
    [assignments[name].detach().cpu().numpy() for name in assignments]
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
final_size_mb = bytes_to_mb(compressed_bytes + centroid_bytes + bias_bytes)
huff_time = time.perf_counter() - huff_start
final_acc = evaluate(model)

stage_results.append(
    {
        "stage": "+ Huffman coding (final)",
        "accuracy": final_acc,
        "size_mb": final_size_mb,
        "compression": baseline_size_mb / final_size_mb
        if final_size_mb
        else None,
        "sparsity": None,
        "time_sec": huff_time,
    }
)

print("\n=== FINAL RESULT (Deep Compression reproduction) ===")
print(
    f"Baseline accuracy : {baseline_acc:.4f} | "
    f"Size: {baseline_size_mb:.3f} MB"
)
print(
    f"Final accuracy : {final_acc:.4f} | "
    f"Final size: {final_size_mb:.3f} MB"
)
print(
    f"Compression ratio : {baseline_size_mb / final_size_mb:.2f}× | "
    f"Sparsity after pruning: {sparsity:.2f}%"
)
print_stage_table(stage_results)
