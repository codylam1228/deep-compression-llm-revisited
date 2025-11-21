# Deep Compression for Modern LLMs

Revisiting Deep Compression (Han et al., 2016) on modern Large Language Models. Demonstrates why weight sharing fails on Transformers and presents a successful PTQ alternative.

## Tasks

| Task | Description | File | Status |
|------|-------------|------|--------|
| Task 1 | Original Deep Compression on LeNet-300-100 (MNIST) | `task1.py` | ✅ Success (52.9× compression, 98.08% accuracy) |
| Task 2 | Original Deep Compression on Qwen2-0.5B | `task2.py` | ❌ Failure (perplexity 90,754) |
| Task 3 | Activation-aware hybrid quantization | `task3.py` | ❌ Failure (perplexity 57,712) |
| Task 4 | Outlier-aware PTQ | `task4.py` | ❌ Failure (perplexity 261,036,818) |
| Task 5 | Hessian-aware blockwise PTQ | `task5.py` | ❌ Failure (perplexity 119,458) |
| Task 6 | W4A8 PTQ + short fine-tuning | `task6.py` | ✅ **Success** (4.3× compression, perplexity 54.30) |

## Setup

### Install Dependencies

```bash
uv sync
```

### Run Tasks

```bash
uv run task1.py  # LeNet baseline
uv run task2.py  # Original Deep Compression on LLM
uv run task3.py  # Activation-aware hybrid quantization
uv run task4.py  # Outlier-aware PTQ
uv run task5.py  # Hessian-aware blockwise PTQ
uv run task6.py  # W4A8 PTQ + short FT (successful)
```

## Result Files

Experimental results for each task are saved in `task*_result.txt` files:

- `task1_result.txt` - LeNet baseline results (accuracy, compression ratio, sparsity)
- `task2_result.txt` - Original Deep Compression on Qwen2-0.5B results
- `task3_result.txt` - Activation-aware hybrid quantization results
- `task4_result.txt` - Outlier-aware PTQ results
- `task5_result.txt` - Hessian-aware blockwise PTQ results
- `task6_result.txt` - W4A8 PTQ + short fine-tuning results

Each result file contains detailed metrics including perplexity/accuracy, model size, compression ratio, sparsity, and processing time for each stage of the compression pipeline.