import torch, platform
print("torch version:", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("device count:", torch.cuda.device_count())



"""
Display the GPU information
```bash
nvidia-smi
```  

Install the CUDA-enabled build of PyTorch
```bash
uv pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```
"""
