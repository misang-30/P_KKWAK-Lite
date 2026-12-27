"""Explicit CUDA selection with a real kernel compatibility check."""
import torch

def resolve_device(requested="cuda"):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Run setup_windows_gpu.bat then check_gpu.bat. Use --device cpu only for an intentional CPU test.")
        try:
            x = torch.ones((32, 32), device=device)
            (x @ x).sum().item()
            torch.cuda.synchronize(device)
        except Exception as exc:
            raise RuntimeError("CUDA kernel check failed; check the PyTorch build and NVIDIA driver.") from exc
    elif device.type != "cpu":
        raise ValueError("Supported devices: cuda, cuda:0, cuda:1, cpu, auto")
    return device

def print_device(device):
    print(f"PyTorch: {torch.__version__}; CUDA build: {torch.version.cuda}; device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}; capability: {torch.cuda.get_device_capability(device)}")
