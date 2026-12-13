import platform
import subprocess

import torch

print("PyTorch GPU check")
print("-" * 35)
print(f"Platform: {platform.platform()}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA build: {torch.version.cuda or 'None (CPU-only PyTorch)'}")
print(f"GPU available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU count: {torch.cuda.device_count()}")
    for index in range(torch.cuda.device_count()):
        print(f"GPU {index}: {torch.cuda.get_device_name(index)}")
        print(f"Memory: {torch.cuda.get_device_properties(index).total_memory / 1024**3:.2f} GB")

    # Minimal operation to verify GPU tensor computation.
    x = torch.randn(1000, 1000, device="cuda")
    y = torch.randn(1000, 1000, device="cuda")
    z = torch.matmul(x, y)
    torch.cuda.synchronize()
    print(f"CUDA operation succeeded: {z.shape}")
else:
    print("\nNo usable GPU detected. Training will use CPU.")
    print("WSL GPU troubleshooting:")
    print("1. Install NVIDIA's Windows GPU driver (newer than the WSL release).")
    print("2. Run 'nvidia-smi' in WSL.")
    print("3. Install a CUDA-enabled PyTorch build, not the '+cpu' build.")

    nvidia_smi = subprocess.run(
        ["nvidia-smi"], capture_output=True, text=True
    )
    if nvidia_smi.returncode == 0:
        print("\nnvidia-smi works in WSL:")
        print(nvidia_smi.stdout.strip())
    else:
        print("\nnvidia-smi is not available or cannot access the GPU.")

