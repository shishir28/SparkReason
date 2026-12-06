import torch

from spark_reason.device import get_device


def main():
    print(f"PyTorch: {torch.__version__}, CUDA build: {torch.version.cuda}")
    device = get_device()
    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"Compute capability: {torch.cuda.get_device_capability()}")
        print(f"FP32 matmul precision: {torch.backends.cuda.matmul.fp32_precision}")
        print(f"FP32 conv precision: {torch.backends.cudnn.conv.fp32_precision}")

    # .item() forces a sync, so an unsupported-GPU PyTorch build fails here, not silently.
    x = torch.randn(256, 256, device=device)
    checksum = (x @ x).sum().item()
    print(f"Matmul OK on {device}: checksum={checksum:.2f}")


if __name__ == "__main__":
    main()
