import torch

def get_device():
    print("Initializing device...")
    print(f"PyTorch version: {torch.__version__}")
    if torch.cuda.is_available():
        print("CUDA is available. Using GPU for computations.")
        return torch.device("cuda")
    else:
        print("CUDA is not available. Using CPU for computations.")
        return torch.device("cpu")