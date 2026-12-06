import torch

def get_device(enable_tensor_cores: bool = True) -> torch.device:
    
    if torch.cuda.is_available():
        print("CUDA is available. Using GPU for computations.")
        device =  torch.device("cuda")
        if enable_tensor_cores:
            print("Tensor cores are enabled for faster computations.")
            
            major, minor = map(int, torch.__version__.split(".")[:2])
            if(major,minor) >= (2, 11):
                torch.backends.cuda.matmul.fp32_precision   = "tf32"
                torch.backends.cudnn.conv.fp32_precision  = "tf32"
            else:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
        
    else:
        print("CUDA is not available. Using CPU for computations.")
        device = torch.device("cpu")
    return device
