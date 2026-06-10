import torch 

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.arange(10, device=device)
    
    print("Tensor:", x)
    print("Shape: ", x.shape)
    print("Device:", x.device)

if __name__ == "__main__":
    main()