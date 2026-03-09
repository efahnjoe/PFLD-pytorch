import torch

print(torch.__file__)
print(torch.cuda.is_available())

if torch.cuda.is_available():
    print(f"GPU Device: {torch.cuda.get_device_name(0)}")
    print(
        f"GPU Memory Total: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
    )

    x = torch.rand(5, 3).cuda()
    print("Tensor successfully moved to CUDA:", x.device)
else:
    print("CUDA is not available")
