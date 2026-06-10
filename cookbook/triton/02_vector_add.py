import torch 
import triton
import triton.language as tl

@triton.jit 
def add_kernel(x_ptr, y_ptr, z_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    
    mask = offsets < n_elements
    
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0 )
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0 )
    
    z = x + y 
    
    tl.store(z_ptr + offsets, z, mask=mask)


def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and y.is_cuda 
    assert x.shape == y.shape 
    
    z = torch.empty_like(x)
    n_elements = x.numel()
    
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    
    add_kernel[grid](x, y, z, n_elements, BLOCK_SIZE=1024)
    
    return z

if __name__ == "__main__":
    x = torch.arange(10, device="cuda", dtype=torch.float32)
    y = torch.arange(10, device="cuda", dtype=torch.float32)
    
    z = add(x ,y)
    
    print("x: ", x)
    print("y: ", y)
    print("z: ", z)
    
    torch_z = x + y 
    print("torch_z:", torch_z)
    
    print("Correct:", torch.allclose(z, torch_z))
    
