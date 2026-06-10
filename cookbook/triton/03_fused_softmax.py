import torch
import triton 
import triton.language as tl 
from triton.runtime import driver

DEVICE = triton.runtime.driver.active.get_active_torch_device()

@triton.jit
def softmax_kernel(output_ptr, 
                input_ptr, 
                input_row_stride, 
                output_row_stride, 
                n_rows, 
                n_cols, 
                BLOCK_SIZE: tl.constexpr):
    
    row_idx = tl.program_id(0)
    
    row_start_ptr = input_ptr + row_idx * input_row_stride 
    
    col_offsets = tl.arange(0, BLOCK_SIZE)
    input_ptrs = row_start_ptr + col_offsets
    
    mask = col_offsets < n_cols
    row = tl.load(input_ptrs, mask = mask, other=float("-inf"))
    
    row_minus_max = row - tl.max(row, axis=0)
    num = tl.exp(row_minus_max)
    deno = tl.sum(num, axis=0)
    softmax_output = num / deno
    
    output_row_start_ptr = output_ptr + row_idx * output_row_stride
    output_ptrs = output_row_start_ptr + col_offsets
    
    tl.store(output_ptrs, softmax_output, mask=mask)

def softmax(x):
    n_rows, n_cols = x.shape 
    y = torch.empty_like(x)
    block_size = triton.next_power_of_2(n_cols)
    
    grid = (n_rows,)
    
    softmax_kernel[grid](y, x, x.stride(0), y.stride(0), n_rows, n_cols, BLOCK_SIZE=block_size)
    
    return y


if __name__ == "__main__":
    torch.manual_seed(0)
    
    x = torch.randn((4,7), device=DEVICE)
    
    y_triton = softmax(x)
    y_torch = torch.softmax(x, dim=1)
    
    print("Input:")
    print(x)
    
    print("\n Triton Softmax : ")
    print(y_triton)
    
    print("\n Torch Softmax :")
    print(y_torch)
    
    print("\n Close:", torch.allclose(y_triton, y_torch, atol=1e-4))
