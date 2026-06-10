from typing import Tuple 

import torch

from servelite.kv_cache.block_allocator import BlockAllocator



class PagedKVCache:
    def __init__(self,
                num_blocks: int,
                block_size: int, 
                num_heads: int, 
                head_dim: int,
                dtype: torch.dtype = torch.float16, 
                device: str = 'cuda'):
        
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device
        
        self.allocator = BlockAllocator(num_blocks=num_blocks)
        
        self.key_cache = torch.empty(
            num_blocks,
            block_size,
            num_heads,
            head_dim,
            dtype=dtype,
            device=device,
        )
        
        self.value_cache = torch.empty(
            num_blocks,
            block_size,
            num_heads,
            head_dim,
            dtype=dtype,
            device=device,
        )
        
    
    def allocate_block(self) -> int:
        return self.allocator.allocate()
    
    def free_block(self, block_id: int) -> None:
        self.allocator.free(block_id)
    
    def write(self,
              block_id: int, 
              offset: int, 
              key: torch.Tensor, 
              value: torch.Tensor) -> None:
        
        if offset < 0 or offset >= self.block_size:
            raise ValueError(f"Invalid offset {offset}")
        
        expected_shape = (self.num_heads, self.head_dim)
        
        if key.shape != expected_shape:
            raise ValueError(f"Expected key shape {expected_shape}, got {key.shape}")
        
        if value.shape != expected_shape:
            raise ValueError(f"Expected value shape {expected_shape}, got {value.shape}")
        
        
        self.key_cache[block_id, offset].copy_(key)
        self.value_cache[block_id, offset].copy_(value)
    
    
    def read(self, 
             block_id: int, 
             offset: int
             ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        if offset < 0 or offset >= self.block_size:
            raise ValueError(f" Invalid offset {offset}")
        
        key = self.key_cache[block_id, offset]
        value = self.value_cache[block_id, offset]
        
        return key, value