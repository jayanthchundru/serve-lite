import torch 
from typing import Tuple 

from servelite.kv_cache.paged_kv_cache import PagedKVCache
from servelite.kv_cache.block_table import BlockTable

class SequenceKVManager: 
    
    def __init__(self, paged_cache: PagedKVCache):
        
        self.paged_cache = paged_cache
        self.block_table = BlockTable()
        self.num_tokens = 0 
    
    def append_token(self, key: torch.Tensor, value: torch.Tensor) -> None:
        
        logical_block_idx = self.num_tokens // self.paged_cache.block_size
        offset = self.num_tokens % self.paged_cache.block_size
        
        if logical_block_idx == self.block_table.num_blocks():
            physical_block_id = self.paged_cache.allocate_block()
            self.block_table.append(physical_block_id)
        
        else:
            physical_block_id = self.block_table.get_physical_block(logical_block_idx=logical_block_idx)
        
        self.paged_cache.write(
            block_id=physical_block_id,
            offset=offset,
            key=key,
            value=value
        )
        
        self.num_tokens += 1
    
    def read_token(
        self,
        token_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        if token_idx < 0 or token_idx >= self.num_tokens:
            raise ValueError(f"Invalid token index : {token_idx}")
        
        logical_block_idx = token_idx // self.paged_cache.block_size
        offset = token_idx % self.paged_cache.block_size
        
        physical_block_id = self.block_table.get_physical_block(logical_block_idx)
        
        return self.paged_cache.read(
            block_id=physical_block_id,
            offset=offset,
        )
    
    def free(self) -> None:
        """
        Free all physical blocks used by this request.
        """

        block_ids = self.block_table.clear()

        for block_id in block_ids:
            self.paged_cache.free_block(block_id)
        
        
        self.num_tokens = 0
    
    def read_all_tokens(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Read KV tensors for all tokens in this request.

        Returns:
            keys:   [num_tokens, num_heads, head_dim]
            values: [num_tokens, num_heads, head_dim]
        """

        # Store all keys/values in Python lists first.
        keys = []
        values = []

        # Read every token using logical token index.
        for token_idx in range(self.num_tokens):
            key, value = self.read_token(token_idx)
            keys.append(key)
            values.append(value)

        # Convert list of token tensors into one tensor.
        return torch.stack(keys, dim=0), torch.stack(values, dim=0)

