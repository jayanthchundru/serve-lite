from typing import List

class BlockTable: 
    
    def __init__(self):
        self.physical_blocks: List[int] = []
    
    def append(self, block_ids: List[int]) -> None:
        
        self.physical_blocks.append(block_ids)
    
    def extend(self, block_ids: List[int]) -> None:
        self.physical_blocks.extend(block_ids)
    
    def get_physical_block(self, logical_block_idx: int) -> int:
        if logical_block_idx < 0 or logical_block_idx >= len(self.physical_blocks):
            raise IndexError(f" Invalid logical_block_idx : {logical_block_idx}")
        
        return self.physical_blocks[logical_block_idx]
    
    def num_blocks(self) -> int:
        return len(self.physical_blocks)
    
    def blocks(self) -> List[int]:
        return self.physical_blocks
    
    def clear(self) -> List[int]:
        old_blocks = self.physical_blocks
        self.physical_blocks = []
        return old_blocks