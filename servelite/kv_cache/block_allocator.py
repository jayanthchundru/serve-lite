from typing import List

class BlockAllocator:
    '''
        Manages Physical KV Caches block IDs.
    '''
    
    def __init__(self, num_blocks: int):
        if num_blocks <= 0: 
            raise ValueError("num_blocks must be positive")
        
        self.num_blocks = num_blocks
        self.free_blocks = list(range(num_blocks))
    
    def allocate(self) -> int:
        
        if not self.free_blocks:
            raise ValueError("No free KV blocks available")
        
        return self.free_blocks.pop()
    
    def allocate_many(self, n: int) -> List[int] :
        
        if n <= 0: 
            return []
        
        if len(self.free_blocks) < n :
            raise RuntimeError(
                f"Not Enough free blocks: requested {n}, available {len(self.free_blocks)}"
            )
        
        return [self.allocate() for _ in range(n)]
    
    def free(self, block_id : int ) -> None: 
        
        if block_id < 0 or block_id >= self.num_blocks:
            raise ValueError(f"Invalid block_id : {block_id}")
        
        if block_id in self.free_blocks:
            raise ValueError(f"block_id : {block_id} is already free")
        
        self.free_blocks.append(block_id)
    
    def free_many(self, block_ids: List[int]) -> None:
        
        for bock_id in block_ids:
            self.free(block_id=bock_id)
    
    @property
    def num_free_blocks(self) -> int: 
        return len(self.free_blocks)
    
    @property
    def num_used_blocks(self) -> int:
        return self.num_blocks - len(self.free_blocks)