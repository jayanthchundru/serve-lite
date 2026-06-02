import torch 
from typing import Optional
class Sampler():
    '''
        Converts model logits into the next token 
    '''
    
    def __init__(self, 
                temperature: float=0.0,
                top_k : Optional[int] = None,
                top_p : Optional[float] = None) :
        
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
    
    def sample(self, logits: torch.Tensor) -> torch.Tensor :
        '''
        Args : 
            logits : Tensor of shape [batch_size, vocab_size]
        
        Returns : 
            next_token_ids : Tensor of shape [batch_size]
        '''
        
        if logits.dim() != 2:
            raise ValueError(
                f" Expected logits shape [batch_size, vocab_size], got {logits.shape} "
            )
        
        if self.temperature == 0.0:
            return torch.argmax(logits, dim=-1)
        
        logits = logits / self.temperature 
        
        if self.top_p is not None:
            logits = self._apply_top_p(logits, self.top_p)
        
        if self.top_k is not None:
            logits = self._apply_top_k(logits, self.top_k)
        
        
        
        probs = torch.softmax(logits, dim=-1)
        next_token_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)
        
        return next_token_ids
    
    
    def _apply_top_p(self, logits: torch.Tensor, top_p : float) -> torch.Tensor :
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        
        sorted_mask = cumulative_probs > top_p
        
        sorted_mask[:, 1:] = sorted_mask[:, :-1].clone()
        sorted_mask[:,0] = False
        
        mask = torch.zeros_like(logits, dtype=torch.bool)
        mask.scatter_(dim=-1, index=sorted_indices, src=sorted_mask)
        
        return logits.masked_fill(mask, float("-inf"))
    
    
    def _apply_top_k(self, logits: torch.Tensor, top_k: int) -> torch.Tensor:
        top_k = min(top_k, logits.size(-1))
        
        values, _ = torch.topk(logits , top_k, dim=-1)
        min_values = values[:, -1].unsqueeze(-1)
        
        return torch.where(
            logits < min_values, 
            torch.full_like(logits, float("-inf")),
            logits,
        )