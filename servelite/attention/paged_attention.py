import math
import torch
from servelite.kv_cache.sequence_kv_manager import SequenceKVManager 

def paged_attention(
    query: torch.Tensor, 
    request_cache : SequenceKVManager
) -> torch.Tensor:
    
    keys, values = request_cache.read_all_tokens()
    
    keys = keys.transpose(0, 1)
    
    values = values.transpose(0 , 1)
    
    query = query.unsqueeze(1)
    
    scores = torch.matmul(query, keys.transpose(-1, -2))
    
    scores = scores / math.sqrt(query.size(-1))
    
    attn_weights = torch.softmax(scores, dim=-1)
    
    output = torch.matmul(attn_weights, values)
    
    return output.squeeze(1)