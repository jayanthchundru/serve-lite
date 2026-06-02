import torch 
from typing import Optional
from servelite.model_runner.model_runner import ModelRunner 
from servelite.sampler.sampler import Sampler

class LLMEngine:
    '''
        Custom Autoregressive decoding loop
    '''
    
    def __init__(self, 
                model_name: str, 
                temperature: float=0.0, 
                top_k : Optional[int] = None, 
                top_p : Optional[float] = None, 
                device: Optional[str] = None):
        
        self.runner = ModelRunner(model_name=model_name, device=device)
        self.sampler = Sampler(temperature=temperature, top_k=top_k, top_p=top_p)
        
    
    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 500) -> str:
        input_ids = self.runner.encode(prompt)
        
        for _ in range(max_new_tokens):
            output = self.runner.forward(input_ids=input_ids)
            
            logits = output.logits
            
            next_token_logits = logits[:, -1, :]
            
            next_token_id = self.sampler.sample(next_token_logits)
            
            input_ids = torch.cat(
                [input_ids, next_token_id.unsqueeze(-1)],
                dim=-1,
            )
            
            eos_token_id = self.runner.tokenizer.eos_token_id 
            if eos_token_id is not None and next_token_id.item() == eos_token_id:
                break 
        
        return self.runner.decode(input_ids[0])
    