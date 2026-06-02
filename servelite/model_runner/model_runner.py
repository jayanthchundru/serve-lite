import torch 
from transformers import AutoTokenizer, AutoModelforCausalLM

class ModelRunner:
    '''
    Loads Tokenizer/Model and runs forward pass
    
    '''
    def __init__(self, model_name: str, device: str | None = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda_is_available() else "cpu")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelforCausalLM.from_pretrained(model_name, torch_dtype=torch.float16 if self.device == "cuda" else torch.float32).to(self.device)
        self.model.eval()
    
    def encode(self, prompt: str) -> torch.Tensor:
        encoded = self.tokenizer(prompt, return_tensors='pt')
        return encoded["input_ids"].to(self.device)
    
    def decode(self, token_ids: torch.Tensor) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)
    
    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor):
        return self.model(inputs=input_ids)