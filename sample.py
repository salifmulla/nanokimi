# sample.py
import torch
import tiktoken
from model import Kimi, KimiConfig
def load_model(checkpoint_path):
checkpoint = torch.load(checkpoint_path, map_location='cpu')
config = KimiConfig(**checkpoint['config'])
model = Kimi(config)
model.load_state_dict(checkpoint['model'])
model.eval()
return model
def generate_text(model, prompt, max_new_tokens=100, temperature=0.8, top_k=200):
enc = tiktoken.get_encoding("gpt2")
tokens = enc.encode(prompt)
tokens = torch.tensor(tokens, dtype=torch.long, device='cuda')[None, ...]
with torch.no_grad():
generated = model.generate(tokens, max_new_tokens, temperature=temperature, top_k
return enc.decode(generated[0].tolist())
if __name__ == '__main__':
model = load_model('nanokimi_checkpoint.pt')
model = model.cuda()
prompt = "To be or not to be, that is the"
generated_text = generate_text(model, prompt)
print(generated_text)
