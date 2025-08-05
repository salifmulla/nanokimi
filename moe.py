# moe.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class Expert(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.fc2 = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        
    def forward(self, x):
        x = F.silu(self.fc1(x))  # SwiGLU activation
        x = self.dropout(x)
        return self.fc2(x)

class Router(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = nn.Linear(config.n_embd, config.num_experts, bias=False)
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        
    def forward(self, x):
        # x: [batch_size, seq_len, n_embd]
        gate_logits = self.gate(x)  # [batch_size, seq_len, num_experts]
        
        # Top-k selection
        top_k_logits, top_k_indices = torch.topk(gate_logits, self.top_k, dim=-1)
        top_k_probs = F.softmax(top_k_logits, dim=-1)
        
        return top_k_probs, top_k_indices

class MixtureOfExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        
        self.router = Router(config)
        self.experts = nn.ModuleList([Expert(config) for _ in range(config.num_experts)])
        
    def forward(self, x):
        batch_size, seq_len, n_embd = x.shape
        
        # Get routing decisions
        top_k_probs, top_k_indices = self.router(x)
        
        # Flatten for easier processing
        x_flat = x.view(-1, n_embd)
        top_k_probs_flat = top_k_probs.view(-1, self.top_k)
        top_k_indices_flat = top_k_indices.view(-1, self.top_k)
        
        # Initialize output
        output = torch.zeros_like(x_flat)
        
        # Process each expert
        for expert_idx, expert in enumerate(self.experts):
            # Find tokens routed to this expert
            expert_mask = (top_k_indices_flat == expert_idx).any(dim=-1)
            
            if expert_mask.any():
                expert_input = x_flat[expert_mask]
                expert_output = expert(expert_input)
                
                # Apply routing weights
                routing_weights = torch.zeros(expert_mask.sum(), device=x.device)
                for i, token_experts in enumerate(top_k_indices_flat[expert_mask]):
                    for j, exp_idx in enumerate(token_experts):
                        if exp_idx == expert_idx:
                            routing_weights[i] = top_k_probs_flat[expert_mask][i, j]
                            break
                
                output[expert_mask] += expert_output * routing_weights.unsqueeze(-1)
        
        return output.view(batch_size, seq_len, n_embd)
