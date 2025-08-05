# attention.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadLatentAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.latent_dim = config.latent_dim  # Compressed dimension
        
        # Compressed key-value projections
        self.kv_a_proj = nn.Linear(config.n_embd, config.latent_dim, bias=False)
        self.kv_b_proj = nn.Linear(config.latent_dim, 2 * config.n_embd, bias=False)
        
        # Query projection
        self.q_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        
        # Output projection
        self.o_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        
        self.dropout = nn.Dropout(config.dropout)
        
    def forward(self, x, mask=None):
        B, T, C = x.size()
        
        # Compute queries
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        
        # Compute compressed key-value pairs
        kv_compressed = self.kv_a_proj(x)  # [B, T, latent_dim]
        kv = self.kv_b_proj(kv_compressed)  # [B, T, 2*n_embd]
        
        k, v = kv.chunk(2, dim=-1)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        
        if mask is not None:
            att = att.masked_fill(mask == 0, -1e9)
            
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)
        
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        return self.o_proj(y)
