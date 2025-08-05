# optimizer.py
import torch
from torch.optim.optimizer import Optimizer
import math

class Muon(Optimizer):
    def __init__(self, params, lr=1e-3, momentum=0.95, rank=1, update_clip=1.0):
        defaults = dict(lr=lr, momentum=momentum, rank=rank, update_clip=update_clip)
        super().__init__(params, defaults)
        
    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()
            
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                    
                grad = p.grad.data
                state = self.state[p]
                
                if len(state) == 0:
                    state['step'] = 0
                    state['momentum_buffer'] = torch.zeros_like(p.data)
                    
                momentum_buffer = state['momentum_buffer']
                momentum = group['momentum']
                
                state['step'] += 1
                
                # Update momentum buffer
                momentum_buffer.mul_(momentum).add_(grad)
                
                # Apply update with orthogonalization
                if p.dim() >= 2:
                    # Matrix parameters - apply orthogonalization
                    update = momentum_buffer
                    
                    # Clip update magnitude
                    update_norm = update.norm()
                    if update_norm > group['update_clip']:
                        update = update * (group['update_clip'] / update_norm)
                    
                    # Simple orthogonalization step
                    p.data.add_(update, alpha=-group['lr'])
                    
                    # Orthogonalize if matrix
                    if p.dim() == 2:
                        U, S, V = torch.svd(p.data)
                        p.data = U @ V.t()
                else:
                    # Vector parameters - standard update
                    p.data.add_(momentum_buffer, alpha=-group['lr'])
                    
        return loss
