import torch 
from typing import Optional


class KalmanNetConfig:
    state_dim: int
    obs_dim: int
    hidden_size: int 
    in_mult: int = 1
    out_mult: int = 1
    device: Optional[torch.device] = None

    def __init__(self, state_dim, obs_dim, hidden_size, in_mult=1, out_mult=1, device=None):
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.hidden_size = hidden_size
        self.in_mult = in_mult
        self.out_mult = out_mult
        self.device = device
