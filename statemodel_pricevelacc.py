import torch

class PriceVelAccModel:
    def __init__(self, delta_t=1.0, device='cpu'):
        self.delta_t = delta_t
        self.device = device
        self.state_dim = 3  # [price, velocity, acceleration]
        self.obs_dim = 1    # observing velocity (change to 0th element for price)
        
    def F(self):
        dt = self.delta_t
        F = torch.tensor([
            [1, dt, 0.5 * dt**2],
            [0, 1, dt],
            [0, 0, 1]
        ], dtype=torch.float32, device=self.device)
        return F
    
    def H(self):
        # Observe velocity only (second element)
        H = torch.tensor([[0, 1, 0]], dtype=torch.float32, device=self.device)
        return H
