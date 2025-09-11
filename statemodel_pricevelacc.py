import torch

class PriceVelAccModel:
    def __init__(self, delta_t=1.0, device='cpu'):
        self.delta_t = delta_t
        self.device = device
        self.state_dim = 3  # [price, velocity, acceleration] 
        self.obs_dim = 1    # Only price is observed
    
    def F(self):
        dt = self.delta_t
        F = torch.tensor([
            [1, dt, 0.5 * dt**2],  # price = price + vel*dt + 0.5*acc*dt²
            [0, 1, dt],            # velocity = velocity + acc*dt
            [0, 0, 1]              # acceleration (constant)
        ], dtype=torch.float32, device=self.device)
        return F
    
    def H(self):
        # Only price is observed (first state component)
        H = torch.tensor([[1, 0, 0]], dtype=torch.float32, device=self.device)
        return H