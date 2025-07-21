import torch

class PriceVelocityVolatilityModel:

    
    def __init__(self, dt=1.0):
        self.dt = dt
        self.state_dim = 3
        self.obs_dim = 1  #
        
    def F(self) -> torch.Tensor:
    
        F = torch.tensor([
            [1.0, self.dt, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ], dtype=torch.float32)
        return F
        
    def H(self) -> torch.Tensor:
    
        H = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
        return H
        
    def initial_state(self, price_init: float, velocity_init: float = 0.0, S_init: float = 0.1) -> torch.Tensor:
 
        x0 = torch.tensor([price_init, velocity_init, S_init], dtype=torch.float32)
        return x0