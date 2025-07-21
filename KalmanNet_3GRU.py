import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass

def get_optimal_device():
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    elif torch.cuda.is_available(): 
        return torch.device("cuda")
    else:
        return torch.device("cpu")

@dataclass
class KalmanNetConfig:
    """Configuration class for KalmanNet hyperparameters"""
    state_dim: int
    obs_dim: int
    
    hidden_size: int = 64 
    
    # Multipliers for input/output dimensions
    in_mult: int = 1
    out_mult: int = 1
    
    # Device
    device: Optional[torch.device] = None


class KalmanNet3GRU(nn.Module):
    def __init__(self, config: KalmanNetConfig, 
                 prior_Q: Optional[torch.Tensor] = None, 
                 prior_P: Optional[torch.Tensor] = None,
                 prior_S: Optional[torch.Tensor] = None):
        super(KalmanNet3GRU, self).__init__()
        
        self.config = config
        self.state_dim = config.state_dim
        self.obs_dim = config.obs_dim
        self.hidden_size = config.hidden_size 
        self.device = config.device or get_optimal_device()
        
        self.is_mps = self.device.type == 'mps'
        
        # Priors for hidden-state initialization
        self.register_buffer('prior_Q',
                           prior_Q if prior_Q is not None else torch.eye(config.state_dim, device=self.device))
        self.register_buffer('prior_P', 
                           prior_P if prior_P is not None else torch.eye(config.state_dim, device=self.device))
        self.register_buffer('prior_S',
                           prior_S if prior_S is not None else torch.eye(config.obs_dim, device=self.device))
        
        # Compute input dimensions for GRUs
        self.d_input_Q = config.state_dim * config.in_mult
        self.d_input_P = self.hidden_size + config.state_dim * config.in_mult
        self.d_input_S = config.obs_dim**2 + 2 * config.obs_dim * config.in_mult
        
        # GRUs
        self.gru_Q = nn.GRU(self.d_input_Q, self.hidden_size, batch_first=True)
        self.gru_P = nn.GRU(self.d_input_P, self.hidden_size, batch_first=True)
        self.gru_K = nn.GRU(self.d_input_S, self.hidden_size, batch_first=True)

        # FC layers for processing state differences
        self.FC_Q_input = nn.Sequential(
            nn.Linear(config.state_dim, config.state_dim * config.in_mult),
            nn.ReLU()
        )
        self.FC_P_input = nn.Sequential(
            nn.Linear(config.state_dim, config.state_dim * config.in_mult),
            nn.ReLU()
        )
        
        # FC layer for observation covariance prediction
        self.FC_obs_cov = nn.Sequential(
            nn.Linear(self.hidden_size, config.obs_dim**2),
            nn.ReLU()
        )
        
        # FC layer for processing observation differences
        self.FC_obs_proc = nn.Sequential(
            nn.Linear(2 * config.obs_dim, 2 * config.obs_dim * config.in_mult),
            nn.ReLU()
        )
        
        # Kalman gain computation
        kalman_input_dim = self.hidden_size * 2
        kalman_output_dim = config.state_dim * config.obs_dim
        self.FC_kalman_gain = nn.Sequential(
            nn.Linear(kalman_input_dim, kalman_output_dim),
            nn.ReLU()
        )
        
        # Backward flow layers
        self.FC_backward1 = nn.Sequential(
            nn.Linear(self.hidden_size + config.state_dim * config.obs_dim, config.state_dim**2),
            nn.ReLU()
        )
        self.FC_backward2 = nn.Sequential(
            nn.Linear(self.hidden_size + config.state_dim**2, self.hidden_size),
            nn.ReLU()
        )
        
        # Fixed observation matrix H for linear observation model
        H = torch.zeros(config.obs_dim, config.state_dim, device=self.device)
        if config.obs_dim <= config.state_dim:
            for i in range(config.obs_dim):
                H[i, i] = 1.0
        else:
            H[:config.state_dim, :] = torch.eye(config.state_dim, device=self.device)
        
        self.register_buffer('H', H)
        
        self.to(self.device)
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights using orthogonal scheme for all applicable layers."""
        if isinstance(module, (nn.Linear, nn.GRU)):
            for name, param in module.named_parameters():
                if 'weight' in name:
                    nn.init.orthogonal_(param)
                elif 'bias' in name:
                    nn.init.constant_(param, 0) 
    
    def init_hidden(self, batch_size: int):
        """Initialize hidden states for GRUs with proper prior initialization"""
        self.h_Q = torch.zeros(1, batch_size, self.hidden_size, device=self.device)
        self.h_P = torch.zeros(1, batch_size, self.hidden_size, device=self.device)
        self.h_K = torch.zeros(1, batch_size, self.hidden_size, device=self.device)
        
        # Initialize with prior covariance information if hidden size allows
        # More robust initialization
        if self.hidden_size >= self.state_dim ** 2: 
            prior_Q_flat = self.prior_Q.flatten()
            prior_P_flat = self.prior_P.flatten()
            self.h_Q[:, :, :len(prior_Q_flat)] = prior_Q_flat.unsqueeze(0).unsqueeze(0).expand(1, batch_size, len(prior_Q_flat))
            self.h_P[:, :, :len(prior_P_flat)] = prior_P_flat.unsqueeze(0).unsqueeze(0).expand(1, batch_size, len(prior_P_flat))
        
        if self.hidden_size >= self.obs_dim ** 2:
            prior_S_flat = self.prior_S.flatten()
            self.h_K[:, :, :len(prior_S_flat)] = prior_S_flat.unsqueeze(0).unsqueeze(0).expand(1, batch_size, len(prior_S_flat))
    
    def predict_step(self, x_est: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prediction step of Kalman filter"""
        # Random walk model: x_{t|t-1} = x_{t-1|t-1}
        x_pred = x_est
        # Predicted observation: y_{t|t-1} = H * x_{t|t-1}
        y_pred = torch.matmul(x_est, self.H.T)
        return x_pred, y_pred
    
    def update_step(self, x_pred: torch.Tensor, K: torch.Tensor, 
                   innovation: torch.Tensor) -> torch.Tensor:
        """Update step of Kalman filter"""
        # x_{t|t} = x_{t|t-1} + K_t * (y_t - H * x_{t|t-1})
        correction = torch.bmm(K, innovation.unsqueeze(-1)).squeeze(-1)  
        x_updated = x_pred + correction
        return x_updated
    
    def _safe_normalize(self, x: torch.Tensor, eps: float = None) -> torch.Tensor:
        """Safe normalization with appropriate epsilon for device"""
        if eps is None:
            eps = 1e-8 if self.device.type == 'mps' else 1e-12 
        return F.normalize(x, p=2, dim=1, eps=eps)
    
    def forward(self, y_seq: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network"""
        B, T, _ = y_seq.shape
        
        # Pre-allocate output tensor
        outputs = torch.zeros(B, T, self.state_dim, device=self.device)

        # Initialize states - CORRECTED STATE MANAGEMENT
        x_posterior = x0.to(self.device)  # x_{0|0}
        x_posterior_prev = x_posterior.clone()  # x_{-1|-1} (initialized to x0)
        x_prior_prev = x_posterior.clone()  # x_{0|-1} (initialized to x0)
        y_prev = torch.matmul(x_posterior, self.H.T)  # y_{-1}
        
        # Initialize hidden states for GRUs
        self.init_hidden(B)
        
        for t in range(T):
            y_t = y_seq[:, t, :]  # Current observation y_t
            
            # Prediction step: x_{t|t-1} = f(x_{t-1|t-1})
            x_prior, y_pred = self.predict_step(x_posterior)
            
            # Innovation: ν_t = y_t - ŷ_{t|t-1}
            innovation = y_t - y_pred
            
            # CORRECTED: Compute differences according to architecture
            # Δx̂_t = x_{t|t-1} - x_{t-1|t-1} (evolution difference)
            fw_evol_diff = x_prior - x_posterior_prev
            
            # Δx̃_t = x_{t-1|t-1} - x_{t-1|t-2} (update difference from previous step)
            fw_update_diff = x_posterior_prev - x_prior_prev
            
            # Δy_t = y_t - y_{t-1} (observation difference)
            obs_diff = y_t - y_prev
            
            # Δỹ_t = ν_t (innovation, equivalent to y_t - ŷ_{t|t-1})
            obs_innov_diff = innovation
            
            # Normalize inputs for stability
            fw_evol_diff = self._safe_normalize(fw_evol_diff)
            fw_update_diff = self._safe_normalize(fw_update_diff)
            obs_diff = self._safe_normalize(obs_diff)
            obs_innov_diff = self._safe_normalize(obs_innov_diff)
            
            # Process covariance Q (GRU 1)
            # Input: Δx̃_t (update difference)
            out_FC_Q_input = self.FC_Q_input(fw_update_diff).unsqueeze(1)
            out_Q, self.h_Q = self.gru_Q(out_FC_Q_input, self.h_Q)
            
            # Process covariance P (GRU 2)  
            # Input: concatenation of Q output and evolution difference
            out_FC_P_input = self.FC_P_input(fw_evol_diff).unsqueeze(1)
            in_P = torch.cat([out_Q, out_FC_P_input], dim=2)
            out_P, self.h_P = self.gru_P(in_P, self.h_P)
            
            # Observation covariance prediction
            out_FC_obs_cov = self.FC_obs_cov(out_P.squeeze(1)).unsqueeze(1)
            
            # Process observation differences
            obs_combined = torch.cat([obs_diff, obs_innov_diff], dim=1)
            out_FC_obs_proc = self.FC_obs_proc(obs_combined).unsqueeze(1)
            
            # Process through observation GRU (GRU 3)
            in_K = torch.cat([out_FC_obs_cov, out_FC_obs_proc], dim=2)
            out_K, self.h_K = self.gru_K(in_K, self.h_K)
            
            # Kalman gain computation
            in_FC_kalman_gain = torch.cat([out_P.squeeze(1), out_K.squeeze(1)], dim=1)
            kalman_gain_flat = self.FC_kalman_gain(in_FC_kalman_gain)
            
            # Backward flow layers
            in_FC_backward1 = torch.cat([out_K.squeeze(1), kalman_gain_flat], dim=1)
            out_FC_backward1 = self.FC_backward1(in_FC_backward1)
            
            in_FC_backward2 = torch.cat([out_P.squeeze(1), out_FC_backward1], dim=1)
            out_FC_backward2 = self.FC_backward2(in_FC_backward2)
            
            # Update hidden state of gru_P (backward flow)
            self.h_P = out_FC_backward2.unsqueeze(0)
            
            # Reshape Kalman gain and perform update
            K_t = kalman_gain_flat.view(B, self.state_dim, self.obs_dim)
            
            # Update step: x_{t|t} = x_{t|t-1} + K_t * ν_t
            x_updated = self.update_step(x_prior, K_t, innovation)
            
            # CORRECTED: Update states for next iteration
            x_posterior_prev = x_posterior.clone()  # Store current posterior as previous
            x_prior_prev = x_prior.clone()         # Store current prior as previous
            x_posterior = x_updated                # Update current posterior
            y_prev = y_t.clone()                  # Store current observation as previous
            
            # Store output
            outputs[:, t, :] = x_posterior
        
        return outputs
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information and hyperparameters"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            "config": self.config,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "device": self.device,
            "model_size_mb": total_params * 4 / (1024**2),  
        }


def create_optimized_kalman_net(config: KalmanNetConfig, **kwargs) -> KalmanNet3GRU:
    """Create optimized KalmanNet with device-specific optimizations"""
    if config.device is None:
        config.device = get_optimal_device()
    
    model = KalmanNet3GRU(config, **kwargs)
    
    if hasattr(torch, 'compile'): 
        if config.device.type == 'mps':
            print("Skipping torch.compile for MPS due to known compatibility issues.")
        else: 
            try:
                mode = 'max-autotune' if config.device.type == 'cuda' else 'default'
                model = torch.compile(model, mode=mode)
                print(f"Model compiled with torch.compile for {config.device.type.upper()}")
            except Exception as e:
                print(f"Compilation failed: {e}")
                print("Continuing with uncompiled model...")
    
    return model


def optimize_memory_usage():
    """Optimize memory usage for different devices"""
    device = get_optimal_device()
    
    if device.type == 'mps':
        torch.mps.empty_cache()
        if hasattr(torch.mps, 'set_per_process_memory_fraction'):
            torch.mps.set_per_process_memory_fraction(0.9)
        print("MPS memory optimizations enabled")
    else: 
        if device.type == 'cuda': 
            torch.cuda.empty_cache()
            torch.backends.cudnn.benchmark = True
            print("GPU (CUDA) memory optimizations enabled") 
        else: 
            print("CPU device - no GPU-specific optimizations available")
    
    print(f"Using device: {device}")