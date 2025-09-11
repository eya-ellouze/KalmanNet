import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union, Dict, Any
import numpy as np

class KalmanNet(nn.Module):
    """
    KalmanNet with 3 GRUs and a 7-FC Kalman-gain head.
    - GRU q-net: processes delta_x (state deltas)
    - GRU sigma-net: processes concatenated [delta_x, x_prior]  
    - GRU s-net: processes concatenated [delta_y, delta_y_hat]
    - FC heads to produce lower-triangular vecs -> Q_t and R_t via L @ L^T (softplus on diag)
    - 7-layer MLP (with dropout) to produce flattened Kalman gain (n * m), scaled by tanh*max_gain.
    """
    
    def __init__(
        self,
        price_model: Optional[object] = None,
        hidden_size: int = 64,
        device: Union[str, torch.device] = "cpu",
        gru_layers: int = 1,
        max_gain: float = 0.12,
        q_eps: float = 1e-6,
        r_eps: float = 1e-6,
        jitter: float = 1e-6,
        dropout: float = 0.05,
    ):
        super().__init__()
        
        # Device handling: accept string or torch.device
        self.device = torch.device(device) if isinstance(device, str) else (device or torch.device("cpu"))
        self.hidden_size = int(hidden_size)
        self.gru_layers = int(gru_layers)
        self.max_gain = float(max_gain)
        self.q_eps = float(q_eps)
        self.r_eps = float(r_eps)
        self.jitter = float(jitter)
        self.dropout_p = float(dropout)
        
        # State/obs dims and optional fixed system matrices from price_model
        if price_model is not None:
            self.state_dim = int(price_model.state_dim)
            self.obs_dim = int(price_model.obs_dim)
            self.register_buffer("F", price_model.F())
            self.register_buffer("H", price_model.H())
        else:
            # Defaults
            self.state_dim = 3
            self.obs_dim = 1
            self.register_buffer("F", torch.eye(self.state_dim, dtype=torch.float32))
            H = torch.zeros((self.obs_dim, self.state_dim), dtype=torch.float32)
            H[0, 0] = 1.0
            self.register_buffer("H", H)
        
        # Initialize layers and buffers
        self._init_layers()
        self._init_covariance_buffers()
        # Initialize weights
        self._init_weights()
        # Reset online tracking state
        self._reset_online_state()
        self.last_states = None
        
        # Move module to device
        if self.device is not None:
            self.to(self.device)

    def _init_layers(self):
        n, m = self.state_dim, self.obs_dim
        
        # GRUs: batch_first=True
        self.gru_q = nn.GRU(input_size=n, hidden_size=self.hidden_size,
                           num_layers=self.gru_layers, batch_first=True)
        self.gru_sigma = nn.GRU(input_size=2 * n, hidden_size=self.hidden_size,
                               num_layers=self.gru_layers, batch_first=True)
        self.gru_s = nn.GRU(input_size=2 * m, hidden_size=self.hidden_size,
                           num_layers=self.gru_layers, batch_first=True)
        
        # Triangular dims for Q, R
        self.q_out_dim = n * (n + 1) // 2
        self.r_out_dim = m * (m + 1) // 2
        
        # Small MLPs to produce vecs for lower-triangular factors
        self.fc_q = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.q_out_dim),
        )
        self.fc_r = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.r_out_dim),
        )
        
        # 7xFC gain head: input = concat(q_feat, sigma_feat, s_feat) -> 3*hidden
        in_dim = 3 * self.hidden_size
        hidden = self.hidden_size
        gain_layers = []
        fc_dims = [in_dim, hidden, hidden, hidden, hidden, hidden, hidden]  # 7 linears total
        
        for i in range(6):
            gain_layers.append(nn.Linear(fc_dims[i], fc_dims[i + 1]))
            gain_layers.append(nn.ReLU(inplace=True))
            if self.dropout_p > 0.0:
                gain_layers.append(nn.Dropout(self.dropout_p))
        
        # Final linear to n*m
        gain_layers.append(nn.Linear(hidden, self.state_dim * self.obs_dim))
        self.fc_gain = nn.Sequential(*gain_layers)

    def _init_weights(self):
        """Initialize weights using Xavier for linear layers and orthogonal for recurrent weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.GRU, nn.LSTM, nn.RNN)):
                for name, param in module.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param.data)
                    elif 'weight_hh' in name:
                        try:
                            nn.init.orthogonal_(param.data)
                        except Exception:
                            nn.init.xavier_uniform_(param.data)
                    elif 'bias' in name:
                        nn.init.zeros_(param.data)

    def _init_covariance_buffers(self):
        """Initialize default covariance matrices."""
        n, m = self.state_dim, self.obs_dim
        Q0 = torch.eye(n, dtype=torch.float32) * 1e-6
        R0 = torch.eye(m, dtype=torch.float32) * 0.5
        P0 = torch.eye(n, dtype=torch.float32) * 1e-2
        
        self.register_buffer("Q0", Q0)
        self.register_buffer("R0", R0)
        self.register_buffer("P_init", P0)

    @staticmethod
    def _vec_to_lower_tri(vec: torch.Tensor, n: int) -> torch.Tensor:
        """
        Build lower-triangular L from vectorized lower-tri entries.
        vec shape: (..., n*(n+1)//2) -> L shape: (..., n, n)
        """
        assert vec.shape[-1] == n * (n + 1) // 2
        idx_i, idx_j = torch.tril_indices(n, n, device=vec.device)
        lead_shape = vec.shape[:-1]
        L = torch.zeros(*lead_shape, n, n, dtype=vec.dtype, device=vec.device)
        L[..., idx_i, idx_j] = vec
        return L

    def _build_pd_from_vec(self, vec: torch.Tensor, n: int,
                          diag_transform: str = "softplus", min_diag: float = 1e-6) -> torch.Tensor:
        """Convert vec -> lower-tri L -> PD matrix PD = L @ L^T."""
        L = self._vec_to_lower_tri(vec, n)
        diag_inds = torch.arange(n, device=vec.device)
        diag_vals = L[..., diag_inds, diag_inds]
        
        if diag_transform == "softplus":
            diag_pos = F.softplus(diag_vals) + min_diag
        else:
            diag_pos = torch.exp(diag_vals) + min_diag
            
        L = L.clone()
        L[..., diag_inds, diag_inds] = diag_pos
        PD = L @ L.transpose(-2, -1)
        return PD

    def _compute_k_q_r(self, delta_x_t: torch.Tensor, x_prior: torch.Tensor,
                       delta_y_t: torch.Tensor, delta_y_hat_t: torch.Tensor,
                       h_q: torch.Tensor, h_sigma: torch.Tensor, h_s: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute Kalman gain, Q, and R matrices using GRU outputs."""
        B = delta_x_t.shape[0]
        n, m = self.state_dim, self.obs_dim
        
        # Run GRUs with 1-step sequence (batch_first=True expects [B, 1, feat])
        q_out, h_q_new = self.gru_q(delta_x_t.unsqueeze(1), h_q)
        sigma_in = torch.cat([delta_x_t, x_prior], dim=-1).unsqueeze(1)
        sigma_out, h_sigma_new = self.gru_sigma(sigma_in, h_sigma)
        s_in = torch.cat([delta_y_t, delta_y_hat_t], dim=-1).unsqueeze(1)
        s_out, h_s_new = self.gru_s(s_in, h_s)
        
        q_feat = q_out.squeeze(1)
        sigma_feat = sigma_out.squeeze(1)
        s_feat = s_out.squeeze(1)
        
        # Q, R heads
        q_vec = self.fc_q(q_feat)
        Q_t = self._build_pd_from_vec(q_vec, n, diag_transform="softplus", min_diag=self.q_eps)
        
        r_vec = self.fc_r(s_feat)
        R_t = self._build_pd_from_vec(r_vec, m, diag_transform="softplus", min_diag=self.r_eps)
        
        # Kalman gain head
        combined = torch.cat([q_feat, sigma_feat, s_feat], dim=-1)
        K_flat = self.fc_gain(combined)
        K_scaled = self.max_gain * torch.tanh(K_flat)
        K_t = K_scaled.view(B, n, m)
        
        return K_t, Q_t, R_t, h_q_new, h_sigma_new, h_s_new

    def forward(self, observations: torch.Tensor, return_full_outputs: bool = False) -> Union[torch.Tensor, Tuple]:
        """
        Main forward pass for batch processing.
        
        Args:
            observations: [B, T, m] tensor of observations
            return_full_outputs: if True, returns tuple with all intermediate results
            
        Returns:
            est_states: [B, T, n] estimated states
            OR tuple: (est_states, y_preds, innovations, K_all, P_priors, Q_mats, R_mats)
        """
        device = observations.device
        B, T, m = observations.shape
        n = self.state_dim
        
        F_mat = self.F.to(device)
        H_mat = self.H.to(device)
        
        est_states = torch.zeros(B, T, n, device=device, dtype=observations.dtype)
        
        if return_full_outputs:
            y_preds = torch.zeros(B, T, m, device=device, dtype=observations.dtype)
            innovations = torch.zeros(B, T, m, device=device, dtype=observations.dtype)
            K_all = torch.zeros(B, T, n, m, device=device, dtype=observations.dtype)
            P_priors = torch.zeros(B, T, n, n, device=device, dtype=observations.dtype)
            Q_mats = torch.zeros(B, T, n, n, device=device, dtype=observations.dtype)
            R_mats = torch.zeros(B, T, m, m, device=device, dtype=observations.dtype)
        
        # Init GRU hidden states
        h_q = torch.zeros(self.gru_layers, B, self.hidden_size, device=device)
        h_sigma = torch.zeros(self.gru_layers, B, self.hidden_size, device=device)
        h_s = torch.zeros(self.gru_layers, B, self.hidden_size, device=device)
        
        # Initialize x_post from first observation
        x_post = self._initialize_state_from_observation(observations[:, 0, :], device)
        P_post = self.P_init.unsqueeze(0).expand(B, n, n).to(device)
        
        # Previous trackers for deltas
        x_post_prev = x_post.clone().detach()
        y_prev = observations[:, 0, :].clone().detach()
        y_pred_prev = (x_post @ H_mat.T).clone().detach()
        
        # Expand matrices for batch operations
        F_b = F_mat.unsqueeze(0).expand(B, n, n)
        H_b = H_mat.unsqueeze(0).expand(B, m, n)
        I_n = torch.eye(n, device=device).unsqueeze(0).expand(B, n, n)
        
        for t in range(T):
            y_t = observations[:, t, :]
            
            # Prediction step
            x_prior = x_post @ F_mat.T
            P_prior = F_b @ P_post @ F_b.transpose(-2, -1)
            y_pred = x_prior @ H_mat.T
            innovation = y_t - y_pred
            
            # Store intermediate results if needed
            if return_full_outputs:
                innovations[:, t, :] = innovation
                y_preds[:, t, :] = y_pred
                P_priors[:, t, :, :] = P_prior
            
            # Compute deltas for GRU features
            delta_x_t = x_post - x_post_prev
            delta_y_t = y_t - y_prev
            delta_y_hat_t = y_pred - y_pred_prev
            
            # Get adaptive matrices from neural networks
            K_t, Q_t, R_t, h_q, h_sigma, h_s = self._compute_k_q_r(
                delta_x_t, x_prior, delta_y_t, delta_y_hat_t, h_q, h_sigma, h_s
            )
            
            # Add learned process noise
            P_prior = P_prior + Q_t
            
            if return_full_outputs:
                Q_mats[:, t, :, :] = Q_t
                R_mats[:, t, :, :] = R_t
                K_all[:, t, :, :] = K_t
            
            # Update step
            corr = torch.bmm(K_t, innovation.unsqueeze(-1)).squeeze(-1)
            x_post_new = x_prior + corr
            
            # Joseph-form covariance update for numerical stability
            I_KH = I_n - torch.bmm(K_t, H_b)
            P_post_new = I_KH @ P_prior @ I_KH.transpose(-2, -1) + torch.bmm(
                torch.bmm(K_t, R_t), K_t.transpose(-2, -1)
            )
            
            # Ensure symmetry and positive definiteness
            P_post_new = 0.5 * (P_post_new + P_post_new.transpose(-2, -1))
            P_post_new = P_post_new + self.jitter * torch.eye(n, device=device).unsqueeze(0)
            
            est_states[:, t, :] = x_post_new
            
            # Update for next iteration
            x_post_prev = x_post_new.clone().detach()
            x_post = x_post_new
            P_post = P_post_new
            y_prev = y_t.clone().detach()
            y_pred_prev = y_pred.clone().detach()
        
        self.last_states = est_states.detach()
        
        if return_full_outputs:
            return est_states, y_preds, innovations, K_all, P_priors, Q_mats, R_mats
        return est_states

    def _initialize_state_from_observation(self, y0: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Initialize state from first observation using pseudo-inverse of H matrix."""
        B, m = y0.shape
        n = self.state_dim
        
        try:
            H_pinv = torch.linalg.pinv(self.H.to(device))
            x_post = y0 @ H_pinv.T
        except Exception:
            x_post = torch.zeros(B, n, device=device, dtype=y0.dtype)
            x_post[:, 0] = y0[:, 0]  # Set first state component to first observation
        
        return x_post

    # Online filtering methods for single-sequence processing
    def initialize_online_state(self, initial_state: Optional[torch.Tensor] = None,
                               initial_observation: Optional[torch.Tensor] = None):
        """Initialize online filtering state."""
        device = self.device
        n, m = self.state_dim, self.obs_dim
        
        if initial_state is None:
            if initial_observation is not None:
                x0 = self._initialize_state_from_observation(
                    initial_observation.view(1, m).to(device), device
                ).squeeze(0)
            else:
                x0 = torch.zeros(n, device=device)
        else:
            x0 = initial_state.to(device)
        
        self.online_state = x0.clone().detach()
        self.online_P = self.P_init.clone().detach().to(device)
        self.online_h_q = torch.zeros(self.gru_layers, 1, self.hidden_size, device=device)
        self.online_h_sigma = torch.zeros(self.gru_layers, 1, self.hidden_size, device=device)
        self.online_h_s = torch.zeros(self.gru_layers, 1, self.hidden_size, device=device)
        self.online_x_prev = self.online_state.clone().unsqueeze(0)
        
        if initial_observation is not None:
            y0 = initial_observation.to(device).view(1, m)
            self.online_y_prev = y0
            self.online_y_pred_prev = (self.online_state.view(1, n) @ self.H.T.to(device))
        else:
            self.online_y_prev = torch.zeros(1, m, device=device)
            self.online_y_pred_prev = torch.zeros(1, m, device=device)

    def online_step(self, obs: torch.Tensor) -> torch.Tensor:
        """Single-step online filtering update."""
        if getattr(self, "online_state", None) is None:
            raise ValueError("Call initialize_online_state() before online_step()")
        
        device = self.online_state.device
        n, m = self.state_dim, self.obs_dim
        obs_tensor = obs.to(device).view(1, m)
        
        x_post = self.online_state.view(1, n)
        P_post = self.online_P.view(1, n, n)
        
        # Prediction
        x_prior = x_post @ self.F.T.to(device)
        P_prior = self.F.to(device).view(1, n, n) @ P_post @ self.F.T.to(device).view(1, n, n)
        y_pred = x_prior @ self.H.T.to(device)
        innovation = obs_tensor - y_pred
        
        # Compute deltas
        delta_x_t = (x_post - self.online_x_prev).view(1, n)
        delta_y_t = (obs_tensor - self.online_y_prev).view(1, m)
        delta_y_hat_t = (y_pred - self.online_y_pred_prev).view(1, m)
        
        # Get adaptive matrices
        K_t, Q_t, R_t, h_q_new, h_sigma_new, h_s_new = self._compute_k_q_r(
            delta_x_t, x_prior, delta_y_t, delta_y_hat_t,
            self.online_h_q, self.online_h_sigma, self.online_h_s
        )
        
        # Update with process noise
        P_prior = P_prior + Q_t
        
        # Correction
        corr = torch.bmm(K_t, innovation.unsqueeze(-1)).squeeze(-1)
        x_post_new = x_prior + corr
        
        # Joseph-form covariance update
        I_n = torch.eye(n, device=device).view(1, n, n)
        H = self.H.to(device).view(1, m, n)
        I_KH = I_n - torch.bmm(K_t, H)
        P_post_new = I_KH @ P_prior @ I_KH.transpose(-2, -1) + torch.bmm(
            torch.bmm(K_t, R_t), K_t.transpose(-2, -1)
        )
        P_post_new = 0.5 * (P_post_new + P_post_new.transpose(-2, -1))
        P_post_new = P_post_new + self.jitter * torch.eye(n, device=device).view(1, n, n)
        
        # Update online state (detach to prevent autograd accumulation)
        self.online_state = x_post_new.view(n).detach()
        self.online_P = P_post_new.view(n, n).detach()
        self.online_x_prev = x_post.detach()
        self.online_y_prev = obs_tensor.detach()
        self.online_y_pred_prev = y_pred.detach()
        self.online_h_q = h_q_new.detach()
        self.online_h_sigma = h_sigma_new.detach()
        self.online_h_s = h_s_new.detach()
        
        return self.online_state

    def _reset_online_state(self):
        """Reset all online filtering state variables."""
        attrs = [
            "online_state", "online_P", "online_h_q", "online_h_sigma", "online_h_s",
            "online_x_prev", "online_y_prev", "online_y_pred_prev"
        ]
        for attr in attrs:
            if hasattr(self, attr):
                try:
                    delattr(self, attr)
                except Exception:
                    pass


# Corrected loss function for unsupervised learning
def unsupervised_kalman_loss(
    y_pred: torch.Tensor, 
    y_obs: torch.Tensor, 
    model_named_params=None, 
    huber_delta: float = 0.5, 
    gamma: float = 1e-3
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Unsupervised loss function for KalmanNet training.
    
    Args:
        y_pred: Predicted observations [B, T, m]
        y_obs: Actual observations [B, T, m] 
        model_named_params: Model parameters for regularization
        huber_delta: Threshold for Huber loss
        gamma: Regularization weight
        
    Returns:
        total_loss: Combined loss tensor
        loss_dict: Dictionary with loss components
    """
    if y_pred is None or y_obs is None:
        raise ValueError("y_pred and y_obs required for unsupervised loss")

    device = y_pred.device
    dtype = y_pred.dtype

    # Compute innovations (prediction errors)
    innovations = y_pred - y_obs
    innovations = torch.clamp(innovations, -10.0, 10.0)  # Numerical stability

    # Huber loss on innovations (robust to outliers)
    abs_err = torch.abs(innovations)
    delta = torch.as_tensor(huber_delta, device=device, dtype=dtype)
    
    # Huber loss: quadratic for small errors, linear for large errors
    quad_loss = 0.5 * (innovations ** 2)
    linear_loss = delta * (abs_err - 0.5 * delta)
    huber_loss = torch.where(abs_err <= delta, quad_loss, linear_loss).mean()

    # Regularization: separate handling of weight matrices and bias vectors
    reg_weights = torch.tensor(0.0, device=device, dtype=dtype)
    reg_biases = torch.tensor(0.0, device=device, dtype=dtype)
    weight_count = 0
    bias_count = 0

    if model_named_params is not None:
        for name, param in model_named_params:
            if param is None or not param.requires_grad or not torch.isfinite(param).all():
                continue
                
            name_lower = name.lower()
            if 'bias' in name_lower or param.dim() == 1:
                # L2 norm for bias terms
                reg_biases += torch.norm(param, p=2)
                bias_count += 1
            elif param.dim() >= 2:
                # Frobenius norm for weight matrices
                reg_weights += torch.norm(param, p='fro')
                weight_count += 1
            else:
                # Fallback: treat as bias
                reg_biases += torch.norm(param, p=2)
                bias_count += 1

    # Average regularization terms to make them scale-invariant
    avg_reg_weights = reg_weights / max(1, weight_count)
    avg_reg_biases = reg_biases / max(1, bias_count)
    total_reg = avg_reg_weights + avg_reg_biases

    # Total loss
    total_loss = huber_loss + gamma * total_reg

    # Numerical safety check
    if not torch.isfinite(total_loss):
        total_loss = torch.tensor(1.0, device=device, dtype=dtype)

    # Return loss components for monitoring
    loss_dict = {
        'total': float(total_loss.detach().cpu()),
        'innovation': float(huber_loss.detach().cpu()),
        'regularization': float(total_reg.detach().cpu()),
        'reg_weights': float(avg_reg_weights.detach().cpu()),
        'reg_biases': float(avg_reg_biases.detach().cpu())
    }
    
    return total_loss, loss_dict