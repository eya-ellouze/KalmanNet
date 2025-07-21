import torch
import torch.nn as nn
from typing import Optional, Dict, Any
from KalmanConfig import KalmanNetConfig
from device import get_optimal_device

class KalmanNet(nn.Module):
    def __init__(self,
                 state_space_model,
                 config: KalmanNetConfig,
                 prior_Q: Optional[torch.Tensor] = None,
                 prior_Sigma: Optional[torch.Tensor] = None,
                 prior_S: Optional[torch.Tensor] = None):
        super().__init__()
        self.ssm = state_space_model
        self.state_dim = state_space_model.state_dim
        self.obs_dim = state_space_model.obs_dim
        self.config = config
        self.hidden_size = config.hidden_size
        self.device = config.device or get_optimal_device()
        self.is_mps = self.device.type == 'mps'

        # Register prior covariance matrices as buffers
        self.register_buffer('prior_Q', prior_Q if prior_Q is not None else torch.eye(self.state_dim, device=self.device))
        self.register_buffer('prior_Sigma', prior_Sigma if prior_Sigma is not None else torch.eye(self.state_dim, device=self.device))
        self.register_buffer('prior_S', prior_S if prior_S is not None else torch.eye(self.obs_dim, device=self.device))

        # Input dims
        self.d_input_Q = self.state_dim * config.in_mult
        self.d_input_Sigma = self.hidden_size + self.state_dim * config.in_mult
        self.d_input_S = self.obs_dim ** 2 + 2 * self.obs_dim * config.in_mult

        # Add dropout to GRU layers as per your question
        dropout_rate = config.dropout if hasattr(config, 'dropout') else 0.0

        self.gru_Q = nn.GRU(self.d_input_Q, self.hidden_size, batch_first=True, dropout=dropout_rate if self.hidden_size > 1 else 0.0)
        self.gru_Sigma = nn.GRU(self.d_input_Sigma, self.hidden_size, batch_first=True, dropout=dropout_rate if self.hidden_size > 1 else 0.0)
        self.gru_S = nn.GRU(self.d_input_S, self.hidden_size, batch_first=True, dropout=dropout_rate if self.hidden_size > 1 else 0.0)

        # Fully connected layers for input processing
        self.FC_Q_input = nn.Sequential(
            nn.Linear(self.state_dim, self.d_input_Q),
            nn.ReLU()
        )

        self.FC_Sigma_input = nn.Sequential(
            nn.Linear(self.state_dim, self.state_dim * config.in_mult),
            nn.ReLU()
        )

        # Output processing layers
        self.FC_obs_cov = nn.Sequential(
            nn.Linear(self.hidden_size, self.obs_dim ** 2),
            nn.ReLU()
        )

        self.FC_obs_proc = nn.Sequential(
            nn.Linear(2 * self.obs_dim, 2 * self.obs_dim * config.in_mult),
            nn.ReLU()
        )

        # Kalman gain computation
        self.FC_kalman_gain = nn.Sequential(
            nn.Linear(self.hidden_size * 2, self.state_dim * self.obs_dim),
            nn.ReLU()
        )

        # Backward connection layers
        self.FC_backward1 = nn.Sequential(
            nn.Linear(self.hidden_size + self.state_dim * self.obs_dim, self.state_dim ** 2),
            nn.ReLU()
        )

        self.FC_backward2 = nn.Sequential(
            nn.Linear(self.hidden_size + self.state_dim ** 2, self.hidden_size),
            nn.ReLU()
        )

        self.to(self.device)
        self.apply(self._init_weights)

        self.reset_online_state()

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.GRU)):
            for name, param in module.named_parameters():
                if 'weight' in name:
                    with torch.no_grad():
                        param_cpu = param.detach().cpu()
                        nn.init.orthogonal_(param_cpu)
                        param.copy_(param_cpu.to(param.device))
                elif 'bias' in name:
                    nn.init.constant_(param, 0)

    def _init_gru_hidden(self, batch_size: int):
        h_Q = torch.zeros(1, batch_size, self.hidden_size, device=self.device)
        h_Sigma = torch.zeros(1, batch_size, self.hidden_size, device=self.device)
        h_S = torch.zeros(1, batch_size, self.hidden_size, device=self.device)

        if self.hidden_size >= self.state_dim ** 2:
            h_Q[:, :, :self.state_dim ** 2] = self.prior_Q.flatten().unsqueeze(0).expand(batch_size, -1)
            h_Sigma[:, :, :self.state_dim ** 2] = self.prior_Sigma.flatten().unsqueeze(0).expand(batch_size, -1)

        if self.hidden_size >= self.obs_dim ** 2:
            h_S[:, :, :self.obs_dim ** 2] = self.prior_S.flatten().unsqueeze(0).expand(batch_size, -1)

        return h_Q, h_Sigma, h_S

    def predict_step(self, x_est: torch.Tensor, F_t: torch.Tensor, H_t: torch.Tensor):
        x_pred = torch.bmm(F_t, x_est.unsqueeze(-1)).squeeze(-1)
        y_pred = torch.bmm(H_t, x_pred.unsqueeze(-1)).squeeze(-1)
        return x_pred, y_pred

    def update_step(self, x_pred: torch.Tensor, K: torch.Tensor, innovation: torch.Tensor):
        return x_pred + torch.bmm(K, innovation.unsqueeze(-1)).squeeze(-1)

    def forward(self, y_seq: torch.Tensor, x0: torch.Tensor, return_intermediate: bool = False) -> torch.Tensor:
        B, T, _ = y_seq.shape
        outputs = torch.zeros(B, T, self.state_dim, device=self.device)
        
        if return_intermediate:
            x_prior_seq = torch.zeros(B, T, self.state_dim, device=self.device)
            y_pred_seq = torch.zeros(B, T, self.obs_dim, device=self.device)
        else:
            x_prior_seq = None
            y_pred_seq = None
        
        F_t = self.ssm.F().unsqueeze(0).expand(B, -1, -1).to(self.device)
        H_t = self.ssm.H().unsqueeze(0).expand(B, -1, -1).to(self.device)
        
        x_posterior = x0.to(self.device)
        x_posterior_prev = x_posterior.clone()
        x_prior_prev = x_posterior.clone()
        y_prev = torch.bmm(H_t, x_posterior.unsqueeze(-1)).squeeze(-1)
        
        h_Q, h_Sigma, h_S = self._init_gru_hidden(B)
        
        for t in range(T):
            y_t = y_seq[:, t, :]
            
            # Prediction step
            x_prior, y_pred = self.predict_step(x_posterior, F_t, H_t)
            
            if return_intermediate:
                x_prior_seq[:, t, :] = x_prior
                y_pred_seq[:, t, :] = y_pred
            
            innovation = y_t - y_pred
            
            obs_diff = y_t - y_prev
            obs_innov_diff = innovation
            fw_evol_diff = x_posterior - x_posterior_prev
            fw_update_diff = x_posterior - x_prior_prev
            
            q_input = self.FC_Q_input(fw_update_diff).unsqueeze(1)
            out_Q, h_Q = self.gru_Q(q_input, h_Q)
            
            sigma_input = torch.cat([out_Q, self.FC_Sigma_input(fw_evol_diff).unsqueeze(1)], dim=2)
            out_Sigma, h_Sigma = self.gru_Sigma(sigma_input, h_Sigma)
            
            obs_cov = self.FC_obs_cov(out_Sigma.squeeze(1)).unsqueeze(1)
            obs_proc = self.FC_obs_proc(torch.cat([obs_diff, obs_innov_diff], dim=1)).unsqueeze(1)
            s_input = torch.cat([obs_cov, obs_proc], dim=2)
            out_S, h_S = self.gru_S(s_input, h_S)
            
            kalman_gain_flat = self.FC_kalman_gain(torch.cat([out_Sigma.squeeze(1), out_S.squeeze(1)], dim=1))
            K_t = kalman_gain_flat.view(B, self.state_dim, self.obs_dim)
            
            h_Sigma = self.FC_backward2(
                torch.cat([
                    out_Sigma.squeeze(1),
                    self.FC_backward1(torch.cat([out_S.squeeze(1), kalman_gain_flat], dim=1))
                ], dim=1)
            ).unsqueeze(0)
            
            x_posterior_prev = x_posterior.clone()
            x_posterior = self.update_step(x_prior, K_t, innovation)
            x_prior_prev = x_prior.clone()
            y_prev = y_t.clone()
            
            outputs[:, t, :] = x_posterior
        
        if return_intermediate:
            return outputs, x_prior_seq, y_pred_seq
        else:
            return outputs


    def reset_online_state(self):
        self.x_posterior_online = None
        self.x_posterior_prev_online = None
        self.x_prior_prev_online = None
        self.y_prev_online = None
        self.h_Q_online = None
        self.h_Sigma_online = None
        self.h_S_online = None

    def initialize_online_state(self, x0_initial: torch.Tensor):
        x0_initial = x0_initial.unsqueeze(0) if x0_initial.dim() == 1 else x0_initial
        self.x_posterior_online = x0_initial.to(self.device).float()
        self.x_posterior_prev_online = self.x_posterior_online.clone()
        self.x_prior_prev_online = self.x_posterior_online.clone()
        self.y_prev_online = torch.zeros(x0_initial.shape[0], self.obs_dim, device=self.device, dtype=torch.float32)
        self.h_Q_online, self.h_Sigma_online, self.h_S_online = self._init_gru_hidden(x0_initial.shape[0])

    def online_step(self, y_t: torch.Tensor):
        if self.x_posterior_online is None:
            raise RuntimeError("Call initialize_online_state() before online_step().")

        y_t = y_t.to(self.device).float()
        if y_t.dim() == 1:
            y_t = y_t.unsqueeze(0)
        elif y_t.dim() == 3:
            y_t = y_t.squeeze(1)

        if y_t.shape[0] != self.x_posterior_online.shape[0]:
            y_t = y_t.expand(self.x_posterior_online.shape[0], -1)

        F_t = self.ssm.F().unsqueeze(0).expand(y_t.shape[0], -1, -1).to(self.device)
        H_t = self.ssm.H().unsqueeze(0).expand(y_t.shape[0], -1, -1).to(self.device)

        x_prior, y_pred = self.predict_step(self.x_posterior_online, F_t, H_t)
        innovation = y_t - y_pred

        obs_diff = y_t - self.y_prev_online
        obs_innov_diff = innovation
        fw_evol_diff = self.x_posterior_online - self.x_posterior_prev_online
        fw_update_diff = self.x_posterior_online - self.x_prior_prev_online

        q_input = self.FC_Q_input(fw_update_diff).unsqueeze(1)
        out_Q, self.h_Q_online = self.gru_Q(q_input, self.h_Q_online)

        sigma_input = torch.cat([out_Q, self.FC_Sigma_input(fw_evol_diff).unsqueeze(1)], dim=2)
        out_Sigma, self.h_Sigma_online = self.gru_Sigma(sigma_input, self.h_Sigma_online)

        obs_cov = self.FC_obs_cov(out_Sigma.squeeze(1)).unsqueeze(1)

        obs_concat = torch.cat([obs_diff, obs_innov_diff], dim=1)
        if obs_concat.shape[1] != 2 * self.obs_dim:
            # Padding or trimming to expected size
            if obs_concat.shape[1] < 2 * self.obs_dim:
                padding = torch.zeros(obs_concat.shape[0], 2 * self.obs_dim - obs_concat.shape[1], device=self.device)
                obs_concat = torch.cat([obs_concat, padding], dim=1)
            else:
                obs_concat = obs_concat[:, :2 * self.obs_dim]

        obs_proc = self.FC_obs_proc(obs_concat).unsqueeze(1)
        s_input = torch.cat([obs_cov, obs_proc], dim=2)
        out_S, self.h_S_online = self.gru_S(s_input, self.h_S_online)

        kalman_gain_flat = self.FC_kalman_gain(torch.cat([out_Sigma.squeeze(1), out_S.squeeze(1)], dim=1))
        K_t = kalman_gain_flat.view(y_t.shape[0], self.state_dim, self.obs_dim)

        self.h_Sigma_online = self.FC_backward2(
            torch.cat([
                out_Sigma.squeeze(1),
                self.FC_backward1(torch.cat([out_S.squeeze(1), kalman_gain_flat], dim=1))
            ], dim=1)
        ).unsqueeze(0)

        self.x_posterior_prev_online = self.x_posterior_online.clone()
        self.x_prior_prev_online = x_prior.clone()
        self.x_posterior_online = self.update_step(x_prior, K_t, innovation)
        self.y_prev_online = y_t.clone()

        return self.x_posterior_online, x_prior, innovation

    def get_model_info(self) -> Dict[str, Any]:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "config": self.config,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "device": self.device,
            "model_size_mb": total_params * 4 / (1024 ** 2),
            "state_space_model": type(self.ssm).__name__
        }


def create_kalman_net(state_space_model, config: KalmanNetConfig, **kwargs) -> KalmanNet:
    if config.device is None:
        config.device = get_optimal_device()

    model = KalmanNet(state_space_model, config, **kwargs)

    if hasattr(torch, 'compile'):
        if config.device.type != 'mps':
            try:
                mode = 'max-autotune' if config.device.type == 'cuda' else 'default'
                model = torch.compile(model, mode=mode)
            except Exception as e:
                print(f"Compilation failed: {e}\nProceeding without compilation.")

    return model
