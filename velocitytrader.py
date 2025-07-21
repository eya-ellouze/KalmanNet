import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Dict, Any

class VelocityTrader(nn.Module):
    
    def __init__(self, 
                 velocity_threshold: float = 0.1,
                 acceleration_threshold: float = 0.05,
                 strong_accel_threshold: float = 0.2,
                 position_size: float = 1.0,
                 device: str = 'cpu'):
 
        super().__init__()
        self.velocity_threshold = velocity_threshold
        self.acceleration_threshold = acceleration_threshold
        self.strong_accel_threshold = strong_accel_threshold
        self.position_size = position_size
        self.device = device
        
        # Trading state
        self.reset_state()
        
    def reset_state(self):
        """Reset trading state"""
        self.current_position = 0.0
        self.entry_price = None
        self.trade_count = 0
        self.last_signal = 'HOLD'
        
    def get_trading_signal(self, state_estimate: torch.Tensor) -> Tuple[str, Dict[str, float]]:
        """
        Generate trading signal based on state estimate
        
        Args:
            state_estimate: [price, velocity, acceleration] from KalmanNet
            
        Returns:
            signal: 'BUY', 'SELL', or 'HOLD'
            info: Dictionary with signal details
        """
        if state_estimate.dim() > 1:
            state_estimate = state_estimate.squeeze()
            
        price = state_estimate[0].item()
        velocity = state_estimate[1].item()
        acceleration = state_estimate[2].item()
        
        # Normalize thresholds based on price level (adaptive thresholds)
        adaptive_vel_threshold = self.velocity_threshold * (price / 100.0)  # Adjust for price level
        adaptive_accel_threshold = self.acceleration_threshold * (price / 100.0)
        adaptive_strong_accel_threshold = self.strong_accel_threshold * (price / 100.0)
        
        info = {
            'price': price,
            'velocity': velocity,
            'acceleration': acceleration,
            'adaptive_vel_threshold': adaptive_vel_threshold,
            'adaptive_accel_threshold': adaptive_accel_threshold
        }
        
        # Trading Logic
        if velocity > adaptive_vel_threshold and acceleration > adaptive_accel_threshold:
            # Strong upward momentum - BUY signal
            signal = 'BUY'
            info['reason'] = 'Positive velocity with positive acceleration (increasing momentum)'
            
        elif velocity < -adaptive_vel_threshold:
            # Negative velocity - SELL signal
            signal = 'SELL'
            info['reason'] = 'Negative velocity (downward momentum)'
            
        elif acceleration < -adaptive_strong_accel_threshold:
            # Strong negative acceleration - SELL signal (momentum fading)
            signal = 'SELL'
            info['reason'] = 'Strong negative acceleration (momentum fading)'
            
        elif velocity > 0 and acceleration < -adaptive_accel_threshold:
            # Positive velocity but negative acceleration - potential reversal warning
            if self.current_position > 0:
                signal = 'SELL'
                info['reason'] = 'Positive velocity but negative acceleration (take profits)'
            else:
                signal = 'HOLD'
                info['reason'] = 'Mixed signals - velocity positive but acceleration negative'
                
        else:
            # No clear signal
            signal = 'HOLD'
            info['reason'] = 'No clear momentum signal'
            
        return signal, info
        
    def step(self, state_estimate: torch.Tensor, current_position: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:

        if isinstance(current_position, torch.Tensor):
            current_position = current_position.item()
            
        self.current_position = current_position
        
        # Get trading signal
        signal, signal_info = self.get_trading_signal(state_estimate)
        
        # Determine new position
        if signal == 'BUY':
            new_position = self.position_size
            if current_position <= 0:  # Only count as new trade if changing position
                self.trade_count += 1
                self.entry_price = signal_info['price']
                
        elif signal == 'SELL':
            new_position = -self.position_size
            if current_position >= 0:  # Only count as new trade if changing position
                self.trade_count += 1
                self.entry_price = signal_info['price']
                
        else:  # HOLD
            new_position = current_position
            
        self.last_signal = signal
        
        # Prepare trade info
        trade_info = {
            'signal': signal,
            'price': signal_info['price'],
            'velocity': signal_info['velocity'],
            'acceleration': signal_info['acceleration'],
            'position_change': new_position - current_position,
            'reason': signal_info['reason'],
            'trade_count': self.trade_count,
            'entry_price': self.entry_price
        }
        
        return torch.tensor(new_position, dtype=torch.float32, device=self.device), trade_info
        
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics"""
        return {
            'total_trades': self.trade_count,
            'current_position': self.current_position,
            'last_signal': self.last_signal,
            'entry_price': self.entry_price,
            'velocity_threshold': self.velocity_threshold,
            'acceleration_threshold': self.acceleration_threshold,
            'strong_accel_threshold': self.strong_accel_threshold
        }
        
    def to(self, device):
        """Move to device"""
        self.device = device
        return super().to(device)
        
    def __repr__(self):
        return f"VelocityTrader(vel_thresh={self.velocity_threshold}, " \
               f"accel_thresh={self.acceleration_threshold}, " \
               f"strong_accel_thresh={self.strong_accel_threshold})"