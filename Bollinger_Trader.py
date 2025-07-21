import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Dict, Any

class BollingerBandTrader(nn.Module):
    """Bollinger Band trader using KalmanNet filtered K*std with crossover logic"""
    
    def __init__(self, window_size=20, max_position=0.3):
        super().__init__()
        self.window_size = window_size
        self.max_position = max_position
        self.register_buffer('prices', torch.zeros(window_size))
        self.register_buffer('idx', torch.tensor(0, dtype=torch.long))
        self.register_buffer('count', torch.tensor(0, dtype=torch.long))
        
        # Track previous price and band positions for crossover detection
        self.register_buffer('prev_price', torch.tensor(0.0))
        self.register_buffer('prev_upper', torch.tensor(0.0))
        self.register_buffer('prev_lower', torch.tensor(0.0))
        self.register_buffer('prev_middle', torch.tensor(0.0))
        self.register_buffer('has_prev_bands', torch.tensor(False))
        
    def reset_state(self):
        """Reset trader state"""
        self.prices.zero_()
        self.idx.zero_()
        self.count.zero_()
        self.prev_price.zero_()
        self.prev_upper.zero_()
        self.prev_lower.zero_()
        self.prev_middle.zero_()
        self.has_prev_bands.fill_(False)
        
    def update_history(self, price):
        """Add new price to history"""
        self.prices[self.idx] = price
        self.idx = (self.idx + 1) % self.window_size
        self.count = torch.min(self.count + 1, torch.tensor(self.window_size))
        
    def calculate_bands(self, price, k_std):
        """Calculate Bollinger Bands using filtered K*std directly"""
        if self.count < self.window_size:
            return None, None, None
            
        # Calculate moving average
        active_prices = self.prices[:self.count]
        middle = active_prices.mean()
        
        # Use filtered K*std directly (no need to calculate std or multiply by K)
        upper = middle + k_std
        lower = middle - k_std
        
        return middle, upper, lower
        
    def detect_crossover(self, current_price, upper, lower, middle):
        """Detect crossover events - crossing FROM inside bands TO outside bands"""
        if not self.has_prev_bands:
            return False, False, "No crossover"
            
        # Check if previous price was inside the bands
        prev_inside_bands = (self.prev_price >= self.prev_lower and 
                           self.prev_price <= self.prev_upper)
        
        # Upper breakout: was inside, now above upper band
        upper_crossover = (prev_inside_bands and current_price > upper)
        
        # Lower breakout: was inside, now below lower band  
        lower_crossover = (prev_inside_bands and current_price < lower)
        
        crossover_type = "No crossover"
        if upper_crossover:
            crossover_type = "Upper breakout"
        elif lower_crossover:
            crossover_type = "Lower breakout"
            
        return upper_crossover, lower_crossover, crossover_type
        
    def generate_signal(self, price, middle, upper, lower, prev_position):
        """Generate trading signals based on crossover logic"""
        if middle is None:
            return prev_position, "Hold"
            
        # Detect crossover events
        upper_crossover, lower_crossover, crossover_type = self.detect_crossover(price, upper, lower, middle)
        
        if lower_crossover:
            # Price broke below lower band (oversold) - Buy signal
            return torch.tensor(self.max_position), f"Buy ({crossover_type})"
            
        elif upper_crossover:
            # Price broke above upper band (overbought) - Sell signal
            return torch.tensor(-self.max_position), f"Sell ({crossover_type})"
            
        elif prev_position != 0 and self.should_exit_position(price, middle, upper, lower, prev_position):
            # Exit existing position
            return torch.tensor(0.0), "Exit"
            
        else:
            # Hold current position
            return prev_position, "Hold"
            
    def should_exit_position(self, price, middle, upper, lower, position):
        """Determine if we should exit current position"""
        band_width = upper - lower
        if band_width == 0:
            return False
            
        # Exit if price returns close to middle band
        distance_to_middle = abs(price - middle)
        threshold = 0.2 * band_width  # Exit when within 20% of band width from middle
        
        return distance_to_middle < threshold
        
    def step(self, state_est, current_position):
        """Main trading step using state vector [price, velocity, k*std]"""
        # Extract components from state vector
        price = state_est[0] if state_est.dim() == 1 else state_est[0, 0]
        velocity = state_est[1] if state_est.dim() == 1 else state_est[0, 1]
        k_std = state_est[2] if state_est.dim() == 1 else state_est[0, 2]
        
        # Ensure k_std is positive (volatility measure)
        k_std = torch.abs(k_std)
        
        # Update price history
        self.update_history(price)
        
        # Calculate bands using filtered K*std
        middle, upper, lower = self.calculate_bands(price, k_std)
        
        # Generate signal with crossover logic
        new_position, signal = self.generate_signal(price, middle, upper, lower, current_position)
        
        # Update previous values for next crossover detection
        if middle is not None:
            self.prev_price = price
            self.prev_upper = upper
            self.prev_lower = lower
            self.prev_middle = middle
            self.has_prev_bands.fill_(True)
        
        # Prepare info
        info = {
            'price': price.item(),
            'velocity': velocity.item(),
            'k_std': k_std.item(),
            'middle_band': middle.item() if middle is not None else 0.0,
            'upper_band': upper.item() if upper is not None else 0.0,
            'lower_band': lower.item() if lower is not None else 0.0,
            'signal': signal,
            'position_size': abs(new_position.item()),
            'ready': middle is not None,
            'has_prev_bands': self.has_prev_bands.item()
        }
        
        return new_position, info