import torch
import copy

def calculate_lma_torch(series_tensor: torch.Tensor, period: int, steepness: float) -> torch.Tensor:
    """
    Simplified Logarithmic Moving Average calculation
    """
    if series_tensor.numel() < period:
        return torch.full_like(series_tensor, torch.nan)
    
    # Clamp steepness to avoid numerical issues
    steepness = max(steepness, 0.1)
    
    # Calculate weights: 1 / (log(i + steepness))^2
    i_values = torch.arange(1, period + 1, dtype=torch.float32, device=series_tensor.device)
    log_arg = i_values + steepness
    weights = 1.0 / torch.pow(torch.log(log_arg), 2)
    
    # Handle potential numerical issues
    weights = torch.clamp(weights, min=1e-8, max=1e8)
    weights = weights / weights.sum()
    
    # Pad series and calculate LMA
    pad_length = period - 1
    if pad_length > 0:
        padded_series = torch.cat([series_tensor[0].repeat(pad_length), series_tensor])
    else:
        padded_series = series_tensor
    
    # Use unfold for efficient sliding window
    windows = padded_series.unfold(0, period, 1)
    lma_values = torch.sum(windows * weights.flip(0), dim=1)
    
    return lma_values