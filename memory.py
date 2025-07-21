import torch
from device import get_optimal_device

def optimize_memory_usage():
    device = get_optimal_device()
    if device.type == 'mps':
        torch.mps.empty_cache()
        if hasattr(torch.mps, 'set_per_process_memory_fraction'):
            torch.mps.set_per_process_memory_fraction(0.9)
    elif device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.backends.cudnn.benchmark = True