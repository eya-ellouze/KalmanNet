import torch
import copy

class EarlyStopping:
    def __init__(self, patience=10, min_delta=1e-6, verbose=False):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False
        self.best_model_state = None
        self.best_params = {}
        
    def __call__(self, val_loss, model, **params):
        """Check if early stopping should be triggered"""
        if self.best_loss - val_loss > self.min_delta:
            if self.verbose:
                print(f"New best validation loss: {val_loss:.6f}")
            self.best_loss = val_loss
            self.counter = 0
            
            # Save best model state
            self.best_model_state = copy.deepcopy(model.state_dict())
            
            # Save additional parameters
            self.best_params = {}
            for k, v in params.items():
                if isinstance(v, torch.Tensor):
                    self.best_params[k] = v.item()
                else:
                    self.best_params[k] = v
        else:
            self.counter += 1
            if self.verbose:
                print(f"No improvement for {self.counter}/{self.patience} epochs")
            
            if self.counter >= self.patience:
                self.early_stop = True
                
        return self.early_stop
    
    def restore_best_weights(self, model, **param_tensors):
        """Restore the best model weights and parameters"""
        if self.best_model_state is None:
            if self.verbose:
                print("No best weights to restore.")
            return
            
        if self.verbose:
            print(f"Restoring best model weights (loss: {self.best_loss:.6f})")
            
        model.load_state_dict(self.best_model_state)
        
        # Restore parameters
        for param_name, param_tensor in param_tensors.items():
            if param_name in self.best_params:
                with torch.no_grad():
                    param_tensor.data = torch.tensor(
                        self.best_params[param_name],
                        dtype=param_tensor.dtype,
                        device=param_tensor.device
                    )