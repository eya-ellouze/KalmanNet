import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
import random
import time
import plotly.graph_objects as go
from KalmanNet_Bollinger_Band.KalmanNet_3GRU import KalmanNet3GRU, KalmanNetConfig, create_optimized_kalman_net, optimize_memory_usage, get_optimal_device
from KalmanNet_Bollinger_Band.Early_Stopping import EarlyStopping # Make sure this is the updated Early_Stopping.py
from KalmanNet_Bollinger_Band.lma_utils import calculate_lma_torch 

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available(): 
        torch.mps.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(42) 
device = get_optimal_device() 
print(f"Using {device} for computations.")
optimize_memory_usage()

seq_len = 30 # Increased sequence length to provide more context
batch_size = 64
epochs = 30 # Increased max epochs to allow for longer training if early stopping is modified
gamma = 0 # Regularization parameter (L2 for model weights, currently off)
lr = 1e-5 # Adjusted learning rate - often a key factor for early plateaus
hidden_size = 32 # Increased hidden size for more model capacity

lma_period = 20 
steepness_init = 2.0 # Initial steepness

# Early Stopping Parameters
patience = 7
min_delta = 1e-6 # Minimum change in validation loss to qualify as an improvement
restore_best_weights = True 

# --- Data Loading and Preprocessing ---
try:
    df = pd.read_csv("/Users/Eya/Downloads/ES_10_Min_2023_09_25-2025_06_05.txt")
except FileNotFoundError:
    print("Error: File not found. Please check the path to your CSV file.")
    exit() 

df["Datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"])
df.sort_values("Datetime", inplace=True)

target_col = "Close" 
close_series = df[target_col].astype(np.float32)

df.loc[:, 'Velocity'] = close_series.diff().fillna(0).astype(np.float32)
df.loc[:, 'Acceleration'] = df['Velocity'].diff().fillna(0).astype(np.float32)

features_for_state = ["Close", "Velocity", "Acceleration"]
states_data = df[features_for_state].values.astype(np.float32) 
observations_data = df[[target_col]].values.astype(np.float32)

# Calculate normalization parameters on the entire dataset
state_min = states_data.min(axis=0)
state_max = states_data.max(axis=0)

states_normalized = (states_data - state_min) / (state_max - state_min + 1e-9)
observations_normalized = (observations_data - state_min[0]) / (state_max[0] - state_min[0] + 1e-9)

def create_sequences_with_raw_obs(states_norm, obs_norm, raw_close_values, seq_len_param):
    """
    Creates overlapping sequences for training/validation.
    target_sequences are shifted by 1 relative to state_sequences.
    """
    state_sequences, target_sequences, raw_close_sequences = [], [], []
    for i in range(len(states_norm) - seq_len_param):
        state_sequences.append(states_norm[i:i+seq_len_param])
        target_sequences.append(obs_norm[i+1:i+seq_len_param+1]) # Target is next 'seq_len_param' observations
        raw_close_sequences.append(raw_close_values[i:i+seq_len_param].reshape(-1, 1)) 
            
    return np.array(state_sequences), np.array(target_sequences), np.array(raw_close_sequences)

# Split data into training and validation sets based on the original data length
train_split_idx = int(len(states_normalized) * 0.8)

train_states, train_targets, train_raw_close = create_sequences_with_raw_obs(
    states_normalized[:train_split_idx], 
    observations_normalized[:train_split_idx], 
    close_series.values[:train_split_idx], 
    seq_len
)
# val_states_all, val_targets_all, val_raw_close_all will be used for both val_loader and vis_sample
val_states_all, val_targets_all, val_raw_close_all = create_sequences_with_raw_obs(
    states_normalized[train_split_idx:], 
    observations_normalized[train_split_idx:], 
    close_series.values[train_split_idx:], 
    seq_len
)

def create_tensor_dataset(states, targets, raw_close):
    """Converts numpy arrays to PyTorch tensors and creates a TensorDataset."""
    states_tensor = torch.tensor(states, dtype=torch.float32).to(device)
    targets_tensor = torch.tensor(targets, dtype=torch.float32).to(device)
    raw_close_tensor = torch.tensor(raw_close, dtype=torch.float32).to(device)
    initial_states_tensor = states_tensor[:, 0, :] # Initial state for each sequence in batch
    return TensorDataset(raw_close_tensor, initial_states_tensor, targets_tensor)

train_dataset = create_tensor_dataset(train_states, train_targets, train_raw_close)
val_dataset = create_tensor_dataset(val_states_all, val_targets_all, val_raw_close_all)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)

# --- Model Setup ---
config = KalmanNetConfig(
    state_dim=3, 
    obs_dim=1,   
    hidden_size=hidden_size, 
    device=device
)
model = create_optimized_kalman_net(config)

steepness_param = torch.nn.Parameter(torch.tensor([steepness_init], dtype=torch.float32, device=device))

# Add steepness_param to the optimizer
optimizer = torch.optim.Adam(list(model.parameters()) + [steepness_param], lr=lr)

# Learning Rate Scheduler: Reduces LR when validation loss plateaus
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, 
    mode='min', 
    factor=0.5, # Reduce LR by half
    patience=5, # Number of epochs with no improvement after which learning rate will be reduced
    min_lr=1e-7 # Minimum learning rate
)
early_stopping = EarlyStopping(patience=patience, min_delta=min_delta, 
                               restore_best_weights=restore_best_weights, verbose=True)

print(f"Model created with {sum(p.numel() for p in model.parameters() if p.requires_grad) + steepness_param.numel()} parameters (including LMA steepness)")
print(f"Model size: {model.get_model_info()['model_size_mb']:.2f} MB")
print(f"Early stopping patience: {patience} epochs, LR scheduler patience: {scheduler.patience} epochs")

def kalmannet_loss(state_estimates, observation_predictions, target_observations, model, gamma):
    mse = F.mse_loss(observation_predictions, target_observations)
    
    if gamma > 0:
        l2_reg = sum(torch.sum(p ** 2) for p in model.parameters() if p.requires_grad)
        return mse + gamma * l2_reg
    else:
        return mse

# --- Overfit Test (Sanity Check) ---
print("\nRunning overfit test on small batch (sanity check)...")
model.train()
small_batch = next(iter(train_loader))
raw_close_batch, initial_states_batch, target_observations_batch = small_batch

optimizer.zero_grad()

lma_input_batch = torch.empty_like(raw_close_batch).to(device)
for i in range(raw_close_batch.shape[0]):
    steepness_param.data.clamp_(min=1e-4) # Clamping to 0.0001 to prevent log(0) issues or division by zero
    lma_sequence = calculate_lma_torch(raw_close_batch[i, :, 0], lma_period, steepness_param.item())
    lma_sequence_normalized = (lma_sequence - state_min[0]) / (state_max[0] - state_min[0] + 1e-9)
    lma_input_batch[i, :, 0] = lma_sequence_normalized.squeeze(-1)

state_estimates = model(lma_input_batch, initial_states_batch)
B, T, state_dim = state_estimates.shape
state_estimates_flat = state_estimates.reshape(B * T, state_dim)
observation_predictions = torch.matmul(state_estimates_flat, model.H.T).reshape(B, T, -1)

loss = kalmannet_loss(state_estimates, observation_predictions, target_observations_batch, model, gamma)
loss.backward()
optimizer.step()
print(f"[Overfit Test] Loss after one step: {loss.item():.6f}")
print(f"[Overfit Test] Steepness after one step: {steepness_param.item():.6f}")

vis_seq_len = 250 

vis_data_start_idx_in_original_df = train_split_idx + seq_len 
if vis_data_start_idx_in_original_df + vis_seq_len > len(observations_normalized):
    vis_seq_len = len(observations_normalized) - vis_data_start_idx_in_original_df -1 # -1 for 1 step ahead target
    if vis_seq_len <= 0:
        print("Not enough data for interactive plot after adjusting. Disabling interactive plot.")
        interactive_plot_enabled = False
    else:
        print(f"Adjusted vis_seq_len to {vis_seq_len} due to data limits for interactive plot.")
        interactive_plot_enabled = True
else:
    interactive_plot_enabled = True

if interactive_plot_enabled:

    lma_input_start_for_vis = max(0, vis_data_start_idx_in_original_df - lma_period + 1)
    
    vis_raw_close_for_lma = close_series.values[lma_input_start_for_vis : vis_data_start_idx_in_original_df + vis_seq_len +1] # +1 for the last LMA input point
    
    vis_initial_state_full = states_normalized[vis_data_start_idx_in_original_df, :].reshape(1, -1)
 
    vis_targets_series_full = observations_normalized[vis_data_start_idx_in_original_df + 1 : vis_data_start_idx_in_original_df + vis_seq_len + 1].reshape(-1, 1)

    
    vis_initial_state_tensor = torch.tensor(vis_initial_state_full, dtype=torch.float32).to(device)
    vis_targets_tensor = torch.tensor(vis_targets_series_full, dtype=torch.float32).unsqueeze(0).to(device) # Add batch dim

    fig, ax = plt.subplots(figsize=(12, 6))
    line_true, = ax.plot([], [], 'o-', label='True Close (Val Sample)', markersize=2, alpha=0.7)
    line_pred, = ax.plot([], [], 's--', label='Predicted Close (Val Sample)', markersize=2, alpha=0.7)
    ax.set_title("Predicted vs True Close Price (Long Val Sample) - Epoch 0")
    ax.set_xlabel("Time Step (relative to visualization start)")
    ax.set_ylabel("Normalized Close Price")
    ax.legend()
    ax.grid(True)
    plt.ion() # Turn on interactive mode
    plt.show()

print("\nStarting main KalmanNet training loop...")
train_losses, val_losses = [], []
steepness_history = []
current_lr_history = [] 

for epoch in range(epochs):
    model.train()
    total_loss = 0
    num_batches = 0
    
    for batch_idx, (raw_close_batch, initial_states_batch, target_observations_batch) in enumerate(train_loader):
        optimizer.zero_grad()

        lma_input_batch = torch.empty_like(raw_close_batch).to(device)
        for i in range(raw_close_batch.shape[0]):
            steepness_param.data.clamp_(min=1e-4)
            lma_sequence = calculate_lma_torch(raw_close_batch[i, :, 0], lma_period, steepness_param.item())
            lma_sequence_normalized = (lma_sequence - state_min[0]) / (state_max[0] - state_min[0] + 1e-9)
            lma_input_batch[i, :, 0] = lma_sequence_normalized.squeeze(-1)

        state_estimates = model(lma_input_batch, initial_states_batch)
        
        B, T, state_dim = state_estimates.shape
        state_estimates_flat = state_estimates.reshape(B * T, state_dim)
        observation_predictions = torch.matmul(state_estimates_flat, model.H.T).reshape(B, T, -1)
        
        loss = kalmannet_loss(state_estimates, observation_predictions, target_observations_batch, model, gamma)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    avg_train_loss = total_loss / num_batches
    steepness_history.append(steepness_param.item())
    current_lr_history.append(optimizer.param_groups[0]['lr']) # Store current LR

    model.eval()
    val_loss = 0
    num_val_batches = 0
    
    with torch.no_grad():
        for raw_close_val, initial_states_val, target_observations_val in val_loader:
            lma_input_val = torch.empty_like(raw_close_val).to(device)
            for i in range(raw_close_val.shape[0]):
                steepness_param.data.clamp_(min=1e-4)
                lma_sequence_val = calculate_lma_torch(raw_close_val[i, :, 0], lma_period, steepness_param.item())
                lma_sequence_val_normalized = (lma_sequence_val - state_min[0]) / (state_max[0] - state_min[0] + 1e-9)
                lma_input_val[i, :, 0] = lma_sequence_val_normalized.squeeze(-1)
                
            state_estimates_val = model(lma_input_val, initial_states_val)
            
            B, T, state_dim = state_estimates_val.shape
            state_estimates_flat_val = state_estimates_val.reshape(B * T, state_dim)
            observation_predictions_val = torch.matmul(state_estimates_flat_val, model.H.T).reshape(B, T, -1)
            
            val_loss += kalmannet_loss(state_estimates_val, observation_predictions_val, target_observations_val, model, gamma).item()
            num_val_batches += 1
    
    avg_val_loss = val_loss / num_val_batches
    
    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)
    
    print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, "
          f"Steepness: {steepness_param.item():.6f}, LR: {optimizer.param_groups[0]['lr']:.8f}")
    
    # Step the learning rate scheduler
    scheduler.step(avg_val_loss)

    # Update interactive plot with the longer visualization sequence
    if interactive_plot_enabled and ((epoch + 1) % 5 == 0 or epoch == 0 or epoch == epochs - 1):
        with torch.no_grad():
            steepness_param.data.clamp_(min=1e-4)
            lma_sequence_vis_full = calculate_lma_torch(
                torch.tensor(vis_raw_close_for_lma, dtype=torch.float32).to(device), 
                lma_period, steepness_param.item()
            )
            lma_input_vis_core = lma_sequence_vis_full[vis_raw_close_for_lma.shape[0] - vis_seq_len:]
            lma_input_vis_normalized = (lma_input_vis_core - state_min[0]) / (state_max[0] - state_min[0] + 1e-9)
            lma_input_vis_tensor = lma_input_vis_normalized.unsqueeze(0).unsqueeze(-1)
            
            state_estimates_vis = model(lma_input_vis_tensor, vis_initial_state_tensor)
            observation_predictions_vis = torch.matmul(
                state_estimates_vis.reshape(-1, state_dim), model.H.T
            ).reshape(state_estimates_vis.shape[0], state_estimates_vis.shape[1], -1)

            true_seq_vis = vis_targets_tensor[0, :, 0].cpu().numpy()
            pred_seq_vis = observation_predictions_vis[0, :, 0].cpu().numpy()
            
            line_true.set_data(np.arange(vis_seq_len), true_seq_vis)
            line_pred.set_data(np.arange(vis_seq_len), pred_seq_vis)
            ax.relim(); ax.autoscale_view()
            plt.draw(); plt.pause(0.1)

    early_stopping(avg_val_loss, model, steepness_param)
    if early_stopping.early_stop:
        print(f"Early stopping triggered! Best validation loss: {early_stopping.best_loss:.6f}")
        print(f"Stopping training at epoch {epoch+1}")
        break

if interactive_plot_enabled:
    plt.ioff()
    plt.close(fig)

if early_stopping.early_stop and early_stopping._should_restore_weights:
    early_stopping.restore_best_weights(model, steepness_param)

print(f"\nTraining completed after {len(train_losses)} epochs")
print(f"Best validation loss: {early_stopping.best_loss:.6f}")
print(f"Final steepness parameter: {steepness_param.item():.6f}")

# Plotting Training & Validation Loss
plt.figure(figsize=(12, 5))
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training & Validation Loss")
plt.legend()
plt.grid()
plt.show()

# Plotting Steepness Parameter History
plt.figure(figsize=(12, 5))
plt.plot(steepness_history, label="Steepness Parameter", color='purple')
plt.xlabel("Epoch")
plt.ylabel("Steepness Value")
plt.title("Evolution of LMA Steepness Parameter During Training")
plt.legend()
plt.grid()
plt.show()

# Plotting Learning Rate History
plt.figure(figsize=(12, 5))
plt.plot(current_lr_history, label="Learning Rate", color='blue')
plt.xlabel("Epoch")
plt.ylabel("Learning Rate")
plt.title("Evolution of Learning Rate During Training")
plt.legend()
plt.grid()
plt.show()

# --- REAL-TIME CONTINUOUS PREDICTION PLOTTING (Matplotlib) ---
print("\nStarting real-time continuous prediction plotting…")
model.eval()

num_full_predictions = len(close_series) - seq_len
continuous_predictions_denormalized = np.full(num_full_predictions, np.nan)
true_full_series = close_series.values[seq_len:]
dates_full_series = df["Datetime"].iloc[seq_len:].reset_index(drop=True)

plt.ion()
fig_rt, ax_rt = plt.subplots(figsize=(12,6))
line_true_rt, = ax_rt.plot([], [], label="True Close", color='blue')
line_pred_rt, = ax_rt.plot([], [], label="Predicted Close", color='red', linestyle='--')
ax_rt.set_title("Real-Time 1-Step Ahead Prediction")
ax_rt.set_xlabel("Index")
ax_rt.set_ylabel("Close Price")
ax_rt.legend()
ax_rt.grid(True)

with torch.no_grad():
    for i in range(num_full_predictions):
        # Build and normalize LMA input
        raw_window = close_series.values[max(0,i-lma_period+1): i+seq_len+1]
        steepness_param.data.clamp_(min=1e-4)
        lma_seq_full = calculate_lma_torch(
            torch.tensor(raw_window, dtype=torch.float32).to(device),
            lma_period, steepness_param.item()
        )
        lma_seq_input = lma_seq_full[-seq_len:]
        lma_norm = (lma_seq_input - state_min[0]) / (state_max[0] - state_min[0] + 1e-9)
        inp_tensor = lma_norm.unsqueeze(0).unsqueeze(-1).to(device)

        init_state = torch.tensor(states_normalized[i], dtype=torch.float32).unsqueeze(0).to(device)
        est_states = model(inp_tensor, init_state)
        pred_obs = torch.matmul(est_states[0,-1,:], model.H.T).item()
        continuous_predictions_denormalized[i] = pred_obs * (state_max[0]-state_min[0]) + state_min[0]

        # Update Matplotlib plot
        line_true_rt.set_data(np.arange(i+1), true_full_series[:i+1])
        line_pred_rt.set_data(np.arange(i+1), continuous_predictions_denormalized[:i+1])
        ax_rt.relim(); ax_rt.autoscale_view()
        plt.pause(0.001)

plt.ioff()
plt.show()

# --- FINAL ZOOMABLE PLOT (Plotly) ---
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=dates_full_series, y=true_full_series,
    mode='lines', name='True Close'
))
fig.add_trace(go.Scatter(
    x=dates_full_series, y=continuous_predictions_denormalized,
    mode='lines', name='Predicted Close'
))
fig.update_layout(
    title="Full Dataset: Continuous 1-Step Ahead Predictions",
    xaxis_title="Datetime",
    yaxis_title="Close Price",
    hovermode="x unified",
    template="plotly_white",
    height=600
)
fig.show()

print("\nAll main operations completed successfully!")
