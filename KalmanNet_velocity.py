import os
import sys
import torch
import numpy as np
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader
import warnings

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.offline import plot

os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__))))

# Import existing functions from your BB test file
from kalmanNet_BB_test import (
    set_seed,
    create_sequences,
    calculate_basic_metrics,
    prediction_loss,
    get_optimal_device
)

from Early_Stopping import EarlyStopping
from KalmanConfig import KalmanNetConfig
from KalmanNet import KalmanNet, create_kalman_net
from VelocityTrader import VelocityTrader  # Import your velocity trader
from PriceVelAccModel import PriceVelAccModel  # Import your state space model

warnings.filterwarnings('ignore')

def velocity_trade_realtime(
    kalman_model: KalmanNet,
    velocity_trader: VelocityTrader,
    current_observation_norm: torch.Tensor,
    current_position: torch.Tensor,
    state_denorm_params: tuple
):
    
    # Get KalmanNet state estimate
    kalman_state_estimate, _, _ = kalman_model.online_step(current_observation_norm)
    
    # Denormalize state for trading
    state_min, state_range = state_denorm_params
    state_denorm = kalman_state_estimate.squeeze(0).cpu() * state_range + state_min
    
    # Get trading signal from Velocity Trader
    new_position, trade_info = velocity_trader.step(state_denorm, current_position)
    
    return new_position, trade_info, kalman_state_estimate

def create_velocity_plots(results_df, metrics, estimated_states_df):
    """Create interactive plots for velocity trading results"""
    try:
        results_df['Date'] = pd.to_datetime(results_df['Date'])
        
        positions = results_df['Position'].values
        position_changes = np.diff(np.concatenate(([0.], positions)))
        buy_indices_plot = np.where(position_changes > 0)[0]
        sell_indices_plot = np.where(position_changes < 0)[0]
        
        fig = make_subplots(
            rows=4, cols=1,
            subplot_titles=[
                'Price with KalmanNet Estimate & Trade Signals',
                'Velocity & Acceleration Estimates',
                'Position & Equity Curve',
                'Returns Distribution'
            ],
            specs=[[{"secondary_y": False}],
                   [{"secondary_y": True}],
                   [{"secondary_y": True}],
                   [{"secondary_y": False}]],
            vertical_spacing=0.08,
            row_heights=[0.35, 0.25, 0.25, 0.15]
        )
        
        # Price and estimates
        fig.add_trace(go.Scatter(x=results_df['Date'], y=results_df['Price'], 
                                mode='lines', name='Actual Price', 
                                line=dict(color='blue', width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=estimated_states_df['Date'], y=estimated_states_df['Estimated Price'], 
                                mode='lines', name='Estimated Price (KalmanNet)', 
                                line=dict(color='purple', width=1.5, dash='dot')), row=1, col=1)
        
        # Trade signals
        if len(buy_indices_plot) > 0:
            fig.add_trace(go.Scatter(x=results_df['Date'].iloc[buy_indices_plot],
                                   y=results_df['Price'].iloc[buy_indices_plot],
                                   mode='markers', name='Buy Signal',
                                   marker=dict(symbol='triangle-up', size=10, color='green')), row=1, col=1)
        if len(sell_indices_plot) > 0:
            fig.add_trace(go.Scatter(x=results_df['Date'].iloc[sell_indices_plot],
                                   y=results_df['Price'].iloc[sell_indices_plot],
                                   mode='markers', name='Sell Signal',
                                   marker=dict(symbol='triangle-down', size=10, color='red')), row=1, col=1)
        
        # Velocity and acceleration
        fig.add_trace(go.Scatter(x=estimated_states_df['Date'], y=estimated_states_df['Estimated Velocity'],
                                mode='lines', name='Estimated Velocity',
                                line=dict(color='orange', width=1.5)), row=2, col=1)
        fig.add_trace(go.Scatter(x=estimated_states_df['Date'], y=estimated_states_df['Estimated Acceleration'],
                                mode='lines', name='Estimated Acceleration',
                                line=dict(color='red', width=1.5)), row=2, col=1, secondary_y=True)
        
        # Position and equity
        fig.add_trace(go.Scatter(x=results_df['Date'], y=positions, 
                                mode='lines', name='Position', 
                                line=dict(color='purple', width=1.5)), row=3, col=1)
        fig.add_trace(go.Scatter(x=results_df['Date'], y=results_df['Equity'], 
                                mode='lines', name='Equity Curve', 
                                line=dict(color='green', width=2)), row=3, col=1, secondary_y=True)
        
        # Returns distribution
        non_zero_returns = results_df['Returns'][results_df['Returns'] != 0]
        fig.add_trace(go.Histogram(x=non_zero_returns, name='Returns Distribution', 
                                  nbinsx=50, marker_color='lightblue'), row=4, col=1)
        
        fig.update_layout(
            title=f'Velocity Trading Results - Total Return: {metrics["Total Return (%)"]:.2f}%, Sharpe: {metrics["Sharpe Ratio"]:.3f}, Num Trades: {metrics["Num Trades"]}',
            xaxis_title='Date',
            height=1200,
            showlegend=True,
            hovermode="x unified",
            xaxis=dict(rangeslider_visible=True)
        )
        
        fig.update_yaxes(title_text="Price", row=1, col=1)
        fig.update_yaxes(title_text="Velocity", row=2, col=1, secondary_y=False)
        fig.update_yaxes(title_text="Acceleration", row=2, col=1, secondary_y=True)
        fig.update_yaxes(title_text="Position", row=3, col=1, secondary_y=False)
        fig.update_yaxes(title_text="Equity", row=3, col=1, secondary_y=True)
        fig.update_yaxes(title_text="Frequency", row=4, col=1)
        
        return fig
    except Exception as e:
        print(f"Error creating plots: {e}")
        return None

def main():
    set_seed(42)
    device = get_optimal_device()
    print(f"Using {device} for computations.")
    
    # Hyperparameters
    seq_len = 30
    batch_size = 32
    epochs = 30
    lr = 1e-4
    hidden_size = 64
    initial_capital = 10000.0
    patience = 5
    
    # Velocity trader parameters
    velocity_threshold = 0.1
    acceleration_threshold = 0.05
    strong_accel_threshold = 0.2
    
    # Load data
    try:
        file_path = "/Users/Eya/Downloads/ES_10_Min_2023_09_25-2025_06_05.txt"
        df = pd.read_csv(file_path)
        print(f"Loaded data with {len(df)} rows from {file_path}")
    except FileNotFoundError:
        print("Error: Data file not found. Please ensure the file exists at the specified path.")
        return
    
    # Prepare data
    df["Datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"])
    df.sort_values("Datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    # Initialize state space model
    price_model = PriceVelAccModel(dt=1.0, device=device)
    state_dim = price_model.state_dim
    obs_dim = price_model.obs_dim
    
    # Prepare features for velocity/acceleration model
    close_series = df["Close"].astype(np.float32)
    
    # Calculate velocity (price differences)
    velocity = close_series.diff().fillna(0).astype(np.float32)
    
    # Calculate acceleration (velocity differences)
    acceleration = velocity.diff().fillna(0).astype(np.float32)
    
    # Create state and observation data
    # State: [price, velocity, acceleration]
    # Observation: velocity (as per your model's H matrix)
    states_data = np.column_stack([
        close_series.values,
        velocity.values, 
        acceleration.values
    ]).astype(np.float32)
    
    observations_data = velocity.values.reshape(-1, 1).astype(np.float32)  # Observing velocity
    
    # Normalize data
    state_min = states_data.min(axis=0)
    state_max = states_data.max(axis=0)
    state_range = state_max - state_min
    state_range[state_range < 1e-9] = 1.0
    states_normalized = (states_data - state_min) / state_range
    
    obs_min = observations_data.min()
    obs_max = observations_data.max()
    obs_range = obs_max - obs_min
    if obs_range < 1e-9: obs_range = 1.0
    observations_normalized = (observations_data - obs_min) / obs_range
    
    # Split data
    train_split = int(len(states_normalized) * 0.8)
    print(f"Training on {train_split} samples, testing on {len(states_normalized) - train_split} samples")
    
    # Create sequences
    try:
        train_states, train_obs, train_initial = create_sequences(
            states_normalized[:train_split],
            observations_normalized[:train_split],
            seq_len
        )
        
        val_states, val_obs, val_initial = create_sequences(
            states_normalized[train_split:],
            observations_normalized[train_split:],
            seq_len
        )
        
        print(f"Created {len(train_states)} training sequences and {len(val_states)} validation sequences")
        
    except ValueError as e:
        print(f"Error creating sequences: {e}")
        return
    
    # Create datasets
    train_dataset = TensorDataset(
        torch.tensor(train_obs, dtype=torch.float32),
        torch.tensor(train_initial, dtype=torch.float32),
        torch.tensor(train_states, dtype=torch.float32)
    )
    
    val_dataset = TensorDataset(
        torch.tensor(val_obs, dtype=torch.float32),
        torch.tensor(val_initial, dtype=torch.float32),
        torch.tensor(val_states, dtype=torch.float32)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Create model
    config = KalmanNetConfig(state_dim=state_dim, obs_dim=obs_dim, hidden_size=hidden_size, device=device)
    model = create_kalman_net(price_model, config)
    
    # Create velocity trader
    trader = VelocityTrader(
        velocity_threshold=velocity_threshold,
        acceleration_threshold=acceleration_threshold,
        strong_accel_threshold=strong_accel_threshold,
        device=device
    )
    
    # Optimizer and early stopping
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    early_stopping = EarlyStopping(patience=patience, verbose=True)
    
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Training loop
    print("\nStarting training...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        
        for batch_idx, (obs_batch, initial_batch, target_states_batch) in enumerate(train_loader):
            try:
                obs_batch = obs_batch.to(device)
                initial_batch = initial_batch.to(device)
                target_states_batch = target_states_batch.to(device)
                
                optimizer.zero_grad()
                
                # Forward pass
                state_estimates = model(obs_batch, initial_batch)
                
                # Loss on state prediction
                loss = prediction_loss(state_estimates, target_states_batch)
                
                if torch.isnan(loss):
                    print(f"NaN loss detected at epoch {epoch+1}, batch {batch_idx}")
                    continue
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss += loss.item()
                
            except Exception as e:
                print(f"Error in training batch {batch_idx}: {e}")
                continue
        
        # Validation
        model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for obs_val, initial_val, target_states_val in val_loader:
                try:
                    obs_val = obs_val.to(device)
                    initial_val = initial_val.to(device)
                    target_states_val = target_states_val.to(device)
                    
                    state_estimates_val = model(obs_val, initial_val)
                    val_loss += prediction_loss(state_estimates_val, target_states_val).item()
                    
                except Exception as e:
                    print(f"Error in validation batch: {e}")
                    continue
        
        avg_train_loss = train_loss / len(train_loader) if len(train_loader) > 0 else float('inf')
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else float('inf')
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")
        
        early_stop_triggered = early_stopping(avg_val_loss, model)
        if early_stop_triggered:
            print(f"Early stopping at epoch {epoch+1}")
            break
    
    early_stopping.restore_best_weights(model)
    
    # Testing phase
    print("\nRunning out-of-sample test...")
    
    test_start_idx = train_split
    test_dates = df["Datetime"].iloc[test_start_idx:].reset_index(drop=True)
    test_prices_raw = close_series.values[test_start_idx:]
    test_obs_norm = observations_normalized[test_start_idx:]
    
    print(f"Testing on {len(test_prices_raw)} price points")
    
    # Initialize for online processing
    initial_state_norm = torch.tensor(states_normalized[test_start_idx], dtype=torch.float32).to(device)
    model.initialize_online_state(initial_state_norm)
    trader.reset_state()
    
    # Trading simulation
    positions = []
    estimated_prices = []
    estimated_velocities = []
    estimated_accelerations = []
    
    current_position = torch.tensor(0.0, dtype=torch.float32)
    state_denorm_params = (state_min, state_range)
    
    model.eval()
    with torch.no_grad():
        for t in range(len(test_prices_raw)):
            current_obs_norm = torch.tensor([test_obs_norm[t]], dtype=torch.float32).to(device)
            
            # Get trading signal
            new_position, trade_info, kalman_state_estimate = velocity_trade_realtime(
                model, trader, current_obs_norm, current_position, state_denorm_params
            )
            
            positions.append(new_position.item())
            current_position = new_position
            
            # Store estimates (denormalized)
            estimated_state_denorm = kalman_state_estimate.squeeze(0).cpu().numpy() * state_range + state_min
            estimated_prices.append(estimated_state_denorm[0])
            estimated_velocities.append(estimated_state_denorm[1])
            estimated_accelerations.append(estimated_state_denorm[2])
    
    # Calculate returns and metrics
    positions_array = np.array(positions)
    returns = np.zeros_like(test_prices_raw)
    if len(test_prices_raw) > 1:
        returns[1:] = positions_array[:-1] * np.diff(test_prices_raw)
    
    equity_curve = np.cumsum(returns) + initial_capital
    metrics = calculate_basic_metrics(returns[1:], equity_curve)
    
    # Print results
    print(f"\nVelocity Trading Results:")
    print(f"Total Return: {metrics['Total Return (%)']:.2f}%")
    print(f"Sharpe Ratio: {metrics['Sharpe Ratio']:.3f}")
    print(f"Max Drawdown: {metrics['Max Drawdown (%)']:.2f}%")
    print(f"Number of trades: {metrics['Num Trades']}")
    print(f"Final equity: ${equity_curve[-1]:.2f}")
    
    # Save results
    try:
        results_df = pd.DataFrame({
            'Date': test_dates,
            'Price': test_prices_raw,
            'Position': positions_array,
            'Returns': returns,
            'Equity': equity_curve,
        })
        
        estimated_states_df = pd.DataFrame({
            'Date': test_dates,
            'Estimated Price': estimated_prices,
            'Estimated Velocity': estimated_velocities,
            'Estimated Acceleration': estimated_accelerations,
        })
        
        filename = f"velocity_trading_results_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"
        results_df.to_csv(filename, index=False)
        print(f"\nTrading results saved to: {filename}")
        
        # Create and save plots
        print("\nCreating interactive plots...")
        fig = create_velocity_plots(results_df, metrics, estimated_states_df)
        
        if fig is not None:
            plot_filename = f"velocity_trading_plots_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.html"
            fig.write_html(plot_filename)
            print(f"Interactive plots saved to: {plot_filename}")
            fig.show()
        
    except Exception as e:
        print(f"Error preparing or saving results/plots: {e}")

if __name__ == "__main__":
    main()