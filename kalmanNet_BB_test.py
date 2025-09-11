import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import warnings
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend to save memory
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
import matplotlib.dates as mdates
from sklearn.preprocessing import StandardScaler
from statemodel_KalmanNet_BB import PriceVelocityVolatilityModel
import gc

os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__))))

from Early_Stopping import EarlyStopping
from device import get_optimal_device
from KalmanConfig import KalmanNetConfig
from KalmanNet import KalmanNet, create_kalman_net
from Bollinger_Trader import BollingerBandTrader

warnings.filterwarnings('ignore')


class SequenceDataset(Dataset):
    """Memory-efficient sequence dataset that creates sequences on-the-fly"""
    
    def __init__(self, obs_data, seq_len, state_dim, raw_prices=None):
        self.obs_data = obs_data  # Keep reference to original data
        self.seq_len = seq_len
        self.state_dim = state_dim
        self.raw_prices = raw_prices  # Original price data for volatility calculation
        self.num_sequences = len(obs_data) - seq_len + 1
        
        if self.num_sequences <= 0:
            raise ValueError(f"Sequence length {seq_len} too large for data of length {len(obs_data)}")
    
    def __len__(self):
        return self.num_sequences
    
    def __getitem__(self, idx):
        # Create sequence on-the-fly
        obs_seq = self.obs_data[idx:idx+self.seq_len].copy()
        
        # Create initial state from first observation
        initial_state = np.zeros(self.state_dim, dtype=np.float32)
        price_norm = obs_seq[0, 0]
        initial_state[0] = 0.0  # Innovation
        initial_state[1] = price_norm  # Price
        initial_state[2] = 0.0  # Velocity
        
        # Calculate proper initial volatility using rolling standard deviation
        volatility_window = 20  # 20-period rolling window
        
        if self.raw_prices is not None:
            if idx >= volatility_window:
                # Use rolling window for volatility calculation
                recent_prices = self.raw_prices[idx-volatility_window+1:idx+1]
                if len(recent_prices) > 1:
                    # Use classic price volatility (standard deviation of prices)
                    initial_volatility = np.std(recent_prices)
                else:
                    initial_volatility = 20.0
            elif idx > 1:
                # For early periods, use expanding window
                recent_prices = self.raw_prices[:idx+1]
                if len(recent_prices) > 1:
                    # Use classic price volatility (standard deviation of prices)
                    initial_volatility = np.std(recent_prices)
                else:
                    initial_volatility = 20.0
            else:
                # Very early periods
                initial_volatility = 20.0
        else:
            # Fallback to default when raw_prices is not provided
            print("WARNING: raw_prices not provided to SequenceDataset, using default volatility")
            initial_volatility = 20.0
        
        # Clamp volatility to reasonable range for price volatility
        initial_volatility = max(5.0, min(initial_volatility, 200.0))
        
        initial_state[3] = initial_volatility  # Proper rolling volatility
        
        return torch.tensor(obs_seq, dtype=torch.float32), torch.tensor(initial_state, dtype=torch.float32)


def kalman_net_loss(model, predictions, observations, gamma=0.01):
    batch_size, seq_len, state_dim = predictions.shape
    
    # Convert predicted states to observations using H matrix
    pred_obs = torch.matmul(predictions, model.H.T)  # Shape: [batch, seq, obs_dim]
    
    # Ensure shapes match
    if pred_obs.shape != observations.shape:
        pred_obs = pred_obs.reshape(observations.shape)
    
    # 1. MSE loss: ||ŷ_{t|t-1} - y_t||^2
    mse_loss = torch.mean((pred_obs - observations) ** 2)
    
    # 2. L2 regularization on parameters: γ||Θ||^2
    reg_loss = 0.0
    for name, param in model.named_parameters():
        if param.dim() >= 2:  # Matrix parameters (GRU weights, Linear weights)
            reg_loss += torch.norm(param, p='fro') ** 2  # Frobenius norm squared
        else:  # Vector parameters (biases)
            reg_loss += torch.norm(param, p=2) ** 2      # L2 norm squared
    
    # Combine losses
    total_loss = mse_loss + gamma * reg_loss 
    
    return total_loss


def clear_memory(device):
    """Clear memory based on device type"""
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.empty_cache()


def calculate_returns_with_transaction_costs(positions_array, prices, transaction_cost=0.001):
    """Calculate returns with transaction costs"""
    returns = np.zeros_like(prices)
    if len(prices) > 1:
        price_returns = np.diff(prices) / prices[:-1]
        position_changes = np.diff(np.concatenate(([0], positions_array)))
        
        for i in range(1, len(returns)):
            pnl = positions_array[i-1] * price_returns[i-1] * prices[i-1]
            trade_cost = abs(position_changes[i-1]) * transaction_cost * prices[i-1]
            returns[i] = pnl - trade_cost
    
    return returns


def calculate_metrics(returns, equity_curve, positions):
    """Calculate trading metrics"""
    if len(returns) == 0 or len(equity_curve) == 0:
        return {
            'Total Return (%)': 0.0,
            'Sharpe Ratio': 0.0,
            'Max Drawdown (%)': 0.0,
            'Num Trades': 0,
            'Win Rate (%)': 0.0
        }
    
    equity_curve = np.array(equity_curve)
    returns = np.array(returns)
    positions = np.array(positions)
    
    total_return = (equity_curve[-1] - equity_curve[0]) / equity_curve[0] * 100
    mean_return = np.mean(returns)
    std_return = np.std(returns)
    sharpe_ratio = (mean_return / std_return) * np.sqrt(252) if std_return > 0 else 0.0
    
    running_max = np.maximum.accumulate(equity_curve)
    drawdown = (equity_curve - running_max) / running_max * 100
    max_drawdown = np.min(drawdown) if len(drawdown) > 0 else 0.0
    
    position_changes = np.diff(np.concatenate(([0], positions)))
    trades = np.where(np.abs(position_changes) > 0.1)[0]
    num_trades = len(trades)
    
    non_zero_returns = returns[returns != 0]
    win_rate = len(non_zero_returns[non_zero_returns > 0]) / len(non_zero_returns) * 100 if len(non_zero_returns) > 0 else 0.0
    
    return {
        'Total Return (%)': total_return,
        'Sharpe Ratio': sharpe_ratio,
        'Max Drawdown (%)': max_drawdown,
        'Num Trades': num_trades,
        'Win Rate (%)': win_rate
    }


def create_plots(results_df, metrics, estimated_states_df, train_losses, val_losses, plot_last_n=1000):
    """Create plots for results visualization"""
    try:
        dates = pd.to_datetime(results_df['Date'])
        est_dates = pd.to_datetime(estimated_states_df['Date'])
        
        plt.close('all')  # Close any existing plots
        
        if plot_last_n > 0 and len(results_df) > plot_last_n:
            start_idx = len(results_df) - plot_last_n
            dates = dates[start_idx:]
            results_subset = results_df.iloc[start_idx:].reset_index(drop=True)
            est_dates = est_dates[start_idx:]
            est_subset = estimated_states_df.iloc[start_idx:].reset_index(drop=True)
        else:
            results_subset = results_df
            est_subset = estimated_states_df
        
        # 1. Raw vs Filtered Prices
        fig1, ax1 = plt.subplots(figsize=(14, 8))
        ax1.plot(dates, results_subset['Price'], label='Raw Price', color='blue', linewidth=1.5, alpha=0.8)
        ax1.plot(est_dates, est_subset['Estimated Price'], label='KalmanNet Filtered Price', 
                color='red', linewidth=1.5, alpha=0.8)
        
        ax1.set_title('Raw vs Filtered Prices - Unsupervised KalmanNet')
        ax1.set_ylabel('Price')
        ax1.set_xlabel('Date')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.xaxis.set_major_formatter(DateFormatter('%Y-%m-%d'))
        ax1.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
        plt.tight_layout()
        plt.savefig('prices_comparison.png', dpi=150, bbox_inches='tight')
        plt.close(fig1)
        
        # 2. Training Progress
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        epochs = range(1, len(train_losses) + 1)
        ax2.plot(epochs, train_losses, label='Training Loss', color='orange', marker='o', markersize=4)
        ax2.plot(epochs, val_losses, label='Validation Loss', color='purple', marker='s', markersize=4)
        ax2.set_title('Unsupervised KalmanNet Training Progress')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_yscale('log')  # Use log scale for better visualization
        plt.tight_layout()
        plt.savefig('training_progress.png', dpi=150, bbox_inches='tight')
        plt.close(fig2)
        
        # 3. Trading Performance
        fig3, axes = plt.subplots(3, 1, figsize=(14, 10))
        
        # Subplot 1: Price and Bollinger Bands
        axes[0].plot(dates, results_subset['Price'], label='Price', color='black', linewidth=1)
        axes[0].plot(dates, results_subset['Upper Band'], label='Upper Band', color='red', linestyle='--', alpha=0.7)
        axes[0].plot(dates, results_subset['Lower Band'], label='Lower Band', color='green', linestyle='--', alpha=0.7)
        axes[0].plot(dates, results_subset['Middle Band'], label='Middle Band', color='blue', linestyle='-', alpha=0.7)
        axes[0].fill_between(dates, results_subset['Upper Band'], results_subset['Lower Band'], alpha=0.1, color='gray')
        axes[0].set_title('Price with Bollinger Bands')
        axes[0].set_ylabel('Price')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Subplot 2: Positions
        axes[1].plot(dates, results_subset['Position'], label='Position', color='purple', linewidth=1.5)
        axes[1].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        axes[1].set_title('Trading Positions')
        axes[1].set_ylabel('Position')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # Subplot 3: Equity Curve
        axes[2].plot(dates, results_subset['Equity'], label='Equity', color='green', linewidth=2)
        axes[2].set_title('Equity Curve')
        axes[2].set_ylabel('Equity ($)')
        axes[2].set_xlabel('Date')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        axes[2].xaxis.set_major_formatter(DateFormatter('%Y-%m-%d'))
        axes[2].xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
        plt.setp(axes[2].xaxis.get_majorticklabels(), rotation=45)
        plt.tight_layout()
        plt.savefig('trading_performance.png', dpi=150, bbox_inches='tight')
        plt.close(fig3)
        
        print(f"\nSaved plots to: prices_comparison.png, training_progress.png, trading_performance.png")
        print(f"Plots show last {plot_last_n if plot_last_n > 0 else 'all'} data points")
        return True
        
    except Exception as e:
        print(f"Error creating plots: {e}")
        return False


def main():
    device = get_optimal_device()
    print(f"Using {device} for computations.")
    
    # Hyperparameters
    seq_len = 30
    batch_size = 32
    epochs = 30
    lr = 5e-5
    hidden_size = 64
    initial_capital = 10000.0
    patience = 5
    bb_window_size = 20
    transaction_cost = 0.0005
    gamma = 0.01
    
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
    
    # Create state space model
    price_model = PriceVelocityVolatilityModel(dt=1.0, device=device)
    F = price_model.F()
    H = price_model.H()
    state_dim = price_model.state_dim
    obs_dim = price_model.obs_dim
    
    # Prepare observations
    close_prices = df["Close"].values.astype(np.float32)
    obs = close_prices.reshape(-1, 1).astype(np.float32)
    
    print(f"Observation shape: {obs.shape}")
    print(f"Price range: [{obs.min():.2f}, {obs.max():.2f}]")
    
    # Normalization
    obs_scaler = StandardScaler()
    obs_norm = obs_scaler.fit_transform(obs).astype(np.float32)
    
    print(f"Data statistics:")
    print(f"  Raw prices - Mean: {close_prices.mean():.2f}, Std: {close_prices.std():.2f}")
    print(f"  Normalized obs - Mean: {obs_norm.mean():.6f}, Std: {obs_norm.std():.6f}")
    
    # Split data
    n_train = int(len(obs_norm) * 0.8)
    print(f"Training on {n_train} samples, testing on {len(obs_norm) - n_train} samples")
    
    # Create memory-efficient datasets with raw_prices
    train_dataset = SequenceDataset(
        obs_norm[:n_train], 
        seq_len, 
        state_dim, 
        raw_prices=close_prices[:n_train]  # Pass raw prices for training set
    )
    
    val_dataset = SequenceDataset(
        obs_norm[n_train:], 
        seq_len, 
        state_dim, 
        raw_prices=close_prices[n_train:]  # Pass raw prices for validation set
    )
    
    print(f"Created {len(train_dataset)} training sequences and {len(val_dataset)} validation sequences")
    
    # Check for NaN or inf values
    if np.any(np.isnan(obs_norm)) or np.any(np.isinf(obs_norm)):
        print("WARNING: NaN or inf values detected in normalized observations!")
        return
    
    # Create data loaders with memory-efficient settings
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        drop_last=True,
        num_workers=0,  # Avoid multiprocessing memory issues
        pin_memory=False  # Disable pin_memory to save memory
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        drop_last=True,
        num_workers=0,
        pin_memory=False
    )
    
    # Create model
    model = create_kalman_net(F, H, state_dim, obs_dim, hidden_size)
    model = model.to(device)
    model.set_model_matrices(price_model.F(), price_model.H())
    
    trader = BollingerBandTrader(window_size=bb_window_size, max_position=0.2)
    
    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.7, patience=5
    )
    
    early_stopping = EarlyStopping(patience=patience, verbose=True)
    
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Training with memory management
    print(f"\nStarting unsupervised training...")
    train_losses, val_losses = [], []
    
    for epoch in range(1, epochs+1):
        model.train()
        train_loss = 0.0
        
        for batch_idx, (obs_b, init_b) in enumerate(train_loader):
            obs_b, init_b = obs_b.to(device), init_b.to(device)
            optimizer.zero_grad()
            
            # Forward pass - model returns predicted states
            pred_states = model(obs_b, init_b)
            
            # Calculate loss
            loss = kalman_net_loss(model, pred_states, obs_b, gamma=gamma)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
            
            # Clear intermediate tensors
            del obs_b, init_b, pred_states, loss
            
            # Periodic memory cleanup
            if batch_idx % 50 == 0:
                clear_memory(device)
        
        avg_train = train_loss / len(train_loader)
        train_losses.append(avg_train)
        
        # Validation with memory management
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for obs_v, init_v in val_loader:
                obs_v, init_v = obs_v.to(device), init_v.to(device)
                pred_states_v = model(obs_v, init_v)
                batch_val_loss = kalman_net_loss(model, pred_states_v, obs_v, gamma=gamma)
                val_loss += batch_val_loss.item()
                
                # Clear tensors
                del obs_v, init_v, pred_states_v, batch_val_loss
        
        avg_val = val_loss / len(val_loader)
        val_losses.append(avg_val)
        scheduler.step(avg_val)
        
        # Memory cleanup after each epoch
        clear_memory(device)
        
        # Logging
        if epoch % 10 == 0 or epoch <= 10:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch:3d}/{epochs} | Train Loss: {avg_train:.6f} | Val Loss: {avg_val:.6f} | LR: {current_lr:.2e}")
        
        if early_stopping(avg_val, model):
            print(f"Early stopping at epoch {epoch}")
            break
    
    early_stopping.restore_best_weights(model)
    
    # Testing with memory-efficient processing
    print("\nRunning out-of-sample test...")
    df_test = df.iloc[n_train:].reset_index(drop=True)
    prices_test = df_test["Close"].values
    dates_test = df_test["Datetime"].values
    obs_test = obs_norm[n_train:]

    # Calculate proper initial volatility using classic price volatility from training data
    volatility_window = 20
    # Use the last volatility_window prices from training + first test price
    if n_train >= volatility_window:
        recent_prices = close_prices[n_train - volatility_window + 1:n_train + 1]
    else:
        recent_prices = close_prices[:n_train + 1]

    if len(recent_prices) > 1:
        # Use classic price volatility (standard deviation of prices)
        initial_volatility = np.std(recent_prices)
        print(f"[Debug] Initial price volatility: {initial_volatility:.2f}")
    else:
        initial_volatility = 20.0

    # Clamp volatility to reasonable range for price volatility
    initial_volatility = max(5.0, min(initial_volatility, 200.0))

    # Initialize state with computed volatility
    initial_obs = obs_test[0]
    initial_state = np.array([0.0, initial_obs[0], 0.0, initial_volatility], dtype=np.float32)

    print(f"[Init] Estimated initial volatility: {initial_volatility:.2f}")

    # Set initial state for KalmanNet
    model.initialize_online_state(torch.tensor(initial_state, dtype=torch.float32).to(device))

    trader.reset_state()

    # For rolling volatility calculation during testing
    test_price_history = list(close_prices[max(0, n_train - volatility_window):n_train])  # Keep last 20 training prices

    # Process in smaller chunks to save memory
    chunk_size = 1000
    positions, equities = [], []
    estimated_states = []
    band_info = []
    equity = initial_capital
    current_position = 0.0
    equities.append(equity)

    model.eval()
    with torch.no_grad():
        for chunk_start in range(0, len(prices_test), chunk_size):
            chunk_end = min(chunk_start + chunk_size, len(prices_test))
            
            for t in range(chunk_start, chunk_end):
                obs_t = torch.tensor(obs_test[t], dtype=torch.float32).to(device)
                
                # Get filtered state from KalmanNet
                state_est, *_ = model.online_step(obs_t)
                state_cpu = state_est.squeeze(0).cpu().numpy()
                
                innovation = state_cpu[0]
                filtered_price = state_cpu[1]
                filtered_velocity = state_cpu[2]
                
                # Convert filtered price back to original scale
                filtered_price_original = obs_scaler.inverse_transform([[filtered_price]])[0, 0]
                
                # Add current price to history for rolling volatility
                test_price_history.append(prices_test[t])
                if len(test_price_history) > volatility_window:
                    test_price_history.pop(0)  # Keep only last 20 prices
                
                # Calculate rolling volatility using classic price volatility
                if len(test_price_history) >= 2:
                    price_array = np.array(test_price_history)
                    # Classic Bollinger Band volatility: standard deviation of prices
                    rolling_volatility = np.std(price_array)
                    
                    # Debug print for early steps
                    if t < 10:
                        print(f"Step {t}:")
                        print(f"  Recent prices: [{price_array[-3:] if len(price_array) >= 3 else price_array}]")
                        print(f"  Price volatility (std): {rolling_volatility:.2f}")
                    
                    # Clamp to reasonable range for price volatility
                    rolling_volatility = max(5.0, min(rolling_volatility, 200.0))
                else:
                    rolling_volatility = initial_volatility
                
                # Use the rolling volatility instead of model's volatility
                filtered_volatility = rolling_volatility
                
                # Trading decision using actual rolling volatility
                state_vector = torch.tensor([filtered_price_original, filtered_velocity, filtered_volatility], dtype=torch.float32)
                new_pos, info = trader.step(state_vector, torch.tensor(current_position))
                
                current_position = new_pos.item()
                positions.append(current_position)
                band_info.append(info)
                
                # Calculate returns
                if t > 0:
                    rets = calculate_returns_with_transaction_costs(np.array(positions), prices_test[:t+1], transaction_cost)
                    equity = initial_capital + np.sum(rets)
                else:
                    equity = initial_capital
                
                equities.append(equity)
                estimated_states.append([innovation, filtered_price_original, filtered_velocity, filtered_volatility])
                
                # Debug print for first few steps
                if t < 5:
                    print(f"Step {t}: Price={prices_test[t]:.2f}, Rolling Vol={rolling_volatility:.2f}, Model Vol={abs(state_cpu[3]):.2f}")
                
                # Clear tensors
                del obs_t, state_est
            
            # Clear memory after each chunk
            clear_memory(device)
            print(f"Processed chunk {chunk_start//chunk_size + 1}/{(len(prices_test) + chunk_size - 1)//chunk_size}")

    # Calculate metrics
    returns = np.diff(equities)
    metrics = calculate_metrics(returns, equities[1:], positions)

    print("\nUnsupervised KalmanNet Trading Results:")
    volatility_values = [state[3] for state in estimated_states]  # Get actual volatility values used
    print(f"Average Used Volatility: {np.mean(volatility_values):.2f}")
    print(f"Volatility Range: [{np.min(volatility_values):.2f}, {np.max(volatility_values):.2f}]")

    for k, v in metrics.items():
        print(f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}")

    # Save results
    results_df = pd.DataFrame({
        'Date': dates_test,
        'Price': prices_test,
        'Position': positions,
        'Equity': equities[1:],
        'Middle Band': [i.get('middle_band', prices_test[idx]) for idx, i in enumerate(band_info)],
        'Upper Band': [i.get('upper_band', prices_test[idx]) for idx, i in enumerate(band_info)],
        'Lower Band': [i.get('lower_band', prices_test[idx]) for idx, i in enumerate(band_info)],
        'Volatility': volatility_values,  # Use the actual volatility values
        'Signal': [i.get('signal', 'Hold') for i in band_info]
    })

    est_df = pd.DataFrame(estimated_states, columns=['Innovation', 'Estimated Price', 'Velocity', 'Volatility'])
    est_df['Date'] = dates_test
        
    csv_fname = f"memory_optimized_kalman_results_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"
    results_df.to_csv(csv_fname, index=False)
    print(f"\nSaved results to {csv_fname}")
    
    # Create plots (saves to files instead of displaying)
    plot_success = create_plots(results_df, metrics, est_df, train_losses, val_losses, plot_last_n=1000)
    
    # Final memory cleanup
    clear_memory(device)
    print("Training completed successfully!")


if __name__ == "__main__":
    main()