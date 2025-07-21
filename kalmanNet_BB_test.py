import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader
import random
import warnings
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
import matplotlib.dates as mdates
from sklearn.preprocessing import StandardScaler
from statemodel_KalmanNet_BB import PriceVelocityVolatilityModel

os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__))))

from Early_Stopping import EarlyStopping
from device import get_optimal_device
from KalmanConfig import KalmanNetConfig
from KalmanNet import KalmanNet, create_kalman_net
from Bollinger_Trader import BollingerBandTrader

warnings.filterwarnings('ignore')
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

def create_sequences(states_norm, obs_norm, seq_len):
    """Create sequences for training/validation"""
    num_sequences = len(states_norm) - seq_len + 1
    if num_sequences <= 0:
        raise ValueError(f"Sequence length {seq_len} too large for data of length {len(states_norm)}")
    
    state_sequences = np.zeros((num_sequences, seq_len, states_norm.shape[1]), dtype=np.float32)
    obs_sequences = np.zeros((num_sequences, seq_len, obs_norm.shape[1]), dtype=np.float32)
    initial_states = np.zeros((num_sequences, states_norm.shape[1]), dtype=np.float32)
    
    for i in range(num_sequences):
        state_sequences[i] = states_norm[i:i+seq_len]
        obs_sequences[i] = obs_norm[i:i+seq_len]
        initial_states[i] = states_norm[i]
    
    return state_sequences, obs_sequences, initial_states

def calculate_returns_with_transaction_costs(positions_array, prices, transaction_cost=0.001):
    """Calculate returns with transaction costs"""
    returns = np.zeros_like(prices)
    if len(prices) > 1:
        # Price returns
        price_returns = np.diff(prices) / prices[:-1]
        # Position changes (trades)
        position_changes = np.diff(np.concatenate(([0], positions_array)))
        
        for i in range(1, len(returns)):
            # P&L from position
            pnl = positions_array[i-1] * price_returns[i-1] * prices[i-1]
            # Transaction cost
            trade_cost = abs(position_changes[i-1]) * transaction_cost * prices[i-1]
            # Net return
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
    
    # Basic metrics
    total_return = (equity_curve[-1] - equity_curve[0]) / equity_curve[0] * 100
    mean_return = np.mean(returns)
    std_return = np.std(returns)
    sharpe_ratio = (mean_return / std_return) * np.sqrt(252) if std_return > 0 else 0.0
    
    # Drawdown calculation
    running_max = np.maximum.accumulate(equity_curve)
    drawdown = (equity_curve - running_max) / running_max * 100
    max_drawdown = np.min(drawdown) if len(drawdown) > 0 else 0.0
    
    # Trade analysis
    position_changes = np.diff(np.concatenate(([0], positions)))
    trades = np.where(np.abs(position_changes) > 0.1)[0]
    num_trades = len(trades)
    
    # Win rate
    non_zero_returns = returns[returns != 0]
    win_rate = len(non_zero_returns[non_zero_returns > 0]) / len(non_zero_returns) * 100 if len(non_zero_returns) > 0 else 0.0
    
    return {
        'Total Return (%)': total_return,
        'Sharpe Ratio': sharpe_ratio,
        'Max Drawdown (%)': max_drawdown,
        'Num Trades': num_trades,
        'Win Rate (%)': win_rate
    }

def regularized_loss(state_predictions, target_states, model, l1_lambda=1e-5, velocity_weight=2.0):
    """Enhanced loss function with velocity consistency"""
    # Basic MSE loss
    mse_loss = F.mse_loss(state_predictions, target_states)
    
    # L1 regularization
    l1_loss = sum(p.abs().sum() for p in model.parameters())
    
    # Velocity consistency loss - ensure velocity represents price changes
    if state_predictions.shape[-1] >= 2:
        # Extract price and velocity from predictions
        pred_price = state_predictions[:, :, 0]
        pred_velocity = state_predictions[:, :, 1]
        
        # Calculate actual price changes
        if pred_price.shape[1] > 1:
            actual_velocity = pred_price[:, 1:] - pred_price[:, :-1]
            predicted_velocity = pred_velocity[:, :-1]
            
            # Velocity consistency loss
            velocity_loss = F.mse_loss(predicted_velocity, actual_velocity)
        else:
            velocity_loss = 0.0
    else:
        velocity_loss = 0.0
    
    # K*Std should be positive and reasonable
    k_std_penalty = 0.0
    if state_predictions.shape[-1] >= 3:
        k_std_pred = state_predictions[:, :, 2]
        # Penalty for negative or too large k_std values
        k_std_penalty = torch.mean(torch.relu(-k_std_pred)) + torch.mean(torch.relu(k_std_pred - 5.0))
    
    total_loss = mse_loss + l1_lambda * l1_loss + velocity_weight * velocity_loss + 0.1 * k_std_penalty
    
    return total_loss

def create_proper_state_sequence(prices, window_size=20):
    """Create proper state sequence with correct velocity and k_std initialization"""
    n = len(prices)
    states = np.zeros((n, 3), dtype=np.float32)
    
    # Price (first column)
    states[:, 0] = prices
    
    # Velocity (second column) - price changes
    states[1:, 1] = np.diff(prices)
    states[0, 1] = 0.0  # First velocity is 0
    
    # K*Std (third column) - adaptive volatility parameter
    rolling_std = pd.Series(prices).rolling(window=window_size, min_periods=1).std()
    rolling_std = rolling_std.fillna(rolling_std.iloc[window_size-1] if window_size <= len(rolling_std) else rolling_std.iloc[-1])
    
    # Initialize k_std as 2 * rolling_std (traditional Bollinger Band)
    # but constrain it to reasonable bounds
    k_std = 2.0 * rolling_std.values
    k_std = np.clip(k_std, 0.5, 5.0)  # Reasonable bounds for k_std
    states[:, 2] = k_std
    
    return states

def create_plots(results_df, metrics, estimated_states_df, train_losses, val_losses):
    """Create separate matplotlib plots in individual windows"""
    try:
        # Convert dates to datetime
        dates = pd.to_datetime(results_df['Date'])
        est_dates = pd.to_datetime(estimated_states_df['Date'])
        
        # Close any existing figures
        plt.close('all')
        
        # 1. Price with Bollinger Bands and signals
        plt.figure(1, figsize=(14, 8))
        plt.plot(dates, results_df['Price'], label='Actual Price', color='blue', linewidth=1.5)
        plt.plot(est_dates, estimated_states_df['Estimated Price'], label='Filtered Price',
                color='red', linewidth=1, linestyle='--', alpha=0.7)
        
        # Bollinger Bands
        plt.plot(dates, results_df['Upper Band'], color='gray', linewidth=1, alpha=0.7)
        plt.plot(dates, results_df['Lower Band'], color='gray', linewidth=1, alpha=0.7)
        plt.fill_between(dates, results_df['Upper Band'], results_df['Lower Band'],
                        color='gray', alpha=0.2, label='Adaptive BB Bands')
        
        # Trading signals
        positions = results_df['Position'].values
        position_changes = np.diff(np.concatenate(([0.], positions)))
        buy_indices = np.where(position_changes > 0.1)[0]
        sell_indices = np.where(position_changes < -0.1)[0]
        
        if len(buy_indices) > 0:
            plt.scatter(dates.iloc[buy_indices], results_df['Price'].iloc[buy_indices],
                       color='green', marker='^', s=50, label='Buy', zorder=5)
        if len(sell_indices) > 0:
            plt.scatter(dates.iloc[sell_indices], results_df['Price'].iloc[sell_indices],
                       color='red', marker='v', s=50, label='Sell', zorder=5)
        
        plt.title(f'Price with Adaptive Bollinger Bands | Return: {metrics["Total Return (%)"]:.2f}%')
        plt.ylabel('Price')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.gca().xaxis.set_major_formatter(DateFormatter('%Y-%m-%d'))
        plt.gca().xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        plt.setp(plt.gca().xaxis.get_majorticklabels(), rotation=45)
        plt.tight_layout()
        
        # 2. Training and Validation Loss
        plt.figure(2, figsize=(10, 6))
        epochs = range(1, len(train_losses) + 1)
        plt.plot(epochs, train_losses, label='Training Loss', color='orange', marker='o', markersize=3)
        plt.plot(epochs, val_losses, label='Validation Loss', color='purple', marker='s', markersize=3)
        plt.title('Training Progress')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # 3. Positions and Equity
        plt.figure(3, figsize=(12, 6))
        ax3 = plt.gca()
        ax3_twin = ax3.twinx()
        line1 = ax3.plot(dates, positions, label='Position', color='purple', linewidth=2)
        line2 = ax3_twin.plot(dates, results_df['Equity'], label='Equity', color='green', linewidth=2)
        
        ax3.set_title(f'Positions and Equity Curve | Sharpe: {metrics["Sharpe Ratio"]:.2f}')
        ax3.set_ylabel('Position', color='purple')
        ax3_twin.set_ylabel('Equity ($)', color='green')
        ax3.tick_params(axis='y', labelcolor='purple')
        ax3_twin.tick_params(axis='y', labelcolor='green')
        
        # Combined legend
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax3.legend(lines, labels, loc='upper left')
        ax3.grid(True, alpha=0.3)
        ax3.xaxis.set_major_formatter(DateFormatter('%Y-%m-%d'))
        ax3.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
        plt.tight_layout()
        
        # 4. Adaptive K*Std values
        plt.figure(4, figsize=(12, 6))
        plt.plot(dates, results_df['K_Std'], label='Adaptive K*Std', color='orange', linewidth=2)
        plt.axhline(y=2.0, color='red', linestyle='--', alpha=0.5, label='Traditional K=2')
        plt.title('Adaptive Bollinger Band Volatility (K*Std) - Learned by KalmanNet')
        plt.ylabel('K*Std Value')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.gca().xaxis.set_major_formatter(DateFormatter('%Y-%m-%d'))
        plt.gca().xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        plt.setp(plt.gca().xaxis.get_majorticklabels(), rotation=45)
        plt.tight_layout()
        
        # 5. Velocity and Volatility
        plt.figure(5, figsize=(12, 6))
        ax5 = plt.gca()
        ax5_twin = ax5.twinx()
        line1 = ax5.plot(est_dates, estimated_states_df['Velocity'], label='Velocity', color='red', linewidth=1.5)
        line2 = ax5_twin.plot(est_dates, estimated_states_df['K_Std'], label='K*Std (Volatility)', color='blue', linewidth=1.5)
        
        ax5.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax5.set_title('Filtered Velocity and Adaptive Volatility (K*Std)')
        ax5.set_ylabel('Velocity', color='red')
        ax5_twin.set_ylabel('K*Std', color='blue')
        ax5.tick_params(axis='y', labelcolor='red')
        ax5_twin.tick_params(axis='y', labelcolor='blue')
        
        # Combined legend
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax5.legend(lines, labels, loc='upper left')
        ax5.grid(True, alpha=0.3)
        ax5.xaxis.set_major_formatter(DateFormatter('%Y-%m-%d'))
        ax5.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        plt.setp(ax5.xaxis.get_majorticklabels(), rotation=45)
        plt.tight_layout()
        
        # 6. Signal distribution
        plt.figure(6, figsize=(8, 6))
        signal_counts = results_df['Signal'].value_counts()
        colors = ['green' if 'Buy' in str(sig) else 'red' if 'Sell' in str(sig) else 'gray' for sig in signal_counts.index]
        bars = plt.bar(range(len(signal_counts)), signal_counts.values, color=colors, alpha=0.7)
        plt.title('Trading Signal Distribution')
        plt.xlabel('Signal Type')
        plt.ylabel('Count')
        plt.xticks(range(len(signal_counts)), signal_counts.index, rotation=45, ha='right')
        
        # Add value labels on bars
        for bar, value in zip(bars, signal_counts.values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    str(value), ha='center', va='bottom', fontsize=10)
        plt.tight_layout()
        
        return True
        
    except Exception as e:
        print(f"Error creating plots: {e}")
        return False

def main():
    set_seed(42)
    device = get_optimal_device()
    print(f"Using {device} for computations.")
    
    # Hyperparameters
    seq_len = 20
    batch_size = 32 
    epochs = 100
    lr = 1e-4  # Reduced learning rate
    hidden_size = 16  # Increased hidden size
    initial_capital = 10000.0
    patience = 10  # Increased patience
    bb_window_size = 20
    transaction_cost = 0.0005
    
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
    
    # Create proper state space model
    price_model = PriceVelocityVolatilityModel(dt=1.0)
    state_dim = price_model.state_dim
    obs_dim = price_model.obs_dim
    
    # Create proper state sequence
    close_prices = df["Close"].values.astype(np.float32)
    states = create_proper_state_sequence(close_prices, bb_window_size)
    obs = close_prices.reshape(-1, 1).astype(np.float32)  # Only observe price
    
    print(f"State vector shape: {states.shape} - [Price, Velocity, K*Std]")
    print(f"Price range: [{states[:, 0].min():.2f}, {states[:, 0].max():.2f}]")
    print(f"Velocity range: [{states[:, 1].min():.3f}, {states[:, 1].max():.3f}]")
    print(f"K*Std range: [{states[:, 2].min():.3f}, {states[:, 2].max():.3f}]")
    
    # Normalization
    state_scaler = StandardScaler()
    obs_scaler = StandardScaler()
    states_norm = state_scaler.fit_transform(states).astype(np.float32)
    obs_norm = obs_scaler.fit_transform(obs).astype(np.float32)
    
    # Split data
    n_train = int(len(states_norm) * 0.8)
    print(f"Training on {n_train} samples, testing on {len(states_norm) - n_train} samples")
    
    train_states, train_obs, train_init = create_sequences(states_norm[:n_train], obs_norm[:n_train], seq_len)
    val_states, val_obs, val_init = create_sequences(states_norm[n_train:], obs_norm[n_train:], seq_len)
    
    print(f"Created {len(train_states)} training sequences and {len(val_states)} validation sequences")
    
    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(train_obs, dtype=torch.float32),
            torch.tensor(train_init, dtype=torch.float32),
            torch.tensor(train_states, dtype=torch.float32)
        ), batch_size=batch_size, shuffle=True
    )
    
    val_loader = DataLoader(
        TensorDataset(
            torch.tensor(val_obs, dtype=torch.float32),
            torch.tensor(val_init, dtype=torch.float32),
            torch.tensor(val_states, dtype=torch.float32)
        ), batch_size=batch_size, shuffle=False
    )
    
    # Build models
    model = create_kalman_net(
        price_model,
        KalmanNetConfig(state_dim=state_dim, obs_dim=obs_dim, hidden_size=hidden_size, device=device)
    )
    
    trader = BollingerBandTrader(
        window_size=bb_window_size,
        max_position=0.2
    )
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5, min_lr=1e-6)
    early_stopping = EarlyStopping(patience=patience, verbose=True)
    
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Training
    print("\nStarting training...")
    train_losses, val_losses = [], []
    
    for epoch in range(1, epochs+1):
        model.train()
        train_loss = 0.0
        
        for obs_b, init_b, tgt_b in train_loader:
            obs_b, init_b, tgt_b = obs_b.to(device), init_b.to(device), tgt_b.to(device)
            optimizer.zero_grad()
            preds = model(obs_b, init_b)
            loss = regularized_loss(preds, tgt_b, model, l1_lambda=1e-6, velocity_weight=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        
        avg_train = train_loss / len(train_loader)
        train_losses.append(avg_train)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for obs_v, init_v, tgt_v in val_loader:
                obs_v, init_v, tgt_v = obs_v.to(device), init_v.to(device), tgt_v.to(device)
                val_loss += regularized_loss(model(obs_v, init_v), tgt_v, model, l1_lambda=1e-6, velocity_weight=1.0).item()
        
        avg_val = val_loss / len(val_loader)
        val_losses.append(avg_val)
        scheduler.step(avg_val)
        
        if epoch % 10 == 0 or epoch <= 5:
            print(f"Epoch {epoch:2d}/{epochs} | Train Loss: {avg_train:.6f} | Val Loss: {avg_val:.6f}")
        
        if early_stopping(avg_val, model):
            print(f"Early stopping at epoch {epoch}")
            break
    
    early_stopping.restore_best_weights(model)
    
    print("\nRunning out-of-sample test...")
    df_test = df.iloc[n_train:].reset_index(drop=True)
    prices_test = df_test["Close"].values
    dates_test = df_test["Datetime"].values
    obs_test = obs_norm[n_train:]
    
    # Initialize with proper state
    initial_state_unnorm = states[n_train]
    initial_state_norm = state_scaler.transform(initial_state_unnorm.reshape(1, -1)).flatten()
    model.initialize_online_state(torch.tensor(initial_state_norm, dtype=torch.float32).to(device))
    
    trader.reset_state()
    positions, equities = [], []
    estimated_states = []
    band_info = []
    equity = initial_capital
    current_position = 0.0
    equities.append(equity)
    
    model.eval()
    with torch.no_grad():
        for t in range(len(prices_test)):
            obs_t = torch.tensor([[obs_test[t]]], dtype=torch.float32).to(device)
            state_est, *_ = model.online_step(obs_t)
            state_den = state_scaler.inverse_transform(state_est.squeeze(0).cpu().numpy().reshape(1, -1)).flatten()
            
            # Ensure k_std is positive and reasonable
            state_den[2] = max(0.5, min(5.0, state_den[2]))
            
            # Create state vector [price, velocity, k_std]
            filtered_price = state_den[0]
            filtered_velocity = state_den[1]
            filtered_k_std = state_den[2]
            
            state_vector = torch.tensor([filtered_price, filtered_velocity, filtered_k_std], dtype=torch.float32)
            
            # Trading decision
            new_pos, info = trader.step(state_vector, torch.tensor(current_position))
            
            # Update position
            current_position = new_pos.item()
            positions.append(current_position)
            band_info.append(info)
            
            # Calculate equity
            if t > 0:
                rets = calculate_returns_with_transaction_costs(np.array(positions), prices_test[:t+1], transaction_cost)
                equity = initial_capital + np.sum(rets)
            else:
                equity = initial_capital
            
            equities.append(equity)
            estimated_states.append(state_den)
    
    # Calculate metrics
    returns = np.diff(equities)
    metrics = calculate_metrics(returns, equities[1:], positions)
    
    print("\nKalmanNet Trading Results:")
    k_values = [info.get('k_std', 2.0) for info in band_info]
    print(f"Average Learned K*Std: {np.mean(k_values):.3f}")
    print(f"K*Std Range: [{np.min(k_values):.3f}, {np.max(k_values):.3f}]")
    print(f"K*Std Std: {np.std(k_values):.3f}")
    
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
        'K_Std': [i.get('k_std', 2.0) for i in band_info],
        'Signal': [i.get('signal', 'Hold') for i in band_info]
    })
    
    est_df = pd.DataFrame(estimated_states, columns=['Estimated Price', 'Velocity', 'K_Std'])
    est_df['Date'] = dates_test
    
    csv_fname = f"kalman_trading_results_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"
    results_df.to_csv(csv_fname, index=False)
    print(f"\nSaved results to {csv_fname}")
    
    # Create and show plots
    plot_success = create_plots(results_df, metrics, est_df, train_losses, val_losses)
    
    if plot_success:
        plt.show()
        
        # Save plots
        for i in range(1, 7):
            if plt.fignum_exists(i):
                plt.figure(i)
                plot_fname = f"kalman_trading_plot_{i}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.png"
                plt.savefig(plot_fname, dpi=300, bbox_inches='tight')
                print(f"Saved plot {i} to {plot_fname}")

if __name__ == "__main__":
    main()