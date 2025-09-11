import os
import sys
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import gc
import pickle
import random

# Allow Apple MPS fallback (you already used this env)
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

# Add project path
_BASE_DIR = os.path.dirname(__file__) if '__file__' in globals() else os.getcwd()
sys.path.append(os.path.abspath(os.path.join(_BASE_DIR)))

# External dependencies you already have
from trader import Trader
from Early_Stopping import EarlyStopping
from device import get_optimal_device
from KalmanConfig import KalmanNetConfig
from statemodel_pricevelacc import PriceVelAccModel
from KalmanNet import KalmanNet

warnings.filterwarnings('ignore')


# ---------------------------
# Device & RNG (MPS-friendly)
# ---------------------------
def get_device(prefer_mps=True):
    """Return a torch.device. Prefer MPS if available, else CUDA, else CPU.
       If get_optimal_device() is available and returns a usable value, use it."""
    try:
        gd = get_optimal_device()
        # allow get_optimal_device to return either str or torch.device
        if isinstance(gd, torch.device):
            return gd
        if isinstance(gd, str):
            # canonicalize
            if gd.lower().startswith('mps') and getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                return torch.device('mps')
            if gd.lower().startswith('cuda') and torch.cuda.is_available():
                return torch.device('cuda')
            return torch.device(gd)
    except Exception:
        pass

    if prefer_mps and getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device('mps')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def set_random_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Only set cudnn flags if CUDA is present
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    # Do NOT touch cudnn flags for MPS — they're irrelevant and may error


# ---------------------------
# Dataset
# ---------------------------
class SimpleSequenceDataset(Dataset):
    def __init__(self, price_data, seq_len):
        self.price_data = np.asarray(price_data, dtype=np.float32)
        self.seq_len = int(seq_len)
        self.num_sequences = len(self.price_data) - self.seq_len + 1
        if self.num_sequences <= 0:
            raise ValueError(f"Sequence length {seq_len} too large for data of length {len(price_data)}")

    def __len__(self):
        return self.num_sequences

    def __getitem__(self, idx):
        price_seq = self.price_data[idx:idx + self.seq_len].copy()
        obs_seq = price_seq.reshape(-1, 1)
        return torch.tensor(obs_seq, dtype=torch.float32)


# ---------------------------
# Unsup loss (innovations only) - CORRECTED REGULARIZATION
# ---------------------------
def unsupervised_kalman_loss(y_pred, y_obs, model_named_params=None, huber_delta=0.5, gamma=1e-3):
    """
    Unsupervised loss:
      - Huber loss on innovations: y_pred - y_obs
      - regularization: L2 for biases, Frobenius norm for weight matrices (averaged)
    Both y_pred and y_obs are expected in normalized space and have same shape (B,T,obs_dim).
    """
    if y_pred is None or y_obs is None:
        raise ValueError("y_pred and y_obs required for unsupervised loss")

    device = y_pred.device
    dtype = y_pred.dtype

    # innovations
    innovations = y_pred - y_obs
    innovations = torch.clamp(innovations, -10.0, 10.0)

    abs_err = torch.abs(innovations)
    delta = torch.as_tensor(huber_delta, device=device, dtype=dtype)
    quad = 0.5 * (innovations ** 2)
    lin = delta * (abs_err - 0.5 * delta)
    huber = torch.where(abs_err <= delta, quad, lin).mean()

    # REGULARIZATION: L2 for biases, Frobenius for weight matrices
    reg_weights = torch.tensor(0.0, device=device, dtype=dtype)
    reg_biases = torch.tensor(0.0, device=device, dtype=dtype)
    weight_count = 0
    bias_count = 0

    if model_named_params is not None and gamma > 0:
        for name, p in model_named_params:
            if p is None or (not p.requires_grad):
                continue
            # ensure finite
            if not torch.isfinite(p).all():
                continue
            # treat 1D params or those with 'bias' in their name as biases
            if p.dim() == 1 or 'bias' in name.lower():
                # L2 (Euclidean) norm
                reg_biases = reg_biases + torch.norm(p.view(-1), p=2)
                bias_count += 1
            elif p.dim() >= 2:
                # Frobenius norm for matrices/tensors
                # squared Frobenius is sum of squares; we can use norm(p,'fro')
                reg_weights = reg_weights + torch.norm(p, p='fro')
                weight_count += 1
            else:
                # fallback treat as bias
                reg_biases = reg_biases + torch.norm(p.view(-1), p=2)
                bias_count += 1

    # average to make scale-invariant across model sizes (avoid huge reg for many params)
    avg_reg_weights = (reg_weights / float(weight_count)) if weight_count > 0 else torch.tensor(0.0, device=device, dtype=dtype)
    avg_reg_biases = (reg_biases / float(bias_count)) if bias_count > 0 else torch.tensor(0.0, device=device, dtype=dtype)

    total_reg = avg_reg_weights + avg_reg_biases

    total_loss = huber + gamma * total_reg

    # safety clamp and numeric guard
    if not torch.isfinite(total_loss):
        total_loss = torch.tensor(1.0, device=device, dtype=dtype)

    loss_dict = {
        'total': float(total_loss.detach().cpu().item()),
        'innovation': float(huber.detach().cpu().item()),
        'regularization': float(total_reg.detach().cpu().item()),
        'reg_weights': float(avg_reg_weights.detach().cpu().item()) if isinstance(avg_reg_weights, torch.Tensor) else float(avg_reg_weights),
        'reg_biases': float(avg_reg_biases.detach().cpu().item()) if isinstance(avg_reg_biases, torch.Tensor) else float(avg_reg_biases)
    }
    return total_loss, loss_dict


# ---------------------------
# Safe forward + helpers (minor numeric clamping kept)
# ---------------------------
def _unpack_model_outputs(outputs):
    est_states = y_pred = innovations = kalman_gains = P_priors = Q_mats = R_mats = None
    if isinstance(outputs, (list, tuple)):
        if len(outputs) >= 1:
            est_states = outputs[0]
        if len(outputs) >= 2:
            y_pred = outputs[1]
        if len(outputs) >= 3:
            innovations = outputs[2]
        if len(outputs) >= 4:
            kalman_gains = outputs[3]
        if len(outputs) >= 5:
            P_priors = outputs[4]
        if len(outputs) >= 6:
            Q_mats = outputs[5]
        if len(outputs) >= 7:
            R_mats = outputs[6]
    else:
        est_states = outputs
    return est_states, y_pred, innovations, kalman_gains, P_priors, Q_mats, R_mats


def safe_model_forward(model, obs_tensor, max_retries=2):
    """Attempt forward pass; fall back to zeros if numerical failures occur."""
    device = obs_tensor.device
    for attempt in range(max_retries):
        try:
            outputs = model(obs_tensor, return_full_outputs=True)
            est_states, y_pred, innovations, kalman_gains, P_priors, Q_mats, R_mats = _unpack_model_outputs(outputs)

            # sanitize key outputs
            if est_states is not None and not torch.isfinite(est_states).all():
                if attempt < max_retries - 1:
                    continue
                est_states = torch.where(torch.isfinite(est_states), est_states, torch.zeros_like(est_states))

            if y_pred is not None and not torch.isfinite(y_pred).all():
                if attempt < max_retries - 1:
                    continue
                y_pred = torch.where(torch.isfinite(y_pred), y_pred, torch.zeros_like(y_pred))

            # clamp extremely large values to avoid instability downstream
            if est_states is not None and torch.abs(est_states).max() > 1e4:
                if attempt < max_retries - 1:
                    continue
                est_states = torch.clamp(est_states, -1e3, 1e3)
            if y_pred is not None and torch.abs(y_pred).max() > 1e4:
                if attempt < max_retries - 1:
                    continue
                y_pred = torch.clamp(y_pred, -1e3, 1e3)

            return est_states, y_pred, innovations, kalman_gains, P_priors, Q_mats, R_mats
        except Exception:
            if attempt < max_retries - 1:
                continue
            # fallback zero tensors (shapes best-effort)
            B, T, _ = obs_tensor.shape
            est_states = torch.zeros(B, T, 3, device=device, dtype=obs_tensor.dtype)
            y_pred = torch.zeros(B, T, 1, device=device, dtype=obs_tensor.dtype)
            return est_states, y_pred, None, None, None, None, None


# ---------------------------
# Utility functions (plots, metrics) - DOWN-SAMPLE TO 1000 POINTS
# ---------------------------
def _downsample_to_max(x, max_points=1000):
    """Downsample any 1d array-like to at most max_points preserving endpoints."""
    x = np.asarray(x)
    n = len(x)
    if n <= max_points:
        return x
    idx = np.linspace(0, n - 1, max_points).astype(int)
    return x[idx]


def moving_average(x, window=3):
    if window <= 1:
        return x
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode='same')


def update_equity(equity_prev, position_prev, position_new, price_prev, price_curr, transaction_cost=0.0001):
    if price_prev is None or price_curr is None or price_prev <= 0 or not np.isfinite(price_prev) or not np.isfinite(price_curr):
        return equity_prev
    pct_ret = (price_curr - price_prev) / price_prev
    pct_ret = np.clip(pct_ret, -0.1, 0.1)
    pnl = equity_prev * position_prev * pct_ret
    trade_cost = equity_prev * abs(position_new - position_prev) * transaction_cost
    new_equity = equity_prev + pnl - trade_cost
    return max(new_equity, equity_prev * 0.5)


def calculate_performance_metrics(equity_curve, data_frequency_minutes=10):
    if len(equity_curve) <= 1:
        return {'Total Return (%)': 0.0, 'Sharpe Ratio': 0.0, 'Max Drawdown (%)': 0.0}
    equity_curve = np.array(equity_curve, dtype=float)
    returns = np.diff(equity_curve) / equity_curve[:-1]
    returns = returns[np.isfinite(returns)]
    if len(returns) == 0:
        return {'Total Return (%)': 0.0, 'Sharpe Ratio': 0.0, 'Max Drawdown (%)': 0.0}
    total_return = (equity_curve[-1] - equity_curve[0]) / equity_curve[0] * 100.0
    mean_return = np.mean(returns)
    std_return = np.std(returns)
    bars_per_day = (6.5 * 60) / data_frequency_minutes
    ann_factor = np.sqrt(252 * bars_per_day)
    sharpe_ratio = (mean_return / std_return) * ann_factor if std_return > 0 else 0.0
    running_max = np.maximum.accumulate(equity_curve)
    drawdown = (equity_curve - running_max) / running_max * 100
    max_drawdown = np.min(drawdown) if len(drawdown) > 0 else 0.0
    return {'Total Return (%)': total_return, 'Sharpe Ratio': sharpe_ratio, 'Max Drawdown (%)': max_drawdown}


def create_separate_plots(train_losses, val_losses, loss_components_history,
                          raw_prices, filtered_prices, velocities, accelerations,
                          positions, equities, dates=None, max_plot_points=1000):
    try:
        # Downsample everything to at most max_plot_points
        raw_prices_ds = _downsample_to_max(raw_prices, max_plot_points)
        filtered_prices_ds = _downsample_to_max(filtered_prices, max_plot_points)
        velocities_ds = _downsample_to_max(velocities, max_plot_points)
        accelerations_ds = _downsample_to_max(accelerations, max_plot_points)
        positions_ds = _downsample_to_max(positions, max_plot_points)
        equities_ds = _downsample_to_max(equities, max_plot_points)

        min_len = min(len(raw_prices_ds), len(filtered_prices_ds), len(velocities_ds),
                      len(accelerations_ds), len(positions_ds), len(equities_ds))
        if min_len == 0:
            print("Error: All data arrays are empty")
            return False

        if dates is not None and len(dates) >= 1:
            # downsample dates consistently by indices mapping
            dates_arr = np.asarray(dates)
            idx = np.linspace(0, len(dates_arr) - 1, min_len).astype(int)
            time_axis = pd.to_datetime(dates_arr[idx])
            use_dates = True
        else:
            time_axis = np.arange(min_len)
            use_dates = False

        # Training loss + loss components plot
        if len(train_losses) > 0 and len(val_losses) > 0:
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

            # Main losses
            epochs = range(1, len(train_losses) + 1)
            ax1.plot(epochs, train_losses, label='Train Loss', linewidth=2)
            ax1.plot(epochs, val_losses, label='Val Loss', linewidth=2)
            ax1.set_title('Training Progress (UNSUPERVISED)')
            ax1.set_xlabel('Epoch'); ax1.set_ylabel('Total Loss')
            ax1.legend(); ax1.grid(True, alpha=0.3)
            try:
                ax1.set_yscale('log')
            except Exception:
                pass

            # Loss components (we kept only innovation/reg)
            if loss_components_history:
                epochs_comp = range(1, len(loss_components_history) + 1)
                innovation_vals = [lh.get('innovation', 0.0) for lh in loss_components_history]
                reg_vals = [lh.get('regularization', 0.0) for lh in loss_components_history]

                ax2.plot(epochs_comp, innovation_vals, label='Innovation (Primary)', linewidth=2)
                ax2.plot(epochs_comp, reg_vals, label='Reg (Secondary)', linewidth=2)
                ax2.set_title('Loss Components (Unsupervised)')
                ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss Value')
                ax2.legend(); ax2.grid(True, alpha=0.3)
                try:
                    ax2.set_yscale('log')
                except Exception:
                    pass

                # small per-component subplot (reuse ax3)
                ax3.plot(epochs_comp, reg_vals, label='regularization')
                ax3.set_title('Regularization')
                ax3.set_xlabel('Epoch'); ax3.set_ylabel('Value')
                ax3.legend(); ax3.grid(True, alpha=0.3)

                # Validation trend
                ax4.plot(epochs, val_losses, linewidth=2, marker='o', markersize=3)
                ax4.set_title('Validation Loss Trend')
                ax4.set_xlabel('Epoch'); ax4.set_ylabel('Validation Loss')
                ax4.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig('training_analysis_unsup.png', dpi=150, bbox_inches='tight')
            plt.close()

        # Raw vs filtered
        plt.figure(figsize=(12, 6))
        plt.plot(time_axis, raw_prices_ds, label='Raw Price', alpha=0.7)
        plt.plot(time_axis, filtered_prices_ds, label='Filtered Price', linewidth=2)
        plt.title('Raw vs Filtered Prices')
        plt.xlabel('Date'); plt.ylabel('Price')
        plt.legend(); plt.grid(True)
        if use_dates: plt.gcf().autofmt_xdate()
        plt.tight_layout(); plt.savefig('raw_vs_filtered_prices.png', dpi=150); plt.close()

        # Trading signals on filtered
        plt.figure(figsize=(12, 6))
        plt.plot(time_axis, filtered_prices_ds, label='Filtered Prices', linewidth=2)
        if len(positions_ds) > 1:
            position_diff = np.diff(positions_ds)
            buy_indices = np.where((position_diff > 0) & (positions_ds[1:] > 0))[0] + 1
            sell_indices = np.where((position_diff < 0) & (positions_ds[1:] < 0))[0] + 1
            valid_buy_indices = [i for i in buy_indices if 0 <= i < len(time_axis)]
            valid_sell_indices = [i for i in sell_indices if 0 <= i < len(time_axis)]
            if valid_buy_indices:
                buy_times = [time_axis[i] for i in valid_buy_indices]
                buy_prices = [filtered_prices_ds[i] for i in valid_buy_indices]
                plt.scatter(buy_times, buy_prices, marker='^', s=60, label='Buy', zorder=5)
            if valid_sell_indices:
                sell_times = [time_axis[i] for i in valid_sell_indices]
                sell_prices = [filtered_prices_ds[i] for i in valid_sell_indices]
                plt.scatter(sell_times, sell_prices, marker='v', s=60, label='Sell', zorder=5)
        plt.title('Trading Signals (on Filtered Prices)')
        plt.xlabel('Time'); plt.ylabel('Price')
        plt.legend(); plt.grid(True)
        if use_dates: plt.gcf().autofmt_xdate()
        plt.tight_layout(); plt.savefig('trading_signals.png', dpi=150); plt.close()

        # Velocity & Acceleration (from filtered prices)
        fig, (axv, axa) = plt.subplots(2, 1, figsize=(12, 10))
        axv.plot(time_axis, velocities_ds, label='Velocity', linewidth=2)
        axv.axhline(0, linestyle='--', alpha=0.5)
        axv.set_title('Velocity (from filtered prices)'); axv.legend(); axv.grid(True)
        axa.plot(time_axis, accelerations_ds, label='Acceleration', linewidth=2)
        axa.axhline(0, linestyle='--', alpha=0.5)
        axa.set_title('Acceleration (from filtered prices)'); axa.legend(); axa.grid(True)
        if use_dates: plt.gcf().autofmt_xdate()
        plt.tight_layout(); plt.savefig('velocity_acceleration.png', dpi=150); plt.close()

        # Equity
        plt.figure(figsize=(12, 6))
        plt.plot(time_axis, equities_ds, label='Equity', linewidth=2)
        metrics = calculate_performance_metrics(equities_ds)
        metrics_text = f"Total Return: {metrics['Total Return (%)']:.2f}%\nSharpe: {metrics['Sharpe Ratio']:.2f}\nMax Drawdown: {metrics['Max Drawdown (%)']:.2f}%"
        plt.text(0.02, 0.98, metrics_text, transform=plt.gca().transAxes, fontsize=10,
                 verticalalignment='top', bbox=dict(facecolor='white', alpha=0.8))
        plt.title('Equity Curve')
        plt.xlabel('Time'); plt.ylabel('Equity')
        plt.legend(); plt.grid(True)
        if use_dates: plt.gcf().autofmt_xdate()
        plt.tight_layout(); plt.savefig('equity_curve.png', dpi=150); plt.close()

        print("Saved plots: training_analysis_unsup.png, raw_vs_filtered_prices.png, trading_signals.png, velocity_acceleration.png, equity_curve.png")
        return True

    except Exception as e:
        print("Error creating plots:", e)
        import traceback; traceback.print_exc()
        return False


def clear_memory(device):
    gc.collect()
    if isinstance(device, str):
        device = torch.device(device)
    # cude cache only if cuda
    if device.type == 'cuda':
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    # mps cache clearing (best-effort)
    if device.type == 'mps' and hasattr(torch, 'mps'):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


# ---------------------------
# Main
# ---------------------------
def main():
    set_random_seeds(42)
    device = get_device(prefer_mps=True)
    print("Using device:", device)
    print("UNSUPERVISED: Huber-on-innovation loss; scaling fixed; MPS-friendly.")

    # Hyperparameters
    seq_len = 30
    batch_size = 32
    epochs = 50
    lr = 1e-5
    hidden_size = 32
    patience = 8
    initial_capital = 10000.0
    gamma = 1e-2

    # Data
    file_path = "/Users/Eya/Downloads/ES_10_Min_2023_09_25-2025_06_05.txt"
    if not os.path.exists(file_path):
        print("Data file not found:", file_path)
        return
    df = pd.read_csv(file_path)

    # Build Datetime robustly
    if "Date" in df.columns and "Time" in df.columns:
        try:
            df["Datetime"] = pd.to_datetime(df["Date"].astype(str) + " " + df["Time"].astype(str))
        except Exception:
            df["Datetime"] = pd.RangeIndex(len(df))
    else:
        df["Datetime"] = pd.RangeIndex(len(df))

    # Get close price column robustly
    if "Close" not in df.columns:
        possible = [c for c in df.columns if c.lower() in ("close", "last", "price", "close_price")]
        if possible:
            df["Close"] = df[possible[0]]
        else:
            raise ValueError("Could not find Close price column")

    df.sort_values("Datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)
    close_prices = df["Close"].astype(float).values

    # Model init
    price_model = PriceVelAccModel(delta_t=1.0, device=device)
    state_dim = getattr(price_model, "state_dim", 3)
    obs_dim = getattr(price_model, "obs_dim", 1)
    print(f"State dim {state_dim}, obs dim {obs_dim}")

    # Split & scaler (fit on train only)
    n_total = len(close_prices)
    n_train = int(n_total * 0.8)
    if n_train < seq_len:
        raise ValueError("Not enough training data")

    train_prices = close_prices[:n_train].reshape(-1, 1)
    price_scaler = StandardScaler()
    price_scaler.fit(train_prices.astype(float))  # fit only on train set

    prices_norm = price_scaler.transform(close_prices.reshape(-1, 1)).flatten().astype(np.float32)

    train_std = prices_norm[:n_train].std() if n_train > 0 else 1.0
    clip_val = max(1.5 * (train_std if train_std > 0 else 1.0), 1.0)
    prices_norm = np.clip(prices_norm, -clip_val, clip_val)

    # Dataloaders (pin_memory only if CUDA)
    pin_mem = True if device.type == 'cuda' else False
    train_dataset = SimpleSequenceDataset(prices_norm[:n_train], seq_len)
    val_dataset = SimpleSequenceDataset(prices_norm[n_train:], seq_len)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True, pin_memory=pin_mem, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False, pin_memory=pin_mem, num_workers=0)

    print(f"Train sequences: {len(train_dataset)}, Val sequences: {len(val_dataset)}")

    # Model, opt, scheduler
    model = KalmanNet(price_model, hidden_size, device=device).to(device)
    # small init
    def init_weights(m):
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.normal_(m.weight, 0.0, 0.01)
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias)
    model.apply(init_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-8, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=6, min_lr=1e-8)
    early_stopping = EarlyStopping(patience=patience, verbose=True)

    train_losses = []
    val_losses = []
    loss_components_history = []

    # Training
    print("Starting training (unsupervised)...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        processed_batches = 0
        epoch_components = {'innovation': 0.0, 'regularization': 0.0}
        skipped_batches = 0

        for batch_idx, obs_b in enumerate(train_loader):
            obs_b = obs_b.to(device, non_blocking=True)
            optimizer.zero_grad()

            # small augmentation (normalized space)
            noise_scale = 1e-4
            obs_b_aug = obs_b + torch.randn_like(obs_b) * noise_scale

            try:
                est_states, y_pred, innovations, kalman_gains, P_priors, Q_mats, R_mats = safe_model_forward(model, obs_b_aug)

                # if model doesn't provide y_pred, use state first component as predicted observation
                if y_pred is None and est_states is not None:
                    y_pred = est_states[..., :1]

                if y_pred is None:
                    skipped_batches += 1
                    continue

                loss, loss_dict = unsupervised_kalman_loss(
                    y_pred=y_pred,
                    y_obs=obs_b_aug,
                    model_named_params=model.named_parameters(),
                    huber_delta=0.5,
                    gamma=gamma
                )

                if not torch.isfinite(loss) or loss.item() > 1e4:
                    skipped_batches += 1
                    continue

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                total_train_loss += loss.item()
                processed_batches += 1

                epoch_components['innovation'] += loss_dict.get('innovation', 0.0)
                epoch_components['regularization'] += loss_dict.get('regularization', 0.0)

            except Exception as e:
                print(f"Training error epoch {epoch} batch {batch_idx}: {e}")
                optimizer.zero_grad()
                skipped_batches += 1
                continue

        if processed_batches == 0:
            print("No train batches processed this epoch, aborting.")
            break

        avg_train = total_train_loss / processed_batches
        train_losses.append(avg_train)
        epoch_components['innovation'] /= max(1, processed_batches)
        epoch_components['regularization'] /= max(1, processed_batches)
        loss_components_history.append(epoch_components.copy())

        # Validation
        model.eval()
        total_val_loss = 0.0
        val_batches = 0
        val_skipped = 0
        with torch.no_grad():
            for obs_v in val_loader:
                obs_v = obs_v.to(device, non_blocking=True)
                try:
                    est_states, y_pred, innovations, kalman_gains, P_priors, Q_mats, R_mats = safe_model_forward(model, obs_v)
                    if y_pred is None and est_states is not None:
                        y_pred = est_states[..., :1]
                    if y_pred is None:
                        val_skipped += 1
                        continue

                    val_loss, val_ld = unsupervised_kalman_loss(
                        y_pred=y_pred,
                        y_obs=obs_v,
                        model_named_params=None,
                        huber_delta=0.5,
                        gamma=0.0
                    )

                    if torch.isfinite(val_loss):
                        total_val_loss += val_loss.item()
                        val_batches += 1
                    else:
                        val_skipped += 1
                except Exception as e:
                    print("Validation batch error:", e)
                    val_skipped += 1
                    continue

        avg_val = (total_val_loss / val_batches) if val_batches > 0 else float('inf')
        val_losses.append(avg_val)

        # scheduler (only step with finite val)
        if np.isfinite(avg_val):
            scheduler.step(avg_val)
        current_lr = optimizer.param_groups[0]['lr']

        print(f"Epoch {epoch}/{epochs} Train: {avg_train:.6f} Val: {avg_val:.6f} LR: {current_lr:.2e}")
        print(f"  Innovation(avg): {epoch_components['innovation']:.6f}, Reg(avg): {epoch_components['regularization']:.6f}")
        if skipped_batches > 0 or val_skipped > 0:
            print(f"  Skipped - Train: {skipped_batches}, Val: {val_skipped}")

        if early_stopping(avg_val, model):
            print("Early stopping triggered.")
            break

        if epoch % 10 == 0:
            clear_memory(device)

    # restore best weights if supported
    try:
        if hasattr(early_stopping, "restore_best_weights"):
            early_stopping.restore_best_weights(model)
            print("Restored best model weights from early stopping")
    except Exception as e:
        print(f"Warning: Could not restore best weights: {e}")

    # Save model & scaler
    try:
        torch.save(model.state_dict(), "kalmannet_unsup_mps.pth")
        with open('price_scaler_unsup.pkl', 'wb') as f:
            pickle.dump(price_scaler, f)
        print("Saved model and scaler.")
    except Exception as e:
        print("Save error:", e)

    # ---------------------------
    # Backtest / inference
    # ---------------------------
    print("Starting backtest...")
    trader = Trader(device=device)  # adapt constructor if needed
    model.eval()

    test_start = n_train
    test_len = len(close_prices) - test_start
    test_sequences = max(0, test_len - seq_len + 1)
    if test_sequences <= 0:
        print("No test sequences available.")
        return

    filtered_prices_actual = []
    positions = []
    equities = [initial_capital]
    raw_test_prices = []
    test_dates = df['Datetime'].iloc[test_start + seq_len - 1:].tolist()
    prev_position = 0.0
    equity = initial_capital

    with torch.no_grad():
        for t in range(test_sequences):
            start_idx = test_start + t
            end_idx = start_idx + seq_len
            seq_raw = close_prices[start_idx:end_idx].astype(float)
            raw_test_prices.append(float(seq_raw[-1]))

            seq_norm = price_scaler.transform(seq_raw.reshape(-1, 1)).flatten().astype(np.float32)
            seq_norm = np.clip(seq_norm, -clip_val, clip_val)
            seq_tensor = torch.tensor(seq_norm.reshape(1, seq_len, 1), dtype=torch.float32, device=device)

            try:
                est_states, y_pred, innovations, kalman_gains, P_priors, Q_mats, R_mats = safe_model_forward(model, seq_tensor)
                # prefer y_pred; fallback to first state component
                if y_pred is not None:
                    last_price_norm = float(y_pred[0, -1, 0].cpu().numpy())
                else:
                    last_price_norm = float(est_states[0, -1, 0].cpu().numpy())

                last_price = float(price_scaler.inverse_transform(np.array(last_price_norm).reshape(-1, 1)).flatten()[0])
                filtered_prices_actual.append(last_price)

                std_price = float(price_scaler.scale_[0]) if hasattr(price_scaler, 'scale_') else 1.0
                last_vel = float(est_states[0, -1, 1].cpu().numpy() * std_price) if est_states.shape[-1] > 1 else 0.0
                last_acc = float(est_states[0, -1, 2].cpu().numpy() * std_price) if est_states.shape[-1] > 2 else 0.0

                state_vector = [last_price, last_vel, last_acc]
                try:
                    pos_out = trader.step(state_vector, prev_position)
                    # support both (tensor, info) or float returns
                    if isinstance(pos_out, tuple) or isinstance(pos_out, list):
                        pos_candidate = pos_out[0]
                    else:
                        pos_candidate = pos_out
                    if isinstance(pos_candidate, torch.Tensor):
                        current_position = float(pos_candidate.cpu().numpy())
                    else:
                        current_position = float(pos_candidate)
                except Exception:
                    # fallback simple rule
                    if last_vel > 0:
                        current_position = 0.1
                    elif last_vel < 0:
                        current_position = -0.1
                    else:
                        current_position = 0.0

                current_position = float(np.clip(current_position, -0.2, 0.2))
                positions.append(current_position)

                price_prev = float(seq_raw[-2]) if seq_raw.size >= 2 else float(seq_raw[-1])
                price_curr = float(seq_raw[-1])
                equity = update_equity(equity, prev_position, current_position, price_prev, price_curr)
                equities.append(equity)
                prev_position = current_position

            except Exception as e:
                print(f"Backtest step error t={t}: {e}")
                if filtered_prices_actual:
                    filtered_prices_actual.append(filtered_prices_actual[-1])
                else:
                    filtered_prices_actual.append(float(seq_raw[-1]))
                positions.append(prev_position)
                equities.append(equity)

    # final adjust
    if len(raw_test_prices) > 1:
        equity = update_equity(equities[-1], positions[-1], positions[-1], raw_test_prices[-2], raw_test_prices[-1])
        equities[-1] = equity

    filtered_prices_arr = np.array(filtered_prices_actual)
    if len(filtered_prices_arr) >= 2:
        velocities = np.gradient(filtered_prices_arr, edge_order=2)
        accelerations = np.gradient(velocities, edge_order=2)
        velocities = moving_average(velocities, window=3)
        accelerations = moving_average(accelerations, window=3)
    else:
        velocities = np.zeros_like(filtered_prices_arr)
        accelerations = np.zeros_like(filtered_prices_arr)

    metrics = calculate_performance_metrics(equities)
    print("=== Trading Performance (UNSUPERVISED) ===")
    print(f"Total Return: {metrics['Total Return (%)']:.2f}%")
    print(f"Sharpe Ratio: {metrics['Sharpe Ratio']:.2f}")
    print(f"Max Drawdown: {metrics['Max Drawdown (%)']:.2f}%")

    create_separate_plots(train_losses, val_losses, loss_components_history,
                          raw_test_prices, filtered_prices_actual,
                          velocities, accelerations,
                          positions, equities[1:], dates=test_dates)

    try:
        torch.save(model.state_dict(), "kalmannet_unsup_mps.pth")
        with open('price_scaler_unsup.pkl', 'wb') as f:
            pickle.dump(price_scaler, f)
        print("Saved model and scaler successfully.")
    except Exception as e:
        print("Error saving model:", e)

    clear_memory(device)
    print("Done.")


if __name__ == "__main__":
    main()
