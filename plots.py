import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import glob

# Import your functions - adjust the filename to match your main file
from kalmanNet_BB_test import create_plots, calculate_metrics

# Load your CSV file
csv_files = glob.glob("kalman_trading_results_*.csv")
csv_file = max(csv_files, key=lambda x: x) if csv_files else "kalman_trading_results.csv"
print(f"Loading: {csv_file}")

results_df = pd.read_csv(csv_file)

# Calculate metrics from your data
equity = results_df['Equity'].values
returns = np.diff(equity)
positions = results_df['Position'].values
metrics = calculate_metrics(returns, equity, positions)

# Create estimated states dataframe 
estimated_states_df = pd.DataFrame({
    'Date': results_df['Date'],
    'Estimated Price': results_df['Price'],
    'Velocity': results_df['Price'].diff().fillna(0),
    'K_Std': results_df['K_Std']
})

# Use your create_plots function - pass empty lists for losses if not needed
fig = create_plots(results_df, metrics, estimated_states_df, [], [])

if fig:
    plt.show()
    
    # Save the plot
    plot_fname = f"kalman_trading_plots_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.png"
    fig.savefig(plot_fname, dpi=300, bbox_inches='tight')
    print(f"Saved plot to {plot_fname}")
else:
    print("Error creating plots")


plt.plot(results_df['Date'], results_df['Price'], label='Price', color='blue', linewidth=1.5)
plt.plot(results_df['Date'], estimated_states_df['Estimated Price'], label='KalmanNet', 
                color='red', linewidth=1, linestyle='--', alpha=0.7)

plt.show()
