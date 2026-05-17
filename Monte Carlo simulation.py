import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from scipy.stats import norm
import time

# ================== parameters ==================
lambda_ = 3
P = 0.6
Lambda_minus = 10
Lambda_plus = 15
sigma = 0.3
gamma0 = 0.2
T = 0.25
M = 1_000_000  # Monte Carlo simulation times

# training parameters
num_epochs = 200
batch_size = 32
learning_rate = 0.001
random_seed = 42
torch.manual_seed(random_seed)
np.random.seed(random_seed)

# ================== Monte Carlo ==================
print("Generating Monte Carlo data...")

# Record start time of the entire Monte Carlo process
mc_start_time = time.perf_counter()

# Generate samples of X_T
np.random.seed(42)
W_T = np.random.normal(0, np.sqrt(T), M)  # Brownian motion term
diffusion = sigma * W_T                   # Diffusion term
drift = gamma0 * T                        # Drift term

# Generate jump component
n_jumps = np.random.poisson(lambda_ * T, M)
jump_sums = np.zeros(M)

for i in range(M):
    n = n_jumps[i]
    if n > 0:
        U = np.random.uniform(size=n)
        Y = np.where(U < P,
                     np.random.exponential(1 / Lambda_plus, n),
                     -np.random.exponential(1 / Lambda_minus, n))
        jump_sums[i] = Y.sum()

# Combine all components
X_T = drift + diffusion + jump_sums

# ================== Probability calculation ==================
h_samples = np.random.uniform(0, 1, 1000)
X_T_sorted = np.sort(X_T)  # Sorting for efficient search

p_values = []
error_values = []

# Compute probabilities for each threshold h
for h in h_samples:
    idx = np.searchsorted(X_T_sorted, h)
    p = (M - idx) / M

    # Standard error and confidence interval
    se = np.sqrt(p * (1 - p) / M)
    error = 1.96 * se

    p_values.append(p)
    error_values.append(error)

# Record end time
mc_end_time = time.perf_counter()
mc_total_elapsed = mc_end_time - mc_start_time

# ================== Output statistics ==================
print("\n=== Total Monte Carlo process (including sample generation and probability computation) ===")
print(f"Total Monte Carlo process time: {mc_total_elapsed:.6f} seconds")

print("\n=== Error statistics ===")
print(f"Average error (1.96×SE): {np.mean(error_values):.6f}")
print(f"Maximum error: {np.max(error_values):.6f}")
print(f"Minimum error: {np.min(error_values):.6f}")

# ================== Save dataset ==================
data = pd.DataFrame({
    'h': h_samples,
    'p': p_values
})

print("Data Sample:\n", data.head())

# Dataset splitting
train_data, test_data = train_test_split(
    data,
    test_size=0.2,
    random_state=42
)

print("\nTraining set statistics:")
print(train_data.describe())

# Save to CSV
train_data.to_csv("train_data.csv", index=True)
test_data.to_csv("test_data.csv", index=True)