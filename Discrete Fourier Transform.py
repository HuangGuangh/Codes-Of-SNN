import numpy as np
import pandas as pd
import time
from sklearn.model_selection import train_test_split
import torch


# ================== parameter ==================
# paremeter of the model
T = 0.25
gamma0 = 0.2
sigma = 0.3
lamb = 3
p = 0.6
eta_plus = 15.0
eta_minus = 10.0
rho = 1
z_max = 200
N = 2**10
dz = z_max / N

# training parameter
num_epochs = 800
batch_size = 32
learning_rate = 0.001
random_seed = 42
torch.manual_seed(random_seed)
np.random.seed(random_seed)
# ================== Precomputation ==================
fr_start_time = time.perf_counter()
z_grid = np.linspace(0, z_max, N + 1)
weights = np.ones(N + 1)
weights[0] = weights[-1] = 0.5

def phi_T(u):
    """Characteristic function"""
    term1 = 1j * u * gamma0
    term2 = -0.5 * sigma**2 * u**2
    term3 = lamb * (
        p * eta_plus / (eta_plus - 1j * u) +
        (1 - p) * eta_minus / (eta_minus + 1j * u) - 1
    )
    return np.exp(T * (term1 + term2 + term3))

u_vals = -z_grid + 1j * rho
phi_vals = phi_T(u_vals)
denominator = rho + 1j * z_grid
integrand_base = phi_vals / denominator * weights  # Precomputed basis vectors

# ================== generate the data set ==================
h_samples = np.random.uniform(0, 1, 1000)
h_samples.sort()

# Time Recording Structure
time_records = np.zeros(len(h_samples))
p_values = np.zeros(len(h_samples))

# Point-by-point calculation
for idx, h in enumerate(h_samples):
    start_time = time.perf_counter()  #start time

    # Calculating exponential terms
    exp_term = np.exp(1j * z_grid * h)

    # Calculate integral
    integral = np.real((exp_term * integrand_base).sum())

    # Calculate probability
    p_val = 1 - np.exp(rho * h) / np.pi * dz * integral

    # Record results and time
    p_values[idx] = p_val
    time_records[idx] = time.perf_counter() - start_time  # Recording time
fr_end_time = time.perf_counter()
fr_total_elapsed = fr_end_time - fr_start_time

# Output
print("\n===The entire Fourier process (including sample generation and probability calculation) takes [time]. ===")
print(f"Total Fourier process time: {fr_total_elapsed:.6f} seconds")


print("\n=== DFT calculation statistics ===")
print(f"Number of thresholds: {len(h_samples)}")
print(f"Total time: {np.sum(time_records):.6f} seconds")
print(f"Average single calculation time: {np.sum(time_records)/len(h_samples):.6f} seconds")
print(f"Maximum single time: {max(time_records):.6f} seconds")
print(f"Minimum single time: {min(time_records):.6f} seconds")
# ================== Building a dataset ==================
data = pd.DataFrame({'h': h_samples, 'p': p_values})
print("Data Sample：\n", data.head())
# ================== Data segmentation and storage ==================
train_data, test_data = train_test_split(
    data, test_size=0.2, random_state=42)
train_data.to_csv("train_data.csv", index=True)
test_data.to_csv("test_data.csv", index=True)

print("\nTraining set statistics description:")
print(train_data.describe())
print("\nTime statistics example (first 5 points):")
print(pd.DataFrame({'h': h_samples[:5],
                    'time(ms)': time_records[:5]*1000}))