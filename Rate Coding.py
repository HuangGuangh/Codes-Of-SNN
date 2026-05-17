import numpy as np
import pandas as pd
import time
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate
import matplotlib.pyplot as plt
from scipy.stats import norm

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
# ================== loss function ==================
class CustomKLMSELoss(nn.Module):
    def __init__(self, lambda_=1.0, eps=1e-8):
        super().__init__()
        self.lambda_ = lambda_
        self.eps = eps

    def forward(self, pred, target):
        # Secure calculation of logarithmic terms
        safe_pred = torch.clamp(pred, min=self.eps, max=1-self.eps)
        safe_target = torch.clamp(target, min=self.eps, max=1-self.eps)

        # calculation of KL terms
        kl_term = (safe_pred - safe_target) * (torch.log(safe_pred) - torch.log(safe_target))
        # calculation of MSE terms
        mse_term = (safe_target - safe_pred)**2
        # combination of the loss
        loss = kl_term.mean() + self.lambda_ * mse_term.mean()
        return loss
# ================== SNN model (with spike recording)==================
class SNNWithSpikeRecording(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1, 64)
        self.lif1 = snn.Leaky(beta=0.9, spike_grad=surrogate.fast_sigmoid())
        self.fc2 = nn.Linear(64, 1)
        self.lif2 = snn.Leaky(beta=0.9, spike_grad=surrogate.fast_sigmoid())
        self.num_steps = 100
        self.spk_rec = [] #use to recode the spike

    def forward(self, x):
        self.spk_rec = []
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        x = x.unsqueeze(1).repeat(1, self.num_steps, 1)

        for step in range(self.num_steps):
            cur_x = x[:, step, :]
            cur1 = self.fc1(cur_x)
            spk1, mem1 = self.lif1(cur1, mem1)
            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            self.spk_rec.append(spk2)  #Record output layer pulses

        return torch.mean(torch.stack([mem.clone() for mem in self.spk_rec]), dim=0)

# Initialize the model
print("\nInitialize the model...")
model = SNNWithSpikeRecording()
criterion = CustomKLMSELoss(lambda_=1.0)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
train_loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(torch.tensor(train_data['h'].values.reshape(-1, 1), dtype=torch.float32),
                                   torch.tensor(train_data['p'].values.reshape(-1, 1), dtype=torch.float32)),
    batch_size=batch_size,
    shuffle=True
)
test_loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(torch.tensor(test_data['h'].values.reshape(-1, 1), dtype=torch.float32),
                                   torch.tensor(test_data['p'].values.reshape(-1, 1), dtype=torch.float32)),
    batch_size=batch_size,
    shuffle=False
)

# Train the model
print("\nTrain the model...")
loss_history = []
lambda_decay = 1.0

for epoch in range(num_epochs):
      # Gradual adjustment of lambda
    current_lambda = 1.0
    criterion.lambda_ = current_lambda
    epoch_loss = 0
    for inputs, targets in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
                # Safe truncation of predicted values
        safe_outputs = torch.clamp(outputs, min=1e-4, max=1-1e-4)
        loss = criterion(safe_outputs, targets)
        loss.backward()
                # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(train_loader)
    loss_history.append(avg_loss)
    if (epoch+1) % 50 == 0:
        for param_group in optimizer.param_groups:
            param_group['lr'] *= 0.5

    if (epoch+1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")


# spike visualization
print("\nspike visualization...")
model.eval()
sample_indices = np.random.choice(len(test_data), 5, replace=False)
sample_h = test_data.iloc[sample_indices]['h'].values
sample_p = test_data.iloc[sample_indices]['p'].values
time_steps = model.num_steps  #Obtain the time step of SNN

with torch.no_grad():
    inputs = torch.tensor(sample_h.reshape(-1, 1), dtype=torch.float32)  #Ensure that the input shape is correct
    outputs = model(inputs)
    spike_data = np.array([spk.detach().numpy() for spk in model.spk_rec]).reshape(time_steps, len(sample_h), -1)  ##Shape: (time step, sample size, 1)

    plt.figure(figsize=(12, 8))
    for i in range(len(sample_h)):
        plt.subplot(len(sample_h), 1, i+1)
        spike_times = np.where(spike_data[:, i, 0] > 0)[0]
        plt.eventplot(spike_times, lineoffsets=1, linelengths=0.8, colors='blue')
        plt.title(f"h = {sample_h[i]:.3f} (True p = {sample_p[i]:.3f})")
        plt.yticks([])
        plt.xlim(0, time_steps)
        if i == len(sample_h)-1:
            plt.xlabel("Time Step")
        plt.ylabel("Spikes" if i == 2 else "")

    plt.tight_layout()
    plt.savefig("spike_activity.png", dpi=300)
    plt.show()

#Make predictions on the test set
model.eval()
with torch.no_grad():
    test_inputs = torch.tensor(test_data['h'].values.reshape(-1, 1), dtype=torch.float32)
    raw_outputs = model(test_inputs)
    test_outputs = torch.clamp(raw_outputs, min=1e-4).numpy().flatten()  # Post processing

true_p = test_data['p'].values
pred_p = test_outputs
errors = pred_p - true_p

plt.figure(figsize=(10, 6))
plt.scatter(test_data['h'], test_data['p'], label='Actual probability', alpha=0.7)
plt.scatter(test_data['h'], test_outputs, label='SNN prediction', alpha=0.5)
plt.xlabel('barrier value h')
plt.ylabel('probability P(X_T ≥ h)')
plt.title('Actual probability vs SNN prediction')
plt.legend()
plt.grid(True)
plt.show()
#Error distribution histogram
plt.figure(figsize=(10, 6))
n_bins = 50
plt.hist(errors, bins=n_bins, density=True, alpha=0.7, color='green')
plt.xlabel('Prediction Error (predictive value - real value)')
plt.ylabel('probability density')
plt.title(f'Error distribution histogram (MAE={np.mean(np.abs(errors)):.4f})')
plt.grid(True)
plt.tight_layout()
plt.show()
abs_errors = np.abs(errors)
epsilon = 1e-6
small_prob_mask = true_p < 0.1
relative_errors = (pred_p - true_p) / (true_p + epsilon)
print("\n=== Comprehensive Performance Report ===")
print(f"Global average absolute error (MAE): {np.mean(abs_errors):.4f}")
print(f"Global root mean square error (RMSE): {np.sqrt(np.mean((pred_p - true_p)**2)):.4f}")
global_rel_error = np.mean(relative_errors) * 100
global_abs_rel_error = np.mean(np.abs(relative_errors)) * 100
print(f"Global average relative error: {global_rel_error:.2f}%")

print("\n=== Low probability area diagnosis (p_true < 0.1) ===")
print(f"- Number of samples: {np.sum(small_prob_mask)}")
print(f"- average absolute error: {np.mean(abs_errors[small_prob_mask]):.4f}")
print(f"- average relative error: {np.mean(relative_errors[small_prob_mask]):.2%}")
print(f"- Maximum Overestimation Multiple: {np.max(pred_p[small_prob_mask]/(true_p[small_prob_mask]+epsilon)):.2f}x")
print(f"- Maximum underestimation ratio: {np.min(relative_errors[small_prob_mask]):.2%}")
# Draw a training loss curve
plt.figure(figsize=(8,4))
plt.plot(np.arange(1, num_epochs+1), loss_history)
plt.xlabel('Epoch')
plt.ylabel('Training Loss')
plt.title('Training Loss Curve')
plt.grid(True)
plt.tight_layout()
plt.show()
abs_errors = np.abs(errors)

# Define a low probability threshold
p_threshold = 0.1
small_prob_mask = true_p < p_threshold

# Calculate relative error (avoid zero division)
epsilon = 1e-6
relative_errors = (pred_p - true_p) / (true_p + epsilon)

plt.figure(figsize=(18, 12))

# ---- Subfigure 1: Global Prediction Comparison ----
plt.subplot(2, 2, 1)
sc = plt.scatter(true_p, pred_p, c=abs_errors, cmap='viridis',
                alpha=0.6, vmin=0, vmax=0.1)
plt.plot([0,1], [0,1], 'r--', lw=2)
plt.colorbar(sc, label='absolute error')
plt.xlabel('real probability')
plt.ylabel('predicted probability')
plt.title(f'Global prediction comparison (MAE={np.mean(abs_errors):.4f})')
plt.grid(True)

# ---- Subfigure 2: Small probability area enlargement ----
plt.subplot(2, 2, 2)
sc_small = plt.scatter(true_p[small_prob_mask], pred_p[small_prob_mask],
                      c=relative_errors[small_prob_mask], cmap='coolwarm',
                      alpha=0.8, vmin=-2, vmax=2)
plt.colorbar(sc_small, label='relative error')
plt.plot([0,p_threshold], [0,p_threshold], 'r--', lw=2)
plt.xlim(0, p_threshold*1.1)
plt.ylim(0, p_threshold*1.1)
plt.xlabel('real probability(area of small probability)')
plt.ylabel('Predicted Probability')
plt.title(f'Small probability area enlargement(p<{p_threshold})')
plt.grid(True)

# ---- Subfigure 3: Histogram of Error Distribution ----
plt.subplot(2, 2, 3)
n_bins = 50
plt.hist(abs_errors, bins=n_bins, density=True,
        alpha=0.7, color='green', label='absolute error')
mu, std = norm.fit(abs_errors)
xmin, xmax = plt.xlim()
x = np.linspace(xmin, xmax, 100)
p = norm.pdf(x, mu, std)
plt.plot(x, p, 'k--', linewidth=2, label=f'N(μ={mu:.3f}, σ={std:.3f})')
plt.xlabel('absolute error')
plt.ylabel('probability density')
plt.title('Absolute error distribution')
plt.grid(True)

# ---- Subfigure 4：Relative error distribution ----
plt.subplot(2, 2, 4)
plt.hist(relative_errors[small_prob_mask], bins=n_bins,
        density=True, alpha=0.7, color='purple')
plt.xlabel('Relative error')
plt.ylabel('probability density')
plt.title(f'Distribution of relative error in low probability areas(p<{p_threshold})')
plt.grid(True)
plt.tight_layout()
plt.show()
plt.figure(figsize=(8,4))

sc_small = plt.scatter(true_p[small_prob_mask], pred_p[small_prob_mask],
                      c=relative_errors[small_prob_mask], cmap='coolwarm',
                      alpha=0.8, vmin=-2, vmax=2)
plt.colorbar(sc_small, label='relative error')
plt.plot([0,p_threshold], [0,p_threshold], 'r--', lw=2)
plt.xlim(0, p_threshold*1.1)
plt.ylim(0, p_threshold*1.1)
plt.xlabel('real probability(area of small probability)')
plt.ylabel('Predicted Probability')
plt.title(f'Small probability area enlargement(p<{p_threshold})')
plt.grid(True)
# ================== Predictive Time Measurement ==================
model.eval()
with torch.no_grad():
    test_inputs = torch.tensor(test_data['h'].values.reshape(-1, 1), dtype=torch.float32)

    start_time = time.time()

    raw_outputs = model(test_inputs)

    end_time = time.time()
    prediction_time = end_time - start_time

    test_outputs = torch.clamp(raw_outputs, min=1e-4).numpy().flatten()

print(f"\n=== Estimated time report ===")
print(f"Number of test set samples: {len(test_data)}")
print(f"Total prediction time: {prediction_time:.4f} s")
print(f"Average single sample time: {prediction_time/len(test_data)*1e3:.2f} ms")  # 虽然用户不要求，但提供参考
