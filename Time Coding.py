import numpy as np
import pandas as pd
import time
import torch
import torch.nn as nn
import torch.utils.data as tud
import snntorch as snn
from snntorch import surrogate
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

random_seed = 42
np.random.seed(random_seed)
torch.manual_seed(random_seed)

# ================== parameter ==================
T = 0.25
gamma0 = 0.2
sigma = 0.3
lamb = 3
p_jump = 0.6
eta_plus = 15.0
eta_minus = 10.0
rho = 1.0

# ================== Integral grid parameters ==================
N = 2**10       # Number of grid divisions (4096)
z_max = 200.0   # upper limit of integration
dz = z_max / N  # Grid step size

# ================== Precomputation ==================
z_grid = np.linspace(0, z_max, N + 1)
weights = np.ones(N + 1)
weights[0] = weights[-1] = 0.5

def phi_T(u):
    """Characteristic function ϕ_T(u)."""
    term1 = 1j * u * gamma0
    term2 = -0.5 * sigma**2 * u**2
    term3 = lamb * (
        p_jump * eta_plus / (eta_plus - 1j * u) +
        (1 - p_jump) * eta_minus / (eta_minus + 1j * u) - 1
    )
    return np.exp(T * (term1 + term2 + term3))


u_vals = -z_grid + 1j * rho
phi_vals = phi_T(u_vals)
denominator = rho + 1j * z_grid
integrand_base = phi_vals / denominator * weights

# ================== generate the data set ==================
h_samples = np.random.uniform(0, 1, 1000)
h_samples.sort()
p_vals = []

for h in h_samples:
    exp_term = np.exp(1j * z_grid * h)
    integral = dz * np.real((exp_term * integrand_base).sum())
    p_val = 1 - (np.exp(rho * h) / np.pi) * integral
    p_vals.append(p_val)

p_vals = np.array(p_vals)


# ================== Numerical error processing ==================
tol = 1e-6
num_large_neg = np.sum(p_vals < -tol)
if num_large_neg > 0:
    print(f"Warning: Detected {num_large_neg} p_vals < -1e-6 (Further examination of the integration parameters may be necessary.)")
# Set only negative values within the range [-tol, 0) to zero.
p_vals = np.where((p_vals < 0) & (p_vals >= -tol), 0.0, p_vals)
p_vals = np.where(p_vals > 1.0, 1.0, p_vals)

df = pd.DataFrame({'h': h_samples, 'p': p_vals})
train_df, test_df = train_test_split(df, test_size=0.2, random_state=random_seed)

# ================== SNN architecture configuration ===================
H_bins = 100  # Map h ∈ [0,1] to time step [0,100]
rho_bin = 1   # Tolerance window (1 discrete time step)
M = 4096        # Number of hidden neurons
tau_d_bins = torch.linspace(0, H_bins, M)  # Discrete delay for each neuron

hidden_offset = H_bins + 5
max_phi_bins = H_bins
time_steps = hidden_offset + max_phi_bins + 1
# ================== Dataset 和 DataLoader ==================
class FourierDataset(tud.Dataset):
    def __init__(self, df):
        self.h = torch.tensor(df['h'].values, dtype=torch.float32).unsqueeze(-1)
        self.p = torch.tensor(df['p'].values, dtype=torch.float32).unsqueeze(-1)
    def __len__(self):
        return len(self.h)
    def __getitem__(self, idx):
        return self.h[idx], self.p[idx]

train_ds = FourierDataset(train_df)
test_ds = FourierDataset(test_df)
batch_size = 32
train_loader = tud.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
test_loader = tud.DataLoader(test_ds, batch_size=batch_size)


# ================== loss function ==================
class CustomKLMSELoss(nn.Module):
    def __init__(self, lambda_=1.0, eps=1e-8):
        super().__init__()
        self.lambda_ = lambda_
        self.eps = eps

    def forward(self, pred, target):
        safe_pred = torch.clamp(pred, min=self.eps, max=1.0 - self.eps)
        safe_target = torch.clamp(target, min=self.eps, max=1.0 - self.eps)

        # KL
        kl_term = (safe_pred - safe_target) * (torch.log(safe_pred) - torch.log(safe_target))
        # MSE
        mse_term = (safe_target - safe_pred)**2

        loss = kl_term.mean() + self.lambda_ * mse_term.mean()
        return loss

# ================== SNN model ==================
class PiecewiseSNNSurrogate(nn.Module):
    def __init__(self, M, H_bins, tau_d_bins, rho_bin, hidden_offset):
        super(PiecewiseSNNSurrogate, self).__init__()
        self.M = M
        self.H_bins = H_bins
        self.tau_d_bins = tau_d_bins  # [M]
        self.rho_bin = rho_bin
        self.hidden_offset = hidden_offset

        # Trainable parameter: the output pulse interval of each hidden neuron (continuous domain ∈ [0,1])
        self.phi_raw = nn.Parameter(torch.zeros(M))

        # Store the pulse trajectory of forward propagation
        self.last_traj = None

    def forward(self, h_batch):
        """
        Input:

h_batch: A tensor of [batch_size, 1] representing the true input h ∈ [0,1]

Output:

pred_p: A tensor of [batch_size, 1], with a predicted probability φ_j for each sample

traj: A spike trajectory tensor of [time_steps, batch_size, 1] for easy visualization of spike times
        """
        batch_size = h_batch.shape[0]
        device = h_batch.device

        # 1.Continuous h -> Discrete h_bin
        #h_bin represents the time step of the second input spike transmission. The first input spike is always emitted at t=0, so the input is actually a "spike pair": t=0 and t=h_bin.
        h_bin = torch.clamp((h_batch * self.H_bins).round(), 0, self.H_bins).long().squeeze(-1)

        # 2. Calculate distance：|h_bin - tau_d_bins[j]| -> [batch_size, M]
        distances = torch.abs(h_bin.unsqueeze(-1).float() - self.tau_d_bins.unsqueeze(0).to(device))

        # 3. Determining which neurons are within the tolerance window: mask=1 indicates |distance| <= rho_bin
        mask = (distances <= self.rho_bin).float()

        # # If a sample has multiple neurons that "satisfy" mask=1, select the one with the smallest distance;
        # Otherwise, select the one with the smallest distance as the "default trigger".
        #4. Select the trigger neuron index
        idx_min = torch.argmin(distances, dim=1) # Nearest neuron
        large = torch.full_like(distances, fill_value=1e6)
        distances_masked = torch.where(mask > 0, distances, large)
        idx_window = torch.argmin(distances_masked, dim=1) # Minimum distance within the tolerance window
        has_trigger = (mask.sum(dim=1) > 0)
        idx_trigger = torch.where(has_trigger, idx_window, idx_min) # Triggering index tensor [batch_size]

        # 5. Obtain phi_j as the prediction value, read and map the output delay parameter φ_j (Output Φ).
        phi_j = torch.sigmoid(self.phi_raw)       # [M]，∈ [0,1],# Length M represents the delay coding value of each neuron.
        pred_p = phi_j[idx_trigger].unsqueeze(-1)  # [batch_size,1]

        # 6. Generate spike trajectories (for visualization).
        traj = torch.zeros(time_steps, batch_size, 1, device=device)
        for i in range(batch_size):
            # —— Input Layer Spike——
            # Send the first spike at t=0:
            hb = h_bin[i].item()
            traj[0, i, 0] = 1.0
            # Send the second input spike at t=h_bin[i]:
            traj[hb, i, 0] = 1.0
            # —— Hidden Layer First Spike——
            # The triggered neuron j fires its first spike at hidden_offset:
            j = idx_trigger[i].item()
            traj[self.hidden_offset, i, 0] = 1.0

            # —— Hidden Layer Second Spike——
            # Delay φ_j before sending the second spike: φ_j ∈ [0,1] -> Distance from the set number φ_bin ∈ [0,H_bins]
            phi_val = phi_j[j]
            phi_bin = int((phi_val * self.H_bins).round().item())
            t2 = self.hidden_offset + phi_bin
            if t2 < time_steps:
                traj[t2, i, 0] = 1.0
        # The dimensions of traj are [time_steps, batch_size, 1], where "1" at each position indicates that there is a spike at that time step.
        self.last_traj = traj.detach().cpu()
        return pred_p

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PiecewiseSNNSurrogate(M, H_bins, tau_d_bins, rho_bin, hidden_offset).to(device)

# ================== traning ==================
criterion = CustomKLMSELoss(lambda_=1.0, eps=1e-8)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
num_epochs = 800
train_losses = []

model.train()
for epoch in range(num_epochs):
    running_loss = 0.0
    for xb, yb in train_loader:
        xb = xb.to(device)      # [batch,1]
        yb = yb.to(device)      # [batch,1]

        optimizer.zero_grad()
        out = model(xb)         # prediction [batch,1]
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * xb.size(0)

    epoch_loss = running_loss / len(train_ds)
    train_losses.append(epoch_loss)
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.6f}")
model.eval()

# ================== visualization ==================

# 1. training loss curve
plt.figure(figsize=(8, 4))
plt.plot(train_losses)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Curve')
plt.grid(True)
plt.tight_layout()
plt.show()

# 2. visualization
# sample_idx = np.random.choice(len(test_df), 5, replace=False)
# sample_h = test_df.iloc[sample_idx]['h'].values
# sample_p = test_df.iloc[sample_idx]['p'].values
# inputs = torch.tensor(sample_h, dtype=torch.float32).unsqueeze(-1).to(device)
#
# with torch.no_grad():
#     _ = model(inputs)
# spike_data = model.last_traj[:, :, 0]  # [time_steps, batch]
#
# plt.figure(figsize=(12, 8))
# for i in range(len(sample_h)):
#     plt.subplot(len(sample_h), 1, i + 1)
#     spike_times = np.where(spike_data[:, i].numpy() > 0)[0]
#     plt.eventplot(spike_times, lineoffsets=1, linelengths=0.8, colors='blue')
#     plt.title(f"h = {sample_h[i]:.3f} (True p = {sample_p[i]:.3f})")
#     plt.yticks([])
#     plt.xlim(0, time_steps)
#     if i == len(sample_h) - 1:
#         plt.xlabel('Time Step')
#     plt.ylabel('Spikes' if i == 2 else '')
# plt.tight_layout()
# plt.show()

# 3. Real vs. predicted scatter+error histogram
true_vals = []
pred_vals = []
with torch.no_grad():
    for xb, yb in test_loader:
        xb = xb.to(device)
        yb = yb.to(device)
        out = model(xb)
        true_vals.extend(yb.squeeze().cpu().numpy())
        pred_vals.extend(out.squeeze().cpu().numpy())

true_vals = np.array(true_vals)
pred_vals = np.array(pred_vals)

plt.figure(figsize=(8, 6))
plt.scatter(test_df['h'].values, true_vals, label='True', alpha=0.6)
plt.scatter(test_df['h'].values, pred_vals, label='Pred', alpha=0.6)
plt.xlabel('barrier value h')
plt.ylabel('probability P(X_T ≥ h)')
plt.title('Actual probability vs SNN prediction')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

errors = pred_vals - true_vals
plt.figure(figsize=(6, 4))
plt.hist(errors, bins=50, density=True, alpha=0.7)
plt.title(f'Error Hist (MAE={np.mean(np.abs(errors)):.4f})')
plt.xlabel('Error')
plt.ylabel('Density')
plt.grid()
plt.tight_layout()
plt.show()
errors=pred_vals-true_vals
abs_errors=np.abs(errors)
epsilon = 1e-6
relative_errors = (pred_vals - true_vals) / (true_vals + epsilon)
p_threshold = 0.1
small_prob_mask = true_vals < p_threshold
print("\n=== Comprehensive Performance Report ===")
print(f"Global average absolute error (MAE): {np.mean(abs_errors):.4f}")
print(f"Global root mean square error (RMSE): {np.sqrt(np.mean((pred_vals - true_vals)**2)):.4f}")
global_rel_error = np.mean(relative_errors) * 100
global_abs_rel_error = np.mean(np.abs(relative_errors)) * 100
print(f"Global average relative error: {global_rel_error:.2f}%")

print("\n=== Low probability area diagnosis (p_true < 0.1) ===")
print(f"- Number of samples: {np.sum(small_prob_mask)}")
print(f"- average absolute error: {np.mean(abs_errors[small_prob_mask]):.4f}")
print(f"- average relative error: {np.mean(relative_errors[small_prob_mask]):.2%}")
print(f"- Maximum Overestimation Multiple: {np.max(pred_vals[small_prob_mask]/(true_vals[small_prob_mask]+epsilon)):.2f}x")
print(f"- Maximum underestimation ratio: {np.min(relative_errors[small_prob_mask]):.2%}")
# ================== spike activity visualization (with time annotation) ==================
sample_idx = np.random.choice(len(test_df), 5, replace=False)
sample_h = test_df.iloc[sample_idx]['h'].values
sample_p = test_df.iloc[sample_idx]['p'].values
inputs = torch.tensor(sample_h, dtype=torch.float32).unsqueeze(-1).to(device)

with torch.no_grad():
    _ = model(inputs)
spike_data = model.last_traj[:, :, 0]  # [time_steps, batch]

plt.figure(figsize=(12, 8))
for i in range(len(sample_h)):
    ax = plt.subplot(len(sample_h), 1, i + 1)
    spike_times = np.where(spike_data[:, i].cpu().numpy() > 0)[0]
    ax.eventplot(spike_times, lineoffsets=1, linelengths=0.8, colors='blue')

    for t in spike_times:
        ax.text(t, 1.1, str(t), rotation=90,
                va='bottom', ha='center', fontsize=8, color='red')

    ax.set_title(f"h = {sample_h[i]:.3f} (True p = {sample_p[i]:.3f})")
    ax.set_yticks([])
    ax.set_xlim(0, time_steps)
    if i == len(sample_h) - 1:
        ax.set_xlabel('Time Step')
    if i == len(sample_h) // 2:
        ax.set_ylabel('Spikes')
plt.tight_layout()
plt.show()
plt.figure(figsize=(8,4))

sc_small = plt.scatter(true_vals[small_prob_mask], pred_vals[small_prob_mask],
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
    test_inputs = torch.tensor(test_df['h'].values.reshape(-1, 1), dtype=torch.float32)

    start_time = time.time()

    raw_outputs = model(test_inputs)

    end_time = time.time()
    prediction_time = end_time - start_time

    test_outputs = torch.clamp(raw_outputs, min=1e-4).numpy().flatten()

print(f"\n=== Estimated time report ===")
print(f"Number of test set samples: {len(test_df)}")
print(f"Total prediction time: {prediction_time:.4f} s")
print(f"Average single sample time: {prediction_time/len(test_df)*1e3:.2f} ms")