import numpy as np
import pandas as pd
import time
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# ================== parameter ==================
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

num_epochs = 800
batch_size = 32
learning_rate = 0.001

torch.manual_seed(42)
np.random.seed(42)

# ================== Fourier==================
z_grid = np.linspace(0, z_max, N + 1)
weights = np.ones(N + 1)
weights[0] = weights[-1] = 0.5

def phi_T(u):
    term1 = 1j * u * gamma0
    term2 = -0.5 * sigma**2 * u**2
    term3 = lamb * (
        p * eta_plus / (eta_plus - 1j * u) +
        (1 - p) * eta_minus / (eta_minus + 1j * u) - 1
    )
    return np.exp(T * (term1 + term2 + term3))

u_vals = -z_grid + 1j * rho
phi_vals = phi_T(u_vals)
integrand_base = phi_vals / (rho + 1j * z_grid) * weights

h_samples = np.random.uniform(0, 1, 1000)
h_samples.sort()

p_values = np.zeros(len(h_samples))

for idx, h in enumerate(h_samples):
    exp_term = np.exp(1j * z_grid * h)
    integral = np.real((exp_term * integrand_base).sum())
    p_values[idx] = 1 - np.exp(rho * h) / np.pi * dz * integral

data = pd.DataFrame({'h': h_samples, 'p': p_values})

train_data, test_data = train_test_split(data, test_size=0.2, random_state=42)

# ================== loss function ==================
class CustomKLMSELoss(nn.Module):
    def __init__(self, lambda_=1.0, eps=1e-8):
        super().__init__()
        self.lambda_ = lambda_
        self.eps = eps

    def forward(self, pred, target):
        pred = torch.clamp(pred, self.eps, 1-self.eps)
        target = torch.clamp(target, self.eps, 1-self.eps)

        kl = (pred - target) * (torch.log(pred) - torch.log(target))
        mse = (pred - target) ** 2

        return kl.mean() + self.lambda_ * mse.mean()

# ================== MLP==================
class MLPModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

train_loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(
        torch.tensor(train_data['h'].values.reshape(-1,1), dtype=torch.float32),
        torch.tensor(train_data['p'].values.reshape(-1,1), dtype=torch.float32)
    ),
    batch_size=batch_size,
    shuffle=True
)

test_loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(
        torch.tensor(test_data['h'].values.reshape(-1,1), dtype=torch.float32),
        torch.tensor(test_data['p'].values.reshape(-1,1), dtype=torch.float32)
    ),
    batch_size=batch_size,
    shuffle=False
)

model = MLPModel()
criterion = CustomKLMSELoss(lambda_=1.0)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# ================== training ==================
loss_history = []

for epoch in range(num_epochs):
    total_loss = 0

    for x, y in train_loader:
        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    loss_history.append(avg_loss)

    if (epoch+1) % 50 == 0:
        for g in optimizer.param_groups:
            g['lr'] *= 0.5

    if (epoch+1) % 50 == 0:
        print(f"Epoch {epoch+1}, Loss: {avg_loss:.6f}")

# ================== prediction ==================
model.eval()
with torch.no_grad():
    x_test = torch.tensor(test_data['h'].values.reshape(-1,1), dtype=torch.float32)

    start = time.time()
    pred = model(x_test)
    end = time.time()

    pred = pred.numpy().flatten()

true = test_data['p'].values

# ================== error ==================
errors = pred - true
abs_errors = np.abs(errors)
epsilon = 1e-6

relative_errors = (pred - true) / (true + epsilon)
small_mask = true < 0.1

print("\n=== MLP Performance ===")
print(f"MAE: {np.mean(abs_errors):.4f}")
print(f"RMSE: {np.sqrt(np.mean(errors**2)):.4f}")
print(f"RE: {np.mean(relative_errors)*100:.2f}%")

print("\n=== Small Probability Region (p<0.1) ===")
print(f"MAE: {np.mean(abs_errors[small_mask]):.4f}")
print(f"RE: {np.mean(relative_errors[small_mask]):.2%}")

print("\n=== Prediction Time ===")
print(f"Total: {end-start:.4f}s")
print(f"Per sample: {(end-start)/len(pred)*1000:.4f} ms")

# ================== visualization ==================
plt.figure(figsize=(8,6))
plt.scatter(true, pred, alpha=0.6)
plt.plot([0,1],[0,1],'r--')
plt.xlabel("True")
plt.ylabel("Predicted")
plt.title("MLP Prediction vs True")
plt.grid()
plt.show()

# loss curve
plt.figure()
plt.plot(loss_history)
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid()
plt.show()