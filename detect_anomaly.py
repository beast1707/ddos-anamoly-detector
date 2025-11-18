
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt


class VAE(nn.Module):
    def __init__(self, input_dim=1, latent_dim=2):
        super(VAE, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU()
        )
        self.mu = nn.Linear(8, latent_dim)
        self.log_var = nn.Linear(8, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 8),
            nn.ReLU(),
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
            nn.Sigmoid()
        )
    def forward(self, x):
        h = self.encoder(x)
        mu = self.mu(h)
        log_var = self.log_var(h)
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        z = mu + eps * std
        out = self.decoder(z)
        return out, mu, log_var


data = pd.read_csv("traffic_data.csv")
scaler = joblib.load("scaler.save")
x_all = scaler.transform(data[['traffic']].values)

vae = VAE()
vae.load_state_dict(torch.load("vae_model.pth"))
vae.eval()


errors = []
with torch.no_grad():
    for i in range(len(x_all)):
        x = torch.tensor(x_all[i], dtype=torch.float32).unsqueeze(0)
        recon, mu, log_var = vae(x)
        err = torch.mean((x - recon) ** 2).item()
        errors.append(err)

errors = np.array(errors)


thr = errors[:700].mean() + 3 * errors[:700].std()
anomalies = np.where(errors > thr)[0]

print("Threshold:", thr)
print("Anomaly indices:", anomalies)


plt.figure(figsize=(10,4))
plt.plot(data['time'], errors, label='reconstruction error')
plt.axhline(thr, color='r', linestyle='--', label='threshold')
plt.scatter(data['time'].iloc[anomalies], errors[anomalies], color='red', label='anomalies')
plt.xlabel("time")
plt.ylabel("reconstruction error")
plt.legend()
plt.title("VAE Reconstruction Error — anomalies marked")
plt.tight_layout()
plt.show()
