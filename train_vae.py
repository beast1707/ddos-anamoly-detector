
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm


data = pd.read_csv("traffic_data.csv")
scaler = MinMaxScaler()
x = scaler.fit_transform(data[['traffic']].values)


x_train = torch.tensor(x[:700], dtype=torch.float32)


class VAE(nn.Module):
    def __init__(self, input_dim=1, latent_dim=2):
        super(VAE, self).__init__()
      
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8)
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


vae = VAE()
optimizer = optim.Adam(vae.parameters(), lr=0.001)
criterion = nn.MSELoss()


epochs = 100
for epoch in range(epochs):
    total_loss = 0
    for i in range(len(x_train)):
        x_batch = x_train[i].unsqueeze(0)
        optimizer.zero_grad()
        recon, mu, log_var = vae(x_batch)
        recon_loss = criterion(recon, x_batch)
        kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
        loss = recon_loss + kl_loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if (epoch+1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(x_train):.6f}")


torch.save(vae.state_dict(), "vae_model.pth")
print("✅ VAE model trained and saved as vae_model.pth")
import joblib
joblib.dump(scaler, "scaler.save")
print("✅ Scaler saved as scaler.save")
