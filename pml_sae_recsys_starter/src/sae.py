from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

class TopKSAE(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, k: int):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.k = k
        self.encoder = nn.Linear(input_dim, latent_dim)
        self.decoder = nn.Linear(latent_dim, input_dim)

    def encode(self, x):
        h = F.relu(self.encoder(x))
        k = min(self.k, h.shape[-1])
        vals, idx = torch.topk(h, k=k, dim=-1)
        z = torch.zeros_like(h)
        z.scatter_(1, idx, vals)
        return z

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        xhat = self.decode(z)
        return xhat, z
