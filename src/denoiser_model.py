# src/denoiser_model.py
import torch
import torch.nn as nn


class Denoiser(nn.Module):
    """Denoiser v3/v4/v5: residual MLP, используется во всех текущих eval-ах."""
    def __init__(self, d=768, h=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, h), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(h, h), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(h, d),
        )

    def forward(self, x):
        return x + self.net(x)


class VelocityNet(nn.Module):
    """mini-GLP: velocity model с условием на t (Luo et al. 2026).
    Зарезервирован для будущего эксперимента с полным flow-matching."""
    def __init__(self, d=768, h=1024, t_dim=16):
        super().__init__()
        self.t_emb = nn.Sequential(nn.Linear(1, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.net = nn.Sequential(
            nn.Linear(d + t_dim, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, d),
        )

    def forward(self, z, t):          # z: [..., d], t: [..., 1]
        return self.net(torch.cat([z, self.t_emb(t)], dim=-1))