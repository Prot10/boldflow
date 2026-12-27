"""Velocity network, learned Gaussian source, beta-NLL loss and Euler sampler."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEmbedding(nn.Module):
    """Sinusoidal embedding of the flow time ``tau`` in ``[0, 1]``."""

    def __init__(self, dim: int):
        super().__init__()
        self.half = dim // 2

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        freqs = torch.exp(
            torch.arange(self.half, device=tau.device) * (-math.log(10000) / (self.half - 1))
        )
        args = tau[:, None] * freqs
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class AdaLNZeroBlock(nn.Module):
    """Residual MLP block with zero-initialised scale, shift and gate."""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 4, dim), nn.Dropout(dropout),
        )
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 3 * dim))
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        gamma, beta, a = self.adaLN_modulation(m).chunk(3, dim=-1)
        return h + a * self.ffn((1 + gamma) * self.norm(h) + beta)


class VelocityNet(nn.Module):
    """Velocity field ``v(z_tau, tau | c)`` built from AdaLN-Zero blocks."""

    def __init__(self, flow_dim: int, cond_dim: int, hidden: int = 512,
                 n_layers: int = 4, time_dim: int = 64):
        super().__init__()
        self.time_embed = TimeEmbedding(time_dim)
        self.time_proj = nn.Sequential(
            nn.Linear(time_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden),
        )
        self.eeg_proj = nn.Sequential(
            nn.Linear(cond_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden),
        )
        self.input_proj = nn.Linear(flow_dim, hidden)
        self.blocks = nn.ModuleList([AdaLNZeroBlock(hidden) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(hidden)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 2 * hidden))
        self.output_proj = nn.Linear(hidden, flow_dim)
        for layer in (self.final_adaLN[-1], self.output_proj):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, z: torch.Tensor, tau: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        m = self.time_proj(self.time_embed(tau)) + self.eeg_proj(c)
        h = self.input_proj(z)
        for block in self.blocks:
            h = block(h, m)
        gamma, beta = self.final_adaLN(m).chunk(2, dim=-1)
        return self.output_proj((1 + gamma) * self.final_norm(h) + beta)


class SourcePrior(nn.Module):
    """Mean and scale of the Gaussian source, predicted from the EEG embedding."""

    def __init__(self, flow_dim: int, cond_dim: int, dropout: float = 0.1,
                 sigma_floor: float = 0.05, init_sigma: float = 0.2):
        super().__init__()
        self.sigma_floor = sigma_floor
        self.trunk = nn.Sequential(
            nn.Linear(cond_dim, 256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(dropout),
        )
        self.mu_head = nn.Linear(128, flow_dim)
        self.sigma_head = nn.Linear(128, flow_dim)
        nn.init.zeros_(self.sigma_head.weight)
        # Inverse softplus, so that sigma starts at init_sigma.
        nn.init.constant_(self.sigma_head.bias, math.log(math.expm1(init_sigma - sigma_floor)))

    def forward(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(c)
        return self.mu_head(h), F.softplus(self.sigma_head(h)) + self.sigma_floor


def beta_nll(mu: torch.Tensor, sigma: torch.Tensor, target: torch.Tensor,
             beta: float) -> torch.Tensor:
    """Gaussian NLL weighted by ``stopgrad(sigma^(2 beta))`` (Seitzer et al., 2022)."""
    var = sigma.pow(2)
    nll = 0.5 * ((target - mu).pow(2) / var + var.log())
    return (var.detach().pow(beta) * nll).mean()


def euler_integrate(velocity_net: nn.Module, z: torch.Tensor, c: torch.Tensor,
                    n_steps: int) -> torch.Tensor:
    """Integrate ``dz/dtau = v(z, tau | c)`` from 0 to 1 with explicit Euler steps."""
    dt = 1.0 / n_steps
    for i in range(n_steps):
        tau = torch.full((z.shape[0],), i * dt, device=z.device, dtype=z.dtype)
        z = z + velocity_net(z, tau, c) * dt
    return z
