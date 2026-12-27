"""EEG encoders: REVE and the multi-scale spectral encoder.

Except for the attention pooling, the parameter names in ``REVEEncoder`` follow the
released REVE checkpoint.
"""
import itertools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from linear_attention_transformer import LinearAttentionTransformer

# Electrode positions: x to the nose, y to the left ear, z up.
ELECTRODES = {
    "FP1": (0.950, 0.309, -0.035), "FP2": (0.950, -0.309, -0.035),
    "F3": (0.673, 0.545, 0.500), "F4": (0.673, -0.545, 0.500),
    "C3": (0.000, 0.707, 0.707), "C4": (0.000, -0.707, 0.707),
    "P3": (-0.545, 0.673, 0.500), "P4": (-0.545, -0.673, 0.500),
    "O1": (-0.950, 0.309, -0.035), "O2": (-0.950, -0.309, -0.035),
    "F7": (0.587, 0.809, -0.035), "F8": (0.587, -0.809, -0.035),
    "T7": (0.000, 1.000, 0.000), "T8": (0.000, -1.000, 0.000),
    "P7": (-0.587, 0.809, -0.035), "P8": (-0.587, -0.809, -0.035),
    "FPZ": (1.000, 0.000, 0.000), "FZ": (0.707, 0.000, 0.707),
    "CZ": (0.000, 0.000, 1.000), "PZ": (-0.707, 0.000, 0.707),
    "POZ": (-0.809, 0.000, 0.309), "OZ": (-1.000, 0.000, 0.000),
    "FT9": (0.309, 0.950, -0.035), "FT10": (0.309, -0.950, -0.035),
    "TP9": (-0.309, 0.950, -0.035), "TP10": (-0.309, -0.950, -0.035),
    "FC1": (0.354, 0.354, 0.866), "FC2": (0.354, -0.354, 0.866),
    "CP1": (-0.354, 0.354, 0.866), "CP2": (-0.354, -0.354, 0.866),
    "FC5": (0.354, 0.809, 0.469), "FC6": (0.354, -0.809, 0.469),
    "CP5": (-0.354, 0.809, 0.469), "CP6": (-0.354, -0.809, 0.469),
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class GEGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gate = x.chunk(2, dim=-1)
        return F.gelu(gate) * x


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, heads * head_dim * 3, bias=False)
        self.to_out = nn.Linear(heads * head_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = (y.view(b, n, self.heads, -1).transpose(1, 2)
                   for y in self.to_qkv(self.norm(x)).chunk(3, dim=-1))
        out = F.scaled_dot_product_attention(q, k, v)
        return self.to_out(out.transpose(1, 2).reshape(b, n, -1))


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            RMSNorm(dim),
            nn.Linear(dim, hidden_dim * 2, bias=False),
            GEGLU(),
            nn.Linear(hidden_dim, dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FourierEmb4D(nn.Module):
    """Fixed Fourier features of electrode position and patch time."""

    def __init__(self, dim: int, n_freqs: int = 4, margin: float = 0.4,
                 time_increment: float = 0.1):
        super().__init__()
        self.time_increment = time_increment
        freqs = [2 * math.pi * k / (1 + 2 * margin) for k in range(n_freqs)]
        grid = torch.tensor(list(itertools.product(freqs, repeat=4)), dtype=torch.float32)
        self.register_buffer("freq_grid", grid[: dim // 2])

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        pos = positions.clone()
        pos[..., 3] *= self.time_increment
        phase = torch.einsum("bnd,kd->bnk", pos, self.freq_grid)
        return torch.cat([torch.cos(phase), torch.sin(phase)], dim=-1)


class AttentionPooling(nn.Module):
    """Pool the tokens into one vector with a learned query."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.cross_attn(self.query.expand(x.shape[0], -1, -1), x, x)
        return self.norm(out.squeeze(1))


class REVEEncoder(nn.Module):
    """REVE encoder: ``(B, C, T)`` z-scored EEG to ``(B, embed_dim)``."""

    def __init__(self, channels: tuple[str, ...], embed_dim: int = 512, depth: int = 22,
                 heads: int = 8, head_dim: int = 64, mlp_ratio: float = 2.66,
                 patch_size: int = 200, patch_stride: int = 180):
        super().__init__()
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.to_patch_embedding = nn.Sequential(nn.Linear(patch_size, embed_dim))
        self.fourier4d = FourierEmb4D(embed_dim)
        self.mlp4d = nn.Sequential(
            nn.Linear(4, embed_dim, bias=False), nn.GELU(), nn.LayerNorm(embed_dim),
        )
        self.ln = nn.LayerNorm(embed_dim)
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList([
            nn.ModuleList([
                Attention(embed_dim, heads, head_dim),
                FeedForward(embed_dim, int(embed_dim * mlp_ratio)),
            ])
            for _ in range(depth)
        ])
        self.attn_pool = AttentionPooling(embed_dim, heads)
        self.register_buffer(
            "channel_coords", torch.tensor([ELECTRODES[ch.upper()] for ch in channels]),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patches = x.unfold(2, self.patch_size, self.patch_stride)
        b, c, h, _ = patches.shape
        tokens = self.to_patch_embedding(patches.reshape(b, c * h, self.patch_size))

        xyz = self.channel_coords[None, :, None].expand(b, c, h, 3)
        time = torch.arange(h, device=x.device, dtype=xyz.dtype)
        time = time[None, None, :, None].expand(b, c, h, 1)
        pos = torch.cat([xyz, time], dim=-1).reshape(b, c * h, 4)
        tokens = tokens + self.ln(self.fourier4d(pos) + self.mlp4d(pos))

        for attn, ff in self.transformer.layers:
            tokens = tokens + attn(tokens)
            tokens = tokens + ff(tokens)
        return self.attn_pool(tokens)


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, dropout: float, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe = torch.zeros(1, max_len, dim)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class SpectralEncoder(nn.Module):
    """Multi-scale STFT encoder: ``(B, C, T)`` to ``(B, embed_dim)``."""

    def __init__(self, n_channels: int, input_length: int, embed_dim: int = 512,
                 scales: tuple[int, ...] = (100, 200, 400, 800), depth: int = 4,
                 heads: int = 8, dropout: float = 0.2):
        super().__init__()
        self.scales = scales
        n_times = input_length // scales[0]
        self.patch_freq_embeddings = nn.ModuleList(
            [nn.Linear(s // 2 + 1, embed_dim) for s in scales])
        self.patch_time_embeddings = nn.ModuleList(
            [nn.Linear(input_length // s, n_times) for s in scales])
        self.channel_tokens = nn.Embedding(n_channels, embed_dim)
        self.register_buffer("channel_indices", torch.arange(n_channels))
        self.positional_encoding = PositionalEncoding(embed_dim, dropout)
        self.transformer = LinearAttentionTransformer(
            dim=embed_dim, heads=heads, depth=depth, max_seq_len=2048,
            attn_layer_dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = []
        for ch in range(x.shape[1]):
            emb = 0
            for i, scale in enumerate(self.scales):
                spec = torch.stft(
                    x[:, ch], n_fft=scale, hop_length=scale,
                    window=torch.ones(scale, device=x.device),
                    center=False, return_complex=True,
                ).abs()
                freq = self.patch_freq_embeddings[i](spec.transpose(1, 2))
                emb = emb + self.patch_time_embeddings[i](freq.transpose(1, 2)).transpose(1, 2)
            emb = emb + self.channel_tokens(self.channel_indices[ch])
            tokens.append(self.positional_encoding(emb))
        return self.transformer(torch.cat(tokens, dim=1)).mean(dim=1)
