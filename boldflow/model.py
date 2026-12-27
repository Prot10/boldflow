"""BOLDFlow: EEG encoders, learned Gaussian source and conditional flow matching."""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from boldflow.encoders import REVEEncoder, SpectralEncoder
from boldflow.flow import SourcePrior, VelocityNet, beta_nll, euler_integrate


class BoldFlow(nn.Module):
    """Maps an EEG window ``(B, C, T)`` to a block of ``n_out_timesteps`` fMRI volumes.

    The block ends at the anchor TR and is returned flattened, with shape
    ``(B, n_out_timesteps * n_rois)``. ``channels`` gives the electrode names in
    the order of the input.
    """

    def __init__(
        self,
        channels: tuple[str, ...],
        input_length: int = 6400,
        n_rois: int = 64,
        n_out_timesteps: int = 4,
        embed_dim: int = 512,
        velocity_layers: int = 4,
        n_inference_steps: int = 50,
        prior_beta: float = 0.5,
        prior_loss_weight: float = 1.0,
        prior_sigma_floor: float = 0.05,
        prior_init_sigma: float = 0.2,
    ):
        super().__init__()
        self.n_rois = n_rois
        self.n_out_timesteps = n_out_timesteps
        self.n_inference_steps = n_inference_steps
        self.prior_beta = prior_beta
        self.prior_loss_weight = prior_loss_weight
        flow_dim = n_rois * n_out_timesteps

        self.encoder = REVEEncoder(channels, embed_dim)
        self.spectral_encoder = SpectralEncoder(len(channels), input_length, embed_dim)
        self.velocity_net = VelocityNet(flow_dim, embed_dim, n_layers=velocity_layers)
        self.source_prior = SourcePrior(
            flow_dim, embed_dim, sigma_floor=prior_sigma_floor, init_sigma=prior_init_sigma,
        )

    def encode(self, eeg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the EEG embedding and the mean and scale of the source."""
        c = F.gelu(self.encoder(eeg) + self.spectral_encoder(eeg))
        mu, sigma = self.source_prior(c)
        return c, mu, sigma

    def loss(self, eeg: torch.Tensor, fmri: torch.Tensor) -> torch.Tensor:
        """Flow-matching loss plus the weighted beta-NLL of the source.

        Both terms are averaged over the target coordinates.
        """
        c, mu, sigma = self.encode(eeg)
        z0 = mu + sigma * torch.randn_like(mu)
        tau = torch.rand(z0.shape[0], device=eeg.device)
        z_tau = (1 - tau[:, None]) * z0 + tau[:, None] * fmri
        flow_loss = F.mse_loss(self.velocity_net(z_tau, tau, c), fmri - z0)
        prior_loss = beta_nll(mu, sigma, fmri, self.prior_beta)
        return flow_loss + self.prior_loss_weight * prior_loss

    @torch.no_grad()
    def forward(self, eeg: torch.Tensor, sample: bool = True) -> torch.Tensor:
        """Predict from one draw of the source, or from its mean if ``sample=False``."""
        if sample:
            return self.sample(eeg, 1)[0]
        c, mu, _ = self.encode(eeg)
        return euler_integrate(self.velocity_net, mu, c, self.n_inference_steps)

    @torch.no_grad()
    def sample(self, eeg: torch.Tensor, n_samples: int) -> torch.Tensor:
        """Draw ``n_samples`` independent predictions, stacked on the first axis."""
        c, mu, sigma = self.encode(eeg)
        return torch.stack([
            euler_integrate(self.velocity_net, mu + sigma * torch.randn_like(mu), c,
                            self.n_inference_steps)
            for _ in range(n_samples)
        ])

    def load_reve(self, path: str | Path) -> None:
        """Load the pretrained REVE weights; the attention pooling starts from scratch."""
        missing, unexpected = self.encoder.load_state_dict(load_file(path), strict=False)
        missing = [k for k in missing
                   if not k.startswith(("attn_pool.", "channel_coords", "fourier4d."))]
        unexpected = [k for k in unexpected if k != "cls_query_token"]
        if missing or unexpected:
            raise RuntimeError(f"{path} does not match REVE: "
                               f"missing {missing}, unexpected {unexpected}")
