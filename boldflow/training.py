"""Training of one fold and evaluation on whole scans."""
import logging
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from boldflow.metrics import fc_correlation, temporal_correlation
from boldflow.model import BoldFlow

logger = logging.getLogger(__name__)


@torch.no_grad()
def predict(model: BoldFlow, loader: DataLoader, device: str,
            sample: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return predicted and measured blocks ``(N, n_out_timesteps, n_rois)``."""
    model.eval()
    shape = (-1, model.n_out_timesteps, model.n_rois)
    pred, target = [], []
    for eeg, fmri in loader:
        pred.append(model(eeg.to(device), sample=sample).cpu())
        target.append(fmri)
    return torch.cat(pred).numpy().reshape(shape), torch.cat(target).numpy().reshape(shape)


def overlap_average(blocks: np.ndarray) -> np.ndarray:
    """Average the blocks of consecutive anchors into one ``(L, R)`` trajectory."""
    n, t_out, r = blocks.shape
    total = np.zeros((n + t_out - 1, r))
    count = np.zeros((n + t_out - 1, 1))
    for t in range(t_out):
        total[t:t + n] += blocks[:, t]
        count[t:t + n] += 1
    return total / count


def evaluate(model: BoldFlow, loader: DataLoader, device: str) -> dict[str, float]:
    """Metrics of one sampled trajectory per scan.

    MSE pools all TRs and components. T.Corr and FC Corr are computed within each
    scan and averaged over scans.
    """
    pred, target = predict(model, loader, device)
    ends = loader.dataset.cumulative_sizes[:-1]
    pred = [overlap_average(p) for p in np.split(pred, ends)]
    target = [overlap_average(t) for t in np.split(target, ends)]
    return {
        "mse": float(((np.concatenate(pred) - np.concatenate(target)) ** 2).mean()),
        "t_corr": float(np.mean([temporal_correlation(p, t) for p, t in zip(pred, target)])),
        "fc_corr": float(np.mean([fc_correlation(p, t) for p, t in zip(pred, target)])),
    }


def lr_factor(step: int, warmup: int, total: int, min_factor: float) -> float:
    """Linear warmup followed by cosine decay to ``min_factor``."""
    if step + 1 < warmup:
        return (step + 1) / warmup
    progress = min((step + 1 - warmup) / max(1, total - warmup), 1.0)
    return min_factor + 0.5 * (1 - min_factor) * (1 + math.cos(math.pi * progress))


def train(model: BoldFlow, train_loader: DataLoader, val_loader: DataLoader,
          checkpoint: Path, device: str, *, epochs: int, lr: float, min_lr: float,
          weight_decay: float, warmup_epochs: int, max_grad_norm: float,
          patience: int) -> None:
    """Train one fold and leave the best weights in ``model`` and ``checkpoint``.

    The best epoch has the highest validation Pearson correlation, averaged over
    components and computed on all validation blocks integrated from the source mean.
    """
    model.to(device)
    device_type = torch.device(device).type
    amp = device_type == "cuda"
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_factor(s, warmup_epochs * steps, epochs * steps, min_lr / lr))
    scaler = torch.amp.GradScaler(device_type, enabled=amp)

    best, best_epoch = -math.inf, 0
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for eeg, fmri in train_loader:
            optimizer.zero_grad()
            with torch.autocast(device_type, dtype=torch.float16, enabled=amp):
                loss = model.loss(eeg.to(device), fmri.to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())

        pred, target = predict(model, val_loader, device, sample=False)
        score = temporal_correlation(pred.reshape(-1, model.n_rois),
                                     target.reshape(-1, model.n_rois))
        logger.info("epoch %d: loss %.4f, validation r %.4f", epoch, np.mean(losses), score)
        if score > best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(), checkpoint)
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
