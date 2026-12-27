"""MSE, temporal correlation and functional-connectivity correlation."""
import numpy as np

# Zero-based indices of the DiFuMo-64 components without a cortical network in the
# atlas labels ("No network found" in Yeo_networks7). FC uses the other 55.
NO_NETWORK = {64: (1, 8, 10, 14, 20, 21, 24, 46, 63)}


def temporal_correlation(pred: np.ndarray, target: np.ndarray) -> float:
    """Pearson correlation over time ``(L, R)``, averaged over components."""
    p = pred - pred.mean(axis=0)
    t = target - target.mean(axis=0)
    return float(((p * t).sum(0) / (np.sqrt((p**2).sum(0) * (t**2).sum(0)) + 1e-12)).mean())


def fc_correlation(pred: np.ndarray, target: np.ndarray) -> float:
    """Correlation between the upper triangles of the two FC matrices."""
    keep = np.setdiff1d(np.arange(pred.shape[1]), NO_NETWORK[pred.shape[1]])
    upper = np.triu_indices(len(keep), k=1)
    a = np.corrcoef(pred[:, keep], rowvar=False)[upper]
    b = np.corrcoef(target[:, keep], rowvar=False)[upper]
    return float(np.corrcoef(a, b)[0, 1])
