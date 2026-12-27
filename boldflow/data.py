"""Preprocessing and data loaders for NeuroBOLT and OpenNeuroSleep."""
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, filtfilt
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset

SFREQ = 200.0

# Scalp channels in the order of the recordings, other sensors to drop, and the
# event that marks each fMRI volume.
DATASETS = {
    "neurobolt": {
        "channels": (
            "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
            "F7", "F8", "T7", "T8", "P7", "P8", "FPZ", "FZ", "CZ", "PZ",
            "POZ", "OZ", "FT9", "FT10", "TP9", "TP10",
        ),
        "exclude": ("EOG1", "EOG2", "EMG1", "EMG2", "EMG3", "ECG",
                    "CWL1", "CWL2", "CWL3", "CWL4"),
        "event": "R149",
    },
    "sleep": {
        "channels": (
            "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
            "F7", "F8", "T7", "T8", "P7", "P8", "FZ", "CZ", "PZ", "OZ",
            "FC1", "FC2", "CP1", "CP2", "FC5", "FC6", "CP5", "CP6", "TP9", "TP10",
        ),
        "exclude": ("EOG", "ECG"),
        "event": "R128",
    },
}


def load_scan(data_root: str | Path, scan: str, dataset: str, n_rois: int,
              input_length: int, n_out_timesteps: int, tr: float) -> TensorDataset:
    """Load one scan as ``(eeg, fmri)`` pairs, one per anchor TR.

    ``eeg`` holds the ``input_length`` samples before the anchor and ``fmri`` the
    flattened block of ``n_out_timesteps`` volumes that ends at the anchor.
    """
    spec = DATASETS[dataset]
    data_root = Path(data_root)

    raw = mne.io.read_raw_eeglab(data_root / "EEG_set" / f"{scan}_eeg.set",
                                 preload=True, verbose=False)
    raw.drop_channels([ch for ch in spec["exclude"] if ch in raw.ch_names])
    # NeuroBOLT names its mastoid channels TP9' and TP10'.
    names = tuple(ch.upper().rstrip("'’") for ch in raw.ch_names)
    if names != spec["channels"]:
        raise ValueError(f"{scan}: unexpected channels {raw.ch_names}")
    raw.filter(l_freq=0.5, h_freq=None, verbose=False)
    if raw.info["sfreq"] != SFREQ:
        raw.resample(SFREQ, verbose=False)
    eeg = raw.get_data(units="uV")
    eeg = (eeg - eeg.mean(axis=1, keepdims=True)) / (eeg.std(axis=1, keepdims=True) + 1e-8)
    eeg = np.clip(eeg, -15, 15).astype(np.float32)

    fmri = pd.read_pickle(data_root / f"fMRI_difumo{n_rois}" / f"{scan}_difumo{n_rois}_roi.pkl")
    fmri = fmri[[c for c in fmri.columns if "global signal" not in c.lower()]].to_numpy().T
    b, a = butter(N=5, Wn=0.15 / (0.5 / tr), btype="low")
    fmri = filtfilt(b, a, fmri, axis=1)
    fmri = fmri - fmri.mean(axis=1, keepdims=True)
    fmri = fmri / (np.quantile(np.abs(fmri), 0.95, axis=1, keepdims=True) + 1e-8)
    fmri = fmri.T.astype(np.float32)

    # The n-th event is the trigger of the n-th volume.
    events, _ = mne.events_from_annotations(raw, event_id={spec["event"]: 1}, verbose=False)
    triggers = events[:, 0] - raw.first_samp
    anchors = [t for t in range(n_out_timesteps - 1, min(len(triggers), len(fmri)))
               if triggers[t] >= input_length]
    return TensorDataset(
        torch.from_numpy(np.stack([eeg[:, triggers[t] - input_length:triggers[t]]
                                   for t in anchors])),
        torch.from_numpy(np.stack([fmri[t - n_out_timesteps + 1:t + 1].ravel()
                                   for t in anchors])),
    )


def make_loader(data_root: str | Path, scans: list[str], cfg: dict,
                train: bool = False) -> DataLoader:
    """Loader over ``scans``; its dataset keeps one ``TensorDataset`` per scan."""
    model = cfg["model"]
    data = ConcatDataset([
        load_scan(data_root, scan, cfg["data"]["dataset"], model["n_rois"],
                  model["input_length"], model["n_out_timesteps"], cfg["data"]["tr"])
        for scan in scans
    ])
    return DataLoader(data, batch_size=cfg["training"]["batch_size"], shuffle=train,
                      drop_last=train, num_workers=cfg["data"]["num_workers"],
                      pin_memory=torch.cuda.is_available())
