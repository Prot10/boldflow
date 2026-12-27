"""Subject-disjoint cross-validation folds."""
import logging
import re
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

SCAN_PATTERNS = {
    "neurobolt": re.compile(r"((sub\d+)-.+?)_eeg\.set"),
    "sleep": re.compile(r"((sub-\d+)_task-\w+_run-\d+)_eeg\.set"),
}


def subject_folds(data_root: str | Path, dataset: str, n_rois: int, k_folds: int,
                  seed: int) -> list[dict[str, list[str]]]:
    """Return the ``train``, ``val`` and ``test`` scans of every fold.

    All scans of a subject are in the same split. Scans without fMRI are skipped.
    """
    data_root = Path(data_root)
    eeg_dir = data_root / "EEG_set"
    fmri_dir = data_root / f"fMRI_difumo{n_rois}"
    for folder in (eeg_dir, fmri_dir):
        if not folder.is_dir():
            raise FileNotFoundError(folder)
    scans: dict[str, list[str]] = {}
    for path in sorted(eeg_dir.glob("*.set")):
        match = SCAN_PATTERNS[dataset].match(path.name)
        if match is None:
            continue
        if not (fmri_dir / f"{match[1]}_difumo{n_rois}_roi.pkl").exists():
            logger.warning("%s has no fMRI in %s, skipped", match[1], fmri_dir)
            continue
        scans.setdefault(match[2], []).append(match[1])

    subjects = sorted(scans)
    if len(subjects) < k_folds:
        raise ValueError(f"{data_root}: {len(subjects)} subjects for {k_folds} folds")
    rng = np.random.RandomState(seed)
    rng.shuffle(subjects)

    size = len(subjects) // k_folds
    folds = []
    for k in range(k_folds):
        end = len(subjects) if k == k_folds - 1 else (k + 1) * size
        test = subjects[k * size:end]
        rest = subjects[:k * size] + subjects[end:]
        rng.shuffle(rest)
        n_val = max(1, int(0.2 * len(rest)))
        split = {"train": rest[n_val:], "val": rest[:n_val], "test": test}
        folds.append({name: sorted(s for subject in group for s in scans[subject])
                      for name, group in split.items()})
    return folds
