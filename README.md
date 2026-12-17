# BOLDFlow

**Network-Level Recovery of fMRI Connectivity from EEG via Conditional Flow Matching**

BOLDFlow models the conditional distribution of parcellated BOLD activity
given concurrent EEG, using conditional flow matching with a learned
EEG-conditioned Gaussian source. Regional trajectories are sampled jointly, so
they carry the model's residual cross-region covariance into functional
connectivity (FC) estimation; repeated draws give an input-conditional
ensemble spread that reaches nominal coverage after a single-parameter
recalibration.

| Dataset         | MSE                | T. Corr.            | FC Corr.            |
| --------------- | ------------------ | ------------------- | ------------------- |
| NeuroBOLT       | 0.239 (±0.002)     | **0.326** (±0.008)  | **0.584** (±0.017)  |
| OpenNeuroSleep  | 0.255 (±0.001)     | **0.212** (±0.001)  | **0.528** (±0.017)  |

5-fold subject-disjoint CV with 3 seeds per fold (mean ± std over 15 runs),
DiFuMo-64. All three metrics use the same sampled trajectory (`M = 1`: one
source draw per anchor, overlap-averaged). MSE and T. Corr. summarise the 64
output components; FC Corr. is computed within each scan on the fixed
55-component cortical mask (`boldflow.difumo.cortical_network_indices`).

## Architecture

```
EEG (B, 26, 6400)              # 32 s at 200 Hz, z-scored, clipped to [-15, 15]
   |
   +-- REVE encoder         (~70.2 M, fine-tuned from pretrained weights)
   +-- MSS spectral encoder (~13.0 M, multi-scale STFT + linear-attention pooling)
        |
        v
     additive fusion + GELU  ->  z_eeg  (B, 512)
        |
        +-- DistributionalPrior(z_eeg) -> (mu, sigma)        # ~0.18 M, learned Gaussian
        +-- AdaLN-Zero velocity net  v(x_t, t, z_eeg)        # ~13.0 M, 4 blocks
        |
        v
     50 explicit Euler steps  ->  predicted fMRI (B, 256) = 4 x DiFuMo-64

Total: ~96.4 M parameters at the default embed_dim=512, n_out_timesteps=4.
```

**Sequence-to-sequence output.** Each EEG window predicts the block of
`n_out_timesteps` consecutive DiFuMo volumes ending at the anchor TR (the
main comparison uses `T_out = 4`), so the flow dimension is
`D = n_rois * n_out_timesteps = 256`. Because neighbouring windows overlap,
each TR is covered by up to `T_out` blocks; evaluation overlap-averages
those estimates into the final per-TR trajectory. Set `n_out_timesteps=1`
for the seq2one variant (`D = n_rois`).

Training loss: `MSE(v, x_1 - x_0) + lambda * beta_NLL(mu, sigma, x_1)` with
`lambda = 1`, `beta = 0.5`, I-CFM (no OT rematching).

Inference draws a source `x_0 = mu + sigma * eps` per anchor and integrates it.

* Sampled trajectory (`M = 1`, default; used for FC and the main comparison):
  one draw per anchor, blocks overlap-averaged per scan.
* Ensemble (`M = 50`, used for UQ): repeat the procedure independently and
  take the per-TR mean and standard deviation.
* Deterministic readout: `x_0 = mu` (`model(eeg, sample=False)`,
  `scripts/evaluate.py --deterministic`).

## Installation

```bash
git clone https://github.com/Prot10/boldflow.git
cd boldflow

# uv (recommended)
uv sync --extra all

# or pip
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
```

Download pretrained REVE encoder weights:

```bash
python scripts/download_pretrained.py
# saves ./checkpoints/reve-base.safetensors  (~265 MB)
```

## Configuration without editing files

The release is path-agnostic. You can run any script with no edits to the
YAML configs by setting environment variables:

| Variable                    | Purpose                                            |
| --------------------------- | -------------------------------------------------- |
| `BOLDFLOW_DATA_ROOT`        | Override `data.data_root` in any config.           |
| `BOLDFLOW_CHECKPOINTS_DIR`  | Where `download_pretrained.py` writes weights, and where `train.py` looks for `reve-base.safetensors` if the config points at a non-existent path. |
| `BOLDFLOW_OUTPUT_DIR`       | Override `output_dir` in any config.               |

CLI flags `--data-root`, `--output-dir`, `--checkpoints-dir` take precedence.

## Quickstart

```python
import torch
from boldflow import BoldFlow

model = BoldFlow()                                 # ~96.4 M parameters, T_out=4
eeg = torch.randn(1, 26, 6400).clamp(-15, 15)      # 32 s @ 200 Hz, z-scored
prediction = model(eeg)                            # (1, 256) = 4 x DiFuMo-64, one source draw
blocks = prediction.reshape(1, 4, 64)              # (1, T_out, R) per-TR volumes

# Native ensemble UQ:
samples = model.sample_ensemble(eeg, n_samples=50) # (50, 1, 256)
mean, std = samples.mean(0), samples.std(0)
```

Load a trained checkpoint:

```python
model = BoldFlow.from_pretrained("checkpoints/boldflow_neurobolt_fold1.pt", device="cuda")
```

## Training

```bash
# Full 5-fold CV, NeuroBOLT row of Table 1
python scripts/train.py --config configs/neurobolt.yaml

# Single fold, 2 epochs (quick run)
python scripts/train.py --config configs/neurobolt.yaml --folds 1 --epochs 2

# Path overrides (no YAML edits)
BOLDFLOW_DATA_ROOT=/scratch/neurobolt python scripts/train.py --config configs/neurobolt.yaml
python scripts/train.py --config configs/neurobolt.yaml --data-root /scratch/neurobolt

# OpenNeuroSleep
python scripts/train.py --config configs/sleep.yaml
```

`train.py` reads a YAML config, builds a `SubjectLevelCVSplitter` over the
data root, and trains a fresh `BoldFlow` per fold with cosine-warmup LR. Each
fold writes `outputs/<run_name>/fold_<i>/best.pt`; after all folds it writes
`outputs/<run_name>/results.json` with per-fold and aggregated metrics.

### Data layout

Both NeuroBOLT and OpenNeuroSleep should be preprocessed into:

```
<data_root>/
  EEG/<scan_name>_eeg.set      # EEGLAB .set + .fdt
  EEG/<scan_name>_eeg.fdt
  fMRI_difumo_64/<scan_name>_difumo64_roi.pkl   # pandas DataFrame, T x ROIs
```

Scan name pattern is `sub01-scan01` for NeuroBOLT and
`sub-01_task-rest_run-1` for OpenNeuroSleep.

## Inference / Evaluation

```bash
# Evaluate a fold's test split (sampled trajectory, M=1; add --deterministic
# for the source-mean readout)
python scripts/evaluate.py \
    --config configs/neurobolt.yaml \
    --checkpoint outputs/boldflow_neurobolt/fold_1/best.pt \
    --fold 1

# Predict on a single preprocessed EEG window (.npy of shape (C, T))
python scripts/predict.py \
    --checkpoint outputs/boldflow_neurobolt/fold_1/best.pt \
    --eeg sample_eeg.npy \
    --ensemble 50      # optional: 50-member ensemble for UQ
```

## Uncertainty Quantification

Native ensemble (`M = 50` sampled trajectories) with a validation-fitted
scalar recalibration:

```bash
# cache trajectories for the validation and test splits of a fold
for split in val test; do
  python scripts/analysis/sample_trajectories.py \
      --config configs/neurobolt.yaml \
      --checkpoint outputs/boldflow_neurobolt/fold_1/best.pt \
      --fold 1 --split $split --n-samples 50 \
      --output-dir outputs/trajectories_$split
done

python scripts/analysis/uq_calibration.py \
    --val-dir outputs/trajectories_val --test-dir outputs/trajectories_test \
    --output uq.json
```

Reports the Spearman correlation between uncertainty and absolute residual,
calibration error, and coverage at the nominal 95% level, before and after
recalibration.

## Repository Layout

```
boldflow/
  boldflow/                    python package
    __init__.py                exports BoldFlow
    model.py                   BoldFlow class
    encoders.py                REVE temporal + MSS spectral encoders
    flow.py                    AdaLN-Zero velocity, distributional prior, beta-NLL, Euler ODE
    data.py                    NeuroBOLT + OpenNeuroSleep loaders
    splits.py                  subject-level K-fold CV
    difumo.py                  DiFuMo labels, non-neural and cortical-network masks
    metrics.py                 MSE, T.Corr, FC Corr (masked, per scan)
    schedulers.py              cosine schedule with linear warmup, parameter groups
    training.py                per-fold loop + K-fold runner + evaluate
    analysis.py                trajectory sampling/caching, FC and resampling helpers
    uncertainty.py             native ensemble, scalar recalibration, calibration error
    utils.py                   logging, seeding, IO, env-var path resolution
  configs/                     main-comparison configs, controls and ablations
  scripts/
    train.py                   K-fold (and multi-seed) training entry point
    evaluate.py                evaluate a checkpoint on a fold's test split
    predict.py                 single-window inference + ensemble UQ from .npy
    download_pretrained.py     download REVE-base weights from HuggingFace
    make_qualitative.py        time-course + FC-matrix plots from saved predictions
    analysis/                  appendix analyses on cached sampled trajectories
                               (see docs/reproducing.md, section 7)
  tests/                       pytest smoke tests
  checkpoints/                 placeholder, see checkpoints/README.md
  docs/                        architecture.md, reproducing.md
```

The release also exposes the **point-prior ablation** as
`boldflow.ablations.BoldFlowPointPrior` with config
`configs/ablation_point_prior.yaml`: a fixed-scale source in place of the
learned one, the fixed-sigma AdaLN-Zero configuration of the decoder ablation
(row L4 of Table 6, FC Corr 0.442).

## Tests

```bash
pytest tests/
```

Covers model instantiation, forward/backward shapes, metric correctness
against numpy references, UQ recalibration recovering known scaling factors,
and the analysis scripts on synthetic trajectories. Runs in under a minute on
CPU.

## License

MIT.
