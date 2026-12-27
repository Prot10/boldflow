<p align="center">
  <a href="https://prot10.github.io/boldflow/"><img src="assets/banner.webp" width="100%" alt="BOLDFlow, accepted at ICLR 2027: EEG traces run into a brain drawn in dots"></a>
</p>

<h2 align="center">Network-Level Recovery of fMRI Connectivity from EEG<br>via Conditional Flow Matching</h2>

<p align="center">
  <a href="https://andreaprotani.com">Andrea Protani</a><sup>1,2</sup> ·
  <a href="https://www.linkedin.com/in/riccardo-taiello/">Riccardo Taiello</a><sup>1</sup> ·
  <a href="https://www.linkedin.com/in/paolocacace1999/">Paolo Cacace</a><sup>1,3</sup> ·
  <a href="https://molinamarcvdb.github.io/">Marc Molina Van Den Bosch</a><sup>1,2</sup><br>
  <a href="https://www.linkedin.com/in/miguelangelgonzalez">Miguel A. Gonzalez Ballester</a><sup>2,4</sup> ·
  <a href="https://www.linkedin.com/in/luigiserio/">Luigi Serio</a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>CERN, Geneva · <sup>2</sup>Universitat Pompeu Fabra, Barcelona · <sup>3</sup>Sapienza University of Rome · <sup>4</sup>ICREA, Barcelona
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=JdSRS0BDoS"><img src="https://img.shields.io/badge/ICLR-2027-3ee8a0?style=for-the-badge&labelColor=0b0d10" alt="ICLR 2027"></a>
  <a href="https://prot10.github.io/boldflow/"><img src="https://img.shields.io/badge/Project-Page-e8956a?style=for-the-badge&labelColor=0b0d10" alt="Project page"></a>
  <a href="https://openreview.net/forum?id=JdSRS0BDoS"><img src="https://img.shields.io/badge/Paper-OpenReview-e8956a?style=for-the-badge&labelColor=0b0d10" alt="Paper on OpenReview"></a>
  <a href="https://prot10.github.io/boldflow/film/"><img src="https://img.shields.io/badge/Film-2_min-e8956a?style=for-the-badge&labelColor=0b0d10" alt="Two-minute film"></a>
</p>

Official PyTorch implementation of BOLDFlow. One EEG window is compatible with many fMRI signals, and their average loses part of the way brain regions vary together. BOLDFlow learns the conditional distribution of regional BOLD activity given EEG and draws whole trajectories from it, so functional connectivity is computed from a sample instead of an average.

## How it works

<table>
  <tr>
    <td width="50%" valign="top"><p><img src="assets/encoders.webp" width="100%" alt="A 32-second EEG window feeds two encoders, one over time and electrodes and one over frequencies at four scales"></p><p><b>1. Read the EEG.</b> A pretrained REVE encoder and a multi-scale spectral encoder read the same 32 seconds. The two are fused into one EEG embedding.</p></td>
    <td width="50%" valign="top"><p><img src="assets/source.webp" width="100%" alt="A cloud of starting points changes position and size with the EEG window"></p><p><b>2. Start from an informed guess.</b> The embedding sets the mean and the scale of a Gaussian source, different for each EEG window.</p></td>
  </tr>
  <tr>
    <td width="50%" valign="top"><p><img src="assets/flow.webp" width="100%" alt="A velocity field moves the starting points until the two regions are correlated"></p><p><b>3. Let the regions shape each other.</b> A velocity field trained with conditional flow matching carries each draw to BOLD values in 50 Euler steps.</p></td>
    <td width="50%" valign="top"><p><img src="assets/trajectory.webp" width="100%" alt="Overlapping blocks of four volumes are averaged into a trajectory, which gives the connectivity matrix"></p><p><b>4. Rebuild the scan.</b> Each draw is a block of four fMRI volumes. Overlapping blocks are averaged into one trajectory, which gives the connectivity matrix.</p></td>
  </tr>
</table>

<p align="center"><sub>Illustrations with simulated signals, from the <a href="https://prot10.github.io/boldflow/film/">film</a>.</sub></p>

## Installation

```bash
git clone https://github.com/Prot10/boldflow.git
cd boldflow
uv sync
uv run hf download brain-bzh/reve-base model.safetensors --local-dir checkpoints
```

## Data

The code reads [NeuroBOLT](https://huggingface.co/datasets/NeurdyLab/NeuroBOLT) and [OpenNeuroSleep](https://openneuro.org/datasets/ds003768) in this layout:

```
<data_root>/
  EEG_set/<scan>_eeg.set, <scan>_eeg.fdt
  fMRI_difumo64/<scan>_difumo64_roi.pkl
```

NeuroBOLT is released in this form. OpenNeuroSleep must first go through the EEG artifact correction, the fMRI preprocessing and the DiFuMo projection described in Appendix A of the paper. The code then applies the EEG high-pass filter, resampling to 200 Hz, z-scoring and clipping, and the BOLD low-pass filter and scaling. All windows are kept in memory.

`<scan>` is `sub01-scan01` for NeuroBOLT and `sub-01_task-rest_run-1` for OpenNeuroSleep. Each `.pkl` file is a pandas DataFrame with one row per volume and one column per DiFuMo component; columns with `global signal` in the name are ignored. The EEG holds one event per fMRI volume: `R149` for NeuroBOLT, `R128` for OpenNeuroSleep.

## Training and evaluation

```bash
uv run python train.py --config configs/neurobolt.yaml --data-root <data_root> --output-dir outputs/neurobolt
```

This trains and tests the five subject-disjoint folds. `--folds` selects some of them, and `--seeds` repeats the training with several seeds on the same folds: the paper uses three. `results.json` gives the mean and standard deviation over all the runs in the output folder. Use `configs/sleep.yaml` for OpenNeuroSleep.

```bash
uv run python evaluate.py --config configs/neurobolt.yaml --data-root <data_root> \
    --checkpoint outputs/neurobolt/seed_12345/fold_1/best.pt --fold 1
```

## Using the model

```python
import torch
from boldflow import BoldFlow
from boldflow.data import DATASETS

model = BoldFlow(DATASETS["neurobolt"]["channels"]).eval()
eeg = torch.randn(1, 26, 6400)       # 32 s at 200 Hz, z-scored per channel over the scan, clipped to ±15
fmri = model(eeg)                    # one draw: (1, 4 * 64), four volumes of 64 components
draws = model.sample(eeg, 50)        # 50 draws: (50, 1, 4 * 64)
```

## Citation

```bibtex
@inproceedings{protani2027boldflow,
  title     = {BOLDFlow: Network-Level Recovery of fMRI Connectivity from EEG via Conditional Flow Matching},
  author    = {Protani, Andrea and Taiello, Riccardo and Cacace, Paolo and Molina Van Den Bosch, Marc and Gonzalez Ballester, Miguel A. and Serio, Luigi},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## License

The code is released under the [MIT License](LICENSE). The REVE weights and the datasets have their own terms.
