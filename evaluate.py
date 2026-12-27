"""Evaluate a checkpoint on the test scans of its fold."""
import argparse
from pathlib import Path

import torch
import yaml

from boldflow import BoldFlow
from boldflow.data import DATASETS, make_loader
from boldflow.splits import subject_folds
from boldflow.training import evaluate


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--fold", type=int, required=True, help="fold of the checkpoint, from 1")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if not 1 <= args.fold <= cfg["k_folds"]:
        p.error(f"--fold must be between 1 and {cfg['k_folds']}")
    torch.manual_seed(cfg["seed"])
    dataset = cfg["data"]["dataset"]
    fold = subject_folds(args.data_root, dataset, cfg["model"]["n_rois"],
                         cfg["k_folds"], cfg["seed"])[args.fold - 1]

    model = BoldFlow(DATASETS[dataset]["channels"], **cfg["model"])
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.to(args.device)
    for name, value in evaluate(model, make_loader(args.data_root, fold["test"], cfg),
                                args.device).items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
