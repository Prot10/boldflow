"""Train and test BOLDFlow with subject-disjoint cross-validation."""
import argparse
import json
import logging
import statistics
from pathlib import Path

import torch
import yaml

from boldflow import BoldFlow
from boldflow.data import DATASETS, make_loader
from boldflow.metrics import NO_NETWORK
from boldflow.splits import subject_folds
from boldflow.training import evaluate, train


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--folds", type=int, nargs="+", help="folds to run, from 1 (default: all)")
    p.add_argument("--seeds", type=int, nargs="+",
                   help="training seeds (default: the seed of the config)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = yaml.safe_load(Path(args.config).read_text())
    selected = args.folds or range(1, cfg["k_folds"] + 1)
    if not set(selected) <= set(range(1, cfg["k_folds"] + 1)):
        p.error(f"--folds must be between 1 and {cfg['k_folds']}")
    if cfg["model"]["n_rois"] not in NO_NETWORK:
        p.error(f"n_rois must be one of {list(NO_NETWORK)}: the FC metric needs its mask")
    options = {k: v for k, v in cfg["training"].items() if k != "batch_size"}

    # The folds depend only on the seed of the config, not on the training seeds.
    dataset = cfg["data"]["dataset"]
    folds = subject_folds(args.data_root, dataset, cfg["model"]["n_rois"],
                          cfg["k_folds"], cfg["seed"])
    for seed in args.seeds or [cfg["seed"]]:
        for k in selected:
            torch.manual_seed(seed)
            fold = folds[k - 1]
            logging.info("seed %d, fold %d: %d train, %d validation, %d test scans", seed, k,
                         *(len(fold[split]) for split in ("train", "val", "test")))
            out = Path(args.output_dir) / f"seed_{seed}" / f"fold_{k}"
            out.mkdir(parents=True, exist_ok=True)

            model = BoldFlow(DATASETS[dataset]["channels"], **cfg["model"])
            model.load_reve(cfg["reve_weights"])
            train(model,
                  make_loader(args.data_root, fold["train"], cfg, train=True),
                  make_loader(args.data_root, fold["val"], cfg),
                  out / "best.pt", args.device, **options)
            metrics = evaluate(model, make_loader(args.data_root, fold["test"], cfg), args.device)
            logging.info("test: %s", metrics)
            (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Mean and standard deviation over all the runs in the output folder.
    runs = [json.loads(path.read_text())
            for path in Path(args.output_dir).glob("seed_*/fold_*/metrics.json")]
    summary = {"runs": len(runs)}
    for name in runs[0]:
        values = [run[name] for run in runs]
        summary[name] = {"mean": statistics.mean(values),
                         "std": statistics.stdev(values) if len(values) > 1 else None}
    (Path(args.output_dir) / "results.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
