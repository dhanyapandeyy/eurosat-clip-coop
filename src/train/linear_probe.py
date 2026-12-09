import argparse
from typing import Sequence

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from src.data.eurosat import sample_k_shot, sample_val_split
from src.data.features import load_or_extract_features, master_split
from src.eval.metrics import mean_std
from src.models.clip_wrapper import build_frozen_clip
from src.utils.io import load_config, save_json
from src.utils.seed import set_seed


def fit_logreg_with_val(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    C_grid: Sequence[float],
    max_iter: int = 1000,
) -> tuple[LogisticRegression, float, float]:
    """L2 multinomial logistic regression; C chosen by val accuracy, ties broken toward stronger regularization."""
    best: tuple[LogisticRegression, float, float] | None = None
    for C in sorted(C_grid):
        clf = LogisticRegression(C=C, max_iter=max_iter).fit(x_train, y_train)
        val_acc = 100.0 * clf.score(x_val, y_val)
        if best is None or val_acc > best[2]:
            best = (clf, C, val_acc)
    assert best is not None
    return best


def run_linear_probe(
    feats: np.ndarray,
    targets: np.ndarray,
    splits: tuple[np.ndarray, np.ndarray, np.ndarray],
    shots: Sequence[int],
    seeds: Sequence[int],
    C_grid: Sequence[float],
    val_shots: int | None,
    max_iter: int,
) -> dict:
    train, val, test = splits
    results = {}
    for k in shots:
        runs = []
        for seed in seeds:
            set_seed(seed)
            support = sample_k_shot(train, targets, k, seed)
            val_idx = sample_val_split(val, targets, k, seed, val_shots)
            clf, C, val_acc = fit_logreg_with_val(
                feats[support], targets[support], feats[val_idx], targets[val_idx], C_grid, max_iter
            )
            test_acc = 100.0 * clf.score(feats[test], targets[test])
            runs.append({"seed": seed, "C": C, "num_val": int(val_idx.size), "val_acc": val_acc, "test_acc": test_acc})
            print(f"k={k:2d} seed={seed:4d} C={C:<6g} val={val_acc:6.2f} test={test_acc:6.2f}")
        results[str(k)] = {"runs": runs, **mean_std([r["test_acc"] for r in runs])}
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Few-shot linear probe on frozen CLIP image features.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--full-val", action="store_true", help="ablation: select C on the full val split")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    val_shots = None if args.full_val else cfg["fewshot"]["val_shots"]
    output = args.output or ("results/linear_probe_fullval.json" if val_shots is None else "results/linear_probe.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feats, targets = load_or_extract_features(cfg, lambda: build_frozen_clip(cfg["model"]["name"], device))
    splits = master_split(cfg, targets)
    lp = cfg["linear_probe"]
    results = run_linear_probe(
        feats.numpy(),
        targets,
        splits,
        cfg["fewshot"]["shots"],
        cfg["fewshot"]["seeds"],
        lp["C_grid"],
        val_shots,
        lp["max_iter"],
    )
    save_json(
        {
            "model": cfg["model"]["name"],
            "val_shots": val_shots,
            "C_grid": sorted(lp["C_grid"]),
            "seeds": cfg["fewshot"]["seeds"],
            "shots": results,
        },
        output,
    )
    for k, r in results.items():
        print(f"k={k:>2}: {r['mean']:.2f} +- {r['std']:.2f}")


if __name__ == "__main__":
    main()
