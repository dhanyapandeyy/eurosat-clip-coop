import argparse
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import SGD
from torch.optim.lr_scheduler import LambdaLR

from src.data.eurosat import CLASSNAMES, NUM_CLASSES, remap_labels, sample_k_shot, sample_val_split
from src.data.features import load_or_extract_features, master_split
from src.eval.metrics import accuracy, mean_std
from src.models.clip_wrapper import FrozenCLIP, build_frozen_clip
from src.models.coop import CoOp
from src.utils.io import load_config, save_json
from src.utils.seed import set_seed

FeatLabels = tuple[torch.Tensor, torch.Tensor]  # ((N, D) unit-norm features, (N,) local labels)


def warmup_cosine_lambda(
    base_lr: float,
    warmup_epochs: int,
    warmup_lr: float,
    max_epochs: int,
) -> Callable[[int], float]:
    """Per-epoch LR multiplier equal to Dassl's ConstantWarmupScheduler wrapping CosineAnnealingLR(T_max=max_epochs).

    Epochs [0, warmup) run at warmup_lr; cosine then starts from base_lr at epoch `warmup_epochs`.
    """
    def multiplier(epoch: int) -> float:
        if epoch < warmup_epochs:
            return warmup_lr / base_lr
        return 0.5 * (1.0 + math.cos(math.pi * (epoch - warmup_epochs) / max_epochs))

    return multiplier


def minibatch_indices(n: int, batch_size: int, generator: torch.Generator) -> tuple[torch.Tensor, ...]:
    # Dassl drops the incomplete last batch only when at least one full batch exists.
    perm = torch.randperm(n, generator=generator)
    stop = n - n % batch_size if n >= batch_size else n
    return perm[:stop].split(batch_size)


def gather(
    feats: torch.Tensor,
    targets: np.ndarray,
    indices: np.ndarray,
    classes: Sequence[int],
    device: torch.device,
) -> FeatLabels:
    labels = remap_labels(targets[indices], classes)
    return feats[indices].to(device), torch.from_numpy(labels).to(device)


@torch.no_grad()
def predict(coop: CoOp, image_feats: torch.Tensor) -> torch.Tensor:
    coop.eval()
    return coop(image_feats).argmax(dim=-1)  # (N,)


def fit_coop(
    coop: CoOp,
    train: FeatLabels,
    val: FeatLabels,
    epochs: int,
    hp: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    x_train, y_train = train
    optimizer = SGD(
        coop.prompt_learner.parameters(),
        lr=hp["lr"],
        momentum=hp["momentum"],
        weight_decay=hp["weight_decay"],
    )
    scheduler = LambdaLR(optimizer, warmup_cosine_lambda(hp["lr"], hp["warmup_epochs"], hp["warmup_lr"], epochs))
    generator = torch.Generator().manual_seed(seed)

    best: dict[str, Any] = {"val_acc": -1.0}
    for epoch in range(epochs):
        coop.train()
        losses = []
        for idx in minibatch_indices(x_train.shape[0], hp["batch_size"], generator):
            idx = idx.to(x_train.device)
            loss = F.cross_entropy(coop(x_train[idx]), y_train[idx])  # logits (B, K)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()

        val_acc = accuracy(predict(coop, val[0]), val[1])
        if val_acc >= best["val_acc"]:  # ties go to the later, more annealed epoch
            best = {
                "val_acc": val_acc,
                "epoch": epoch,
                "state": {k: v.detach().clone() for k, v in coop.prompt_learner.state_dict().items()},
            }
    last_state = {k: v.detach().clone() for k, v in coop.prompt_learner.state_dict().items()}
    return {"best": best, "last_state": last_state, "final_train_loss": float(np.mean(losses))}


def train_and_evaluate(
    clip: FrozenCLIP,
    classnames: Sequence[str],
    train: FeatLabels,
    val: FeatLabels,
    test: FeatLabels,
    epochs: int,
    hp: dict[str, Any],
    seed: int,
) -> tuple[CoOp, dict[str, Any]]:
    """Returns CoOp loaded with the best-val ctx, plus metrics for both best-val and last-epoch ctx."""
    set_seed(seed)
    coop = CoOp(clip.clip, clip.tokenizer, classnames, hp["n_ctx"], hp["ctx_init_std"])
    fit = fit_coop(coop, train, val, epochs, hp, seed)

    coop.prompt_learner.load_state_dict(fit["last_state"])
    test_acc_last = accuracy(predict(coop, test[0]), test[1])
    coop.prompt_learner.load_state_dict(fit["best"]["state"])
    test_acc = accuracy(predict(coop, test[0]), test[1])
    return coop, {
        "seed": seed,
        "epochs": epochs,
        "best_epoch": fit["best"]["epoch"],
        "val_acc": fit["best"]["val_acc"],
        "test_acc": test_acc,
        "test_acc_last": test_acc_last,
        "final_train_loss": fit["final_train_loss"],
        "num_train": int(train[0].shape[0]),
        "num_val": int(val[0].shape[0]),
    }


def save_ctx(coop: CoOp, path: Path, **meta: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ctx": coop.prompt_learner.ctx.detach().cpu(), **meta}, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="CoOp few-shot training on cached CLIP image features.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--shots", type=int, nargs="+", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--full-val", action="store_true", help="ablation: select checkpoint on the full val split")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    hp = cfg["coop"]
    shots = args.shots or cfg["fewshot"]["shots"]
    seeds = args.seeds or cfg["fewshot"]["seeds"]
    val_shots = None if args.full_val else cfg["fewshot"]["val_shots"]
    output = args.output or ("results/coop_fullval.json" if val_shots is None else "results/coop.json")
    ckpt_dir = Path(cfg["paths"]["checkpoints"]) / ("coop_fullval" if val_shots is None else "coop")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clip = build_frozen_clip(cfg["model"]["name"], device)
    feats, targets = load_or_extract_features(cfg, lambda: clip)
    train, val, test = master_split(cfg, targets)
    classes = list(range(NUM_CLASSES))
    test_xy = gather(feats, targets, test, classes, device)

    results = {}
    for k in shots:
        epochs = hp["epochs"][k]
        runs = []
        for seed in seeds:
            support = sample_k_shot(train, targets, k, seed)
            val_idx = sample_val_split(val, targets, k, seed, val_shots)
            coop, run = train_and_evaluate(
                clip,
                CLASSNAMES,
                gather(feats, targets, support, classes, device),
                gather(feats, targets, val_idx, classes, device),
                test_xy,
                epochs,
                hp,
                seed,
            )
            save_ctx(coop, ckpt_dir / f"k{k}_seed{seed}.pt", classnames=list(CLASSNAMES), k=k, seed=seed)
            runs.append(run)
            print(
                f"k={k:2d} seed={seed:4d} epochs={epochs} best_epoch={run['best_epoch']:3d} "
                f"val={run['val_acc']:6.2f} test={run['test_acc']:6.2f} test_last={run['test_acc_last']:6.2f}"
            )
        results[str(k)] = {
            "runs": runs,
            **mean_std([r["test_acc"] for r in runs]),
            "last_epoch": mean_std([r["test_acc_last"] for r in runs]),
        }

    save_json(
        {
            "model": cfg["model"]["name"],
            "n_ctx": hp["n_ctx"],
            "val_shots": val_shots,
            "seeds": seeds,
            "hyperparameters": {k: v for k, v in hp.items() if k != "epochs"},
            "shots": results,
        },
        output,
    )
    for k, r in results.items():
        print(f"k={k:>2}: {r['mean']:.2f} +- {r['std']:.2f}  (last epoch {r['last_epoch']['mean']:.2f})")


if __name__ == "__main__":
    main()
