import argparse
from pathlib import Path

import torch

from src.data.eurosat import (
    CLASSNAMES,
    NUM_CLASSES,
    base_novel_classes,
    filter_by_classes,
    sample_k_shot,
    sample_val_split,
)
from src.data.features import load_or_extract_features, master_split
from src.eval.metrics import accuracy, harmonic_mean, mean_std
from src.eval.zeroshot import evaluate_text_classifier
from src.models.clip_wrapper import build_frozen_clip
from src.train.train_coop import gather, predict, save_ctx, train_and_evaluate
from src.utils.io import load_config, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Base-to-novel generalization: CoOp trained on base classes only.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="results/base_to_novel.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    hp, b2n = cfg["coop"], cfg["base_to_novel"]
    k, seeds, val_shots = b2n["shots"], cfg["fewshot"]["seeds"], cfg["fewshot"]["val_shots"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clip = build_frozen_clip(cfg["model"]["name"], device)
    feats, targets = load_or_extract_features(cfg, lambda: clip)
    train, val, test = master_split(cfg, targets)
    base, novel = base_novel_classes(NUM_CLASSES, b2n["num_base"])
    names = {"base": [CLASSNAMES[i] for i in base], "novel": [CLASSNAMES[i] for i in novel]}
    tests = {
        "base": gather(feats, targets, filter_by_classes(test, targets, base), base, device),
        "novel": gather(feats, targets, filter_by_classes(test, targets, novel), novel, device),
    }  # labels remapped to 0..4 within each split

    zeroshot = {}
    for split in ("base", "novel"):
        text = clip.encode_text([b2n["template"].format(c) for c in names[split]])  # (5, D)
        zeroshot[split] = evaluate_text_classifier(*tests[split], text, clip.logit_scale, names[split])
    zeroshot["H"] = harmonic_mean(zeroshot["base"]["top1"], zeroshot["novel"]["top1"])

    runs = []
    for seed in seeds:
        support = sample_k_shot(filter_by_classes(train, targets, base), targets, k, seed)
        val_idx = sample_val_split(filter_by_classes(val, targets, base), targets, k, seed, val_shots)
        coop, run = train_and_evaluate(
            clip,
            names["base"],
            gather(feats, targets, support, base, device),
            gather(feats, targets, val_idx, base, device),
            tests["base"],
            hp["epochs"][k],
            hp,
            seed,
        )
        save_ctx(coop, Path(cfg["paths"]["checkpoints"]) / "coop_b2n" / f"k{k}_seed{seed}.pt",
                 classnames=names["base"], k=k, seed=seed)
        coop.set_classnames(names["novel"])  # same learned ctx, novel [CLASS] suffixes
        novel_acc = accuracy(predict(coop, tests["novel"][0]), tests["novel"][1])
        runs.append({
            "seed": seed,
            "best_epoch": run["best_epoch"],
            "val_acc": run["val_acc"],
            "base": run["test_acc"],
            "novel": novel_acc,
            "H": harmonic_mean(run["test_acc"], novel_acc),
        })
        print(f"seed={seed:4d} base={run['test_acc']:6.2f} novel={novel_acc:6.2f} H={runs[-1]['H']:6.2f}")

    base_stats = mean_std([r["base"] for r in runs])
    novel_stats = mean_std([r["novel"] for r in runs])
    save_json(
        {
            "model": cfg["model"]["name"],
            "shots": k,
            "val_shots": val_shots,
            "base_classes": names["base"],
            "novel_classes": names["novel"],
            "zeroshot": {"template": b2n["template"], **zeroshot},
            "coop": {
                "runs": runs,
                "base": base_stats,
                "novel": novel_stats,
                # H of seed-averaged accuracies, the convention of Zhou et al. (CoCoOp, CVPR 2022).
                "H": harmonic_mean(base_stats["mean"], novel_stats["mean"]),
            },
        },
        args.output,
    )
    print(f"zero-shot  base={zeroshot['base']['top1']:.2f} novel={zeroshot['novel']['top1']:.2f} H={zeroshot['H']:.2f}")
    print(f"coop       base={base_stats['mean']:.2f} novel={novel_stats['mean']:.2f} "
          f"H={harmonic_mean(base_stats['mean'], novel_stats['mean']):.2f}")


if __name__ == "__main__":
    main()
