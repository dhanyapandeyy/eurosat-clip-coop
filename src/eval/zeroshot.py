import argparse
from typing import Sequence

import torch

from src.data.eurosat import CLASSNAMES, NUM_CLASSES
from src.data.features import load_or_extract_features, master_split
from src.eval.metrics import accuracy, cosine_logits, per_class_accuracy
from src.models.clip_wrapper import FrozenCLIP, build_frozen_clip
from src.utils.io import load_config, save_json


def evaluate_text_classifier(
    image_feats: torch.Tensor,
    labels: torch.Tensor,
    text_feats: torch.Tensor,
    logit_scale: torch.Tensor | float,
    classnames: Sequence[str],
) -> dict:
    preds = cosine_logits(image_feats, text_feats, logit_scale).argmax(dim=-1)  # (N,)
    per_class = per_class_accuracy(preds, labels, len(classnames))
    return {
        "top1": accuracy(preds, labels),
        "per_class": {name: acc for name, acc in zip(classnames, per_class.tolist())},
    }


def run_zeroshot(
    clip: FrozenCLIP,
    image_feats: torch.Tensor,
    labels: torch.Tensor,
    classnames: Sequence[str],
    templates: Sequence[str],
) -> dict:
    image_feats, labels = image_feats.to(clip.device), labels.to(clip.device)
    results = {}
    for template in templates:
        text_feats = clip.encode_text([template.format(c) for c in classnames])  # (C, D)
        results[template] = evaluate_text_classifier(image_feats, labels, text_feats, clip.logit_scale, classnames)
    ensemble = clip.class_embeddings(classnames, templates)  # (C, D)
    results["ensemble"] = evaluate_text_classifier(image_feats, labels, ensemble, clip.logit_scale, classnames)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot CLIP on the EuroSAT test split.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="results/zeroshot.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip = build_frozen_clip(cfg["model"]["name"], device)
    feats, targets = load_or_extract_features(cfg, lambda: clip)
    _, _, test = master_split(cfg, targets)

    results = run_zeroshot(
        clip,
        feats[test],
        torch.from_numpy(targets[test]),
        CLASSNAMES,
        cfg["zeroshot"]["templates"],
    )
    save_json(
        {
            "model": cfg["model"]["name"],
            "split_seed": cfg["data"]["split_seed"],
            "num_test": int(len(test)),
            "num_classes": NUM_CLASSES,
            "logit_scale": clip.logit_scale.item(),
            "templates": results,
        },
        args.output,
    )
    for template, r in results.items():
        print(f"{r['top1']:6.2f}  {template!r}")


if __name__ == "__main__":
    main()
