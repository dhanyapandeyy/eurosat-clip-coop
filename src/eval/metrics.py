from typing import Sequence

import numpy as np
import torch


def cosine_logits(image_feats: torch.Tensor, text_feats: torch.Tensor, logit_scale: torch.Tensor | float) -> torch.Tensor:
    return logit_scale * image_feats @ text_feats.t()  # (N, D) @ (D, C) -> (N, C)


def accuracy(preds: torch.Tensor, labels: torch.Tensor) -> float:
    return 100.0 * (preds == labels).float().mean().item()


def per_class_accuracy(preds: torch.Tensor, labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    correct = torch.bincount(labels[preds == labels], minlength=num_classes).float()  # (C,)
    total = torch.bincount(labels, minlength=num_classes).float()  # (C,)
    return 100.0 * correct / total.clamp_min(1.0)


def confusion_matrix(preds: torch.Tensor, labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Row = true class, column = predicted class."""
    flat = labels * num_classes + preds  # (N,)
    return torch.bincount(flat, minlength=num_classes**2).reshape(num_classes, num_classes)


def harmonic_mean(base: float, novel: float) -> float:
    return 2.0 * base * novel / (base + novel) if base + novel > 0 else 0.0


def mean_std(values: Sequence[float]) -> dict[str, float]:
    # Population std (ddof=0), matching CoOp's parse_test_res.py.
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std())}
