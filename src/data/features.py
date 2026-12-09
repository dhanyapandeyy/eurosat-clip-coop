from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.data.eurosat import Split, get_targets, load_eurosat, stratified_split
from src.models.clip_wrapper import FrozenCLIP


def feature_cache_path(cfg: dict[str, Any]) -> Path:
    slug = cfg["model"]["name"].replace("/", "__")
    return Path(cfg["paths"]["cache"]) / f"eurosat_{slug}_{cfg['data']['image_size']}px.pt"


def extract_image_features(
    clip: FrozenCLIP,
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
) -> torch.Tensor:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=clip.device.type == "cuda",
    )
    feats = [clip.encode_images(images).cpu() for images, _ in tqdm(loader, desc="image features")]
    return torch.cat(feats)  # (N, D), unit-norm rows, dataset order


def load_or_extract_features(
    cfg: dict[str, Any],
    clip_factory: Callable[[], FrozenCLIP],
) -> tuple[torch.Tensor, np.ndarray]:
    """Frozen features for all 27k images, indexed by global dataset index; computed once and cached."""
    path = feature_cache_path(cfg)
    if path.exists():
        blob = torch.load(path)
        if blob["model_name"] != cfg["model"]["name"]:
            raise ValueError(f"Cache {path} was built with {blob['model_name']}")
        return blob["features"], blob["targets"].numpy()

    data_cfg = cfg["data"]
    dataset = load_eurosat(data_cfg["root"], data_cfg["image_size"], data_cfg["download"])
    feats = extract_image_features(clip_factory(), dataset, data_cfg["feature_batch_size"], data_cfg["num_workers"])
    targets = get_targets(dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_name": cfg["model"]["name"], "features": feats, "targets": torch.from_numpy(targets)},
        path,
    )
    return feats, targets


def master_split(cfg: dict[str, Any], targets: np.ndarray) -> Split:
    d = cfg["data"]
    return stratified_split(targets, d["train_frac"], d["val_frac"], d["split_seed"])
