from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from torchvision import transforms
from torchvision.datasets import EuroSAT
from torchvision.transforms import InterpolationMode

# Keys are the raw ImageFolder directory names; sorted order defines the label index.
FOLDER_TO_CLASSNAME: dict[str, str] = {
    "AnnualCrop": "annual crop land",
    "Forest": "forest",
    "HerbaceousVegetation": "herbaceous vegetation land",
    "Highway": "highway or road",
    "Industrial": "industrial buildings",
    "Pasture": "pasture land",
    "PermanentCrop": "permanent crop land",
    "Residential": "residential buildings",
    "River": "river",
    "SeaLake": "sea or lake",
}
CLASS_FOLDERS: tuple[str, ...] = tuple(sorted(FOLDER_TO_CLASSNAME))
CLASSNAMES: tuple[str, ...] = tuple(FOLDER_TO_CLASSNAME[f] for f in CLASS_FOLDERS)
NUM_CLASSES: int = len(CLASSNAMES)

CLIP_MEAN: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)

Split = tuple[np.ndarray, np.ndarray, np.ndarray]


def build_clip_transform(image_size: int = 224) -> Callable:
    return transforms.Compose([
        transforms.Resize(image_size, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])


def load_eurosat(
    root: str | Path,
    image_size: int = 224,
    download: bool = False,
) -> EuroSAT:
    dataset = EuroSAT(root=str(root), transform=build_clip_transform(image_size), download=download)
    if tuple(dataset.classes) != CLASS_FOLDERS:
        raise ValueError(f"Unexpected class folders: {dataset.classes}")
    return dataset


def get_targets(dataset: EuroSAT) -> np.ndarray:
    return np.asarray(dataset.targets, dtype=np.int64)


def stratified_split(
    targets: np.ndarray,
    train_frac: float = 0.6,
    val_frac: float = 0.1,
    seed: int = 42,
) -> Split:
    """Per-class shuffle-and-cut into train/val/test; returns sorted global indices."""
    if not (0.0 < train_frac and 0.0 <= val_frac and train_frac + val_frac < 1.0):
        raise ValueError("Require 0 < train_frac, 0 <= val_frac, train_frac + val_frac < 1.")
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    parts: tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]] = ([], [], [])
    for c in np.unique(targets):  # sorted, so RNG consumption order is fixed
        idx = rng.permutation(np.flatnonzero(targets == c))
        n_train = int(round(train_frac * idx.size))
        n_val = int(round(val_frac * idx.size))
        parts[0].append(idx[:n_train])
        parts[1].append(idx[n_train:n_train + n_val])
        parts[2].append(idx[n_train + n_val:])
    train, val, test = (np.sort(np.concatenate(p)) for p in parts)
    return train, val, test


def sample_k_shot(
    pool: np.ndarray,
    targets: np.ndarray,
    k: int,
    seed: int,
) -> np.ndarray:
    """Exactly k indices per class from `pool`, without replacement.

    Each class pool is permuted once and truncated to k, so for a fixed seed the
    k-shot sets are nested: S_1 subset S_4 subset S_8 subset S_16.
    """
    if k < 1:
        raise ValueError(f"k must be positive, got {k}")
    pool = np.sort(np.asarray(pool))
    pool_targets = np.asarray(targets)[pool]
    rng = np.random.default_rng(seed)
    chosen = []
    for c in np.unique(pool_targets):
        candidates = pool[pool_targets == c]
        if candidates.size < k:
            raise ValueError(f"Class {c} has {candidates.size} < k={k} samples")
        chosen.append(rng.permutation(candidates)[:k])
    return np.sort(np.concatenate(chosen))


def sample_val_split(
    val: np.ndarray,
    targets: np.ndarray,
    k: int,
    seed: int,
    val_shots: int | None,
) -> np.ndarray:
    """Few-shot validation set of min(k, val_shots) per class; val_shots=None returns the full val pool."""
    if val_shots is None:
        return np.sort(np.asarray(val))
    return sample_k_shot(val, targets, min(k, val_shots), seed)


def base_novel_classes(num_classes: int = NUM_CLASSES, num_base: int = 5) -> tuple[np.ndarray, np.ndarray]:
    classes = np.arange(num_classes)
    return classes[:num_base], classes[num_base:]


def filter_by_classes(indices: np.ndarray, targets: np.ndarray, classes: Sequence[int]) -> np.ndarray:
    indices = np.asarray(indices)
    return indices[np.isin(np.asarray(targets)[indices], classes)]


def remap_labels(labels: np.ndarray, classes: Sequence[int]) -> np.ndarray:
    """Map global labels in `classes` to contiguous local labels 0..len(classes)-1."""
    lut = {int(c): i for i, c in enumerate(classes)}
    return np.array([lut[int(y)] for y in np.asarray(labels)], dtype=np.int64)  # KeyError if y not in classes
