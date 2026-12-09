import numpy as np
from PIL import Image

from src.data.eurosat import (
    CLASS_FOLDERS,
    CLASSNAMES,
    NUM_CLASSES,
    base_novel_classes,
    build_clip_transform,
    filter_by_classes,
    remap_labels,
    sample_k_shot,
    sample_val_split,
    stratified_split,
)

# True EuroSAT per-class counts (sorted folder order); total 27,000.
EUROSAT_COUNTS = np.array([3000, 3000, 3000, 2500, 2500, 2000, 2500, 3000, 2500, 3000])
SHOTS = (1, 4, 8, 16)
SEEDS = (42, 123, 2026)


def synthetic_targets(seed: int = 0) -> np.ndarray:
    targets = np.repeat(np.arange(NUM_CLASSES), EUROSAT_COUNTS)
    return np.random.default_rng(seed).permutation(targets)  # (27000,)


def test_classname_mapping() -> None:
    assert CLASS_FOLDERS[0] == "AnnualCrop" and CLASS_FOLDERS[-1] == "SeaLake"
    assert CLASSNAMES[3] == "highway or road" and CLASSNAMES[9] == "sea or lake"
    assert len(set(CLASSNAMES)) == NUM_CLASSES == 10


def test_transform_shape_and_normalization() -> None:
    image = Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8))
    x = build_clip_transform(224)(image)
    assert tuple(x.shape) == (3, 224, 224)
    expected_r = (128 / 255 - 0.48145466) / 0.26862954
    assert abs(x[0].mean().item() - expected_r) < 1e-4


def test_split_sizes_disjoint_sorted() -> None:
    targets = synthetic_targets()
    train, val, test = stratified_split(targets, 0.6, 0.1, seed=42)
    assert (train.size, val.size, test.size) == (16200, 2700, 8100)
    for split in (train, val, test):
        assert np.all(np.diff(split) > 0)  # strictly sorted, no duplicates
    assert not np.intersect1d(train, val).size
    assert not np.intersect1d(train, test).size
    assert not np.intersect1d(val, test).size
    assert np.array_equal(np.sort(np.concatenate([train, val, test])), np.arange(targets.size))


def test_split_is_exactly_stratified() -> None:
    targets = synthetic_targets()
    train, val, test = stratified_split(targets, 0.6, 0.1, seed=42)
    for split, frac in ((train, 0.6), (val, 0.1), (test, 0.3)):
        counts = np.bincount(targets[split], minlength=NUM_CLASSES)
        assert np.array_equal(counts, np.round(frac * EUROSAT_COUNTS).astype(int))


def test_split_determinism() -> None:
    targets = synthetic_targets()
    a = stratified_split(targets, seed=42)
    b = stratified_split(targets, seed=42)
    c = stratified_split(targets, seed=7)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[0], c[0])


def test_k_shot_sampler() -> None:
    targets = synthetic_targets()
    train, _, _ = stratified_split(targets, seed=42)
    for seed in SEEDS:
        previous = np.array([], dtype=np.int64)
        for k in SHOTS:
            support = sample_k_shot(train, targets, k, seed)
            assert support.size == k * NUM_CLASSES
            assert np.unique(support).size == support.size
            assert np.all(np.isin(support, train))
            assert np.array_equal(np.bincount(targets[support], minlength=NUM_CLASSES), np.full(NUM_CLASSES, k))
            assert np.array_equal(support, sample_k_shot(train, targets, k, seed))
            assert np.array_equal(support, sample_k_shot(np.random.default_rng(0).permutation(train), targets, k, seed))
            assert np.all(np.isin(previous, support))  # nested across k
            previous = support
    assert not np.array_equal(sample_k_shot(train, targets, 16, 42), sample_k_shot(train, targets, 16, 123))


def test_few_shot_validation() -> None:
    targets = synthetic_targets()
    train, val, _ = stratified_split(targets, seed=42)
    for k in SHOTS:
        val_idx = sample_val_split(val, targets, k, seed=42, val_shots=4)
        assert np.array_equal(np.bincount(targets[val_idx], minlength=NUM_CLASSES), np.full(NUM_CLASSES, min(k, 4)))
        assert np.all(np.isin(val_idx, val)) and not np.intersect1d(val_idx, train).size
    assert np.array_equal(sample_val_split(val, targets, 16, seed=42, val_shots=None), val)


def test_k_shot_raises_when_class_too_small() -> None:
    targets = np.array([0, 0, 1, 1, 1])
    try:
        sample_k_shot(np.arange(5), targets, k=3, seed=0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_base_novel_partition() -> None:
    targets = synthetic_targets()
    train, val, test = stratified_split(targets, seed=42)
    base, novel = base_novel_classes(NUM_CLASSES, 5)
    assert np.array_equal(base, np.arange(5)) and np.array_equal(novel, np.arange(5, 10))
    for split in (train, val, test):
        b = filter_by_classes(split, targets, base)
        n = filter_by_classes(split, targets, novel)
        assert set(np.unique(targets[b])) == set(base.tolist())
        assert set(np.unique(targets[n])) == set(novel.tolist())
        assert np.array_equal(np.sort(np.concatenate([b, n])), split)
    local = remap_labels(targets[filter_by_classes(test, targets, novel)], novel)
    assert local.min() == 0 and local.max() == 4


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed")
