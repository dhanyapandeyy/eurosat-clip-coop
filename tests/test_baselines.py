import numpy as np
import torch
import torch.nn.functional as F

from src.data.eurosat import stratified_split
from src.eval.metrics import accuracy, confusion_matrix, cosine_logits, mean_std, per_class_accuracy
from src.eval.zeroshot import run_zeroshot
from src.models.clip_wrapper import FrozenCLIP
from src.train.linear_probe import fit_logreg_with_val, run_linear_probe
from tests.helpers import ToyTokenizer, tiny_clip

CLASSNAMES = ("annual crop land", "forest", "river")
TEMPLATES = ("{}", "a photo of {}.", "a centered satellite photo of {}.", "a satellite image of {}.")


def make_clip() -> FrozenCLIP:
    return FrozenCLIP(tiny_clip(), ToyTokenizer())


def test_clip_is_frozen_and_stays_in_eval() -> None:
    clip = make_clip()
    assert all(not p.requires_grad for p in clip.parameters())
    clip.train()
    assert not clip.clip.training and all(not m.training for m in clip.clip.modules())


def test_image_features_shape_and_norm() -> None:
    clip = make_clip()
    feats = clip.encode_images(torch.randn(6, 3, 32, 32))
    assert feats.shape == (6, 16)
    assert not feats.requires_grad
    assert torch.allclose(feats.norm(dim=-1), torch.ones(6), atol=1e-6)


def test_text_features_match_hf_and_ignore_padding_mask() -> None:
    clip = make_clip()
    texts = [t.format(c) for t in TEMPLATES for c in CLASSNAMES]
    feats = clip.encode_text(texts)  # (12, 16)
    assert feats.shape == (len(texts), 16)
    assert torch.allclose(feats.norm(dim=-1), torch.ones(len(texts)), atol=1e-6)
    tokens = clip.tokenizer(texts, max_length=77)
    with torch.no_grad():
        masked = F.normalize(clip.clip.get_text_features(**tokens), dim=-1)
    assert torch.allclose(feats, masked, atol=1e-5)


def test_prompt_ensemble_is_unit_norm() -> None:
    clip = make_clip()
    ens = clip.class_embeddings(CLASSNAMES, TEMPLATES)
    assert ens.shape == (3, 16)
    assert torch.allclose(ens.norm(dim=-1), torch.ones(3), atol=1e-6)


def test_metrics() -> None:
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    preds = torch.tensor([0, 1, 1, 1, 2, 0])
    assert abs(accuracy(preds, labels) - 400 / 6) < 1e-4
    assert torch.allclose(per_class_accuracy(preds, labels, 3), torch.tensor([50.0, 100.0, 50.0]))
    cm = confusion_matrix(preds, labels, 3)
    assert cm.sum() == 6 and torch.equal(cm.diag(), torch.tensor([1, 2, 1])) and cm[2, 0] == 1
    assert mean_std([1.0, 2.0, 3.0]) == {"mean": 2.0, "std": float(np.std([1.0, 2.0, 3.0]))}
    f = F.normalize(torch.randn(5, 8), dim=-1)
    assert torch.allclose(cosine_logits(f, f, 100.0).diag(), torch.full((5,), 100.0), atol=1e-4)


def test_zeroshot_pipeline_shapes() -> None:
    clip = make_clip()
    feats = clip.encode_images(torch.randn(9, 3, 32, 32))
    labels = torch.tensor([0, 1, 2] * 3)
    results = run_zeroshot(clip, feats, labels, CLASSNAMES, TEMPLATES)
    assert set(results) == set(TEMPLATES) | {"ensemble"}
    for r in results.values():
        assert 0.0 <= r["top1"] <= 100.0 and list(r["per_class"]) == list(CLASSNAMES)


def synthetic_features(num_classes: int = 10, per_class: int = 200, dim: int = 32, seed: int = 0):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((num_classes, dim))
    targets = np.repeat(np.arange(num_classes), per_class)  # (N,)
    feats = centers[targets] + 0.3 * rng.standard_normal((targets.size, dim))  # (N, dim)
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    return feats.astype(np.float32), targets


def test_logreg_tie_breaks_to_smallest_C() -> None:
    feats, targets = synthetic_features()
    support = np.arange(0, targets.size, 50)  # 4 per class
    val = np.arange(25, targets.size, 50)
    _, C, val_acc = fit_logreg_with_val(feats[support], targets[support], feats[val], targets[val], [100.0, 0.01, 1.0])
    assert val_acc == 100.0 and C == 0.01


def test_linear_probe_protocol() -> None:
    feats, targets = synthetic_features()
    splits = stratified_split(targets, 0.6, 0.1, seed=42)
    results = run_linear_probe(feats, targets, splits, (1, 8), (42, 123), [0.1, 1.0, 10.0], val_shots=4, max_iter=1000)
    assert results["1"]["runs"][0]["num_val"] == 10 and results["8"]["runs"][0]["num_val"] == 40
    assert results["8"]["mean"] > 90.0
    full = run_linear_probe(feats, targets, splits, (1,), (42,), [1.0], val_shots=None, max_iter=1000)
    assert full["1"]["runs"][0]["num_val"] == splits[1].size
