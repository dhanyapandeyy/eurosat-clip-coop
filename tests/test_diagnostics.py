import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.data.eurosat import CLASSNAMES
from src.eval.error_analysis import (
    highest_confidence_failures,
    load_coop_probs,
    most_confused_pairs,
    normalize_confusion_matrix,
    pairwise_error_breakdown,
    run_error_analysis,
)
from src.eval.metrics import confusion_matrix
from src.eval.plot_results import (
    plot_base_to_novel,
    plot_confusion_comparison,
    plot_confusion_matrix,
    plot_failure_cases,
    plot_fewshot_curve,
)
from src.models.clip_wrapper import FrozenCLIP
from src.models.coop import CoOp
from src.train.train_coop import save_ctx
from tests.helpers import ToyTokenizer, tiny_clip


def test_confusion_matrix_normalization_and_confused_pairs() -> None:
    names = ["c0", "c1", "c2", "c3"]
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 2, 2, 3])
    preds = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2, 2, 0])
    cm = confusion_matrix(preds, labels, 4)  # (4, 4)
    cm_norm = normalize_confusion_matrix(cm)  # (4, 4)

    assert cm.shape == (4, 4) and cm_norm.shape == (4, 4)
    assert torch.allclose(cm_norm.sum(dim=1), torch.ones(4), atol=1e-6)
    assert torch.allclose(cm_norm.diag(), torch.tensor([0.5, 1 / 3, 1.0, 0.0]), atol=1e-6)

    pairs = most_confused_pairs(cm, names, top_n=5)
    assert len(pairs) == 3
    assert all(p["true_id"] != p["pred_id"] for p in pairs)
    # (1 -> 2) and (0 -> 1) both have count 2; higher row_rate (2/3 > 2/4) ranks first.
    assert pairs[0]["true_class"] == "c1" and pairs[0]["pred_class"] == "c2" and pairs[0]["count"] == 2
    assert abs(pairs[0]["row_rate"] - 2 / 3) < 1e-6
    assert pairs[1]["true_class"] == "c0" and pairs[1]["pred_class"] == "c1" and pairs[1]["count"] == 2
    assert pairs[2]["true_class"] == "c3" and pairs[2]["pred_class"] == "c0" and pairs[2]["count"] == 1


def test_pairwise_and_three_way_error_breakdown() -> None:
    labels = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    preds_zs = torch.tensor([0, 0, 2, 1, 1, 0, 2, 2, 2, 1])  # 4 correct
    preds_lp = torch.tensor([0, 1, 2, 1, 1, 1, 0, 2, 2, 0])  # 7 correct
    preds_cp = torch.tensor([0, 1, 2, 0, 1, 2, 0, 2, 2, 0])  # 9 correct

    pw = pairwise_error_breakdown(preds_zs, preds_cp, labels)
    assert pw["both_correct"] + pw["a_only_correct"] + pw["b_only_correct"] + pw["both_wrong"] == 10
    assert pw["a_only_correct"] == 0 and pw["b_only_correct"] == 5
    assert pw["both_wrong"] == 1 and pw["same_wrong_pred"] == 1
    assert abs(pw["mcnemar_chi2"] - (4**2) / 5) < 1e-6

    # Continuity correction must clamp |n01 - n10| - 1 at 0 when discordant difference <= 1.
    tied = pairwise_error_breakdown(torch.tensor([0, 1, 2]), torch.tensor([1, 1, 2]), torch.tensor([0, 1, 2]))
    assert tied["mcnemar_chi2"] == 0.0

    probs = {
        "zeroshot": F.one_hot(preds_zs, num_classes=3).float(),
        "linear_probe": F.one_hot(preds_lp, num_classes=3).float(),
        "coop": F.one_hot(preds_cp, num_classes=3).float(),
    }
    report = run_error_analysis(probs, labels, np.arange(100, 110), ["c0", "c1", "c2"])
    venn = report["error_breakdown"]["venn"]
    assert sum(venn.values()) == 10
    assert venn["all_wrong"] == 1 and venn["only_coop_correct"] == 2
    assert report["per_class_comparison"]["c0"]["delta_coop_vs_zeroshot"] == 75.0


def test_highest_confidence_failures_ranking_and_top3() -> None:
    names = ["a", "b", "c", "d"]
    labels = torch.tensor([0, 1, 2, 3])
    probs = torch.tensor([
        [0.99, 0.01, 0.00, 0.00],  # correct: must be excluded
        [0.60, 0.25, 0.10, 0.05],  # wrong, conf 0.60
        [0.05, 0.85, 0.08, 0.02],  # wrong, conf 0.85 (highest)
        [0.10, 0.15, 0.70, 0.05],  # wrong, conf 0.70
    ])
    test_indices = np.array([10, 20, 30, 40])
    failures = highest_confidence_failures(probs, labels, test_indices, names, top_k=2)

    assert len(failures) == 2
    assert [f["global_index"] for f in failures] == [30, 40]
    assert failures[0]["true_class"] == "c" and failures[0]["pred_class"] == "b"
    assert abs(failures[0]["confidence"] - 0.85) < 1e-6
    assert len(failures[0]["top3"]) == 3
    assert failures[0]["top3"][0]["class_id"] == 1
    assert failures[0]["top3"][0]["prob"] >= failures[0]["top3"][1]["prob"] >= failures[0]["top3"][2]["prob"]


def test_load_coop_probs_roundtrip(tmp_path: Path) -> None:
    clip = FrozenCLIP(tiny_clip(), ToyTokenizer())
    names = list(CLASSNAMES[:4])
    coop = CoOp(clip.clip, clip.tokenizer, names, n_ctx=8).eval()
    ckpt_path = tmp_path / "k16_seed42.pt"
    save_ctx(coop, ckpt_path, classnames=names, k=16, seed=42)

    feats = F.normalize(torch.randn(7, clip.clip.config.projection_dim), dim=-1)
    with torch.no_grad():
        expected = F.softmax(coop(feats), dim=-1)
    loaded = load_coop_probs(clip, ckpt_path, feats, names, n_ctx=8)
    assert loaded.shape == (7, 4)
    assert torch.allclose(loaded.sum(dim=-1), torch.ones(7), atol=1e-6)
    assert torch.allclose(loaded, expected, atol=1e-6)

    try:
        load_coop_probs(clip, ckpt_path, feats, names, n_ctx=4)
    except ValueError:
        return
    raise AssertionError("expected ValueError on mismatched n_ctx")


def test_plotting_pipeline_generates_all_figures(tmp_path: Path) -> None:
    zeroshot = {
        "templates": {
            "{}": {"top1": 42.0},
            "a centered satellite photo of {}.": {"top1": 48.5},
            "ensemble": {"top1": 50.1},
        }
    }
    lp = {"shots": {"1": {"mean": 45.0, "std": 3.2}, "4": {"mean": 68.0, "std": 2.1},
                    "8": {"mean": 76.0, "std": 1.5}, "16": {"mean": 82.0, "std": 0.9}}}
    coop = {"shots": {"1": {"mean": 54.0, "std": 2.8}, "4": {"mean": 72.0, "std": 1.9},
                      "8": {"mean": 79.0, "std": 1.2}, "16": {"mean": 85.0, "std": 0.8}}}
    b2n = {
        "shots": 16,
        "zeroshot": {"base": {"top1": 58.0}, "novel": {"top1": 62.0}, "H": 59.93},
        "coop": {"base": {"mean": 91.0, "std": 1.1}, "novel": {"mean": 56.0, "std": 2.4}, "H": 69.33},
    }

    rng = np.random.default_rng(0)
    labels = torch.arange(10).repeat_interleave(20)  # (200,)
    probs_by_method = {}
    for name, strength in (("zeroshot", 1.2), ("linear_probe", 2.4), ("coop", 3.2)):
        logits = torch.from_numpy(rng.standard_normal((200, 10)).astype(np.float32))
        logits[torch.arange(200), labels] += strength
        probs_by_method[name] = F.softmax(logits, dim=-1)
    analysis = run_error_analysis(probs_by_method, labels, np.arange(200), CLASSNAMES)
    analysis["shots"] = 16

    fig_dir = tmp_path / "figures"
    plot_fewshot_curve(zeroshot, lp, coop, fig_dir / "fewshot_curve.png", coop_fullval=coop)
    plot_base_to_novel(b2n, fig_dir / "base_to_novel.png")
    plot_confusion_matrix(
        np.asarray(analysis["methods"]["coop"]["confusion_matrix_normalized"]),
        CLASSNAMES,
        fig_dir / "confusion_matrix.png",
    )
    plot_confusion_comparison(analysis, fig_dir / "confusion_matrix_comparison.png")

    failures = analysis["methods"]["zeroshot"]["highest_confidence_failures"][:12]
    images = [
        Image.fromarray(rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8))
        for _ in range(len(failures))
    ]
    plot_failure_cases(failures, images, fig_dir / "failure_cases.png")

    expected = [
        "fewshot_curve.png",
        "base_to_novel.png",
        "confusion_matrix.png",
        "confusion_matrix_comparison.png",
        "failure_cases.png",
    ]
    for filename in expected:
        path = fig_dir / filename
        assert path.exists() and path.stat().st_size > 5000
        with Image.open(path) as img:
            assert img.format == "PNG" and img.width >= 1000


def test_colab_notebook_invariants() -> None:
    nb_path = Path("notebooks/run_experiments.ipynb")
    nb = json.loads(nb_path.read_text())
    assert len(nb["cells"]) == 5
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        assert "def " not in src and "class " not in src
        assert "%%bash cat >" not in src
