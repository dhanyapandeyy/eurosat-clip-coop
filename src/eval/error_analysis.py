import argparse
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from src.data.eurosat import CLASSNAMES, NUM_CLASSES, sample_k_shot, sample_val_split
from src.data.features import load_or_extract_features, master_split
from src.eval.metrics import accuracy, confusion_matrix, cosine_logits, per_class_accuracy
from src.models.clip_wrapper import build_frozen_clip
from src.models.coop import CoOp
from src.train.linear_probe import fit_logreg_with_val
from src.utils.io import load_config, save_json
from src.utils.seed import set_seed


def normalize_confusion_matrix(cm: torch.Tensor) -> torch.Tensor:
    """Row-normalized confusion matrix M[i, j] = P(pred = j | true = i); shape (C, C)."""
    row_sums = cm.sum(dim=1, keepdim=True).float().clamp_min(1.0)  # (C, 1)
    return cm.float() / row_sums  # (C, C)


def most_confused_pairs(
    cm: torch.Tensor,
    classnames: Sequence[str],
    top_n: int = 10,
) -> list[dict[str, Any]]:
    row_sums = cm.sum(dim=1).float().clamp_min(1.0)  # (C,)
    off_diag = cm.clone()
    off_diag.fill_diagonal_(0)
    pairs = []
    num_classes = len(classnames)
    for true_id in range(num_classes):
        for pred_id in range(num_classes):
            count = int(off_diag[true_id, pred_id].item())
            if count > 0:
                rate = float(count / row_sums[true_id].item())
                pairs.append({
                    "true_id": true_id,
                    "pred_id": pred_id,
                    "true_class": classnames[true_id],
                    "pred_class": classnames[pred_id],
                    "count": count,
                    "row_rate": rate,
                })
    pairs.sort(key=lambda p: (-p["count"], -p["row_rate"], p["true_id"], p["pred_id"]))
    return pairs[:top_n]


def pairwise_error_breakdown(
    preds_a: torch.Tensor,
    preds_b: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, Any]:
    """Paired error contingency between model A and model B on identical test samples."""
    ok_a = preds_a == labels  # (N,)
    ok_b = preds_b == labels  # (N,)
    both_correct = int((ok_a & ok_b).sum().item())
    a_only = int((ok_a & ~ok_b).sum().item())  # n10: regressions from A -> B
    b_only = int((~ok_a & ok_b).sum().item())  # n01: errors resolved by B over A
    both_wrong = int((~ok_a & ~ok_b).sum().item())
    same_wrong = int((~ok_a & ~ok_b & (preds_a == preds_b)).sum().item())
    discordant = a_only + b_only
    # Edwards continuity-corrected McNemar statistic (1 df).
    mcnemar_chi2 = float(max(abs(b_only - a_only) - 1, 0) ** 2 / discordant) if discordant > 0 else 0.0
    return {
        "n_total": int(labels.numel()),
        "both_correct": both_correct,
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "both_wrong": both_wrong,
        "same_wrong_pred": same_wrong,
        "net_gain_b_over_a": b_only - a_only,
        "mcnemar_chi2": mcnemar_chi2,
    }


def three_way_error_breakdown(
    preds: dict[str, torch.Tensor],
    labels: torch.Tensor,
) -> dict[str, Any]:
    zs = preds["zeroshot"] == labels  # (N,)
    lp = preds["linear_probe"] == labels  # (N,)
    cp = preds["coop"] == labels  # (N,)
    venn = {
        "all_correct": int((zs & lp & cp).sum().item()),
        "all_wrong": int((~zs & ~lp & ~cp).sum().item()),
        "only_zeroshot_correct": int((zs & ~lp & ~cp).sum().item()),
        "only_linear_probe_correct": int((~zs & lp & ~cp).sum().item()),
        "only_coop_correct": int((~zs & ~lp & cp).sum().item()),
        "zeroshot_and_linear_probe_only": int((zs & lp & ~cp).sum().item()),
        "zeroshot_and_coop_only": int((zs & ~lp & cp).sum().item()),
        "linear_probe_and_coop_only": int((~zs & lp & cp).sum().item()),
    }
    return {
        "venn": venn,
        "pairwise": {
            "coop_vs_zeroshot": pairwise_error_breakdown(preds["zeroshot"], preds["coop"], labels),
            "coop_vs_linear_probe": pairwise_error_breakdown(preds["linear_probe"], preds["coop"], labels),
            "linear_probe_vs_zeroshot": pairwise_error_breakdown(preds["zeroshot"], preds["linear_probe"], labels),
        },
    }


def highest_confidence_failures(
    probs: torch.Tensor,
    labels: torch.Tensor,
    test_indices: np.ndarray,
    classnames: Sequence[str],
    top_k: int = 12,
) -> list[dict[str, Any]]:
    """Misclassified test samples ranked by descending predicted-class probability."""
    preds = probs.argmax(dim=-1)  # (N,)
    wrong = torch.nonzero(preds != labels, as_tuple=False).squeeze(-1)  # (M,)
    if wrong.numel() == 0:
        return []
    wrong_conf = probs[wrong, preds[wrong]]  # (M,)
    order = torch.argsort(wrong_conf, descending=True)[:top_k]
    k_top = min(3, probs.shape[1])
    failures = []
    for pos in wrong[order].tolist():
        true_id = int(labels[pos].item())
        pred_id = int(preds[pos].item())
        top_vals, top_ids = probs[pos].topk(k_top)
        failures.append({
            "global_index": int(test_indices[pos]),
            "test_position": int(pos),
            "true_id": true_id,
            "pred_id": pred_id,
            "true_class": classnames[true_id],
            "pred_class": classnames[pred_id],
            "confidence": float(probs[pos, pred_id].item()),
            "true_prob": float(probs[pos, true_id].item()),
            "top3": [
                {"class_id": int(cid), "class_name": classnames[int(cid)], "prob": float(val)}
                for val, cid in zip(top_vals.tolist(), top_ids.tolist())
            ],
        })
    return failures


def analyze_method(
    probs: torch.Tensor,
    labels: torch.Tensor,
    test_indices: np.ndarray,
    classnames: Sequence[str],
    top_pairs: int = 10,
    top_failures: int = 12,
) -> dict[str, Any]:
    probs = probs.detach().cpu().float()  # (N, C)
    labels = labels.detach().cpu().long()  # (N,)
    preds = probs.argmax(dim=-1)  # (N,)
    cm = confusion_matrix(preds, labels, len(classnames))  # (C, C)
    cm_norm = normalize_confusion_matrix(cm)  # (C, C)
    per_class = per_class_accuracy(preds, labels, len(classnames))  # (C,)
    top1 = accuracy(preds, labels)
    num_errors = int((preds != labels).sum().item())
    return {
        "top1": top1,
        "error_rate": 100.0 - top1,
        "num_errors": num_errors,
        "per_class_accuracy": {name: float(acc) for name, acc in zip(classnames, per_class.tolist())},
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": cm_norm.tolist(),
        "most_confused_pairs": most_confused_pairs(cm, classnames, top_n=top_pairs),
        "highest_confidence_failures": highest_confidence_failures(
            probs, labels, test_indices, classnames, top_k=top_failures
        ),
    }


def run_error_analysis(
    probs_by_method: dict[str, torch.Tensor],
    labels: torch.Tensor,
    test_indices: np.ndarray,
    classnames: Sequence[str],
    top_pairs: int = 10,
    top_failures: int = 12,
) -> dict[str, Any]:
    labels_cpu = labels.detach().cpu().long()
    methods = {
        name: analyze_method(probs, labels_cpu, test_indices, classnames, top_pairs, top_failures)
        for name, probs in probs_by_method.items()
    }
    preds = {name: probs.detach().cpu().argmax(dim=-1) for name, probs in probs_by_method.items()}
    per_class_comparison = {
        name: {
            "zeroshot": methods["zeroshot"]["per_class_accuracy"][name],
            "linear_probe": methods["linear_probe"]["per_class_accuracy"][name],
            "coop": methods["coop"]["per_class_accuracy"][name],
            "delta_coop_vs_zeroshot": (
                methods["coop"]["per_class_accuracy"][name] - methods["zeroshot"]["per_class_accuracy"][name]
            ),
            "delta_coop_vs_linear_probe": (
                methods["coop"]["per_class_accuracy"][name] - methods["linear_probe"]["per_class_accuracy"][name]
            ),
        }
        for name in classnames
    }
    return {
        "classnames": list(classnames),
        "num_test": int(labels_cpu.numel()),
        "methods": methods,
        "per_class_comparison": per_class_comparison,
        "error_breakdown": three_way_error_breakdown(preds, labels_cpu),
    }


@torch.no_grad()
def load_coop_probs(
    clip,
    ckpt_path: Path,
    test_feats: torch.Tensor,
    classnames: Sequence[str],
    n_ctx: int,
) -> torch.Tensor:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"CoOp checkpoint not found at {ckpt_path}; run train_coop.py first.")
    ckpt = torch.load(ckpt_path, map_location=clip.device, weights_only=True)
    coop = CoOp(clip.clip, clip.tokenizer, classnames, n_ctx=n_ctx).eval()
    if ckpt["ctx"].shape != coop.prompt_learner.ctx.shape:
        raise ValueError(f"Checkpoint ctx shape {tuple(ckpt['ctx'].shape)} != {tuple(coop.prompt_learner.ctx.shape)}")
    coop.prompt_learner.ctx.copy_(ckpt["ctx"].to(clip.device))
    return F.softmax(coop(test_feats.to(clip.device)), dim=-1).cpu()  # (N_test, C)


def main() -> None:
    parser = argparse.ArgumentParser(description="Confusion matrix and 3-way error analysis on EuroSAT test split.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--shots", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--template", default="a centered satellite photo of {}.")
    parser.add_argument("--full-val", action="store_true")
    parser.add_argument("--coop-ckpt", default=None)
    parser.add_argument("--top-pairs", type=int, default=10)
    parser.add_argument("--top-failures", type=int, default=12)
    parser.add_argument("--output", default="results/error_analysis.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    val_shots = None if args.full_val else cfg["fewshot"]["val_shots"]
    ckpt_subdir = "coop_fullval" if val_shots is None else "coop"
    ckpt_path = Path(args.coop_ckpt) if args.coop_ckpt else (
        Path(cfg["paths"]["checkpoints"]) / ckpt_subdir / f"k{args.shots}_seed{args.seed}.pt"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clip = build_frozen_clip(cfg["model"]["name"], device)
    feats, targets = load_or_extract_features(cfg, lambda: clip)
    train, val, test = master_split(cfg, targets)
    test_feats = feats[test]  # (N_test, D)
    test_labels = torch.from_numpy(targets[test]).long()  # (N_test,)

    text_feats = clip.encode_text([args.template.format(c) for c in CLASSNAMES])  # (C, D)
    zs_logits = cosine_logits(test_feats.to(device), text_feats, clip.logit_scale)  # (N_test, C)
    probs_zs = F.softmax(zs_logits, dim=-1).cpu()

    set_seed(args.seed)
    support = sample_k_shot(train, targets, args.shots, args.seed)
    val_idx = sample_val_split(val, targets, args.shots, args.seed, val_shots)
    feats_np = feats.numpy()
    clf, best_C, _ = fit_logreg_with_val(
        feats_np[support], targets[support], feats_np[val_idx], targets[val_idx],
        cfg["linear_probe"]["C_grid"], cfg["linear_probe"]["max_iter"],
    )
    probs_lp = torch.from_numpy(clf.predict_proba(feats_np[test])).float()  # (N_test, C)

    probs_coop = load_coop_probs(clip, ckpt_path, test_feats, CLASSNAMES, cfg["coop"]["n_ctx"])

    analysis = run_error_analysis(
        {"zeroshot": probs_zs, "linear_probe": probs_lp, "coop": probs_coop},
        test_labels,
        test,
        CLASSNAMES,
        top_pairs=args.top_pairs,
        top_failures=args.top_failures,
    )
    analysis.update({
        "model": cfg["model"]["name"],
        "shots": args.shots,
        "seed": args.seed,
        "val_shots": val_shots,
        "zeroshot_template": args.template,
        "linear_probe_C": best_C,
        "coop_checkpoint": str(ckpt_path),
        "num_classes": NUM_CLASSES,
    })
    save_json(analysis, args.output)

    for method in ("zeroshot", "linear_probe", "coop"):
        m = analysis["methods"][method]
        top_pair = m["most_confused_pairs"][0] if m["most_confused_pairs"] else None
        pair_str = (
            f"{top_pair['true_class']} -> {top_pair['pred_class']} ({top_pair['count']})"
            if top_pair else "none"
        )
        print(f"{method:13s} top1={m['top1']:6.2f}%  errors={m['num_errors']:4d}  top_confusion={pair_str}")
    pw = analysis["error_breakdown"]["pairwise"]["coop_vs_zeroshot"]
    print(
        f"CoOp vs Zero-Shot: +{pw['b_only_correct']} resolved, -{pw['a_only_correct']} regressed, "
        f"net={pw['net_gain_b_over_a']:+d}, McNemar chi2={pw['mcnemar_chi2']:.2f}"
    )


if __name__ == "__main__":
    main()
