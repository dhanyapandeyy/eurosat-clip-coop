import argparse
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from torchvision.datasets import EuroSAT

from src.data.eurosat import CLASSNAMES
from src.utils.io import load_config, load_json

SHORT_LABELS: dict[str, str] = {
    "annual crop land": "AnnualCrop",
    "forest": "Forest",
    "herbaceous vegetation land": "HerbVeg",
    "highway or road": "Highway",
    "industrial buildings": "Industrial",
    "pasture land": "Pasture",
    "permanent crop land": "PermCrop",
    "residential buildings": "Residential",
    "river": "River",
    "sea or lake": "SeaLake",
}

PALETTE = {
    "zeroshot": "#4a5568",
    "ensemble": "#718096",
    "linear_probe": "#1f4e79",
    "coop": "#c0392b",
    "accent": "#1b7f79",
}


def short_label(classname: str) -> str:
    return SHORT_LABELS.get(classname, classname)


def _apply_style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    })


def _extract_curve(result: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shots = sorted(int(k) for k in result["shots"])
    means = np.array([result["shots"][str(k)]["mean"] for k in shots], dtype=np.float64)
    stds = np.array([result["shots"][str(k)]["std"] for k in shots], dtype=np.float64)
    return np.array(shots, dtype=np.int64), means, stds


def plot_fewshot_curve(
    zeroshot: dict[str, Any],
    linear_probe: dict[str, Any],
    coop: dict[str, Any],
    out_path: Path,
    template: str = "a centered satellite photo of {}.",
    coop_fullval: dict[str, Any] | None = None,
    lp_fullval: dict[str, Any] | None = None,
) -> None:
    _apply_style()
    fig, ax = plt.subplots(figsize=(6.8, 4.4))

    zs_templates = zeroshot["templates"]
    zs_acc = zs_templates[template]["top1"]
    ax.axhline(
        zs_acc, color=PALETTE["zeroshot"], linestyle="--", linewidth=1.6,
        label=f"Zero-Shot CLIP ({zs_acc:.2f}%)",
    )
    if "ensemble" in zs_templates:
        ens_acc = zs_templates["ensemble"]["top1"]
        ax.axhline(
            ens_acc, color=PALETTE["ensemble"], linestyle=":", linewidth=1.4,
            label=f"Zero-Shot Ensemble ({ens_acc:.2f}%)",
        )

    lp_k, lp_m, lp_s = _extract_curve(linear_probe)
    cp_k, cp_m, cp_s = _extract_curve(coop)

    ax.errorbar(
        lp_k, lp_m, yerr=lp_s, marker="s", markersize=5.5, capsize=3.5, linewidth=2.0,
        color=PALETTE["linear_probe"], label="Linear Probe (few-shot val)",
    )
    ax.fill_between(lp_k, lp_m - lp_s, lp_m + lp_s, color=PALETTE["linear_probe"], alpha=0.12)

    ax.errorbar(
        cp_k, cp_m, yerr=cp_s, marker="o", markersize=5.5, capsize=3.5, linewidth=2.0,
        color=PALETTE["coop"], label="CoOp (few-shot val)",
    )
    ax.fill_between(cp_k, cp_m - cp_s, cp_m + cp_s, color=PALETTE["coop"], alpha=0.12)

    if lp_fullval is not None:
        fk, fm, _ = _extract_curve(lp_fullval)
        ax.plot(
            fk, fm, marker="s", markersize=4, linestyle="--", linewidth=1.2, alpha=0.75,
            color=PALETTE["linear_probe"], label="Linear Probe (full-val ablation)",
        )
    if coop_fullval is not None:
        fk, fm, _ = _extract_curve(coop_fullval)
        ax.plot(
            fk, fm, marker="o", markersize=4, linestyle="--", linewidth=1.2, alpha=0.75,
            color=PALETTE["coop"], label="CoOp (full-val ablation)",
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks(cp_k)
    ax.set_xticklabels([str(k) for k in cp_k])
    ax.set_xlabel("Labeled Examples per Class (k-shot)")
    ax.set_ylabel("EuroSAT Test Top-1 Accuracy (%)")
    ax.set_title("Few-Shot Adaptation on EuroSAT (CLIP ViT-B/16, 3 Seeds)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_base_to_novel(b2n: dict[str, Any], out_path: Path) -> None:
    _apply_style()
    fig, ax = plt.subplots(figsize=(6.2, 4.2))

    groups = ["Base (5 classes)", "Novel (5 classes)", "Harmonic Mean (H)"]
    x = np.arange(len(groups))
    width = 0.34

    zs_vals = [b2n["zeroshot"]["base"]["top1"], b2n["zeroshot"]["novel"]["top1"], b2n["zeroshot"]["H"]]
    cp_vals = [b2n["coop"]["base"]["mean"], b2n["coop"]["novel"]["mean"], b2n["coop"]["H"]]
    cp_errs = [b2n["coop"]["base"]["std"], b2n["coop"]["novel"]["std"], 0.0]

    bars_zs = ax.bar(x - width / 2, zs_vals, width, color=PALETTE["zeroshot"], label="Zero-Shot CLIP")
    bars_cp = ax.bar(
        x + width / 2, cp_vals, width, yerr=cp_errs, capsize=3.5,
        color=PALETTE["coop"], label=f"CoOp ({b2n['shots']}-shot)",
    )

    for bars, errs in ((bars_zs, [0.0, 0.0, 0.0]), (bars_cp, cp_errs)):
        for bar, err in zip(bars, errs):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + err + 1.0,
                f"{height:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, min(108.0, max(zs_vals + cp_vals) + 12.0))
    ax.set_ylabel("Top-1 Accuracy / Harmonic Mean (%)")
    ax.set_title("Base-to-Novel Generalization on EuroSAT (CLIP ViT-B/16)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _draw_confusion_heatmap(
    ax: plt.Axes,
    cm_norm: np.ndarray,
    labels: Sequence[str],
    title: str,
    annotate: bool = True,
    font_size: float = 7.5,
) -> Any:
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    n = len(labels)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticklabels(labels)
    ax.set_title(title)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    if annotate:
        for i in range(n):
            for j in range(n):
                val = cm_norm[i, j]
                color = "white" if val > 0.5 else "#1a202c"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=font_size)
    return im


def plot_confusion_matrix(
    cm_norm: np.ndarray,
    classnames: Sequence[str],
    out_path: Path,
    title: str = "CoOp (16-shot) Normalized Confusion Matrix",
) -> None:
    _apply_style()
    labels = [short_label(c) for c in classnames]
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    im = _draw_confusion_heatmap(ax, np.asarray(cm_norm, dtype=np.float64), labels, title)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Rate")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_comparison(analysis: dict[str, Any], out_path: Path) -> None:
    _apply_style()
    labels = [short_label(c) for c in analysis["classnames"]]
    shots = analysis.get("shots", 16)
    panels = [
        ("zeroshot", "Zero-Shot CLIP"),
        ("linear_probe", f"Linear Probe ({shots}-shot)"),
        ("coop", f"CoOp ({shots}-shot)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6), sharey=True)
    im = None
    for idx, (key, title_prefix) in enumerate(panels):
        method = analysis["methods"][key]
        cm_norm = np.asarray(method["confusion_matrix_normalized"], dtype=np.float64)  # (C, C)
        title = f"{title_prefix} ({method['top1']:.2f}%)"
        im = _draw_confusion_heatmap(axes[idx], cm_norm, labels, title, font_size=6.3)
        axes[idx].set_xlabel("Predicted Class")
        if idx == 0:
            axes[idx].set_ylabel("True Class")

    fig.subplots_adjust(right=0.92, wspace=0.14)
    cbar_ax = fig.add_axes([0.935, 0.16, 0.014, 0.68])
    fig.colorbar(im, cax=cbar_ax, label="Row-Normalized Rate")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_failure_cases(
    failures: Sequence[dict[str, Any]],
    images: Sequence[Any],
    out_path: Path,
    title: str = "Highest-Confidence Misclassifications (CoOp 16-shot)",
) -> None:
    _apply_style()
    n_show = min(12, len(failures), len(images))
    fig, axes = plt.subplots(3, 4, figsize=(12.4, 9.6))
    for idx, ax in enumerate(axes.flat):
        if idx >= n_show:
            ax.axis("off")
            continue
        item = failures[idx]
        ax.imshow(images[idx])
        ax.set_xticks([])
        ax.set_yticks([])
        true_s = short_label(item["true_class"])
        pred_s = short_label(item["pred_class"])
        ax.set_title(f"T: {true_s} | P: {pred_s} ({100 * item['confidence']:.1f}%)", fontsize=8.5, pad=4)
        top3_lines = "\n".join(
            f"{rank + 1}. {short_label(entry['class_name'])}: {100 * entry['prob']:.1f}%"
            for rank, entry in enumerate(item["top3"][:3])
        )
        ax.set_xlabel(top3_lines, fontsize=7.5, labelpad=4)

    fig.suptitle(title, fontsize=12, y=0.99)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _load_optional(path: Path) -> dict[str, Any] | None:
    return load_json(path) if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 300-DPI benchmark and diagnostic figures.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--method", choices=("coop", "linear_probe", "zeroshot"), default="coop")
    parser.add_argument("--template", default="a centered satellite photo of {}.")
    parser.add_argument("--no-images", action="store_true", help="skip failure_cases.png if raw images are absent")
    args = parser.parse_args()

    cfg = load_config(args.config)
    results_dir = Path(args.results_dir or cfg["paths"]["results"])
    out_dir = Path(args.output_dir or cfg["paths"]["figures"])
    out_dir.mkdir(parents=True, exist_ok=True)

    zs = _load_optional(results_dir / "zeroshot.json")
    lp = _load_optional(results_dir / "linear_probe.json")
    cp = _load_optional(results_dir / "coop.json")
    if zs and lp and cp:
        plot_fewshot_curve(
            zs, lp, cp, out_dir / "fewshot_curve.png",
            template=args.template,
            coop_fullval=_load_optional(results_dir / "coop_fullval.json"),
            lp_fullval=_load_optional(results_dir / "linear_probe_fullval.json"),
        )
        print(f"Saved {out_dir / 'fewshot_curve.png'}")

    b2n = _load_optional(results_dir / "base_to_novel.json")
    if b2n:
        plot_base_to_novel(b2n, out_dir / "base_to_novel.png")
        print(f"Saved {out_dir / 'base_to_novel.png'}")

    analysis = _load_optional(results_dir / "error_analysis.json")
    if analysis:
        method_data = analysis["methods"][args.method]
        shots = analysis.get("shots", 16)
        label_map = {
            "zeroshot": "Zero-Shot CLIP",
            "linear_probe": f"Linear Probe ({shots}-shot)",
            "coop": f"CoOp ({shots}-shot)",
        }
        plot_confusion_matrix(
            np.asarray(method_data["confusion_matrix_normalized"], dtype=np.float64),
            analysis.get("classnames", CLASSNAMES),
            out_dir / "confusion_matrix.png",
            title=f"{label_map[args.method]} Normalized Confusion Matrix ({method_data['top1']:.2f}%)",
        )
        print(f"Saved {out_dir / 'confusion_matrix.png'}")

        plot_confusion_comparison(analysis, out_dir / "confusion_matrix_comparison.png")
        print(f"Saved {out_dir / 'confusion_matrix_comparison.png'}")

        if not args.no_images and method_data["highest_confidence_failures"]:
            failures = method_data["highest_confidence_failures"][:12]
            try:
                raw_dataset = EuroSAT(root=str(cfg["data"]["root"]), transform=None, download=False)
            except RuntimeError:
                print(f"Skipping failure_cases.png: EuroSAT images not found under {cfg['data']['root']}")
            else:
                images = [raw_dataset[f["global_index"]][0] for f in failures]
                plot_failure_cases(
                    failures,
                    images,
                    out_dir / "failure_cases.png",
                    title=f"Highest-Confidence Misclassifications ({label_map[args.method]})",
                )
                print(f"Saved {out_dir / 'failure_cases.png'}")


if __name__ == "__main__":
    main()
