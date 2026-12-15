# eurosat-clip-coop

Controlled PyTorch benchmark comparing **Zero-Shot CLIP**, **Few-Shot Linear Probing**, and **CoOp (Context Optimization)** on **EuroSAT** (27,000 Sentinel-2 RGB patches, 10 land-cover classes) with a frozen `openai/clip-vit-base-patch16` backbone ($D = 512$, $L = 77$). Includes Base-to-Novel generalization, strict few-shot vs. full-validation ablations, paired statistical error diagnostics, and a synthetic CPU unit-test suite that verifies exact Hugging Face text-encoder equivalence and gradient flow without downloading weights or imagery.

---

## 1. Problem Formulation

Let $E_I$ and $E_T$ denote the frozen image and text encoders of CLIP ViT-B/16 with learned inverse temperature $\tau^{-1} = \exp(s)$. Given an image $x$ with unit-norm visual embedding $f = E_I(x) / \|E_I(x)\|_2 \in \mathbb{R}^{512}$ and class prompts $\{t_c\}_{c=1}^{K}$ producing unit-norm text embeddings $w_c = E_T(t_c) / \|E_T(t_c)\|_2 \in \mathbb{R}^{512}$:

- **Zero-Shot CLIP:** Classifies $x$ via scaled cosine similarity logits
  $$z_c(x) = \exp(s)\, f^\top w_c, \quad \hat{y} = \arg\max_c z_c(x),$$
  evaluated across four single prompt templates and their unit-normalized embedding-space ensemble.
- **Few-Shot Linear Probe:** Fits an $L_2$-regularized multinomial logistic regression classifier on cached visual features $\{(f_i, y_i)\}_{i=1}^{kK}$, selecting inverse regularization $C \in \{0.01, 0.1, 1.0, 10.0, 100.0\}$ by validation accuracy (ties broken toward smaller $C$).
- **CoOp (Zhou et al., IJCV 2022):** Replaces hand-crafted prompt tokens with $M = 16$ continuous context vectors $V = [v_1, \dots, v_M] \in \mathbb{R}^{M \times 512}$ shared across classes:
  $$P_c = \big[\text{SOS},\; v_1, \dots, v_M,\; \text{CLASS}_c,\; \text{`.'},\; \text{EOS},\; \text{PAD}\dots\big] \in \mathbb{R}^{77 \times 512},$$
  minimizing cross-entropy over $V$ while keeping every parameter of $E_I$ and $E_T$ frozen.
- **Base-to-Novel Generalization:** Trains 16-shot CoOp on the first 5 sorted classes (**Base**), then substitutes the frozen `[CLASS]` suffix embeddings of the remaining 5 unseen classes (**Novel**) while holding the learned context $V$ fixed. Generalization is summarized by the harmonic mean of seed-averaged accuracies (CoCoOp convention):
  $$H = \frac{2 \cdot \text{Acc}_{\text{Base}} \cdot \text{Acc}_{\text{Novel}}}{\text{Acc}_{\text{Base}} + \text{Acc}_{\text{Novel}}}.$$

---

## 2. Method & Architecture

Because Hugging Face's `CLIPModel.get_text_features()` accepts only discrete `input_ids`, `src/models/coop.py` implements `encode_text_from_embeds` explicitly over the frozen `CLIPTextModel` submodules:

1. Add learned positional embeddings: `clip.text_model.embeddings(inputs_embeds=prompts)` producing `(K, 77, W)`.
2. Construct the 4D additive causal attention mask `(K, 1, 77, 77)` filled with `torch.finfo(dtype).min` strictly above the main diagonal (`triu(diagonal=1)`).
3. Run `clip.text_model.encoder(inputs_embeds=hidden, causal_attention_mask=causal_mask)` followed by `final_layer_norm`.
4. Gather the sequence state at the first `[EOS]` position `input_ids.argmax(dim=-1)`, apply `clip.text_projection`, and $L_2$-normalize to `(K, D)`.

Key implementation invariants verified by `tests/test_coop_forward.py`:

- **Exact equivalence:** `encode_text_from_embeds` matches `clip.get_text_features(input_ids=...)` bit-for-bit (`max |delta| == 0.0`, tested at `atol=1e-5`).
- **Gradient flow:** Only image feature extraction, prompt buffer initialization, and evaluation run under `torch.no_grad()`. During training, autograd propagates through the frozen 12-layer text Transformer exclusively into `prompt_learner.ctx`; every parameter in `coop.clip` retains `requires_grad=False` and `grad is None`.
- **Transferable checkpoints:** `token_prefix`, `token_suffix`, and `eot_indices` are registered with `persistent=False`, so `prompt_learner.state_dict()` contains only `ctx`. Calling `coop.set_classnames(novel_names)` swaps class suffixes in place without touching `ctx`.
- **Eval-mode pinning:** Both `FrozenCLIP.train()` and `CoOp.train()` pin `self.clip.eval()` so backbone dropout/norm behavior cannot drift under training calls.

### Repository Layout

```text
configs/default.yaml             Single source of truth for splits, shots, seeds, and hyperparameters
scripts/run_all.sh               Single-command end-to-end sweep for GPU execution
notebooks/run_experiments.ipynb  5-cell Google Colab T4 runner (CLI calls only)
src/data/eurosat.py              Class mapping, CLIP preprocessing, stratified split, nested k-shot sampler
src/data/features.py             One-pass visual feature extraction and caching (27,000 x 512)
src/models/clip_wrapper.py       Frozen CLIP wrapper and embedding-space prompt ensembling
src/models/coop.py               PromptLearner, causal mask, manual text forward, CoOp module
src/train/linear_probe.py        Few-shot L2 logistic regression with validation C selection
src/train/train_coop.py          CoOp training loop (constant warmup + cosine schedule, best/last tracking)
src/eval/zeroshot.py             Zero-shot evaluation across 4 templates + ensemble
src/eval/base_to_novel.py        5-base / 5-novel transfer evaluation and harmonic mean
src/eval/error_analysis.py       Confusion matrices, top confused pairs, 3-way Venn & McNemar tests
src/eval/plot_results.py         300-DPI Matplotlib figures (curves, base-to-novel, heatmaps, failure grid)
tests/                           Synthetic CPU unit tests (< 10 s, zero dataset or weight downloads)
```

---

## 3. Experimental Protocol & Ablations

- **Dataset & Preprocessing:** EuroSAT RGB (27,000 `64x64` Sentinel-2 patches across 10 classes). Raw CamelCase folder names are mapped to natural-language phrases (`AnnualCrop` -> `"annual crop land"`, `Highway` -> `"highway or road"`, `SeaLake` -> `"sea or lake"`, etc.). Images are resized to `224x224` (`BICUBIC`), center-cropped to `224`, and normalized with CLIP channel statistics `mean=(0.48145466, 0.4578275, 0.40821073)`, `std=(0.26862954, 0.26130258, 0.27577711)`.
- **Master Split (`split_seed=42`):** Stratified 60% train pool (`16,200`), 10% validation pool (`2,700`), 30% test split (`8,100`). Because every EuroSAT class count (2,000 / 2,500 / 3,000) yields exact integer counts under 60/10/30, stratification is exact. Note: Zhou et al.'s `split_zhou_EuroSAT.json` uses 13,500 / 5,400 / 8,100, so absolute numbers are not directly interchangeable with published tables on that split.
- **Nested Deterministic $k$-Shot Sampling:** For each seed $\in \{42, 123, 2026\}$, each class pool is permuted once via `np.random.default_rng(seed)` and truncated to $k \in \{1, 4, 8, 16\}$, guaranteeing $S_1 \subset S_4 \subset S_8 \subset S_{16}$ so few-shot curves isolate data scale rather than resampling noise.
- **Validation Protocol (`val_shots` Ablation):** Default evaluation uses strict few-shot validation (`val_shots: 4` -> $\min(k, 4)$ validation images per class), preventing large-validation leakage into hyperparameter or checkpoint selection. Passing `--full-val` runs the 2,700-image validation ablation (`*_fullval.json`). `train_coop.py` also logs `test_acc_last` (final-epoch accuracy with no validation selection, matching Zhou et al.'s reporting).
- **CoOp Schedule:** SGD (`lr=0.002`, `momentum=0.9`, `weight_decay=5e-4`), batch size `32` with Dassl's drop-last rule (retaining the single batch when $n < 32$), 1-epoch constant warmup at `1e-5` followed by `CosineAnnealingLR` for `50` ($k=1$), `100` ($k=4$), and `200` ($k \in \{8, 16\}$) epochs. Standard deviations are reported with `ddof=0` (matching Dassl's `parse_test_res.py`).
- **Cached-Feature Trade-off:** Visual features are extracted once and cached (`(27000, 512)`), making the full 3-seed sweep finish in minutes on a T4 GPU. This intentionally removes per-epoch random-resized-crop and flip augmentation used in the original CoOp codebase, which can increase overfitting at 200 epochs on 16-shot subsets; comparing `test_acc` (best-val) against `test_acc_last` directly quantifies this effect.

---

## 4. Results

*Run `bash scripts/run_all.sh` on a Colab T4 GPU to populate the tables below from `results/*.json`.*

### Table 1: Zero-Shot CLIP Prompt Sensitivity (`results/zeroshot.json`, $N_{\text{test}} = 8{,}100$)

| Prompt Template | Test Top-1 (%) | Worst Class (%) | Best Class (%) |
| :--- | :---: | :---: | :---: |
| `"{}"` | XX.XX | XX.XX | XX.XX |
| `"a photo of {}."` | XX.XX | XX.XX | XX.XX |
| `"a centered satellite photo of {}."` | XX.XX | XX.XX | XX.XX |
| `"a satellite image of {}."` | XX.XX | XX.XX | XX.XX |
| Embedding Ensemble (4 templates) | XX.XX | XX.XX | XX.XX |

### Table 2: Few-Shot Scaling on EuroSAT (`results/linear_probe.json`, `results/coop.json`, 3 seeds)

| Method | Validation Protocol | 1-shot | 4-shot | 8-shot | 16-shot |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Zero-Shot CLIP (`centered satellite`) | None | XX.XX | XX.XX | XX.XX | XX.XX |
| Linear Probe | Few-shot (`min(k, 4)`) | XX.XX +/- X.XX | XX.XX +/- X.XX | XX.XX +/- X.XX | XX.XX +/- X.XX |
| CoOp (best val) | Few-shot (`min(k, 4)`) | XX.XX +/- X.XX | XX.XX +/- X.XX | XX.XX +/- X.XX | XX.XX +/- X.XX |
| CoOp (last epoch) | None (Zhou et al.) | XX.XX +/- X.XX | XX.XX +/- X.XX | XX.XX +/- X.XX | XX.XX +/- X.XX |
| Linear Probe (`--full-val`) | Full val (2,700) | XX.XX +/- X.XX | XX.XX +/- X.XX | XX.XX +/- X.XX | XX.XX +/- X.XX |
| CoOp (`--full-val`) | Full val (2,700) | XX.XX +/- X.XX | XX.XX +/- X.XX | XX.XX +/- X.XX | XX.XX +/- X.XX |

### Table 3: Base-to-Novel Generalization (`results/base_to_novel.json`, 16-shot, 3 seeds)

| Method | Base (5 classes) (%) | Novel (5 classes) (%) | Harmonic Mean $H$ (%) |
| :--- | :---: | :---: | :---: |
| Zero-Shot CLIP (`centered satellite`) | XX.XX | XX.XX | XX.XX |
| CoOp (16-shot, $M=16$) | XX.XX +/- X.XX | XX.XX +/- X.XX | XX.XX |

### Table 4: Diagnostic Error Breakdown (`results/error_analysis.json`, 16-shot, seed 42, $N_{\text{test}} = 8{,}100$)

| Method | Test Top-1 (%) | Errors | Top Confused Pair (True -> Pred) | Resolved vs. ZS | Regressed vs. ZS | McNemar $\chi^2$ |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| Zero-Shot CLIP | XX.XX | XXXX | `ClassA -> ClassB (XXX)` | -- | -- | -- |
| Linear Probe | XX.XX | XXXX | `ClassA -> ClassB (XXX)` | +XXXX | -XXX | XXX.XX |
| CoOp | XX.XX | XXXX | `ClassA -> ClassB (XXX)` | +XXXX | -XXX | XXX.XX |

---

## 5. Reproduction Commands

### Local Verification (CPU, < 10 seconds, no dataset or weight downloads)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest tests -q
```

### Full Benchmark on Google Colab T4

Run all 5 cells in [`notebooks/run_experiments.ipynb`](notebooks/run_experiments.ipynb), or execute the single-command runner directly on a GPU machine:

```bash
bash scripts/run_all.sh
# Optional: skip the 2,700-image full-validation ablations
bash scripts/run_all.sh --skip-fullval
```

### Individual Experiment CLIs

```bash
python -m src.eval.zeroshot --config configs/default.yaml
python -m src.train.linear_probe --config configs/default.yaml
python -m src.train.linear_probe --config configs/default.yaml --full-val
python -m src.train.train_coop --config configs/default.yaml
python -m src.train.train_coop --config configs/default.yaml --full-val
python -m src.eval.base_to_novel --config configs/default.yaml
python -m src.eval.error_analysis --config configs/default.yaml --shots 16 --seed 42
python -m src.eval.plot_results --config configs/default.yaml
```

---

## 6. Failure Analysis & Diagnostic Artifacts

`src/eval/error_analysis.py` evaluates Zero-Shot CLIP, 16-shot Linear Probe, and 16-shot CoOp on the identical 8,100 test images and writes `results/error_analysis.json` containing:

- Raw and row-normalized $10 \times 10$ confusion matrices and ranked off-diagonal confused pairs (`most_confused_pairs`) for every method.
- Per-class accuracy deltas (`CoOp - Zero-Shot` and `CoOp - Linear Probe`) isolating which land-cover categories benefit most from prompt adaptation.
- Mutually exclusive 3-way Venn error counts and Edwards continuity-corrected McNemar $\chi^2$ statistics for paired significance testing (`CoOp vs. Zero-Shot`, `CoOp vs. Linear Probe`, `Linear Probe vs. Zero-Shot`).
- Top-12 highest-confidence misclassifications with global dataset indices and top-3 softmax probabilities.

`src/eval/plot_results.py` renders 300-DPI figures into `results/figures/` (override with `--output-dir figures`):

- `fewshot_curve.png`: Accuracy vs. shots (`1, 4, 8, 16`) with `mean +/- std` error bars and optional `--full-val` ablation overlays.
- `base_to_novel.png`: Grouped Base / Novel / Harmonic Mean bar comparison between Zero-Shot CLIP and 16-shot CoOp.
- `confusion_matrix.png` and `confusion_matrix_comparison.png`: Primary CoOp normalized confusion matrix and 3-panel side-by-side comparison across all three methods.
- `failure_cases.png`: $3 \times 4$ visual grid of the 12 highest-confidence misclassified Sentinel-2 patches annotated with true class, predicted class, and top-3 probabilities.

On EuroSAT RGB (`64x64`, 10 m/pixel), residual errors even after 16-shot adaptation are typically concentrated among spectrally and structurally adjacent land-cover classes—most notably `AnnualCrop` vs. `PermanentCrop` (phenological similarity without multi-temporal or NIR/SWIR bands), `HerbaceousVegetation` vs. `Pasture`, and narrow linear corridors (`Highway` vs. `River`). Base-to-Novel evaluation additionally exposes CoOp's base-class overfitting trade-off, where optimizing $V$ solely on the 5 base classes can depress novel-class accuracy relative to Zero-Shot CLIP despite large base-class gains.
