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

All numbers below are from a full Google Colab T4 sweep on the 8,100-image EuroSAT test split (`results/*.json`).

### Table 1: Zero-Shot CLIP Prompt Sensitivity (`results/zeroshot.json`, $N_{\text{test}} = 8{,}100$)

| Prompt Template | Test Top-1 (%) | Worst Class (%) | Best Class (%) |
| :--- | :---: | :---: | :---: |
| `"{}"` | 46.63 | 0.33 (`herbaceous vegetation`) | 94.56 (`sea or lake`) |
| `"a photo of {}."` | 41.06 | 0.17 (`pasture land`) | 85.22 (`residential buildings`) |
| `"a centered satellite photo of {}."` | **47.78** | 6.67 (`herbaceous vegetation`) | 95.56 (`residential buildings`) |
| `"a satellite image of {}."` | 47.74 | 0.33 (`herbaceous vegetation`) | 95.22 (`residential buildings`) |
| Embedding Ensemble (4 templates) | 45.42 | 0.78 (`herbaceous vegetation`) | 94.44 (`residential buildings`) |

### Table 2: Few-Shot Scaling on EuroSAT (`results/linear_probe.json`, `results/coop.json`, 3 seeds)

| Method | Validation Protocol | 1-shot | 4-shot | 8-shot | 16-shot |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Zero-Shot CLIP (`centered satellite`) | None | 47.78 | 47.78 | 47.78 | 47.78 |
| Linear Probe | Few-shot (`min(k, 4)`) | 49.23 ± 3.94 | **72.72 ± 4.42** | **81.91 ± 1.59** | 82.52 ± 3.18 |
| CoOp (best val) | Few-shot (`min(k, 4)`) | 52.32 ± 0.71 | 71.52 ± 5.00 | 77.88 ± 1.64 | 83.41 ± 1.36 |
| CoOp (last epoch) | None (Zhou et al.) | **55.81 ± 6.42** | 70.83 ± 4.97 | 80.02 ± 2.42 | **84.50 ± 0.51** |
| Linear Probe (`--full-val`) | Full val (2,700) | 52.15 ± 4.75 | 72.72 ± 4.42 | 81.91 ± 1.59 | **85.52 ± 0.28** |
| CoOp (`--full-val`) | Full val (2,700) | **60.12 ± 1.03** | 72.14 ± 4.59 | 80.38 ± 2.12 | 84.62 ± 0.57 |

### Table 3: Base-to-Novel Generalization (`results/base_to_novel.json`, 16-shot, 3 seeds)

| Method | Base (5 classes) (%) | Novel (5 classes) (%) | Harmonic Mean $H$ (%) |
| :--- | :---: | :---: | :---: |
| Zero-Shot CLIP (`centered satellite`) | 57.12 | **63.05** | 59.94 |
| CoOp (16-shot, $M=16$) | **90.61 ± 0.29** | 56.91 ± 4.93 | **69.91** |

### Table 4: Diagnostic Error Breakdown (`results/error_analysis.json`, 16-shot, seed 42, $N_{\text{test}} = 8{,}100$)

| Method | Test Top-1 (%) | Errors | Top Confused Pair (True -> Pred) | Resolved vs. ZS | Regressed vs. ZS | McNemar $\chi^2$ |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| Zero-Shot CLIP | 47.78 | 4,230 | `sea or lake -> highway or road (637)` | -- | -- | -- |
| Linear Probe (`C=1.0`) | 78.21 | 1,765 | `forest -> sea or lake (162)` | +3,040 | -575 | 1679.47 |
| CoOp | **84.46** | **1,259** | `forest -> herbaceous vegetation (73)` | +3,279 | -308 | 2459.13 |

### Key Findings

- **1-Shot CoOp vs. Linear Probe:** In the ultra-low-data regime ($k=1$, 10 training images total), CoOp outperforms linear probing under every validation protocol: **52.32 ± 0.71%** vs. **49.23 ± 3.94%** under strict few-shot validation (+3.09 pp, 5.5x lower variance), **55.81 ± 6.42%** at last epoch, and **60.12 ± 1.03%** vs. **52.15 ± 4.75%** under `--full-val` (+7.97 pp). Logistic regression must fit 5,130 classifier weights from 10 points, whereas CoOp preserves CLIP's frozen class-name text geometry and adapts only 16 shared context vectors. At $k \in \{4, 8\}$ linear probing catches up, and at $k=16$ with reliable regularization selection (`--full-val`, `C=100.0`), linear probing (**85.52 ± 0.28%**) slightly edges out cached-feature CoOp (**84.62 ± 0.57%**), reflecting the absence of per-epoch random crop/flip augmentation in cached-feature training.
- **Strict Few-Shot Validation (`val_shots=4`) vs. `--full-val` Ablation:** Selecting hyperparameters or checkpoints on $\min(k, 4)$ validation images per class introduces substantial model-selection noise. At $k=1$ (10 validation images, accuracy quantized to 10% increments), few-shot validation triggers premature CoOp stopping (epochs 3, 3, 20), losing **-7.80 pp** vs. `--full-val` (52.32% vs. 60.12%) and **-3.49 pp** vs. simply taking the final annealed epoch (55.81%). For 16-shot linear probing on seed 42, a tie at 80.0% validation accuracy selects `C=1.0` (78.21% test) instead of `C=100.0` (85.15% test), reducing 3-seed mean from 85.52 ± 0.28% to 82.52 ± 3.18%. At $k \in \{8, 16\}$, CoOp's last-epoch model (80.02%, 84.50%) nearly matches `--full-val` (80.38%, 84.62%) with zero validation overhead, empirically justifying Zhou et al.'s last-epoch protocol.
- **Base-to-Novel Overfitting Trade-off:** Training 16-shot CoOp on the 5 base classes lifts Base accuracy by **+33.49 pp** (57.12% -> 90.61 ± 0.29%) and raises Harmonic Mean $H$ by **+9.97 pp** (59.94% -> 69.91%), but degrades unseen Novel accuracy by **-6.14 pp** (63.05% -> 56.91 ± 4.93%). Per-seed checkpoint epochs expose the mechanism directly: `seed=2026` (`best_epoch=17`) preserves Novel accuracy at **63.33%** ($H = 74.49\%$), `seed=123` (`best_epoch=30`) drops to **56.03%** ($H = 69.36\%$), and `seed=42` (`best_epoch=199`) overfits most severely to **51.36%** ($H = 65.50\%$) despite identical ~90.4% Base accuracy.
- **Zero-Shot Prompt Sensitivity & Domain Shift:** Satellite-specific phrasing (`"a centered satellite photo of {}."`, 47.78%; `"a satellite image of {}."`, 47.74%) beats generic `"a photo of {}."` (41.06%) by **+6.72 pp**. Averaging all four templates into the embedding ensemble drops accuracy to 45.42% because generic prompts dilute satellite context. Without adaptation, Zero-Shot collapses on `herbaceous vegetation land` (6.67%), `sea or lake` (12.00%, 70.8% misclassified as `highway or road`), and `permanent crop land` (13.33%), all of which jump by +57.7 to +77.1 pp under 16-shot CoOp.
- **Paired Statistical Significance (McNemar's Test, 16-shot, seed 42):** On the identical 8,100 test images, CoOp resolves 3,279 Zero-Shot errors while introducing 308 regressions (net +2,971; Edwards continuity-corrected $\chi^2 = 2459.13$, $p \ll 10^{-100}$). Against the 16-shot Linear Probe on seed 42 (`C=1.0`), CoOp resolves 819 errors with 313 regressions (net +506; $\chi^2 = 225.29$, $p \ll 10^{-50}$), with largest per-class gains on `forest` (+25.22 pp), `annual crop land` (+13.33 pp), and `pasture land` (+13.33 pp). Across all three methods, 3,231 samples are universally correct, 702 remain universally misclassified, and 488 are solved exclusively by CoOp (vs. 249 Linear-Probe-only and 244 Zero-Shot-only).

![Few-Shot Accuracy Curve](results/figures/fewshot_curve.png)
![Base-to-Novel Generalization](results/figures/base_to_novel.png)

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

Observed residual errors after 16-shot CoOp adaptation (1,259 / 8,100 test samples, seed 42) concentrate sharply along spectrally and geometrically adjacent land-cover boundaries in 10 m/pixel RGB imagery:

- **Vegetation and crop confusion:** The top three off-diagonal pairs for 16-shot CoOp are `forest -> herbaceous vegetation land` (73 errors, 8.1%), `permanent crop land -> annual crop land` (68 errors, 9.1%), and `herbaceous vegetation land -> forest` (60 errors, 6.7%). `permanent crop land` remains the lowest-accuracy class overall (71.07%), reflecting phenological ambiguity in single-date RGB patches without NIR/SWIR or multi-temporal channels.
- **High-confidence linear-corridor failures:** Of CoOp's top five highest-confidence misclassifications (99.94%--100.0% softmax probability under CLIP's $\exp(s) \approx 100$ logit scale), three are `river -> highway or road` (narrow linear corridors at `64x64` resolution) and two are `permanent crop land -> herbaceous vegetation land`.
- **Shared error structure:** Of the 946 test images misclassified by both Linear Probe and CoOp, 704 (74.4%) receive the exact same wrong class prediction, indicating that remaining errors are dominated by frozen ViT-B/16 visual feature overlap rather than prompt-optimization noise.

![Confusion Matrix Comparison](results/figures/confusion_matrix_comparison.png)
![Highest-Confidence Failure Cases](results/figures/failure_cases.png)
