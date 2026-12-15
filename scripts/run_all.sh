#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python3}"
CONFIG="${CONFIG:-configs/default.yaml}"
SKIP_FULLVAL=0

for arg in "$@"; do
  case "$arg" in
    --skip-fullval) SKIP_FULLVAL=1 ;;
    *) echo "Unknown argument: $arg" >&2; exit 1 ;;
  esac
done

echo "[1/8] Zero-shot CLIP evaluation"
"$PYTHON" -m src.eval.zeroshot --config "$CONFIG"

echo "[2/8] Linear probe (few-shot validation: min(k, val_shots))"
"$PYTHON" -m src.train.linear_probe --config "$CONFIG"

if [ "$SKIP_FULLVAL" -eq 0 ]; then
  echo "[3/8] Linear probe (full-validation ablation)"
  "$PYTHON" -m src.train.linear_probe --config "$CONFIG" --full-val
else
  echo "[3/8] Skipping linear probe full-validation ablation"
fi

echo "[4/8] CoOp training (few-shot validation: min(k, val_shots))"
"$PYTHON" -m src.train.train_coop --config "$CONFIG"

if [ "$SKIP_FULLVAL" -eq 0 ]; then
  echo "[5/8] CoOp training (full-validation ablation)"
  "$PYTHON" -m src.train.train_coop --config "$CONFIG" --full-val
else
  echo "[5/8] Skipping CoOp full-validation ablation"
fi

echo "[6/8] Base-to-novel generalization (16-shot, 5 base / 5 novel)"
"$PYTHON" -m src.eval.base_to_novel --config "$CONFIG"

echo "[7/8] Failure diagnostics and 3-way error analysis"
"$PYTHON" -m src.eval.error_analysis --config "$CONFIG" --shots 16 --seed 42

echo "[8/8] Generating 300-DPI figures"
"$PYTHON" -m src.eval.plot_results --config "$CONFIG"

echo "Done. Results saved under results/ and figures under results/figures/."
