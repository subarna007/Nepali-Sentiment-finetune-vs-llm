#!/usr/bin/env bash
# Re-run for the paper review: XLM-RoBERTa with three seeds on the paper's split.
# Kaggle: GPU T4, Internet on (data and model come from the Hugging Face Hub).
set -euo pipefail
pip install -q -r requirements.txt
for s in 42 1 2; do
  python src/train_transformer.py --model xlm-roberta-base --seed $s --split_seed 42 --out_dir results/seeds/seed$s
done
mkdir -p /kaggle/working/nepali && cp -r results/seeds /kaggle/working/nepali/
python - <<'PY'
import json, glob
for f in sorted(glob.glob("results/seeds/seed*/finetuned_*.json")):
    d = json.load(open(f)); print(f, "macro_f1", d.get("macro_f1"), "acc", d.get("accuracy"))
PY
echo NEPALI_DONE
