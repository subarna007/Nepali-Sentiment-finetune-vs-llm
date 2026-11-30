"""Statistical analysis of the saved test-set predictions.

Reads results/*_predictions.csv (written by the three experiment scripts) and
reports, for every method and every pair of methods:
  - 95% bootstrap intervals for macro-F1 (percentile method, B resamples of the
    test set drawn with replacement; the same resamples are used for every
    method, so paired differences are computed on identical resamples);
  - McNemar's test on the 2x2 table of which tweets each method gets right
    (exact two-sided binomial test on the discordant pairs);
  - macro-F1 by tweet length (number of whitespace-separated tokens).

Usage:  python src/stats.py --results_dir results --n_boot 2000 --seed 42
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

METHODS = {
    "tfidf_logreg": "TF-IDF + logistic regression",
    "llm_qwen2_5_3b_instruct_0shot": "Qwen2.5-3B, zero-shot",
    "llm_qwen2_5_3b_instruct_2shot": "Qwen2.5-3B, 2 per class",
    "finetuned_xlm_roberta_base": "XLM-RoBERTa, fine-tuned",
}
PAIRS = [
    ("finetuned_xlm_roberta_base", "tfidf_logreg"),
    ("tfidf_logreg", "llm_qwen2_5_3b_instruct_2shot"),
    ("llm_qwen2_5_3b_instruct_2shot", "llm_qwen2_5_3b_instruct_0shot"),
    ("finetuned_xlm_roberta_base", "llm_qwen2_5_3b_instruct_2shot"),
]
LENGTH_BINS = [(1, 10), (11, 20), (21, 40), (41, 10_000)]


def macro_f1(y, p):
    return f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    preds = {k: pd.read_csv(os.path.join(args.results_dir, f"{k}_predictions.csv"))
             for k in METHODS}
    ref = preds["tfidf_logreg"]
    for k, df in preds.items():          # every method must be scored on the same tweets
        assert (df["text"] == ref["text"]).all() and (df["label"] == ref["label"]).all(), k
    y = ref["label"].to_numpy()
    n = len(y)
    p = {k: df["pred"].to_numpy() for k, df in preds.items()}

    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, n, size=(args.n_boot, n))
    boot = {k: np.array([macro_f1(y[i], p[k][i]) for i in idx]) for k in METHODS}

    out = {"n_test": int(n), "n_boot": args.n_boot, "seed": args.seed,
           "methods": {}, "pairs": [], "length": {}}
    for k, name in METHODS.items():
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        out["methods"][k] = {"name": name, "macro_f1": macro_f1(y, p[k]),
                             "ci95": [float(lo), float(hi)]}

    for a, b in PAIRS:
        diff = boot[a] - boot[b]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        ra, rb = p[a] == y, p[b] == y
        only_a, only_b = int((ra & ~rb).sum()), int((~ra & rb).sum())
        pval = binomtest(only_a, only_a + only_b, 0.5).pvalue
        out["pairs"].append({"a": a, "b": b,
                             "delta_macro_f1": macro_f1(y, p[a]) - macro_f1(y, p[b]),
                             "ci95": [float(lo), float(hi)], "only_a_right": only_a,
                             "only_b_right": only_b, "mcnemar_exact_p": float(pval)})

    words = ref["text"].str.split().str.len().to_numpy()
    for lo, hi in LENGTH_BINS:
        m = (words >= lo) & (words <= hi)
        label = f"{lo}-{hi}" if hi < 10_000 else f">{lo - 1}"
        out["length"][label] = {"n": int(m.sum()),
                                **{k: macro_f1(y[m], p[k][m]) for k in METHODS}}

    with open(os.path.join(args.results_dir, "stats.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    print(f"Test tweets: {n}; bootstrap resamples: {args.n_boot}; seed {args.seed}\n")
    for k, r in out["methods"].items():
        print(f"{r['name']:<30} macro-F1 {r['macro_f1']:.3f}  95% CI {r['ci95'][0]:.3f}-{r['ci95'][1]:.3f}")
    print()
    for r in out["pairs"]:
        print(f"{METHODS[r['a']]} vs {METHODS[r['b']]}: delta {r['delta_macro_f1']:.3f} "
              f"(95% CI {r['ci95'][0]:.3f}-{r['ci95'][1]:.3f}); only A right {r['only_a_right']}, "
              f"only B right {r['only_b_right']}; McNemar exact p = {r['mcnemar_exact_p']:.1e}")
    print()
    for b, r in out["length"].items():
        print(f"{b:>6} words (n={r['n']}): " +
              ", ".join(f"{METHODS[k].split(',')[0]} {r[k]:.3f}" for k in METHODS))


if __name__ == "__main__":
    main()
