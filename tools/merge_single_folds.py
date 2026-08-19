# -*- coding: utf-8 -*-
"""
merge_single_folds.py — merge single-fold results into a full cross-assay report
===============================================================================
The single-fold mode (train_cross_assay.py --fold N --tag X) writes one JSON per
fold: data/single_X_foldN.json. This script merges the five fold JSONs into the
standard data/cross_assay_report.json schema (per_fold + per_assay_detail +
means + baselines), so downstream consumers (eval_dna_subset.py) work unchanged.

Run:  python tools/merge_single_folds.py --tag final --n-features 35 \
        --baseline-avg 0.1173 --best-single 0.1973
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def nanmean(vals):
    v = [x for x in vals if x is not None and not np.isnan(x)]
    return float(np.mean(v)) if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-features", type=int, default=35)
    ap.add_argument("--baseline-avg", type=float, default=None)
    ap.add_argument("--best-single", type=float, default=None)
    ap.add_argument("--n-rows", type=int, default=None)
    args = ap.parse_args()

    folds = []
    for f in range(5):
        p = os.path.join(ROOT, "data", f"single_{args.tag}_fold{f}.json")
        if not os.path.isfile(p):
            print(f"[merge] missing {p}")
            return 1
        folds.append(json.load(open(p)))

    spear = {r["fold"]: r["spearman_mean"] for r in folds}
    auc = {r["fold"]: r.get("auc_mean") for r in folds}
    f1 = {r["fold"]: r.get("f1_mean") for r in folds}
    detail = {str(r["fold"]): {str(k): v for k, v in r.get("per_assay", {}).items()}
              for r in folds}

    report = {
        "n_rows": args.n_rows,
        "n_features": args.n_features,
        "hidden": folds[0]["hidden"],
        "n_hidden": folds[0]["n_hidden"],
        "ensembles": 3,
        "mean_per_assay_spearman_ensemble": float(np.mean(list(spear.values()))),
        "mean_per_assay_spearman_baseline_avg": args.baseline_avg,
        "best_single_feature_mean": args.best_single,
        "mean_per_assay_auc": float(np.mean([a for a in auc.values()
                                             if a is not None])),
        "mean_per_assay_f1": float(np.mean([a for a in f1.values()
                                            if a is not None])),
        "per_fold": {str(r["fold"]): {"spearman": spear[r["fold"]],
                                      "auc": auc[r["fold"]],
                                      "f1": f1[r["fold"]],
                                      "n_test": r["n_test"]} for r in folds},
        "per_assay_detail": detail,
        "merged_from": f"single_{args.tag}_fold0..4.json",
    }
    json.dump(report, open(os.path.join(ROOT, "data", "cross_assay_report.json"), "w"),
              indent=2)
    print("=== merged cross-assay report ===")
    print(f"  ensemble Spearman mean: {report['mean_per_assay_spearman_ensemble']:.4f}")
    for f in sorted(spear):
        print(f"    fold {f}: Spearman={spear[f]:.4f} AUC={auc[f]} F1={f1[f]}")
    print(f"[merge] wrote data/cross_assay_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
