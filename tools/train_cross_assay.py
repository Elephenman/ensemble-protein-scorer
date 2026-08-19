# -*- coding: utf-8 -*-
"""
train_cross_assay.py — CPU parallel 5-fold cross-assay training & evaluation
============================================================================
Trains the ensemble-scorer net (1-2 layer MLP, pure NumPy) to predict
per-assay-normalized fitness from sequence-derived features, with **protein-
level** 5-fold cross-validation (no mutation of the same protein in both
train and test). Reports per-assay Spearman vs the raw experimental DMS score.

Baselines reported for the same test rows:
  * each single feature (rank by feature within assay),
  * feature-averaged z (equal-weight ensemble, no training),
so we can prove the trained ensemble adds value over any single score and over
an unweighted combination. All compute is CPU; folds run in parallel processes.

Run:  python tools/train_cross_assay.py [--folds 5] [--hidden 12] [--ensembles 3]
Outputs: data/cross_assay_report.json (+ printed table)
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from ensemble_scorer.model import EnsembleScorerNet  # noqa: E402


# --------------------------- metrics ---------------------------
def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 4 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def per_assay_spearman(pred, raw, assay_ids):
    out = {}
    for aid in sorted(set(assay_ids.tolist())):
        m = assay_ids == aid
        out[int(aid)] = spearman(pred[m], raw[m])
    return out


# --------------------------- scaling / impute ---------------------------
def fit_scale(Xtr):
    med = np.nanmedian(Xtr, axis=0)
    mad = np.nanmedian(np.abs(Xtr - med), axis=0)
    scale = 1.4826 * mad + 1e-9
    return med, scale


def apply_scale(X, med, scale):
    X = np.where(np.isnan(X), med, X)
    return (X - med) / scale


# --------------------------- one fold ---------------------------
def train_eval_fold(cfg):
    fold = cfg["fold"]
    X, y, raw, assay_ids = cfg["X"], cfg["y"], cfg["raw"], cfg["assay_id"]
    row_fold = cfg["row_fold"]
    hidden, nens, epochs, lr, seed0 = (cfg["hidden"], cfg["ensembles"], cfg["epochs"],
                                       cfg["lr"], cfg["seed"])
    tr = row_fold != fold
    te = ~tr
    Xtr, ytr = X[tr], y[tr]
    Xte, raw_te, a_te = X[te], raw[te], assay_ids[te]
    assert len(Xtr) > 0 and len(Xte) > 0, f"fold {fold}: empty split"

    med, scale = fit_scale(Xtr)
    Ztr = apply_scale(Xtr, med, scale)
    Zte = apply_scale(Xte, med, scale)

    # hold out 10% of train rows as a per-fold val split for early stopping
    rng = np.random.default_rng(1000 + int(fold))
    idx = rng.permutation(len(Ztr))
    n_val = max(1, int(0.1 * len(Ztr)))
    v_idx, t_idx = idx[:n_val], idx[n_val:]
    Ztr_v, ytr_v = Ztr[t_idx], ytr[t_idx]
    Zva, yva = Ztr[v_idx], ytr[v_idx]

    # ---- trained ensemble (k seeds) ----
    preds = np.zeros(len(Zte))
    for s in range(nens):
        net = EnsembleScorerNet(Ztr.shape[1], hidden=hidden, act="tanh",
                                seed=seed0 + s)
        net.train(Ztr_v, ytr_v, Z_val=Zva, y_val=yva, lr=lr, epochs=epochs,
                  weight_decay=0.02, batch=4096, patience=400, verbose=False)
        preds += net.predict_score(Zte)
    preds /= nens

    # ---- baselines ----
    feats = cfg["X"].shape[1]
    single = {}
    for j in range(feats):
        single[j] = per_assay_spearman(Zte[:, j], raw_te, a_te)
    # unweighted average of oriented z (higher=better for all features here)
    zavg = Zte.mean(axis=1)
    base_avg = per_assay_spearman(zavg, raw_te, a_te)

    return {"fold": int(fold),
            "ensemble": per_assay_spearman(preds, raw_te, a_te),
            "baseline_avg": base_avg,
            "baseline_single": single,
            "n_test": int(len(Zte))}


def mean_rho(d: dict):
    v = [x for x in d.values() if not np.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default=os.path.join(ROOT, "data", "training_matrix.npz"))
    ap.add_argument("--hidden", type=int, default=12)
    ap.add_argument("--ensembles", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=2500)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--processes", type=int, default=5)
    args = ap.parse_args()

    d = np.load(args.matrix)
    X, y, raw = d["X"], d["y"], d["raw_dms"]
    assay_ids, folds = d["assay_id"], d["fold"]
    print(f"[train] matrix {X.shape} rows x {X.shape[1]} features; "
          f"{len(set(assay_ids.tolist()))} assays; folds {sorted(set(folds.tolist()))}")

    cfg_base = dict(X=X, y=y, raw=raw, assay_id=assay_ids, row_fold=folds,
                    hidden=args.hidden, ensembles=args.ensembles,
                    epochs=args.epochs, lr=args.lr, seed=args.seed)
    cfgs = [dict(cfg_base, fold=f) for f in sorted(set(folds.tolist()))]

    t0 = time.time()
    if args.processes > 1 and len(cfgs) > 1:
        with Pool(processes=min(args.processes, len(cfgs))) as pool:
            results = pool.map(train_eval_fold, cfgs)
    else:
        results = [train_eval_fold(c) for c in cfgs]
    print(f"[train] folds done in {time.time()-t0:.0f}s")

    ens_rho = {r["fold"]: mean_rho(r["ensemble"]) for r in results}
    avg_rho = {r["fold"]: mean_rho(r["baseline_avg"]) for r in results}
    # single-feature best mean over folds
    nf = X.shape[1]
    feat_best = {}
    for j in range(nf):
        vals = []
        for r in results:
            v = mean_rho(r["baseline_single"][j])
            if not np.isnan(v):
                vals.append(v)
        feat_best[j] = float(np.mean(vals)) if vals else float("nan")

    # assemble per-assay detail for the report
    per_assay = {}
    for r in results:
        for aid, rho in r["ensemble"].items():
            per_assay[str(aid)] = rho

    report = {
        "n_rows": int(X.shape[0]), "n_features": int(X.shape[1]),
        "hidden": args.hidden, "ensembles": args.ensembles, "epochs": args.epochs,
        "mean_per_assay_spearman_ensemble": float(np.mean(list(ens_rho.values()))),
        "mean_per_assay_spearman_baseline_avg": float(np.mean(list(avg_rho.values()))),
        "best_single_feature_mean": float(np.nanmax(list(feat_best.values()))),
        "best_single_feature_idx": int(np.nanargmax(list(feat_best.values()))),
        "per_fold": {str(r["fold"]): {"ensemble": ens_rho[r["fold"]],
                                      "baseline_avg": avg_rho[r["fold"]],
                                      "n_test": r["n_test"]} for r in results},
        "feature_spearman_mean": {str(j): feat_best[j] for j in range(nf)},
        "n_assays_ge_0_3": int(sum(1 for v in per_assay.values() if not np.isnan(v) and v >= 0.3)),
        "n_assays_ge_0_5": int(sum(1 for v in per_assay.values() if not np.isnan(v) and v >= 0.5)),
    }
    json.dump(report, open(os.path.join(ROOT, "data", "cross_assay_report.json"), "w"),
              indent=2)

    print("\n=== cross-assay results (per-assay Spearman, mean over folds) ===")
    print(f"  trained ensemble        : {report['mean_per_assay_spearman_ensemble']:.4f}")
    print(f"  baseline equal-z average: {report['mean_per_assay_spearman_baseline_avg']:.4f}")
    print(f"  best single feature     : {report['best_single_feature_mean']:.4f} "
          f"(feature idx {report['best_single_feature_idx']})")
    print(f"  assays >=0.3 / >=0.5    : {report['n_assays_ge_0_3']} / {report['n_assays_ge_0_5']}")
    print("  per fold:")
    for f in sorted(ens_rho):
        print(f"    fold {f}: ensemble={ens_rho[f]:.4f} baseline_avg={avg_rho[f]:.4f}")
    print(f"[train] wrote data/cross_assay_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
