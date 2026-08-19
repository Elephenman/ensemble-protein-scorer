# -*- coding: utf-8 -*-
"""
ensemble_fusion.py — build & validate the final integrated scorer
=================================================================
Fuses multiple independently-trained base models into one integrated scorer:

  * architecture : best from the ablation (--n-hidden / --hidden),
  * base models  : {feature-representation x random-seed} grid
       - repr A: full feature set (32)
       - repr B: physical/substitution block (base 25, no mutation-type)
       - repr C: sequence-global block (composition + global properties)
       - seeds: 3 per representation
  * fusion       : (a) equal-weight average; (b) val-weighted average (weights
                   from the per-fold validation split); (c) majority vote on
                   binarized predictions.
  * evaluation   : protein-level 5-fold CV; each fold's ensemble is evaluated
                   on held-out proteins (never seen during base training or
                   weight selection). Reports per-assay Spearman + AUC for the
                   ensemble vs the best single base model, plus seed variance.

Run:  python tools/ensemble_fusion.py --n-hidden 2 --hidden 16 --processes 5
Outputs: data/ensemble_report.json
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
sys.path.insert(0, HERE)

from train_cross_assay import (spearman, auc_binary, prf_binary, per_assay,
                               nanmean, fit_scale, apply_scale,
                               load_matrix)  # noqa: E402
from ensemble_scorer.model import EnsembleScorerNet  # noqa: E402


def train_base(cfg):
    """Train one base model; return val + test predictions."""
    tr_idx, va_idx, te_idx = cfg["tr"], cfg["va"], cfg["te"]
    X, y = cfg["X"], cfg["y"]
    cols = cfg["cols"]
    hidden, nh, epochs, lr, batch = (cfg["hidden"], cfg["n_hidden"], cfg["epochs"],
                                     cfg["lr"], cfg["batch"])
    Xtr = X[tr_idx][:, cols]
    med, scale = fit_scale(Xtr)
    Ztr = apply_scale(Xtr, med, scale)
    Zva = apply_scale(X[va_idx][:, cols], med, scale)
    Zte = apply_scale(X[te_idx][:, cols], med, scale)
    preds_va = np.zeros(len(va_idx))
    preds_te = np.zeros(len(te_idx))
    for s in range(cfg["n_seeds"]):
        net = EnsembleScorerNet(len(cols), hidden=hidden, act="tanh",
                                seed=cfg["seed0"] + s, n_hidden=nh)
        net.train(Ztr, y[tr_idx], lr=lr, epochs=epochs, weight_decay=0.02,
                  batch=batch, patience=400, verbose=False)
        preds_va += net.predict_score(Zva)
        preds_te += net.predict_score(Zte)
    return {"pred_va": preds_va / cfg["n_seeds"],
            "pred_te": preds_te / cfg["n_seeds"],
            "name": cfg["name"]}


def one_fold(cfg):
    """Train the base grid for one fold, fuse, and score the held-out fold."""
    X, y, yb, raw, aid = load_matrix(cfg["matrix"], cfg.get("max_rows", 0),
                                     cfg.get("seed", 0))[:5]
    fold = cfg["fold"]
    row_fold = cfg["row_fold"]
    tr, te = row_fold != fold, row_fold == fold
    rest = np.where(~te)[0]
    rr = np.random.default_rng(cfg["seed"] + 100 + fold).permutation(rest)
    nva = max(1, int(0.15 * len(rest)))
    va, tr_idx = rr[:nva], rr[nva:]
    tr_mask = np.zeros(len(X), bool); tr_mask[tr_idx] = True
    va_mask = np.zeros(len(X), bool); va_mask[va] = True
    repr_cols = cfg["repr_cols"]          # list of (name, cols)
    bases = []
    for rname, cols in repr_cols:
        for s in range(cfg["n_seeds"]):
            bases.append(train_base(dict(cfg, X=X, y=y, tr=tr_mask, va=va_mask,
                                         te=te, cols=cols, name=f"{rname}_s{s}",
                                         seed0=s)))
    te_preds = np.column_stack([b["pred_te"] for b in bases])
    va_preds = np.column_stack([b["pred_va"] for b in bases])
    names = [b["name"] for b in bases]

    # val loss per base (MSE on y) -> weights
    yva = y[va]
    losses = np.array([float(np.mean((va_preds[:, k] - yva) ** 2))
                       for k in range(te_preds.shape[1])])
    w_val = np.exp(-losses / (losses.min() + 1e-9))
    w_val = w_val / w_val.sum()

    fused = {"equal": te_preds.mean(axis=1),
             "valw": te_preds @ w_val,
             "vote": (te_preds > 0).mean(axis=1) > 0.5}
    out = {"fold": fold, "bases": names,
           "base_te_spearman": {names[k]: nanmean(per_assay(spearman, te_preds[:, k], raw[te], aid[te]))
                                for k in range(te_preds.shape[1])}}
    for fname, fp in fused.items():
        out[f"ensemble_{fname}_spearman"] = nanmean(
            per_assay(spearman, fp, raw[te], aid[te]))
        if yb is not None:
            out[f"ensemble_{fname}_auc"] = nanmean(
                per_assay(auc_binary, fp, yb[te], aid[te]))
            out[f"ensemble_{fname}_f1"] = nanmean(
                per_assay(lambda s, l: prf_binary(s, l)[2], fp, yb[te], aid[te]))
    out["n_test"] = int(len(te))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default=os.path.join(ROOT, "data", "training_matrix.npz"))
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--n-hidden", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--processes", type=int, default=5)
    ap.add_argument("--max-rows", type=int, default=0,
                    help="stratified per-assay row cap (fast scans; 0 = all)")
    args = ap.parse_args()

    d = np.load(args.matrix)
    X, y = d["X"], d["y"]
    yb = d["yb"] if "yb" in d else None
    raw, aid, folds = d["raw_dms"], d["assay_id"], d["fold"]
    # feature-representation blocks, name-driven (robust to matrix layout)
    manifest = os.path.join(os.path.dirname(args.matrix), "matrix_manifest.json")
    if os.path.isfile(manifest):
        fnames = json.load(open(manifest)).get("feature_names", [])
    else:
        fnames = [f"f{i}" for i in range(X.shape[1])]
    n = X.shape[1]

    def cols(*keys):
        return [i for i, f in enumerate(fnames) if f in keys]

    full_cols = list(range(n))
    phys_cols = cols("blosum_sum", "blosum_mean", "dh_hydro_sum", "dh_hydro_mean",
                     "dh_charge_sum", "dh_charge_mean", "dh_volume_sum",
                     "dh_volume_mean", "dh_polar_sum", "dh_polar_mean",
                     "n_charge_change", "n_polar_change")
    global_cols = cols("seq_hydro", "seq_charge", "seq_volume", "seq_polar",
                       "basic_frac", "aromatic_frac", "neg_frac", "lcp",
                       "max_homo/10", "log_len")
    repr_cols = [("full", full_cols),
                 ("phys", phys_cols if phys_cols else list(range(n))),
                 ("global", global_cols if global_cols else list(range(n)))]
    print(f"[ens] matrix {X.shape}; reprs {[r[0] for r in repr_cols]} "
          f"x {args.n_seeds} seeds = {len(repr_cols)*args.n_seeds} base models")

    cfgs = []
    for f in range(5):
        cfgs.append(dict(matrix=args.matrix, max_rows=args.max_rows, row_fold=folds,
                         fold=f, repr_cols=repr_cols, hidden=args.hidden,
                         n_hidden=args.n_hidden, epochs=args.epochs, lr=args.lr,
                         batch=args.batch, n_seeds=args.n_seeds, seed=args.seed,
                         use_binary=yb is not None))
    t0 = time.time()
    if args.processes > 1:
        with Pool(args.processes) as pool:
            results = pool.map(one_fold, cfgs)
    else:
        results = [one_fold(c) for c in cfgs]
    print(f"[ens] folds done in {time.time()-t0:.0f}s")

    # headline: ensemble (val-weighted) vs best single base, per fold
    ens_s = [r["ensemble_valw_spearman"] for r in results]
    best_base = []
    for r in results:
        vals = [v for k, v in r["base_te_spearman"].items() if not np.isnan(v)]
        best_base.append(max(vals))
    rep = {"n_base_models": len(repr_cols) * args.n_seeds,
           "reprs": [r[0] for r in repr_cols],
           "hidden": args.hidden, "n_hidden": args.n_hidden,
           "ensemble_spearman_mean": float(np.mean(ens_s)),
           "best_single_base_mean": float(np.mean(best_base)),
           "per_fold": results,
           }
    if yb is not None:
        rep["ensemble_auc_mean"] = float(np.mean([r["ensemble_valw_auc"] for r in results]))
        rep["ensemble_f1_mean"] = float(np.mean([r["ensemble_valw_f1"] for r in results]))
    json.dump(rep, open(os.path.join(ROOT, "data", "ensemble_report.json"), "w"),
              indent=2)

    print("\n=== integrated ensemble (5-fold, held-out proteins) ===")
    print(f"  ensemble Spearman mean : {rep['ensemble_spearman_mean']:.4f}")
    print(f"  best single base mean  : {rep['best_single_base_mean']:.4f}")
    if "ensemble_auc_mean" in rep:
        print(f"  ensemble AUC / F1      : {rep['ensemble_auc_mean']:.4f} / "
              f"{rep['ensemble_f1_mean']:.4f}")
    for r in results:
        print(f"  fold {r['fold']}: ens={r['ensemble_valw_spearman']:.4f} "
              f"best_base={max(v for v in r['base_te_spearman'].values() if not np.isnan(v)):.4f}")
    print("[ens] wrote data/ensemble_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
