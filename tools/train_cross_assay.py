# -*- coding: utf-8 -*-
"""
train_cross_assay.py — CPU-parallel cross-assay training, ablation & metrics
============================================================================
Trains the ensemble-scorer net (1–K layer MLP, pure NumPy) on the ProteinGym
training matrix with **protein-level** 5-fold cross-validation. Metrics:

  * continuous : mean per-assay Spearman vs raw DMS_score
  * binary     : per-assay AUC, precision, recall, F1 (per-assay median split `yb`)

Windows-multiprocessing safe: worker processes receive only SMALL config dicts
(matrix PATH + hyperparameters); each worker loads the matrix itself via np.load
(avoids pickle corruption of multi-hundred-MB arrays).

Modes:
  default   : train one architecture on all 5 folds, compare vs baselines.
  --ablate  : grid over (n_hidden, hidden) on fold 0 only, unified metrics,
              writes data/ablation_report.json.

Run:
  python tools/train_cross_assay.py --n-hidden 2 --hidden 16 --processes 4
  python tools/train_cross_assay.py --ablate --processes 4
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
    return float(np.corrcoef(np.argsort(np.argsort(a)).astype(float),
                             np.argsort(np.argsort(b)).astype(float))[0, 1])


def auc_binary(score, yb):
    score = np.asarray(score, float); yb = np.asarray(yb, int)
    if len(np.unique(yb)) < 2 or len(yb) < 4:
        return float("nan")
    ranks = np.argsort(np.argsort(score, kind="stable")).astype(float) + 1
    pos = yb.sum(); neg = len(yb) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    return float((ranks[yb == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def prf_binary(score, yb, threshold=0.0):
    yb = np.asarray(yb, int)
    if yb.sum() == 0 or (len(yb) - yb.sum()) == 0:
        return float("nan"), float("nan"), float("nan")
    pred = (np.asarray(score, float) > threshold).astype(int)
    tp = int(((pred == 1) & (yb == 1)).sum())
    fp = int(((pred == 1) & (yb == 0)).sum())
    fn = int(((pred == 0) & (yb == 1)).sum())
    p = tp / (tp + fp) if (tp + fp) else float("nan")
    r = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * p * r / (p + r) if (p + r) and not np.isnan(p) and not np.isnan(r) else float("nan")
    return p, r, f1


def per_assay(fn, pred, labels, assay_ids):
    out = {}
    for aid in set(assay_ids.tolist()):
        m = assay_ids == aid
        out[int(aid)] = fn(pred[m], labels[m])
    return out


def nanmean(d: dict):
    v = [x for x in d.values() if not np.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


# --------------------------- scaling ---------------------------
def fit_scale(Xtr):
    med = np.nanmedian(Xtr, axis=0)
    mad = np.nanmedian(np.abs(Xtr - med), axis=0)
    scale = 1.4826 * mad
    scale = np.where(scale < 1e-9, 1.0, scale)   # near-constant -> z ~ 0
    return med, scale


def apply_scale(X, med, scale, zclip: float = 10.0):
    X = np.where(np.isnan(X), med, X)
    Z = (X - med) / scale
    return np.clip(Z, -zclip, zclip) if zclip else Z


# --------------------------- data loading (worker-side) ---------------------------
def load_matrix(matrix_path, max_rows: int = 0, seed: int = 0):
    """Load the training matrix; optional deterministic per-assay stratified sample.

    Uses memory-mapping (mmap_mode='r') so multiple worker processes share the
    same file-backed pages instead of each copying the full matrix into RAM —
    essential on small-memory machines (8 GB). Slicing/sampling materializes
    only the needed rows.
    """
    d = np.load(matrix_path, mmap_mode="r")
    X, y = d["X"], d["y"]
    yb = d["yb"] if "yb" in d else None
    raw, assay_ids, folds = d["raw_dms"], d["assay_id"], d["fold"]
    if max_rows and X.shape[0] > max_rows:
        frac = max_rows / X.shape[0]
        rng = np.random.default_rng(seed)
        keep = []
        for aid in sorted(set(assay_ids.tolist())):
            idx = np.where(assay_ids == aid)[0]
            nk = max(1, int(len(idx) * frac))
            keep.append(rng.choice(idx, size=nk, replace=False))
        keep = np.concatenate(keep)
        X = np.asarray(X[keep], np.float32); y = np.asarray(y[keep], np.float32)
        yb = np.asarray(yb[keep], np.int8) if yb is not None else None
        raw = np.asarray(raw[keep], np.float32)
        assay_ids = np.asarray(assay_ids[keep], np.int32)
        folds = np.asarray(folds[keep], np.int8)
    else:
        # keep X as the read-only memmap view (shared pages across workers)
        X = X  # noqa: PLW0127  (X stays a memmap; rows are copied on slicing)
        y = np.asarray(y, np.float32)
        yb = np.asarray(yb, np.int8) if yb is not None else None
        raw = np.asarray(raw, np.float32)
        assay_ids = np.asarray(assay_ids, np.int32)
        folds = np.asarray(folds, np.int8)
    return X, y, yb, raw, assay_ids, folds


# --------------------------- one fold ---------------------------
def train_eval_fold(cfg):
    X, y, yb, raw, assay_ids, row_fold = load_matrix(
        cfg["matrix"], cfg.get("max_rows", 0), cfg.get("seed", 0))
    fold = cfg["fold"]
    hidden, nens, epochs, lr, seed0 = (cfg["hidden"], cfg["ensembles"], cfg["epochs"],
                                       cfg["lr"], cfg["seed"])
    n_hidden = cfg.get("n_hidden", 1)
    batch = cfg.get("batch", 8192)
    use_binary = cfg.get("use_binary", False) and yb is not None
    tr = row_fold != fold
    te = ~tr
    Xtr, ytr = X[tr], y[tr]
    Xte, raw_te, a_te = X[te], raw[te], assay_ids[te]
    assert len(Xtr) > 0 and len(Xte) > 0, f"fold {fold}: empty split"

    med, scale = fit_scale(Xtr)
    Ztr = apply_scale(Xtr, med, scale)
    Zte = apply_scale(Xte, med, scale)

    rng = np.random.default_rng(1000 + int(fold))
    idx = rng.permutation(len(Ztr))
    n_val = max(1, int(0.1 * len(Ztr)))
    v_idx, t_idx = idx[:n_val], idx[n_val:]
    Ztr_v, ytr_v = Ztr[t_idx], ytr[t_idx]
    Zva, yva = Ztr[v_idx], ytr[v_idx]

    preds = np.zeros(len(Zte))
    nets = []
    for s in range(nens):
        net = EnsembleScorerNet(Ztr.shape[1], hidden=hidden, act="tanh",
                                seed=seed0 + s, n_hidden=n_hidden)
        net.train(Ztr_v, ytr_v, Z_val=Zva, y_val=yva, lr=lr, epochs=epochs,
                  weight_decay=0.02, batch=batch, patience=400, verbose=False)
        nets.append(net)
        preds += net.predict_score(Zte)
    preds /= nens

    save_path = cfg.get("save_model")
    if save_path:
        json.dump({
            "med": med.tolist(), "scale": scale.tolist(),
            "hidden": int(hidden), "n_hidden": int(n_hidden), "act": "tanh",
            "n_feats": int(X.shape[1]), "n_fold_samples": int(len(Ztr)),
            "weights": [n.export_weights() for n in nets],
        }, open(save_path, "w"))
        print(f"[fold {fold}] model saved -> {os.path.relpath(save_path, ROOT)}")

    res = {"fold": int(fold), "n_test": int(len(Zte)),
           "spearman": per_assay(spearman, preds, raw_te, a_te)}
    if use_binary:
        yb_te = yb[te]
        res["auc"] = per_assay(auc_binary, preds, yb_te, a_te)
        res["f1"] = per_assay(lambda s, l: prf_binary(s, l)[2], preds, yb_te, a_te)
    feats = X.shape[1]
    res["baseline_single"] = {j: per_assay(spearman, Zte[:, j], raw_te, a_te)
                              for j in range(feats)}
    res["baseline_avg"] = per_assay(spearman, Zte.mean(axis=1), raw_te, a_te)
    return res


# --------------------------- ablation ---------------------------
def run_ablation(args):
    grid = []
    for nh in args.layers:
        for h in args.widths:
            grid.append({"n_hidden": nh, "hidden": h})
    print(f"[ablate] grid {len(grid)} configs on fold 0; "
          f"processes={args.processes} (matrix={os.path.basename(args.matrix)})")
    results = []
    cfgs = [dict(matrix=args.matrix, max_rows=args.max_rows, fold=0,
                 ensembles=args.ensembles, epochs=args.epochs, lr=args.lr,
                 seed=args.seed, batch=args.batch, use_binary=True, **g)
            for g in grid]
    if args.processes > 1:
        with Pool(processes=args.processes) as pool:
            results = pool.map(train_eval_fold, cfgs)
    else:
        results = [train_eval_fold(c) for c in cfgs]

    rows = []
    for g, r in zip(grid, results):
        rows.append({"n_hidden": g["n_hidden"], "hidden": g["hidden"],
                     "spearman": nanmean(r["spearman"]),
                     "auc": nanmean(r.get("auc", {})),
                     "f1": nanmean(r.get("f1", {})),
                     "n_test": r["n_test"]})
    rows.sort(key=lambda r: (-(r["auc"] if not np.isnan(r["auc"]) else -1),
                             -(r["spearman"] if not np.isnan(r["spearman"]) else -1)))
    report = {"grid": rows, "best": rows[0] if rows else None}
    json.dump(report, open(os.path.join(ROOT, "data", "ablation_report.json"), "w"),
              indent=2)
    print("\n=== ablation on fold 0 (held-out proteins, per-assay means) ===")
    print(f"{'layers':>6} {'width':>6} {'Spearman':>9} {'AUC':>7} {'F1':>7}")
    for r in rows:
        print(f"{r['n_hidden']:>6} {r['hidden']:>6} {r['spearman']:>9.4f} "
              f"{r['auc']:>7.4f} {r['f1']:>7.4f}")
    print(f"[ablate] best: n_hidden={report['best']['n_hidden']} "
          f"hidden={report['best']['hidden']} "
          f"(Spearman={report['best']['spearman']:.4f} "
          f"AUC={report['best']['auc']:.4f} F1={report['best']['f1']:.4f})")
    print("[ablate] wrote data/ablation_report.json")
    return 0


# --------------------------- main ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default=os.path.join(ROOT, "data", "training_matrix.npz"))
    ap.add_argument("--hidden", type=int, default=12)
    ap.add_argument("--n-hidden", type=int, default=1)
    ap.add_argument("--ensembles", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=2500)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--processes", type=int, default=5)
    ap.add_argument("--max-rows", type=int, default=0,
                    help="cap total rows via per-assay stratified sampling "
                         "(for fast architecture scans; 0 = use all rows)")
    ap.add_argument("--ablate", action="store_true",
                    help="run architecture ablation on fold 0")
    ap.add_argument("--fold", type=int, default=None,
                    help="train a SINGLE fold as a standalone process "
                         "(avoids Windows multiprocessing spawn issues); "
                         "requires --tag to name the output")
    ap.add_argument("--tag", default=None,
                    help="output tag for single-fold mode "
                         "(writes data/single_{tag}.json)")
    ap.add_argument("--layers", type=int, nargs="*", default=[1, 2, 3, 4],
                    help="ablation: hidden-layer counts")
    ap.add_argument("--widths", type=int, nargs="*", default=[8, 16, 32],
                    help="ablation: hidden widths")
    ap.add_argument("--save-model", default=None,
                    help="also write per-fold model weights to this path "
                         "(used by final training; JSON {med,scale,weights,...})")
    args = ap.parse_args()

    if args.ablate:
        return run_ablation(args)

    if args.fold is not None:
        assert args.tag, "--fold requires --tag"
        X, y, yb, raw, assay_ids, folds = load_matrix(args.matrix, args.max_rows,
                                                      args.seed)
        cfg = dict(matrix=args.matrix, max_rows=args.max_rows, fold=args.fold,
                   hidden=args.hidden, n_hidden=args.n_hidden,
                   ensembles=args.ensembles, epochs=args.epochs, lr=args.lr,
                   seed=args.seed, batch=args.batch,
                   use_binary=yb is not None,
                   save_model=args.save_model)
        res = train_eval_fold(cfg)
        out = {"fold": args.fold, "tag": args.tag, "hidden": args.hidden,
               "n_hidden": args.n_hidden,
               "spearman_mean": nanmean(res["spearman"]),
               "auc_mean": nanmean(res.get("auc", {})),
               "f1_mean": nanmean(res.get("f1", {})),
               "n_test": res["n_test"],
               "per_assay": {str(k): v for k, v in res["spearman"].items()}}
        json.dump(out, open(os.path.join(ROOT, "data",
                                         f"single_{args.tag}_fold{args.fold}.json"),
                            "w"), indent=2)
        print(f"[single] fold={args.fold} tag={args.tag} "
              f"n_hidden={args.n_hidden} hidden={args.hidden} "
              f"Spearman={out['spearman_mean']:.4f} "
              f"AUC={out['auc_mean'] if out['auc_mean'] is not None else float('nan'):.4f} "
              f"F1={out['f1_mean'] if out['f1_mean'] is not None else float('nan'):.4f} "
              f"(n_test={res['n_test']})")
        return 0

    X, y, yb, raw, assay_ids, folds = load_matrix(args.matrix, args.max_rows, args.seed)
    print(f"[train] matrix {X.shape}; {len(set(assay_ids.tolist()))} assays; "
          f"folds {sorted(set(folds.tolist()))}; arch hidden={args.hidden} "
          f"n_hidden={args.n_hidden}")
    if args.max_rows and X.shape[0] >= args.max_rows:
        print(f"[train] (stratified sample active: {X.shape[0]} rows)")

    cfg_base = dict(matrix=args.matrix, max_rows=args.max_rows,
                    hidden=args.hidden, n_hidden=args.n_hidden,
                    ensembles=args.ensembles, epochs=args.epochs, lr=args.lr,
                    seed=args.seed, batch=args.batch, use_binary=yb is not None)
    cfgs = [dict(cfg_base, fold=f) for f in sorted(set(folds.tolist()))]
    t0 = time.time()
    if args.processes > 1 and len(cfgs) > 1:
        with Pool(processes=min(args.processes, len(cfgs))) as pool:
            results = pool.map(train_eval_fold, cfgs)
    else:
        results = [train_eval_fold(c) for c in cfgs]
    print(f"[train] folds done in {time.time()-t0:.0f}s")

    spear = {r["fold"]: nanmean(r["spearman"]) for r in results}
    auc = {r["fold"]: nanmean(r.get("auc", {})) for r in results}
    f1 = {r["fold"]: nanmean(r.get("f1", {})) for r in results}
    nf = X.shape[1]
    feat_means = []
    for j in range(nf):
        vals = [nanmean(r["baseline_single"][j]) for r in results]
        vals = [v for v in vals if not np.isnan(v)]
        feat_means.append(float(np.mean(vals)) if vals else float("nan"))
    feat_best = max(feat_means, default=float("nan"))
    avg_rho = np.mean([nanmean(r["baseline_avg"]) for r in results])

    report = {
        "n_rows": int(X.shape[0]), "n_features": int(X.shape[1]),
        "hidden": args.hidden, "n_hidden": args.n_hidden,
        "ensembles": args.ensembles, "epochs": args.epochs,
        "mean_per_assay_spearman_ensemble": float(np.mean(list(spear.values()))),
        "mean_per_assay_spearman_baseline_avg": float(avg_rho),
        "best_single_feature_mean": float(feat_best),
        "mean_per_assay_auc": float(np.mean(list(auc.values()))) if auc else None,
        "mean_per_assay_f1": float(np.mean(list(f1.values()))) if f1 else None,
        "per_fold": {str(r["fold"]): {"spearman": spear[r["fold"]],
                                      "auc": auc.get(r["fold"]),
                                      "f1": f1.get(r["fold"]),
                                      "n_test": r["n_test"]} for r in results},
        "per_assay_detail": {str(r["fold"]): {str(k): v
                                              for k, v in r["spearman"].items()}
                             for r in results},
    }
    json.dump(report, open(os.path.join(ROOT, "data", "cross_assay_report.json"), "w"),
              indent=2)
    print("\n=== cross-assay results (per-assay means) ===")
    print(f"  trained ensemble Spearman: {report['mean_per_assay_spearman_ensemble']:.4f}")
    print(f"  baseline equal-z average : {report['mean_per_assay_spearman_baseline_avg']:.4f}")
    print(f"  best single feature      : {report['best_single_feature_mean']:.4f}")
    if report["mean_per_assay_auc"] is not None:
        print(f"  binary AUC / F1          : {report['mean_per_assay_auc']:.4f} / "
              f"{report['mean_per_assay_f1']:.4f}")
    for f in sorted(spear):
        a = auc.get(f); fi = f1.get(f)
        print(f"    fold {f}: Spearman={spear[f]:.4f} AUC={a if a is None else round(a,4)} "
              f"F1={fi if fi is None else round(fi,4)}")
    print("[train] wrote data/cross_assay_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
