# -*- coding: utf-8 -*-
"""
dna_binding_eval.py — DNA-binding discrimination evaluation (ssDNA-relevant)
============================================================================
Trains and evaluates a sequence-feature classifier on the **PDB14189** dataset
(7,129 DNA-binding vs 7,060 non-binding proteins; classic DNA-binding-protein
prediction benchmark). Uses the SAME sequence-quality feature family as the
ProteinGym fitness model (amino-acid composition + hydrophobic/charge/polar
fractions + LCP + homopolymer + length), so the DNA-binding capability probe is
consistent with the rest of the ensemble system.

Why this matters for the project: the PprI GAF ssDNA activation switch must
discriminate ON (specific ssDNA S1/S2) from OFF (non-specific). A model that
cannot separate DNA-binding from non-binding proteins at sequence level cannot
be trusted to separate binding from non-binding in the switch. This module is
that capability probe; it reports AUC / precision / recall / F1 under 5-fold
cross-validation, plus the ablation "composition-only vs full features".

Run:  python tools/dna_binding_eval.py [--processes 5]
Outputs: data/dna_binding_report.json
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
from ensemble_scorer import sequence as seqmod      # noqa: E402

AAS = "ACDEFGHIKLMNPQRSTVWY"
_HYD = {"I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "W": -0.9,
        "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8, "Y": -1.3, "P": -1.6, "H": -3.2,
        "D": -3.5, "E": -3.5, "Q": -3.5, "N": -3.5, "K": -3.9, "R": -4.5}
_CHG = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1}
_VOL = {"G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1, "P": 112.7,
        "N": 114.1, "T": 116.1, "E": 138.4, "V": 140.0, "Q": 143.8, "H": 153.2,
        "M": 162.9, "I": 166.7, "L": 166.7, "K": 168.6, "R": 173.4, "F": 189.9,
        "Y": 193.6, "W": 227.8}
_POL = {"R": 52.0, "N": 63.0, "D": 65.0, "Q": 68.0, "E": 65.0, "H": 73.0,
        "S": 57.0, "T": 66.0, "Y": 55.0, "K": 49.0, "W": 13.0, "A": 0.0,
        "G": 0.0, "I": 0.0, "L": 0.0, "P": 0.0, "F": 0.0, "M": 1.4, "C": 1.5, "V": 0.0}
_AAMAP = {a: i for i, a in enumerate(AAS)}


def load_fasta(path: str):
    seqs = []
    cur = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                cur = []
            else:
                cur.append(line.upper())
        if cur:
            seqs.append("".join(cur))
    return seqs


def featurize_seq(seq: str, with_composition: bool = True):
    """Sequence-level features: 20-dim composition + global properties."""
    f = []
    if with_composition:
        counts = np.zeros(20)
        for c in seq:
            if c in _AAMAP:
                counts[_AAMAP[c]] += 1
        fracs = counts / max(len(seq), 1)
        f += fracs.tolist()
    n = len(seq)
    hyd = np.mean([_HYD.get(c, 0.0) for c in seq]) if n else 0.0
    chg = np.mean([_CHG.get(c, 0.0) for c in seq]) if n else 0.0
    vol = np.mean([_VOL.get(c, 0.0) for c in seq]) / 100.0 if n else 0.0
    pol = np.mean([_POL.get(c, 0.0) for c in seq]) / 100.0 if n else 0.0
    pos = sum(1 for c in seq if c in "KR") / n if n else 0.0   # cation density
    neg = sum(1 for c in seq if c in "DE") / n if n else 0.0
    arom = sum(1 for c in seq if c in "FWY") / n if n else 0.0
    f += [hyd, chg, vol, pol, pos, neg, arom,
          float(seqmod.lcp_score(seq)),
          float(seqmod.max_homopolymer(seq)) / 10.0,
          float(np.log1p(n))]
    return f


FEATURES_BASE = [f"aa_{a}" for a in AAS]
FEATURES_GLOBAL = ["hyd", "chg", "vol", "pol", "pos_frac", "neg_frac",
                   "arom_frac", "lcp", "max_homo/10", "log_len"]
FEATURES_ALL = FEATURES_BASE + FEATURES_GLOBAL
FEATURES_GLOBAL_ONLY = FEATURES_GLOBAL


def auc_binary(score, yb):
    yb = np.asarray(yb, int)
    if len(np.unique(yb)) < 2 or len(yb) < 4:
        return float("nan")
    ranks = np.argsort(np.argsort(score, kind="stable")).astype(float) + 1
    pos = yb.sum(); neg = len(yb) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    return float((ranks[yb == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def prf_binary(score, yb, threshold=0.5):
    yb = np.asarray(yb, int)
    p = 1.0 / (1.0 + np.exp(-np.asarray(score, float)))
    pred = (p > threshold).astype(int)
    tp = int(((pred == 1) & (yb == 1)).sum()); fp = int(((pred == 1) & (yb == 0)).sum())
    fn = int(((pred == 0) & (yb == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) and not np.isnan(prec) and not np.isnan(rec) else float("nan")
    return prec, rec, f1


def run_fold(cfg):
    tr, te = cfg["tr"], cfg["te"]
    X, y = cfg["X"], cfg["y"]
    hidden, n_hidden, epochs, lr, seed0, batch = (cfg["hidden"], cfg["n_hidden"],
                                                  cfg["epochs"], cfg["lr"],
                                                  cfg["seed"], cfg["batch"])
    Xtr, ytr = X[tr], y[tr]
    med = np.median(Xtr, axis=0); mad = 1.4826 * np.median(np.abs(Xtr - med), axis=0)
    scale = np.where(mad < 1e-9, 1.0, mad)
    Ztr = np.clip((Xtr - med) / scale, -10, 10)
    Zte = np.clip((X[te] - med) / scale, -10, 10)
    # small val split for early stopping
    rng = np.random.default_rng(7 + cfg["fold"])
    idx = rng.permutation(len(Ztr))
    nv = max(1, int(0.1 * len(Ztr)))
    v, t = idx[:nv], idx[nv:]
    preds = np.zeros(len(Zte))
    for s in range(3):
        net = EnsembleScorerNet(Ztr.shape[1], hidden=hidden, act="tanh",
                                seed=seed0 + s, n_hidden=n_hidden)
        net.train(Ztr[t], ytr[t], Z_val=Ztr[v], y_val=ytr[v], loss="bce",
                  lr=lr, epochs=epochs, weight_decay=0.02, batch=batch,
                  patience=300, verbose=False)
        preds += net.predict_score(Zte)
    preds /= 3
    yte = y[te]
    return {"auc": auc_binary(preds, yte),
            "prf": prf_binary(preds, yte)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", default=os.path.join(ROOT, "data", "dna_PDB14189_P.txt"))
    ap.add_argument("--neg", default=os.path.join(ROOT, "data", "dna_PDB14189_N.txt"))
    ap.add_argument("--min-len", type=int, default=50)
    ap.add_argument("--max-len", type=int, default=1000)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--n-hidden", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--processes", type=int, default=5)
    args = ap.parse_args()

    pos = [s for s in load_fasta(args.pos)
           if args.min_len <= len(s) <= args.max_len]
    neg = [s for s in load_fasta(args.neg)
           if args.min_len <= len(s) <= args.max_len]
    print(f"[dna] positives={len(pos)} negatives={len(neg)}")
    # balance negative subsample to positives (keep all positives)
    rng = np.random.default_rng(0)
    if len(neg) > len(pos):
        neg = list(rng.choice(neg, size=len(pos), replace=False))
    seqs = pos + neg
    y = np.array([1] * len(pos) + [0] * len(neg), np.int8)

    X_all = np.array([featurize_seq(s, True) for s in seqs], np.float32)
    X_glob = np.array([featurize_seq(s, False) for s in seqs], np.float32)

    folds = np.arange(len(y)) % 5
    rng.shuffle(folds)  # deterministic shuffle for balanced folds

    def cv(X):
        cfgs = [dict(X=X, y=y, tr=folds != f, te=folds == f, fold=f,
                     hidden=args.hidden, n_hidden=args.n_hidden,
                     epochs=args.epochs, lr=args.lr, batch=args.batch, seed=0)
                for f in range(5)]
        if args.processes > 1:
            with Pool(args.processes) as pool:
                return pool.map(run_fold, cfgs)
        return [run_fold(c) for c in cfgs]

    t0 = time.time()
    res_full = cv(X_all)
    res_glob = cv(X_glob)
    print(f"[dna] CV done in {time.time()-t0:.0f}s")

    def summ(res):
        aucs = [r["auc"] for r in res]
        precs = [r["prf"][0] for r in res]
        recs = [r["prf"][1] for r in res]
        f1s = [r["prf"][2] for r in res]
        return {"auc": float(np.mean(aucs)), "precision": float(np.mean(precs)),
                "recall": float(np.mean(recs)), "f1": float(np.mean(f1s))}

    report = {
        "dataset": "PDB14189 (DNA-binding protein prediction)",
        "n_positive": len(pos), "n_negative": len(neg),
        "features_full": len(FEATURES_ALL),
        "full_features": summ(res_full),
        "global_only": summ(res_glob),
    }
    json.dump(report, open(os.path.join(ROOT, "data", "dna_binding_report.json"), "w"),
              indent=2)
    print("\n=== DNA-binding discrimination (5-fold CV, per-fold mean) ===")
    for name, r in [("full features", report["full_features"]),
                    ("global-only   ", report["global_only"])]:
        print(f"  {name}: AUC={r['auc']:.4f}  precision={r['precision']:.4f}  "
              f"recall={r['recall']:.4f}  F1={r['f1']:.4f}")
    print("[dna] wrote data/dna_binding_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
