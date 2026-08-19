# -*- coding: utf-8 -*-
"""
synthetic_demo.py — self-contained end-to-end demo (no project data, no network)
================================================================================
Generates a synthetic design cohort at PER-DESIGN resolution (each RFdiffusion /
LigandMPNN design is its own candidate, with its own intrinsic features), then:

  1) Phase 1 — distill cheap intrinsic features -> AF3-style ipTM (pseudo-label)
  2) Feature-importance (interpretable weights)
  3) Phase 2 — screening reinforcement on synthetic EMSA binder labels
  4) Composite ranking + uncertainty (active-learning) report

Run:  python examples/synthetic_demo.py
"""
from __future__ import annotations
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ensemble_scorer import (schema, EnsemblePipeline, composite_rank,
                             candidates_to_matrix, write_candidates_csv)

rng = np.random.default_rng(7)
N_DESIGNS = 60
VARIANTS = ["WT", "A3", "B", "BCONS"]


def make_cohort():
    """Synthetic but biologically-motivated cohort.
    Ground-truth 'ipTM' depends on: stability (foldx), electrostatics (apbs),
    naturalness (esm), and specificity (ligand conf). Positives (B/BCONS) get
    higher truth; negatives (WT/A3) lower. Per-design noise makes it a real
    learning problem."""
    cands = []
    for i in range(N_DESIGNS):
        v = rng.choice(VARIANTS)
        if v in ("B", "BCONS"):
            base = 0.82
            fold = rng.normal(-3.0 if v == "BCONS" else -2.0, 0.6)
            apbs = rng.normal(-95.0, 4.0)
            apbs_dd = rng.normal(4.0, 1.0)         # abolished non-specific
            esm = rng.normal(0.6, 0.3)
            lig = rng.normal(0.7, 0.15)
            binder = 1.0
        else:
            base = 0.45
            fold = rng.normal(1.0, 0.8)
            apbs = rng.normal(-90.0, 5.0)
            apbs_dd = rng.normal(0.0, 1.0)
            esm = rng.normal(0.0, 0.4)
            lig = rng.normal(0.3, 0.2)
            binder = 0.0
        truth = base + 0.15 * esm + 0.10 * (-fold) + 0.10 * (-apbs / 100.0) + 0.10 * lig
        truth = float(np.clip(truth + rng.normal(0, 0.05), 0.05, 0.98))
        cands.append({
            "name": f"{v}_d{i:03d}",
            "variant": v,
            "foldx_ddg": float(fold),
            "apbs_dg_bind": float(apbs),
            "apbs_dddg_bind": float(apbs_dd),
            "esm_naturalness": float(esm),
            "ligmpnn_ligconf": float(lig),
            "rfdiff_conf": float(rng.normal(0.6, 0.2)),
            "rfdiff_scrmsd": float(rng.normal(2.0, 1.0)),
            "iptm": truth,
            "plddt_avg": truth * 90.0,
            "_binder": binder,
        })
    return cands


def main():
    cands = make_cohort()
    feats = schema.INTRINSIC_NAMES
    X = candidates_to_matrix(cands, feats)
    y = np.array([c["iptm"] for c in cands], float)

    print(f"=== Synthetic cohort: {len(cands)} per-design candidates ===\n")

    print("=== Phase 1 — distill intrinsic -> ipTM (pseudo-label) ===")
    pipe = EnsemblePipeline(feats, hidden=12, act="tanh", scaler_kind="zscore",
                            n_ensembles=3, seed=0)
    pipe.train_phase1(X, y, lr=0.02, epochs=4000, weight_decay=0.01,
                      batch=16, patience=400, verbose=False)
    pred = pipe.score(X)
    r2 = 1 - np.sum((pred - y) ** 2) / np.sum((y - y.mean()) ** 2)
    print(f"  in-sample R²={r2:.3f}, Pearson r={np.corrcoef(pred, y)[0, 1]:.3f}")

    print("\n=== Feature importance (ensemble-averaged, |effective weight|) ===")
    imp = pipe.feature_importance()
    for k in sorted(imp, key=lambda k: -abs(imp[k])):
        print(f"  {k:<18} {imp[k]:+.4f}")

    print("\n=== Phase 2 — screening reinforcement (synthetic EMSA binder) ===")
    y_exp = np.array([c["_binder"] for c in cands], float)
    pipe.train_phase2(X, y_exp, lr=0.01, epochs=3000, weight_decay=0.02,
                      batch=16, patience=400, verbose=False)
    prob = pipe.predict_binder_prob(X)
    print(f"  temperature={pipe.temperature:.3f}")
    order = np.argsort(-prob)
    for i in order[:6]:
        c = cands[i]
        print(f"  {c['name']:<12} P(binder)={prob[i]:.3f}  truth_binder={c['_binder']:.0f}")

    print("\n=== Composite ranking (weighted, cold-start explainable) ===")
    weights = {"foldx_ddg": 0.3, "apbs_dg_bind": 0.2, "apbs_dddg_bind": 0.2,
               "esm_naturalness": 0.2, "ligmpnn_ligconf": 0.1, "__ensemble__": 0.5}
    ranked = composite_rank(cands, ensemble_score=pipe.score(X), weights=weights,
                            mode="weighted", top_n=8)
    for c in ranked:
        print(f"  {c['name']:<12} composite={c['composite_score']:+.3f} "
              f"ens={c['ensemble_score']:+.3f}")

    # save demo outputs
    out = os.path.join(HERE, "demo_candidates.csv")
    write_candidates_csv(out, cands,
                         list(cands[0].keys()))
    mdl = os.path.join(HERE, "demo_model.json")
    pipe.export(mdl)
    print(f"\n[demo] wrote {out} and {mdl}")


if __name__ == "__main__":
    main()
