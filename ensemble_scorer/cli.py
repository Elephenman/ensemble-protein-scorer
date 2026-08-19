# -*- coding: utf-8 -*-
"""
cli.py — command line interface for ensemble_scorer
===================================================
Usage
-----
  # Phase 1: distill cheap intrinsic features -> expensive structure confidence
  enscore train  --candidates candidates.csv --pseudo-label iptm \
                 --out model.json --hidden 12 --scaler zscore --ensembles 3

  # Phase 2: fine-tune on experimental labels (EMSA binder 0/1 or -log10 Kd)
  enscore finetune --model model.json --candidates candidates.csv \
                 --label-col binder --out model2.json

  # Score new candidates
  enscore score --model model.json --candidates candidates.csv --out scores.csv

  # Rank (transparent cold-start or NN-assisted)
  enscore rank  --candidates candidates.csv [--model model.json] \
                 --mode weighted --weights weights.json --top-n 10 --out ranked.csv

  # Validate the ESM-naturalness feature against a public dataset
  enscore validate --dataset proteingym --dms dms.csv --nll nll.csv

  # Pose self-consistency: DockQ between a designed and a predicted complex
  enscore pose --designed designed.pdb --predicted predicted.cif [--threshold 0.23]

  # Controls calibration: ceiling/floor separation with a trained model
  enscore calibrate --model model.json --controls controls.csv [--min-sep 1.0]
"""
from __future__ import annotations
import argparse
import json
import math
import sys
import numpy as np

from . import schema
from .pipeline import (read_candidates_csv, EnsemblePipeline, composite_rank,
                       candidates_to_matrix, calibrate_controls)
from . import datasets


def _split_train_val(rows, val_frac, label_col=None, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(rows))
    rng.shuffle(idx)
    if label_col:
        # stratified-ish: just hold out a fraction
        pass
    n_val = int(len(idx) * val_frac)
    val = idx[:n_val]
    tr = idx[n_val:]
    return tr, val


def cmd_train(args):
    rows = read_candidates_csv(args.candidates)
    feats = schema.INTRINSIC_NAMES
    X = candidates_to_matrix(rows, feats)
    y = np.array([r.get(args.pseudo_label, np.nan) for r in rows], float)
    mask = ~np.isnan(y)
    if mask.sum() < 2:
        print(f"[train] pseudo-label '{args.pseudo_label}' has <2 values; "
              f"nothing to distill. Check your candidate table.", file=sys.stderr)
        return 1
    X, y = X[mask], y[mask]
    tr, va = _split_train_val(list(range(len(X))), args.val_frac)
    pipe = EnsemblePipeline(feats, hidden=args.hidden, act=args.act,
                            scaler_kind=args.scaler, n_ensembles=args.ensembles)
    pipe.train_phase1(X[tr], y[tr],
                      X_val=X[va] if len(va) else None,
                      y_val=y[va] if len(va) else None,
                      lr=args.lr, epochs=args.epochs,
                      weight_decay=args.weight_decay, batch=args.batch,
                      patience=args.patience, verbose=args.verbose)
    pipe.export(args.out)
    print(f"[train] Phase-1 distilled -> {args.out} "
          f"(n_train={len(tr)}, n_val={len(va)}, features={len(feats)})")
    return 0


def cmd_finetune(args):
    pipe = EnsemblePipeline.load(args.model)
    rows = read_candidates_csv(args.candidates)
    X = candidates_to_matrix(rows, pipe.feature_names)
    y = np.array([r.get(args.label_col, np.nan) for r in rows], float)
    mask = ~np.isnan(y)
    X, y = X[mask], y[mask]
    tr, va = _split_train_val(list(range(len(X))), args.val_frac)
    pipe.train_phase2(X[tr], y[tr],
                      X_val=X[va] if len(va) else None,
                      y_val=y[va] if len(va) else None,
                      lr=args.lr, epochs=args.epochs,
                      weight_decay=args.weight_decay, batch=args.batch,
                      patience=args.patience, verbose=args.verbose)
    pipe.export(args.out)
    print(f"[finetune] Phase-2 screening-reinforcement -> {args.out} "
          f"(temperature={pipe.temperature:.3f})")
    return 0


def cmd_score(args):
    pipe = EnsemblePipeline.load(args.model)
    rows = read_candidates_csv(args.candidates)
    X = candidates_to_matrix(rows, pipe.feature_names)
    s = pipe.score(X)
    if pipe.trained_phase2:
        p = pipe.predict_binder_prob(X)
        for i, r in enumerate(rows):
            r["ensemble_score"] = float(s[i])
            r["binder_prob"] = float(p[i])
    else:
        for i, r in enumerate(rows):
            r["ensemble_score"] = float(s[i])
    from .pipeline import write_candidates_csv
    write_candidates_csv(args.out, rows,
                         list(rows[0].keys()) + ["ensemble_score", "binder_prob"]
                         if "binder_prob" in rows[0] else list(rows[0].keys()))
    print(f"[score] wrote {args.out} ({len(rows)} rows)")
    return 0


def cmd_rank(args):
    rows = read_candidates_csv(args.candidates)
    ens = None
    if args.model:
        pipe = EnsemblePipeline.load(args.model)
        X = candidates_to_matrix(rows, pipe.feature_names)
        ens = pipe.score(X)
    weights = json.load(open(args.weights)) if args.weights else None
    out = composite_rank(rows, ensemble_score=ens, weights=weights,
                         mode=args.mode, objectives=args.objectives, top_n=args.top_n)
    from .pipeline import write_candidates_csv
    write_candidates_csv(args.out, out, list(out[0].keys()))
    print(f"[rank] mode={args.mode} -> {args.out} ({len(out)} rows)")
    for c in out[: (args.top_n or len(out))]:
        key = c.get("composite_score", c.get("pareto_rank", ""))
        print(f"  {c.get('name', c.get('variant','?')):<24} {key}")
    return 0


def cmd_validate(args):
    if args.dataset == "proteingym":
        ok = datasets.validate_proteingym(args.dms, args.nll, args.out)
        return 0 if ok else 1
    print(f"[validate] unknown dataset '{args.dataset}'", file=sys.stderr)
    return 1


def cmd_pose(args):
    """DockQ self-consistency between a designed and a predicted complex."""
    from .pose import compute_dockq, pose_gate
    r = compute_dockq(args.designed, args.predicted)
    pp = pose_gate(r["dockq"], args.threshold)
    print(f"fnat      = {r['fnat']:.4f}")
    print(f"i_rmsd    = {r['i_rmsd']:.3f} Å")
    print(f"l_rmsd    = {r['l_rmsd']:.3f} Å")
    print(f"dockq     = {r['dockq']:.4f}")
    print(f"chain_map = {r['chain_map']}")
    print(f"pose_pass = {pp}  (threshold {args.threshold})")
    if args.out:
        import json
        json.dump({**r, "pose_pass": pp, "threshold": args.threshold},
                  open(args.out, "w"), indent=2)
        print(f"[pose] wrote {args.out}")
    return 0 if pp else 1


def cmd_calibrate(args):
    """Score ceiling/floor controls with a trained model; report separation."""
    rows = read_candidates_csv(args.controls)
    pipe = EnsemblePipeline.load(args.model)
    report = calibrate_controls(pipe, rows, role_key=args.role_col)
    print(f"[calibrate] n_ceiling={report['n_ceiling']}  "
          f"n_floor={report['n_floor']}")
    print(f"            ceiling_mean={report['ceiling_mean']:.4f}  "
          f"floor_mean={report['floor_mean']:.4f}")
    print(f"            separation_z={report['separation_z']:.3f}  "
          f"({'OK' if (report['separation_z'] is not None and report['separation_z'] >= args.min_sep) else 'CHECK'})")
    if args.out:
        import json
        json.dump({k: v for k, v in report.items() if k != "controls"},
                  open(args.out, "w"), indent=2)
        print(f"[calibrate] wrote {args.out}")
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="enscore", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="Phase-1 pseudo-label distillation")
    t.add_argument("--candidates", required=True)
    t.add_argument("--pseudo-label", default="iptm")
    t.add_argument("--out", required=True)
    t.add_argument("--hidden", type=int, default=12)
    t.add_argument("--act", default="tanh")
    t.add_argument("--scaler", default="zscore", choices=["zscore", "robust"])
    t.add_argument("--ensembles", type=int, default=1)
    t.add_argument("--val-frac", type=float, default=0.25)
    t.add_argument("--lr", type=float, default=0.02)
    t.add_argument("--epochs", type=int, default=4000)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--patience", type=int, default=300)
    t.add_argument("--verbose", action="store_true")
    t.set_defaults(func=cmd_train)

    f = sub.add_parser("finetune", help="Phase-2 experimental-label fine-tune")
    f.add_argument("--model", required=True)
    f.add_argument("--candidates", required=True)
    f.add_argument("--label-col", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--val-frac", type=float, default=0.25)
    f.add_argument("--lr", type=float, default=0.01)
    f.add_argument("--epochs", type=int, default=3000)
    f.add_argument("--weight-decay", type=float, default=0.02)
    f.add_argument("--batch", type=int, default=8)
    f.add_argument("--patience", type=int, default=300)
    f.add_argument("--verbose", action="store_true")
    f.set_defaults(func=cmd_finetune)

    s = sub.add_parser("score", help="Score candidates with a trained model")
    s.add_argument("--model", required=True)
    s.add_argument("--candidates", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_score)

    r = sub.add_parser("rank", help="Rank candidates")
    r.add_argument("--candidates", required=True)
    r.add_argument("--model", default=None)
    r.add_argument("--mode", default="weighted", choices=["weighted", "pareto"])
    r.add_argument("--weights", default=None)
    r.add_argument("--objectives", nargs="*", default=None)
    r.add_argument("--top-n", type=int, default=None)
    r.add_argument("--out", required=True)
    r.set_defaults(func=cmd_rank)

    v = sub.add_parser("validate", help="Validate a feature on a public dataset")
    v.add_argument("--dataset", default="proteingym")
    v.add_argument("--dms", required=True, help="DMS experimental CSV")
    v.add_argument("--nll", required=True, help="ESM NLL (per-mutation) CSV")
    v.add_argument("--out", default=None)
    v.set_defaults(func=cmd_validate)

    pz = sub.add_parser("pose", help="DockQ self-consistency (designed vs predicted)")
    pz.add_argument("--designed", required=True, help="designed complex PDB/CIF")
    pz.add_argument("--predicted", required=True, help="seed-best predicted complex PDB/CIF")
    pz.add_argument("--threshold", type=float, default=0.23)
    pz.add_argument("--out", default=None)
    pz.set_defaults(func=cmd_pose)

    cl = sub.add_parser("calibrate", help="Controls calibration (ceiling/floor separation)")
    cl.add_argument("--model", required=True, help="trained model.json")
    cl.add_argument("--controls", required=True,
                    help="controls CSV with a 'role' column (ceiling|floor)")
    cl.add_argument("--role-col", default="role")
    cl.add_argument("--min-sep", type=float, default=1.0,
                    help="minimum acceptable separation_z (default 1.0)")
    cl.add_argument("--out", default=None)
    cl.set_defaults(func=cmd_calibrate)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
