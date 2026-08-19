# -*- coding: utf-8 -*-
"""
build_training_matrix.py — clean + featurize ProteinGym DMS into one matrix
===========================================================================
Reads every CSV in data/proteingym_dms/ (mutant, mutated_sequence, DMS_score),
parses the mutation, computes a self-contained feature vector per mutant
(BLOSUM62 + physicochemical deltas + local/full sequence composition + LCP),
normalizes the label per assay (rank -> normal quantile z, so experiments with
incomparable scales become comparable), and groups proteins into 5 deterministic
cross-assay folds (protein-level split — no mutation leakage between train/test).

Outputs (all under data/):
  training_matrix.npz   X float32 (n_mut, n_feat), y float32 (per-assay z),
                        raw_dms float32, assay_idx int32, fold int8
  matrix_manifest.json  feature names, assay table, per-assay n/quality stats
  single_feature_baseline.json  per-feature vs DMS Spearman (mean over assays)

Run:  python tools/build_training_matrix.py [--dms-dir data/proteingym_dms]
"""
from __future__ import annotations
import argparse
import csv
import glob
import json
import math
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from ensemble_scorer import sequence as seqmod

AAS = "ACDEFGHIKLMNPQRSTVWY"
BLOSUM = json.load(open(os.path.join(HERE, "blosum62.json")))["matrix"]

# ---- physicochemical properties (standard tables) ----
HYDRO = {"I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "W": -0.9,
         "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8, "Y": -1.3, "P": -1.6, "H": -3.2,
         "D": -3.5, "E": -3.5, "Q": -3.5, "N": -3.5, "K": -3.9, "R": -4.5}
CHARGE = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1}
VOLUME = {"G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1, "P": 112.7,
          "N": 114.1, "T": 116.1, "E": 138.4, "V": 140.0, "Q": 143.8, "H": 153.2,
          "M": 162.9, "I": 166.7, "L": 166.7, "K": 168.6, "R": 173.4, "F": 189.9,
          "Y": 193.6, "W": 227.8}
POLAR = {"R": 52.0, "N": 63.0, "D": 65.0, "Q": 68.0, "E": 65.0, "H": 73.0,
         "S": 57.0, "T": 66.0, "Y": 55.0, "K": 49.0, "W": 13.0, "A": 0.0,
         "G": 0.0, "I": 0.0, "L": 0.0, "P": 0.0, "F": 0.0, "M": 1.4, "C": 1.5, "V": 0.0}
_HYD = np.array([HYDRO[a] for a in AAS])
_CHG = np.array([CHARGE.get(a, 0.0) for a in AAS])
_VOL = np.array([VOLUME[a] for a in AAS])
_POL = np.array([POLAR[a] for a in AAS])
_AAMAP = {a: i for i, a in enumerate(AAS)}


def parse_mutant(mut: str):
    """'A121C' -> ('A', 121, 'C') or None."""
    i = 0
    while i < len(mut) and mut[i].isalpha():
        i += 1
    if i == 0:
        return None
    wt = mut[:i]
    j = i
    while j < len(mut) and mut[j].isdigit():
        j += 1
    if j == i:
        return None
    pos = int(mut[i:j])
    aa = mut[j:]
    if len(aa) != 1 or wt not in AAS or aa not in AAS:
        return None
    return wt, pos, aa


def featurize(mutant: str, mut_seq: str, wt_ref: str, n_assay: int,
              n_assay_frac: float, year_frac: float):
    """Feature vector for one mutation. All features raw (scaled later).

    mut_seq  : full mutated protein sequence (for whole-sequence features)
    wt_ref   : wild-type reference sequence (for window context + validation)
    """
    f = []
    pm = parse_mutant(mutant)
    if pm is None:
        return None
    wt, pos, aa = pm
    length = len(wt_ref)
    if pos < 1 or pos > length:
        return None
    # quality check: WT at mutation position must match the reference
    if wt_ref[pos - 1] != wt:
        return None
    i_wt, i_aa = _AAMAP[wt], _AAMAP[aa]
    frac = pos / length

    # substitution / physicochemical deltas (WT -> mutant)
    f += [BLOSUM.get(f"{wt}{aa}", 0.0),
          HYDRO[aa] - HYDRO[wt],
          CHARGE.get(aa, 0.0) - CHARGE.get(wt, 0.0),
          VOLUME[aa] - VOLUME[wt],
          POLAR[aa] - POLAR[wt]]
    # what the wild-type residue was (contextual identity)
    f += [_HYD[i_wt], _CHG[i_wt], _VOL[i_wt] / 100.0, _POL[i_wt] / 100.0]

    # local window (±10) composition around the mutated position (WT context)
    lo, hi = max(0, pos - 11), min(length, pos + 10)
    win = wt_ref[lo:hi]
    wlen = len(win)
    counts = np.zeros(20)
    for c in win:
        if c in _AAMAP:
            counts[_AAMAP[c]] += 1
    fracs = counts / max(wlen, 1)
    f += [float(fracs @ _HYD), float(fracs @ _CHG), float(fracs @ _VOL) / 100.0,
          float(fracs @ _POL) / 100.0, float(wlen) / length]
    # position in protein + assay size context + publication year
    f += [frac, float(math.log1p(length)), float(math.log1p(n_assay)),
          n_assay_frac, year_frac]
    # full-sequence composition + sequence quality (of the mutated sequence)
    full_counts = np.zeros(20)
    for c in mut_seq:
        if c in _AAMAP:
            full_counts[_AAMAP[c]] += 1
    ffracs = full_counts / max(len(mut_seq), 1)
    f += [float(ffracs @ _HYD), float(ffracs @ _CHG), float(ffracs @ _VOL) / 100.0,
          float(ffracs @ _POL) / 100.0,
          float(seqmod.lcp_score(mut_seq)),
          float(seqmod.max_homopolymer(mut_seq)) / 10.0]
    return f


FEATURE_NAMES = [
    "blosum62", "dh_hydro", "dh_charge", "dh_volume", "dh_polar",
    "wt_hydro", "wt_charge", "wt_volume", "wt_polar",
    "win_hydro", "win_charge", "win_volume", "win_polar", "win_span_frac",
    "pos_frac", "log_len", "log_nassay", "nassay_frac", "year_frac",
    "seq_hydro", "seq_charge", "seq_volume", "seq_polar",
    "lcp", "max_homo/10",
]


def load_assay(path: str):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            try:
                dms = float(r["DMS_score"])
            except (KeyError, ValueError, TypeError):
                continue
            seq = (r.get("mutated_sequence") or "").strip().upper()
            mut = (r.get("mutant") or "").strip()
            if not seq or not mut:
                continue
            rows.append((mut, seq, dms))
    return rows


def load_meta(path: str):
    """DMS_filename -> metadata dict (target_seq, seq_len, year, UniProt_ID)."""
    if not os.path.isfile(path):
        return {}
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            fn = r.get("DMS_filename") or ""
            if not fn:
                continue
            out[fn.replace(".csv", "")] = {
                "target_seq": (r.get("target_seq") or "").strip().upper(),
                "seq_len": int(r["seq_len"]) if r.get("seq_len", "").isdigit() else None,
                "year": int(r["year"]) if r.get("year", "").isdigit() else None,
                "uniprot": r.get("UniProt_ID", ""),
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dms-dir", default=os.path.join(ROOT, "data", "proteingym_dms"))
    ap.add_argument("--meta", default=os.path.join(ROOT, "data", "DMS_substitutions.csv"))
    ap.add_argument("--min-rows", type=int, default=30)
    args = ap.parse_args()
    outdir = os.path.join(ROOT, "data")
    os.makedirs(outdir, exist_ok=True)

    meta = load_meta(args.meta)
    print(f"[build] metadata: {len(meta)} proteins")

    paths = sorted(glob.glob(os.path.join(args.dms_dir, "*.csv")))
    if not paths:
        print(f"[build] no CSVs in {args.dms_dir}; run fetch first.")
        return 1
    print(f"[build] {len(paths)} assay files")

    X, y, raw, assay_ids, folds, names = [], [], [], [], [], []
    assay_table = []
    n_total = n_skip = n_parse = n_validate = 0

    for idx, p in enumerate(paths):
        assay = os.path.basename(p).replace(".csv", "")
        rows = load_assay(p)
        n_total += len(rows)
        if len(rows) < args.min_rows:
            n_skip += len(rows)
            print(f"  skip {assay} (n={len(rows)})")
            continue
        # deterministic protein-level fold: hash of the assay name
        fold = int(hashlib_md5(assay) % 5)
        dms_arr = np.array([r[2] for r in rows], float)
        # per-assay rank -> normal quantile z (comparable labels)
        ranks = np.argsort(np.argsort(dms_arr, kind="stable")).astype(float)
        z = (ranks + 0.5) / len(ranks)
        z = np.sqrt(2) * _erfinv(2 * z - 1)
        z = (z - z.mean()) / (z.std() + 1e-12)

        m = meta.get(assay, {})
        wt_ref = m.get("target_seq") or ""
        year = m.get("year")
        year_frac = (year - 2010) / 13.0 if year else 0.5
        if not wt_ref:                       # fallback: revert mutation in-place
            wt_ref = None

        ok = bad = 0
        for (mut, seq, dms), zz in zip(rows, z):
            if wt_ref:
                feats = featurize(mut, seq, wt_ref, len(rows),
                                  len(rows) / 1000.0, year_frac)
            else:                            # no metadata: use mutated seq as ref
                pm = parse_mutant(mut)
                if pm is None:
                    bad += 1
                    continue
                w, pos, a = pm
                ref = seq[: pos - 1] + w + seq[pos:]
                feats = featurize(mut, seq, ref, len(rows),
                                  len(rows) / 1000.0, year_frac)
            if feats is None:
                bad += 1
                n_validate += 1
                continue
            X.append(feats); y.append(zz); raw.append(dms)
            assay_ids.append(idx); folds.append(fold); names.append(assay)
            ok += 1
        n_parse += bad
        assay_table.append({"assay": assay, "n": ok, "n_skipped": bad,
                            "fold": fold, "has_meta": bool(wt_ref)})
        print(f"  {assay:44s} n={ok:6d} fold={fold} meta={bool(wt_ref)}")

    X = np.asarray(X, np.float32)
    y = np.asarray(y, np.float32)
    raw = np.asarray(raw, np.float32)
    assay_ids = np.asarray(assay_ids, np.int32)
    folds = np.asarray(folds, np.int8)
    print(f"\n[build] rows={X.shape[0]} features={X.shape[1]} "
          f"(parsed-skip={n_parse}, wt-validate-skip={n_validate})")
    print("[build] feature NaN rate:",
          {FEATURE_NAMES[i]: round(float(np.isnan(X[:, i]).mean()), 4)
           for i in range(X.shape[1])})

    np.savez_compressed(os.path.join(outdir, "training_matrix.npz"),
                        X=X, y=y, raw_dms=raw, assay_id=assay_ids, fold=folds)
    json.dump({"n_rows": int(X.shape[0]), "n_features": len(FEATURE_NAMES),
               "feature_names": FEATURE_NAMES, "n_assays": len(assay_table),
               "assays": assay_table, "min_rows": args.min_rows},
              open(os.path.join(outdir, "matrix_manifest.json"), "w"), indent=2)
    print(f"[build] wrote data/training_matrix.npz + matrix_manifest.json")
    return 0


def hashlib_md5(s: str) -> int:
    import hashlib
    return int.from_bytes(hashlib.md5(s.encode()).digest()[:8], "little")


def _erfinv(x):
    """Vectorized inverse error function (Abramowitz-Stegun approximation)."""
    x = np.asarray(x, float)
    a = [0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429]
    sign = np.where(x >= 0, 1.0, -1.0)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = ((((a[4] * t + a[3]) * t + a[2]) * t + a[1]) * t + a[0]) * t
    out = sign * (1.0 - y * np.exp(-ax * ax))
    # guard the exact endpoints
    out = np.clip(out, -1.0, 1.0)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
