# -*- coding: utf-8 -*-
"""
build_training_matrix.py — clean + featurize ProteinGym DMS into one matrix
===========================================================================
Reads ProteinGym single-substitution CSVs (mutant, mutated_sequence, DMS_score,
DMS_score_bin) plus indel and multiple-substitution TSVs (sequences, labels),
cleans each row (WT-position validation, mutation-type classification), computes
a self-contained feature vector per mutant, normalizes the label per assay
(rank -> normal-quantile z) and adds a per-assay binary label, then groups
proteins into 5 deterministic protein-level folds.

Feature vector (32): 25 base sequence/physicochemical features + 7 mutation-type
features (mt_sub / mt_multi / mt_ins / mt_del / n_diffs / len_delta / frameshift).

Outputs (data/): training_matrix.npz (X, y, yb, raw_dms, assay_id, fold),
matrix_manifest.json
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
    """25-feature vector for a single substitution (raw scale; scaled later)."""
    f = []
    pm = parse_mutant(mutant)
    if pm is None:
        return None
    wt, pos, aa = pm
    length = len(wt_ref)
    if pos < 1 or pos > length:
        return None
    if wt_ref[pos - 1] != wt:                # WT-position validation
        return None
    i_wt, i_aa = _AAMAP[wt], _AAMAP[aa]
    frac = pos / length
    f += [BLOSUM.get(f"{wt}{aa}", 0.0),
          HYDRO[aa] - HYDRO[wt],
          CHARGE.get(aa, 0.0) - CHARGE.get(wt, 0.0),
          VOLUME[aa] - VOLUME[wt],
          POLAR[aa] - POLAR[wt],
          _HYD[i_wt], _CHG[i_wt], _VOL[i_wt] / 100.0, _POL[i_wt] / 100.0]
    lo, hi = max(0, pos - 11), min(length, pos + 10)
    win = wt_ref[lo:hi]
    counts = np.zeros(20)
    for c in win:
        if c in _AAMAP:
            counts[_AAMAP[c]] += 1
    fracs = counts / max(len(win), 1)
    f += [float(fracs @ _HYD), float(fracs @ _CHG), float(fracs @ _VOL) / 100.0,
          float(fracs @ _POL) / 100.0, float(len(win)) / length]
    f += [frac, float(math.log1p(length)), float(math.log1p(n_assay)),
          n_assay_frac, year_frac]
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
MTYPE_NAMES = ["mt_sub", "mt_multi", "mt_ins", "mt_del", "n_diffs",
               "len_delta", "frameshift"]


def edit_region(wt_ref: str, mut_seq: str):
    """O(L) edit localization via prefix/suffix trimming (no difflib).

    Returns (i, wt_tail, mut_tail, dL, n_diffs_est):
      i          index of the first differing position in wt_ref
      wt_tail    unmatched wt_ref substring
      mut_tail   unmatched mut_seq substring
      dL         length difference (mut - wt)
      n_diffs_est estimated number of edit operations
    """
    L = len(wt_ref); M = len(mut_seq)
    i = 0
    while i < L and i < M and wt_ref[i] == mut_seq[i]:
        i += 1
    j = 0
    while j < L - i and j < M - i and wt_ref[L - 1 - j] == mut_seq[M - 1 - j]:
        j += 1
    wt_tail = wt_ref[i:L - j]
    mut_tail = mut_seq[i:M - j]
    dL = M - L
    n_diffs = max(len(wt_tail), len(mut_tail))
    return i, wt_tail, mut_tail, dL, n_diffs


def mutation_type_features(mut_seq: str, wt_ref: str):
    """[mt_sub, mt_multi, mt_ins, mt_del, n_diffs, len_delta, frameshift]
    or None if synonymous/unparseable. frameshift = indel length change not
    divisible by 3 (frameshift-inducing proxy)."""
    L = len(wt_ref)
    if L == 0:
        return None
    dL = len(mut_seq) - L
    if dL == 0:
        n = sum(1 for a, b in zip(mut_seq, wt_ref) if a != b)
        if n == 0:
            return None
        return ([1, 0, 0, 0] if n == 1 else [0, 1, 0, 0]) + [n, 0, 0]
    _, _, _, dL2, n_diffs = edit_region(wt_ref, mut_seq)
    if n_diffs <= 0:
        return None
    if dL > 0:
        return [0, 0, 1, 0] + [n_diffs, dL, int(dL % 3 != 0)]
    return [0, 0, 0, 1] + [n_diffs, dL, int((-dL) % 3 != 0)]


def precompute_any_ctx(wt_ref: str):
    """Per-assay context for the indel/multiples fast path (O(L) once)."""
    L = len(wt_ref)
    s_hyd = s_chg = s_vol = s_pol = 0.0
    for c in wt_ref:
        if c in _AAMAP:
            s_hyd += HYDRO[c]; s_chg += CHARGE.get(c, 0.0)
            s_vol += VOLUME[c]; s_pol += POLAR[c]
    return {"L": L, "s_hyd": s_hyd, "s_chg": s_chg, "s_vol": s_vol,
            "s_pol": s_pol, "lcp": float(seqmod.lcp_score(wt_ref)),
            "maxh": float(seqmod.max_homopolymer(wt_ref)) / 10.0}


def featurize_any(mut_seq: str, wt_ref: str, n_assay: int,
                  n_assay_frac: float, year_frac: float, ctx=None):
    """Features for any mutation (single / multiple / indel) given the WT ref.
    Substitution/physicochemical block uses the first edit position (O(L)).
    With `ctx` (precompute_any_ctx) the whole-sequence statistics become
    O(|edit region|) and lcp/max_homo use the WT approximation."""
    L = len(wt_ref)
    if L == 0:
        return None
    if len(mut_seq) == L:
        p = next((i for i, (a, b) in enumerate(zip(mut_seq, wt_ref)) if a != b), -1)
        if p < 0:
            return None
        wt_aa, mut_aa = wt_ref[p], mut_seq[p]
        p2 = next((L - 1 - i for i, (a, b) in
                   enumerate(zip(reversed(mut_seq), reversed(wt_ref))) if a != b), p)
        wt_tail, mut_tail = wt_ref[p:p2 + 1], mut_seq[p:p2 + 1]
    else:
        p, wt_tail, mut_tail, _, _ = edit_region(wt_ref, mut_seq)
        if p >= L:
            return None
        wt_aa = wt_tail[0] if wt_tail else ""
        mut_aa = mut_tail[0] if mut_tail else ""
    if p < 0 or p >= L:
        return None
    f = []
    if wt_aa in _AAMAP and mut_aa in _AAMAP:
        i_wt, i_aa = _AAMAP[wt_aa], _AAMAP[mut_aa]
        f += [BLOSUM.get(f"{wt_aa}{mut_aa}", 0.0),
              HYDRO[mut_aa] - HYDRO[wt_aa],
              CHARGE.get(mut_aa, 0.0) - CHARGE.get(wt_aa, 0.0),
              VOLUME[mut_aa] - VOLUME[wt_aa],
              POLAR[mut_aa] - POLAR[wt_aa],
              _HYD[i_wt], _CHG[i_wt], _VOL[i_wt] / 100.0, _POL[i_wt] / 100.0]
    else:
        i_aa = _AAMAP.get(mut_aa or wt_aa, 0)
        f += [0.0, 0.0, 0.0, 0.0, 0.0,
              _HYD[i_aa], _CHG[i_aa], _VOL[i_aa] / 100.0, _POL[i_aa] / 100.0]
    lo, hi = max(0, p - 11), min(L, p + 10)
    win = wt_ref[lo:hi]
    counts = np.zeros(20)
    for c in win:
        if c in _AAMAP:
            counts[_AAMAP[c]] += 1
    fracs = counts / max(len(win), 1)
    f += [float(fracs @ _HYD), float(fracs @ _CHG), float(fracs @ _VOL) / 100.0,
          float(fracs @ _POL) / 100.0, float(len(win)) / L]
    f += [(p + 1) / L, float(math.log1p(L)), float(math.log1p(n_assay)),
          n_assay_frac, year_frac]
    # whole-sequence stats: exact via ctx sums + tail deltas, or per-row scan
    M = max(len(mut_seq), 1)
    if ctx is not None:
        d_hyd = sum(HYDRO.get(c, 0.0) for c in mut_tail) - sum(HYDRO.get(c, 0.0) for c in wt_tail)
        d_chg = sum(CHARGE.get(c, 0.0) for c in mut_tail) - sum(CHARGE.get(c, 0.0) for c in wt_tail)
        d_vol = sum(VOLUME.get(c, 0.0) for c in mut_tail) - sum(VOLUME.get(c, 0.0) for c in wt_tail)
        d_pol = sum(POLAR.get(c, 0.0) for c in mut_tail) - sum(POLAR.get(c, 0.0) for c in wt_tail)
        f += [(ctx["s_hyd"] + d_hyd) / M, (ctx["s_chg"] + d_chg) / M,
              (ctx["s_vol"] + d_vol) / 100.0 / M, (ctx["s_pol"] + d_pol) / 100.0 / M,
              ctx["lcp"], ctx["maxh"]]
    else:
        full_counts = np.zeros(20)
        for c in mut_seq:
            if c in _AAMAP:
                full_counts[_AAMAP[c]] += 1
        ffracs = full_counts / M
        f += [float(ffracs @ _HYD), float(ffracs @ _CHG),
              float(ffracs @ _VOL) / 100.0, float(ffracs @ _POL) / 100.0,
              float(seqmod.lcp_score(mut_seq)),
              float(seqmod.max_homopolymer(mut_seq)) / 10.0]
    mt = mutation_type_features(mut_seq, wt_ref)
    if mt is None:
        return None
    return f + mt


def precompute_ctx(wt_ref: str):
    """Per-assay precomputed context: per-position window composition + WT
    full-sequence stats. Turns per-row featurization from O(L) to O(1)."""
    L = len(wt_ref)
    win = []
    for p in range(L):
        # match the slow path: for 1-based pos (=p+1), window = [pos-11, pos+10)
        # i.e. 0-based [p-10, p+11)
        lo, hi = max(0, p - 10), min(L, p + 11)
        seg = wt_ref[lo:hi]
        counts = np.zeros(20)
        for c in seg:
            if c in _AAMAP:
                counts[_AAMAP[c]] += 1
        fracs = counts / max(len(seg), 1)
        win.append((float(fracs @ _HYD), float(fracs @ _CHG),
                    float(fracs @ _VOL) / 100.0, float(fracs @ _POL) / 100.0,
                    float(len(seg)) / L))
    full_counts = np.zeros(20)
    for c in wt_ref:
        if c in _AAMAP:
            full_counts[_AAMAP[c]] += 1
    ff = full_counts / max(L, 1)
    return {"win": win, "L": L,
            "f_hyd": float(ff @ _HYD), "f_chg": float(ff @ _CHG),
            "f_vol": float(ff @ _VOL) / 100.0, "f_pol": float(ff @ _POL) / 100.0,
            "lcp": float(seqmod.lcp_score(wt_ref)),
            "maxh": float(seqmod.max_homopolymer(wt_ref)) / 10.0}


def featurize_fast(mutant: str, mut_seq: str, wt_ref: str, ctx, n_assay: int,
                   n_assay_frac: float, year_frac: float):
    """O(1) featurization for single substitutions given precomputed ctx."""
    pm = parse_mutant(mutant)
    if pm is None:
        return None
    wt, pos, aa = pm
    if pos < 1 or pos > ctx["L"]:
        return None
    if wt_ref[pos - 1] != wt:
        return None
    i_wt, i_aa = _AAMAP[wt], _AAMAP[aa]
    f = [BLOSUM.get(f"{wt}{aa}", 0.0),
         HYDRO[aa] - HYDRO[wt],
         CHARGE.get(aa, 0.0) - CHARGE.get(wt, 0.0),
         VOLUME[aa] - VOLUME[wt],
         POLAR[aa] - POLAR[wt],
         _HYD[i_wt], _CHG[i_wt], _VOL[i_wt] / 100.0, _POL[i_wt] / 100.0]
    f += list(ctx["win"][pos - 1])
    f += [pos / ctx["L"], float(math.log1p(ctx["L"])),
          float(math.log1p(n_assay)), n_assay_frac, year_frac]
    denom = max(len(mut_seq), 1)
    d_hyd = HYDRO[aa] - HYDRO[wt]
    d_chg = CHARGE.get(aa, 0.0) - CHARGE.get(wt, 0.0)
    d_vol = VOLUME[aa] - VOLUME[wt]
    d_pol = POLAR[aa] - POLAR[wt]
    f += [(ctx["f_hyd"] * ctx["L"] + d_hyd) / denom,
          (ctx["f_chg"] * ctx["L"] + d_chg) / denom,
          (ctx["f_vol"] * 100.0 * ctx["L"] + d_vol) / 100.0 / denom,
          (ctx["f_pol"] * 100.0 * ctx["L"] + d_pol) / 100.0 / denom,
          ctx["lcp"], ctx["maxh"]]
    return f


def load_assay(path: str):
    """Single-read: returns (rows, bin_col). bin_col is None if absent."""
    rows = []
    bin_col = None
    with open(path) as f:
        rdr = csv.DictReader(f)
        has_bin = "DMS_score_bin" in (rdr.fieldnames or [])
        for r in rdr:
            try:
                dms = float(r["DMS_score"])
            except (KeyError, ValueError, TypeError):
                continue
            seq = (r.get("mutated_sequence") or "").strip().upper()
            mut = (r.get("mutant") or "").strip()
            if not seq or not mut:
                continue
            rows.append((mut, seq, dms))
            if has_bin:
                bin_col = bin_col or []
                bin_col.append(r.get("DMS_score_bin"))
    return rows, bin_col


def load_tsv_assay(path: str):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                lab = float(r["labels"])
            except (KeyError, ValueError, TypeError):
                continue
            seq = (r.get("sequences") or "").strip().upper()
            if not seq:
                continue
            rows.append((seq, lab))
    return rows


def load_meta(path: str):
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


def binarize_per_assay(dms_arr: np.ndarray, bin_col=None):
    if bin_col is not None and len(bin_col) == len(dms_arr):
        return np.array([1 if (str(b).strip() not in ("", "0", "0.0")) else 0
                         for b in bin_col], np.int8)
    med = np.median(dms_arr)
    return (dms_arr > med).astype(np.int8)


def process_assay(rows, wt_ref, year, assay, idx, fold, is_singles, bin_col=None):
    out = []
    ctx_cache = {}
    any_ctx = {}
    n = len(rows)
    if n == 0:
        return out
    dms_arr = np.array([r[2] if is_singles else r[1] for r in rows], float)
    ranks = np.argsort(np.argsort(dms_arr, kind="stable")).astype(float)
    z = (ranks + 0.5) / n
    z = np.sqrt(2) * _erfinv(2 * z - 1)
    z = (z - z.mean()) / (z.std() + 1e-12)
    yb = binarize_per_assay(dms_arr, bin_col)
    year_frac = (year - 2010) / 13.0 if year else 0.5
    n_assay_frac = n / 1000.0
    for i, row in enumerate(rows):
        if is_singles:
            mut, seq, dms = row[0], row[1], row[2]
            if wt_ref:
                ctx = ctx_cache.get(assay)
                if ctx is None:
                    ctx = precompute_ctx(wt_ref)
                    ctx_cache[assay] = ctx
                feats = featurize_fast(mut, seq, wt_ref, ctx, n,
                                       n_assay_frac, year_frac)
            else:
                pm = parse_mutant(mut)
                if pm is None:
                    continue
                w, pos, a = pm
                ref = seq[: pos - 1] + w + seq[pos:]
                feats = featurize(mut, seq, ref, n, n_assay_frac, year_frac)
            if feats is None:
                continue
            # singles are by construction mt_sub=1 (skip the Hamming re-scan)
            feats = feats + [1, 0, 0, 0, 1, 0, 0]
        else:
            seq, dms = row[0], row[1]
            if not wt_ref:
                continue
            if wt_ref not in any_ctx:
                any_ctx[wt_ref] = precompute_any_ctx(wt_ref)
            feats = featurize_any(seq, wt_ref, n, n_assay_frac, year_frac,
                                  ctx=any_ctx[wt_ref])
            if feats is None:
                continue
        out.append((feats, z[i], int(yb[i]), dms))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dms-dir", default=os.path.join(ROOT, "data", "proteingym_dms"))
    ap.add_argument("--indels-dir", default=os.path.join(ROOT, "data", "proteingym_indels"))
    ap.add_argument("--multiples-dir", default=os.path.join(ROOT, "data", "proteingym_multiples"))
    ap.add_argument("--meta", default=os.path.join(ROOT, "data", "DMS_substitutions.csv"))
    ap.add_argument("--meta-indels", default=os.path.join(ROOT, "data", "DMS_indels.csv"))
    ap.add_argument("--min-rows", type=int, default=30)
    args = ap.parse_args()
    outdir = os.path.join(ROOT, "data")
    os.makedirs(outdir, exist_ok=True)

    meta = load_meta(args.meta)
    meta_ind = load_meta(args.meta_indels)
    print(f"[build] metadata: {len(meta)} singles-proteins, {len(meta_ind)} indel-proteins")

    X, y, yb, raw, assay_ids, folds, names = [], [], [], [], [], [], []
    assay_table = []
    idx = 0

    def ingest(rows, wt_ref, year, assay, is_singles, bin_col=None):
        nonlocal idx
        if len(rows) < args.min_rows:
            print(f"  skip {assay} (n={len(rows)})")
            return
        fold = int(hashlib_md5(assay) % 5)
        res = process_assay(rows, wt_ref, year, assay, idx, fold, is_singles, bin_col)
        for feats, zz, b, dms in res:
            X.append(feats); y.append(zz); yb.append(b); raw.append(dms)
            assay_ids.append(idx); folds.append(fold); names.append(assay)
        assay_table.append({"assay": assay, "n": len(res), "fold": fold,
                            "type": "singles" if is_singles else
                            ("indels" if "_indels" in assay else "multiples")})
        idx += 1
        print(f"  {assay:48s} n={len(res):6d} fold={fold}", flush=True)

    # ---- singles ----
    for p in sorted(glob.glob(os.path.join(args.dms_dir, "*.csv"))):
        assay = os.path.basename(p).replace(".csv", "")
        rows, bin_col = load_assay(p)
        m = meta.get(assay, {})
        wt_ref = m.get("target_seq") or ""
        ingest(rows, wt_ref, m.get("year"), assay, True, bin_col)

    # ---- indels ----
    for p in sorted(glob.glob(os.path.join(args.indels_dir, "*.tsv"))):
        assay = os.path.basename(p).replace(".tsv", "")
        base = assay.replace("_indels", "")
        rows = load_tsv_assay(p)
        m = meta_ind.get(base) or meta.get(base) or {}
        wt_ref = m.get("target_seq") or ""
        if not wt_ref:
            print(f"  [warn] no target_seq for {assay}; skip")
            continue
        ingest(rows, wt_ref, m.get("year"), assay, False)

    # ---- multiples ----
    for p in sorted(glob.glob(os.path.join(args.multiples_dir, "*.tsv"))):
        assay = os.path.basename(p).replace(".tsv", "")
        rows = load_tsv_assay(p)
        m = meta.get(assay) or {}
        wt_ref = m.get("target_seq") or ""
        if not wt_ref:
            print(f"  [warn] no target_seq for {assay}; skip")
            continue
        ingest(rows, wt_ref, m.get("year"), assay, False)

    X = np.asarray(X, np.float32)
    y = np.asarray(y, np.float32)
    yb = np.asarray(yb, np.int8)
    raw = np.asarray(raw, np.float32)
    assay_ids = np.asarray(assay_ids, np.int32)
    folds = np.asarray(folds, np.int8)
    all_names = FEATURE_NAMES + MTYPE_NAMES
    print(f"\n[build] rows={X.shape[0]} features={X.shape[1]} "
          f"yb-positive-rate={yb.mean():.4f}")
    print("[build] feature NaN rate:",
          {all_names[i]: round(float(np.isnan(X[:, i]).mean()), 4)
           for i in range(X.shape[1])})

    np.savez_compressed(os.path.join(outdir, "training_matrix.npz"),
                        X=X, y=y, yb=yb, raw_dms=raw, assay_id=assay_ids, fold=folds)
    json.dump({"n_rows": int(X.shape[0]), "n_features": len(all_names),
               "feature_names": all_names, "n_assays": len(assay_table),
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
    return np.clip(out, -1.0, 1.0)


if __name__ == "__main__":
    raise SystemExit(main())
