# -*- coding: utf-8 -*-
"""
ppri_build.py — reference integration for the PprI ssDNA-switch design
======================================================================
This is a *use-case example* showing how to wire the generic ensemble_scorer
into an existing pipeline. It is fully config-driven: no variant/condition names
are hardcoded in the logic — they live in ppri_config.example.json.

It reads the real P1–P4 outputs via the generic parsers, merges them into a
candidate table, and writes candidates.csv for `enscore train/score/rank`.

Run (from repo root):
  python examples/ppri_build.py --config examples/ppri_config.example.json
"""
from __future__ import annotations
import os
import sys
import json
import csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ensemble_scorer import parsers, schema, write_candidates_csv


def load_variant_table(path):
    """Load a per-variant intrinsic table (CSV/JSON) -> {VARIANT: {feat:val}}.
    Only known intrinsic feature columns are ingested (others ignored)."""
    known = set(schema.INTRINSIC_NAMES)
    if path.lower().endswith(".json"):
        d = json.load(open(path))
        return {v.upper(): {k: val for k, val in feats.items() if k in known}
                for v, feats in d.items()}
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            v = r.get("variant", "").upper()
            out[v] = {k: (float(val) if val not in ("", "nan", "None") else np.nan)
                      for k, val in r.items()
                      if k != "variant" and k in known}
    return out


def main(config_path):
    cfg = json.load(open(config_path))
    root = cfg.get("project_root", ".")
    af3 = parsers.parse_af3_csv(os.path.join(root, cfg["af3_csv"]))
    print(f"[ppri] AF3 candidates: {len(af3)}")

    variant_intr = load_variant_table(os.path.join(root, cfg["variant_intrinsics"]))

    esm_by_variant = {}
    for v, rel in cfg.get("esm", {}).items():
        d = parsers.parse_esm_tsv(os.path.join(root, rel), v)
        if d:
            esm_by_variant[v] = d

    apbs = parsers.parse_apbs_patch1(os.path.join(root, cfg["apbs_patch1"]))

    lig = parsers.parse_ligandmpnn_csv(
        os.path.join(root, cfg["ligandmpnn_s0"]),
        group_col=cfg.get("ligandmpnn_group_col", "system"),
        conf_col=cfg.get("ligandmpnn_conf_col", "ligand_conf"),
        sr_col=cfg.get("ligandmpnn_sr_col", "seq_rec")) if cfg.get("ligandmpnn_s0") else {}

    sys_map = cfg.get("ligandmpnn_system_map", {})  # condition substring -> system name

    cands = []
    for r in af3:
        v = r["variant"]
        c = r["condition"]
        row = dict(r)
        vi = variant_intr.get(v, {})
        for f in ("foldx_ddg", "apbs_dg_bind", "apbs_dddg_bind"):
            row[f] = vi.get(f, np.nan)
        ev = esm_by_variant.get(v, {})
        row["esm_naturalness"] = ev.get("esm_naturalness", np.nan)
        row["esm_min_dll"] = ev.get("esm_min_dll", np.nan)
        # LigandMPNN per-design feature, mapped from condition via config
        syskey = None
        for sub, key in sys_map.items():
            if sub in c:
                syskey = key
                break
        if syskey and syskey in lig:
            row["ligmpnn_ligconf"] = lig[syskey].get("ligmpnn_best_ligconf", np.nan)
            row["ligmpnn_seqrec"] = lig[syskey].get("ligmpnn_best_seqrec", np.nan)
        else:
            row["ligmpnn_ligconf"] = np.nan
            row["ligmpnn_seqrec"] = np.nan
        cands.append(row)

    cols = ["variant", "condition", "name"] + schema.INTRINSIC_NAMES + schema.STRUCTURE_NAMES
    out = os.path.join(HERE, cfg.get("out", "ppri_candidates.csv"))
    write_candidates_csv(out, cands, cols)
    cov = schema.coverage_report(cands, schema.INTRINSIC_NAMES + schema.STRUCTURE_NAMES)
    print(f"[ppri] wrote {out} ({len(cands)} candidates)")
    print("[ppri] intrinsic coverage (non-NaN / total):")
    for k, n in cov.items():
        print(f"  {k:<18} {n}/{len(cands)}")


if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument("--config", default=os.path.join(HERE, "ppri_config.example.json"))
    main(a.parse_args().config)
