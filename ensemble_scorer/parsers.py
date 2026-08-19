# -*- coding: utf-8 -*-
"""
parsers.py — generic readers for common scorer output formats
==============================================================

Every parser is *format-driven*, never project-driven: it reads a file and
returns plain dict rows with the canonical feature-column names from
schema.DEFAULT_FEATURES. Missing files / missing fields degrade gracefully
(return None / empty).

Supported (auto-detected by sniffing header columns):
  * AF3 / Boltz results CSV  (variant, condition, iptm, ptm, plddt_avg, ...)
  * ESM-3 / ESM-2 NLL TSV    (dll = logp_mut - logp_wt)
  * APBS three-state JSON     (G_complex / G_protein / G_ligand -> dG_bind, dddg)
  * APBS Patch1 elec JSON     (per-residue electrostatic potential)
  * LigandMPNN result CSV     (ligand_conf, seq_rec, grouped by a key column)
  * FoldX mutation TSV        (ddg per mutation)
  * RFdiffusion metrics       (conf / scrmsd)

The user assembles these into a candidate table (CSV) consumed by the pipeline.
"""
from __future__ import annotations
import os
import json
import csv
import re
from typing import Dict, List, Optional


# ----------------------- AF3 / Boltz -----------------------
def parse_af3_csv(path: str, key_cols=("variant", "condition")) -> List[dict]:
    rows = []
    if not _exists(path):
        return rows
    lines = open(path).read().splitlines()
    start = next((i for i, ln in enumerate(lines)
                  if ln.lstrip().lower().startswith("variant,")), None)
    if start is None:
        return rows
    for r in csv.DictReader(lines[start:]):
        v = (r.get("variant") or "").strip()
        if not v or v.startswith("==") or v.startswith("#"):
            continue
        def num(k, d=None):
            try:
                return float(r[k])
            except (KeyError, ValueError, TypeError):
                return d
        row = {
            "variant": v.upper(),
            "condition": (r.get("condition") or "").strip(),
            "name": (r.get("name") or f"{v}_{r.get('condition','')}").strip(),
            "iptm": num("iptm"),
            "ptm": num("ptm"),
            "plddt_avg": num("plddt_avg"),
            "chain_ptm_dna": num("chain_ptm_dna"),
            "has_clash": num("has_clash", 0.0),
            "ranking_score": num("ranking_score"),
        }
        rows.append(row)
    return rows


# ----------------------- ESM NLL -----------------------
def parse_esm_tsv(path: str, variant: str = None) -> Optional[dict]:
    if not _exists(path):
        return None
    dlls = []
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                dlls.append(float(r["dll"]))
            except (KeyError, ValueError):
                continue
    if not dlls:
        return None
    return {
        "variant": (variant or "ESM").upper(),
        "esm_naturalness": float(sum(dlls) / len(dlls)),
        "esm_min_dll": float(min(dlls)),
        "n_mut": len(dlls),
    }


# ----------------------- APBS three-state -----------------------
def parse_apbs_bindfe(path: str, variant: str = "WT") -> dict:
    """Read an APBS three-state ΔG result and emit dG_bind + dddg vs WT.
    Expected JSON shape (example):
      {"complex": <kcal/mol>, "protein": <kcal/mol>, "ligand": <kcal/mol>}
    Or {"dg_bind": <>, "dg_bind_wt": <>} for relative output.
    Returns {apbs_dg_bind, apbs_dddg_bind, variant}."""
    out = {"variant": variant.upper(),
           "apbs_dg_bind": None, "apbs_dddg_bind": None}
    if not _exists(path):
        return out
    try:
        d = json.load(open(path))
    except Exception:
        return out
    if "complex" in d and "protein" in d and "ligand" in d:
        out["apbs_dg_bind"] = float(d["complex"] - d["protein"] - d["ligand"])
    elif "dg_bind" in d:
        out["apbs_dg_bind"] = float(d["dg_bind"])
    if "dg_bind_wt" in d and out["apbs_dg_bind"] is not None:
        out["apbs_dddg_bind"] = out["apbs_dg_bind"] - float(d["dg_bind_wt"])
    return out


# ----------------------- APBS Patch1 elec -----------------------
def parse_apbs_patch1(path: str) -> dict:
    out = {"apbs_patch1_elec": None}
    if not _exists(path):
        return out
    try:
        data = json.load(open(path))
    except Exception:
        return out
    # accept {wt:{85:{mean:..},..}, b:{..}} or a flat list of potentials
    vals = []
    if isinstance(data, dict):
        for grp in data.values():
            if isinstance(grp, dict):
                for v in grp.values():
                    if isinstance(v, dict) and "mean" in v:
                        vals.append(v["mean"])
    elif isinstance(data, list):
        for v in data:
            if isinstance(v, dict) and "mean" in v:
                vals.append(v["mean"])
    if vals:
        out["apbs_patch1_elec"] = float(sum(vals))
    return out


# ----------------------- LigandMPNN -----------------------
def parse_ligandmpnn_csv(path: str, group_col: str = "system",
                         conf_col: str = "ligand_conf",
                         sr_col: str = "seq_rec") -> Dict[str, dict]:
    result: Dict[str, dict] = {}
    if not _exists(path):
        return result
    groups = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            g = r.get(group_col, "?")
            groups.setdefault(g, []).append(r)
    for g, rs in groups.items():
        lig = [float(r[conf_col]) for r in rs if r.get(conf_col) not in (None, "")]
        sr = [float(r[sr_col]) for r in rs if r.get(sr_col) not in (None, "")]
        result[g] = {
            "ligmpnn_best_ligconf": max(lig) if lig else None,
            "ligmpnn_mean_ligconf": (sum(lig) / len(lig)) if lig else None,
            "ligmpnn_best_seqrec": max(sr) if sr else None,
            "ligmpnn_n": len(rs),
        }
    return result


# ----------------------- FoldX mutations -----------------------
def parse_foldx_tsv(path: str, variant: str = None) -> List[dict]:
    rows = []
    if not _exists(path):
        return rows
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                rows.append({
                    "variant": (variant or r.get("variant", "?")).upper(),
                    "rid": int(r["rid"]), "wt": r.get("wt"), "mut": r.get("mut"),
                    "ddg": float(r["ddg"]),
                    "rsa": float(r["rsa"]) if r.get("rsa") not in (None, "") else None,
                })
            except (KeyError, ValueError):
                continue
    return rows


# ----------------------- RFdiffusion -----------------------
def parse_rfdiffusion(path: str, variant: str = None) -> List[dict]:
    """Parse an RFdiffusion metrics file (JSON list or CSV with conf/scrmsd)."""
    rows = []
    if not _exists(path):
        return rows
    if path.lower().endswith(".json"):
        try:
            data = json.load(open(path))
        except Exception:
            return rows
        items = data if isinstance(data, list) else [data]
        for it in items:
            rows.append({
                "variant": (variant or "RF").upper(),
                "name": str(it.get("name", it.get("id", "?"))),
                "rfdiff_conf": float(it["conf"]) if "conf" in it else None,
                "rfdiff_scrmsd": float(it["scrmsd"]) if "scrmsd" in it else None,
            })
    else:
        with open(path) as f:
            for r in csv.DictReader(f):
                rows.append({
                    "variant": (variant or "RF").upper(),
                    "name": r.get("name", "?"),
                    "rfdiff_conf": _f(r.get("conf")),
                    "rfdiff_scrmsd": _f(r.get("scrmsd")),
                })
    return rows


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _exists(p):
    return bool(p) and os.path.isfile(p)


def sniff_and_parse(path: str, variant: str = None) -> List[dict]:
    """Best-effort auto-detection by header / extension."""
    if not _exists(path):
        return []
    low = path.lower()
    if "af3" in low or "boltz" in low or low.endswith("results.csv"):
        return parse_af3_csv(path)
    if low.endswith(".tsv") or "esm" in low:
        d = parse_esm_tsv(path, variant)
        return [d] if d else []
    if "rfdiff" in low:
        return parse_rfdiffusion(path, variant)
    return []
