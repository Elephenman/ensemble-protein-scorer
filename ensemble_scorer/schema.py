# -*- coding: utf-8 -*-
"""
schema.py — generic feature registry for the ensemble scorer
=============================================================

The registry enumerates the *vocabulary* of scores the tool understands. A user's
candidate table only needs to contain a **subset** of these columns; missing
features are handled gracefully (imputed, reported in coverage). This makes the
tool reusable across projects — you declare which scorers you ran, and the
ensemble integrates whatever is present.

Tiers
-----
  intrinsic : cheap, available at design time (FoldX, APBS, ESM, LigandMPNN,
              RFdiffusion, Rosetta). These are the ensemble *inputs*.
  structure : expensive, computed only by structure prediction (AF3 / Boltz-1).
              Used as the Phase-1 pseudo-label (ground-truth proxy) and as a
              cold-start ranking signal. (AF3/Boltz need a GPU, so they are
              treated as labels, never as design-time inputs.)

Sign convention
---------------
  `higher_is_better` records the physical direction. Normalization orients every
  feature so higher == better before the network sees it (see normalize.orient_features).
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import List, Dict


@dataclass
class Feature:
    name: str
    source: str          # originating tool
    tier: str            # 'intrinsic' | 'structure'
    higher_is_better: bool
    unit: str = ""
    desc: str = ""


# ---- Default registry: the full vocabulary of known scores -------------------
DEFAULT_FEATURES: List[Feature] = [
    # --- Intrinsic (cheap, design-time) ---
    Feature("foldx_ddg",        "FoldX",       "intrinsic", False, "kcal/mol",
            "Stability ΔΔG (more negative = more stable)."),
    Feature("foldx_total_energy","FoldX",      "intrinsic", False, "kcal/mol",
            "Total folding free energy ΔE."),
    Feature("apbs_dg_bind",     "APBS",        "intrinsic", False, "kcal/mol",
            "Electrostatic binding free energy (more negative = stronger bind)."),
    Feature("apbs_dddg_bind",   "APBS",        "intrinsic", True,  "kcal/mol",
            "ΔΔG_bind vs WT (positive = weaker / more abolished non-specific grip)."),
    Feature("esm_naturalness",  "ESM",         "intrinsic", True,  "logit",
            "Sequence naturalness (mean ΔLL or exp(-NLL)); higher = more native-like."),
    Feature("esm_min_dll",      "ESM",         "intrinsic", True,  "logit",
            "Worst single-position naturalness (robustness floor)."),
    Feature("ligmpnn_seqrec",   "LigandMPNN",  "intrinsic", True,  "0-1",
            "Sequence recovery of the designed scaffold."),
    Feature("ligmpnn_ligconf",  "LigandMPNN",  "intrinsic", True,  "0-1",
            "Ligand/DNA confidence — specificity proxy for the designed interface."),
    Feature("rfdiff_conf",      "RFdiffusion", "intrinsic", True,  "0-1",
            "Inpainting confidence of the generated backbone."),
    Feature("rfdiff_scrmsd",    "RFdiffusion", "intrinsic", False, "Å",
            "Self-consistency RMSD vs AF2 re-prediction (lower = better)."),
    Feature("rosetta_ddg",      "Rosetta",     "intrinsic", False, "kcal/mol",
            "cartesian_ddg / ddg_monomer stability estimate."),
    Feature("lcp_score",        "LCP",         "intrinsic", True,  "1-20",
            "Local Composition Perplexity — windowed composition entropy; "
            "higher = more diverse local sequence (anti-homopolymer)."),
    Feature("interface_cation_count", "PoseAnalysis", "intrinsic", False, "count",
            "R/K residues contacting the ligand (DNA) in the designed complex; "
            "lower = less non-specific electrostatics."),
    Feature("selectivity_delta_apbs", "APBS",   "intrinsic", True,  "kcal/mol",
            "APBS ΔG_bind(ON) − ΔG_bind(OFF) — switch selectivity (positive = ON > OFF)."),
    # --- Structure (expensive, pseudo-label tier) ---
    Feature("iptm",             "AF3/Boltz",   "structure", True,  "0-1",
            "Interface pTM — complex-formation confidence (primary pseudo-label)."),
    Feature("ptm",              "AF3/Boltz",   "structure", True,  "0-1",
            "Global pTM."),
    Feature("plddt_avg",        "AF3/Boltz",   "structure", True,  "0-100",
            "Mean pLDDT (local confidence)."),
    Feature("chain_ptm_dna",    "AF3/Boltz",   "structure", True,  "0-1",
            "DNA-chain pTM (nucleic-acid interface confidence)."),
    Feature("has_clash",        "AF3/Boltz",   "structure", False, "0/1",
            "Clash flag (1 = steric clash present)."),
    Feature("sc_dockq",         "DockQ+AF3/Boltz", "structure", True, "0-1",
            "Self-consistency DockQ between the designed complex and the "
            "seed-best predicted complex (pose fidelity; near-native >= 0.23)."),
    Feature("pose_pass",        "DockQ",       "structure", True,  "0/1",
            "Pose gate PASS at the frozen threshold (default 0.23)."),
    Feature("selectivity_delta_iptm", "AF3/Boltz", "structure", True, "0-1",
            "ipTM(ON) − ipTM(OFF) — switch selectivity (positive = ON > OFF)."),
]

INTRINSIC_NAMES = [f.name for f in DEFAULT_FEATURES if f.tier == "intrinsic"]
STRUCTURE_NAMES = [f.name for f in DEFAULT_FEATURES if f.tier == "structure"]
DEFAULT_PSEUDO_LABEL = "iptm"

_FEATURE_INDEX: Dict[str, Feature] = {f.name: f for f in DEFAULT_FEATURES}


def get_feature(name: str) -> Feature:
    return _FEATURE_INDEX[name]


def higher_is_better_list(names) -> List[bool]:
    return [_FEATURE_INDEX[n].higher_is_better for n in names]


def registry_to_yaml() -> str:
    """Serialize the active registry to a YAML-ish string (no PyYAML dep)."""
    lines = ["# ensemble_scorer feature registry",
             "# Edit to add/remove score columns your pipeline produces.",
             "features:"]
    for f in DEFAULT_FEATURES:
        lines.append(
            f"  - name: {f.name}\n    source: {f.source}\n    tier: {f.tier}\n"
            f"    higher_is_better: {str(f.higher_is_better).lower()}\n"
            f"    unit: '{f.unit}'\n    desc: '{f.desc}'")
    return "\n".join(lines) + "\n"


def coverage_report(cands, names) -> Dict[str, int]:
    """Count non-NaN entries per feature across candidate dicts."""
    import math
    out = {}
    for n in names:
        cnt = 0
        for c in cands:
            v = c.get(n)
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                cnt += 1
        out[n] = cnt
    return out
