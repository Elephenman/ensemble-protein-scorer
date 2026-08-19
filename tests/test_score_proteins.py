# -*- coding: utf-8 -*-
"""Tests for tools/score_proteins.py (scoring panel)."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import score_proteins as S  # noqa: E402


def _fake_rows():
    """4 fake proteins with distinct features (no PDB needed)."""
    rows = [
        {"name": "p1", "file": "p1.pdb", "sequence": "A" * 100,
         "n_residues": 100, "n_chains": 1, "mean_b_factor": 30.0,
         "n_interface_contacts": 0, "surface_cation_frac": 0.4,
         "surface_cation_count": 20, "core_hydro_frac": 0.7,
         "lcp": 8.0, "max_homopolymer": 2, "dna_prob": 0.9},
        {"name": "p2", "file": "p2.pdb", "sequence": "K" * 100,
         "n_residues": 100, "n_chains": 1, "mean_b_factor": 80.0,
         "n_interface_contacts": 0, "surface_cation_frac": 0.1,
         "surface_cation_count": 5, "core_hydro_frac": 0.2,
         "lcp": 1.5, "max_homopolymer": 100, "dna_prob": 0.3},
        {"name": "p3", "file": "p3.pdb", "sequence": "ACDEFGHIK" * 12,
         "n_residues": 108, "n_chains": 2, "mean_b_factor": np.nan,
         "n_interface_contacts": 80, "surface_cation_frac": 0.25,
         "surface_cation_count": 15, "core_hydro_frac": 0.5,
         "lcp": 12.0, "max_homopolymer": 1, "dna_prob": 0.7},
        {"name": "p4", "file": "p4.pdb", "sequence": "C" * 50,
         "n_residues": 50, "n_chains": 1, "mean_b_factor": 60.0,
         "n_interface_contacts": 0, "surface_cation_frac": 0.15,
         "surface_cation_count": 3, "core_hydro_frac": 0.4,
         "lcp": 2.0, "max_homopolymer": 50, "dna_prob": 0.5},
    ]
    for r in rows:
        r["seq_quality"] = (r["lcp"] / 20.0) * 0.7 - (r["max_homopolymer"] / 10.0) * 0.3
        r["struct_quality"] = 0.6 * (1.0 - r["mean_b_factor"] / 100.0
                                     if not np.isnan(r["mean_b_factor"]) else 0.5) \
                              + 0.4 * min(1.0, r["n_interface_contacts"] / 50.0)
    return rows


def test_featurize_seq_length():
    f = S.featurize_seq("ACDEFGHIKLMNPQRSTVWY" * 3)
    assert len(f) == 30
    assert abs(sum(f[:20]) - 1.0) < 1e-6  # composition sums to 1


def test_extract_structure_missing_b_factor():
    # a minimal PDB without B-factor annotation must not crash
    import tempfile
    pdb = ("ATOM      1  N   GLY A   1       0.000   0.000   0.000  1.00  0.00           N\n"
           "ATOM      2  CA  GLY A   1       0.000   0.000   1.000  1.00  0.00           C\n"
           "ATOM      3  N   GLY B   2       6.000   0.000   0.000  1.00  0.00           N\n"
           "ATOM      4  CA  GLY B   2       6.000   0.000   1.000  1.00  0.00           C\n"
           "END\n")
    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as fh:
        fh.write(pdb)
        path = fh.name
    try:
        s = S.extract_structure(path)
        assert s["n_residues"] == 2
        assert np.isnan(s["mean_b_factor"])
        assert s["n_chains"] == 2
    finally:
        os.unlink(path)


def test_build_panel_ranks_and_pareto():
    rows = _fake_rows()
    rep = S.build_panel(rows)
    assert rep["n_proteins"] == 4
    # best protein: p1 (high dna, high cation, low homo)
    assert rep["best"]["name"] == "p1"
    # ranks are 1..n and sorted by final_score desc
    finals = [r["final_score"] for r in rep["rows"]]
    assert finals == sorted(finals, reverse=True)
    # at least one Pareto-front member
    assert rep["front_count"] >= 1


def test_panel_csv_roundtrip():
    import csv
    rows = _fake_rows()
    rep = S.build_panel(rows)
    out = os.path.join(ROOT, "data", "_test_panel.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=S._PANEL_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rep["rows"]:
            w.writerow({k: r.get(k, "") for k in S._PANEL_COLS})
    with open(out) as f:
        rows2 = list(csv.DictReader(f))
    assert len(rows2) == 4
    os.unlink(out)
