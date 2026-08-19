# -*- coding: utf-8 -*-
"""Tests for the clean-room DockQ self-consistency module (pose.py)."""
import os
import numpy as np
import pytest

from ensemble_scorer import pose


def _make_complex(xB: float = 4.0, jitter: float = 0.0, seed: int = 0):
    """Tiny 2-chain GLY complex; chains in contact when xB ~ 4.0."""
    import biotite.structure as struc
    rng = np.random.default_rng(seed)
    atoms = []
    for chain, x0 in (("A", 0.0), ("B", xB)):
        for i in range(3):
            base = np.array([x0 + rng.normal(0, jitter), i * 3.8, 0.0])
            for j, an in enumerate(["N", "CA", "C", "O"]):
                atoms.append((chain, i + 1, "GLY", an,
                              base + np.array([0.0, j * 0.1, 0.0])))
    arr = struc.AtomArray(len(atoms))
    arr.coord = np.array([a[4] for a in atoms])
    arr.chain_id = [a[0] for a in atoms]
    arr.res_id = [a[1] for a in atoms]
    arr.res_name = [a[2] for a in atoms]
    arr.atom_name = [a[3] for a in atoms]
    arr.element = [a[3][0] for a in atoms]
    return arr


def _write(arr, path):
    from biotite.structure.io.pdb import PDBFile
    f = PDBFile()
    f.set_structure(arr)
    f.write(path)


@pytest.fixture()
def complexes(tmp_path):
    m1 = _make_complex(4.0, 0.0)
    m2 = _make_complex(4.05, 0.02)
    p1 = str(tmp_path / "ref.pdb")
    p2 = str(tmp_path / "mod.pdb")
    _write(m1, p1)
    _write(m2, p2)
    return p1, p2


def test_dockq_identical_is_one(complexes):
    p1, _ = complexes
    r = pose.compute_dockq(p1, p1)
    assert r["fnat"] == 1.0
    assert r["i_rmsd"] < 1e-6
    assert r["l_rmsd"] < 1e-6
    assert r["dockq"] == pytest.approx(1.0, abs=1e-6)


def test_dockq_perturbed_high_but_less(complexes):
    p1, p2 = complexes
    r = pose.compute_dockq(p1, p2)
    assert r["dockq"] > 0.9
    assert r["fnat"] == 1.0


def test_chain_mapping_is_symmetric(complexes):
    p1, _ = complexes
    r = pose.compute_dockq(p1, p1)
    # 2-chain: only a 2-cycle swap exists; mapping must cover both chains
    assert set(r["chain_map"].keys()) == {"A", "B"}
    assert set(r["chain_map"].values()) == {"A", "B"}


def test_fixed_chain_map_respected(complexes):
    p1, p2 = complexes
    r = pose.compute_dockq(p1, p2, chain_map={"A": "A", "B": "B"})
    assert r["chain_map"] == {"A": "A", "B": "B"}


def test_pose_gate_threshold():
    assert pose.pose_gate(0.30) == 1
    assert pose.pose_gate(0.23) == 1
    assert pose.pose_gate(0.10) == 0
    assert pose.pose_gate(float("nan")) == 0
    assert pose.pose_gate(None) == 0


def test_self_consistency_bundle(complexes):
    p1, p2 = complexes
    r = pose.self_consistency(p1, p2, threshold=0.23)
    assert set(["fnat", "i_rmsd", "l_rmsd", "dockq",
                "chain_map", "pose_pass", "threshold"]).issubset(r.keys())
    assert r["pose_pass"] in (0, 1)
