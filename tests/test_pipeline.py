# -*- coding: utf-8 -*-
import numpy as np
from ensemble_scorer.pipeline import (EnsemblePipeline, composite_rank,
                                      merge_sources, candidates_to_matrix,
                                      suggest_next_batch, apply_pose_gate,
                                      calibrate_controls)
from ensemble_scorer import schema


def _toy_rows(n=40):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        v = rng.choice(["WT", "B"])
        fold = rng.normal(-3 if v == "B" else 1, 0.5)
        esm = rng.normal(0.6 if v == "B" else 0.0, 0.3)
        iptm = 0.8 if v == "B" else 0.4 + rng.normal(0, 0.05)
        rows.append({"name": f"{v}_{i}", "variant": v,
                     "foldx_ddg": fold, "esm_naturalness": esm,
                     "iptm": iptm})
    return rows


def test_phase1_distill():
    rows = _toy_rows()
    feats = ["foldx_ddg", "esm_naturalness"]
    X = candidates_to_matrix(rows, feats)
    y = np.array([r["iptm"] for r in rows])
    pipe = EnsemblePipeline(feats, hidden=8, n_ensembles=3, seed=0)
    pipe.train_phase1(X, y, lr=0.02, epochs=3000, weight_decay=0.01,
                      batch=16, patience=300, verbose=False)
    pred = pipe.score(X)
    r2 = 1 - np.sum((pred - y) ** 2) / np.sum((y - y.mean()) ** 2)
    assert r2 > 0.5


def test_export_load_roundtrip():
    rows = _toy_rows()
    feats = ["foldx_ddg", "esm_naturalness"]
    X = candidates_to_matrix(rows, feats)
    y = np.array([r["iptm"] for r in rows])
    pipe = EnsemblePipeline(feats, hidden=8, n_ensembles=2, seed=1)
    pipe.train_phase1(X, y, epochs=1500, verbose=False)
    import json, tempfile, os
    fd = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    fd.close()
    pipe.export(fd.name)
    p2 = EnsemblePipeline.load(fd.name)
    np.testing.assert_allclose(pipe.score(X), p2.score(X), atol=1e-9)
    os.remove(fd.name)


def test_composite_rank_weighted():
    rows = _toy_rows()
    ranked = composite_rank(rows, weights={"foldx_ddg": 1.0, "esm_naturalness": 1.0},
                            mode="weighted")
    assert ranked[0]["composite_score"] >= ranked[-1]["composite_score"]


def test_composite_rank_pareto():
    rows = _toy_rows(30)
    ranked = composite_rank(rows, mode="pareto",
                             objectives=["foldx_ddg", "esm_naturalness"])
    # pareto_rank present and finite
    assert all("pareto_rank" in r for r in ranked)
    assert ranked[0]["pareto_rank"] <= ranked[-1]["pareto_rank"]


def test_merge_sources():
    a = [{"name": "x", "foldx_ddg": 1.0}]
    b = [{"name": "x", "esm_naturalness": 2.0}, {"name": "y", "esm_naturalness": 3.0}]
    m = merge_sources([a, b], on="name")
    byname = {r["name"]: r for r in m}
    assert byname["x"]["foldx_ddg"] == 1.0 and byname["x"]["esm_naturalness"] == 2.0
    assert "y" in byname


def test_suggest_next_batch():
    rows = _toy_rows(20)
    scores = np.arange(20, dtype=float)
    stds = np.abs(np.random.default_rng(0).normal(size=20))
    picked = suggest_next_batch(rows, scores, stds, k=5)
    assert len(picked) == 5


def test_apply_pose_gate():
    rows = [{"name": "a", "sc_dockq": 0.40},
            {"name": "b", "sc_dockq": 0.15},
            {"name": "c", "sc_dockq": float("nan")},
            {"name": "d"}]                       # missing -> 0, never blank
    out = apply_pose_gate(rows)
    assert [r["pose_pass"] for r in out] == [1, 0, 0, 0]
    # custom threshold / key
    out2 = apply_pose_gate([{"name": "a", "dq": 0.3}], dockq_key="dq",
                           threshold=0.25)
    assert out2[0]["pose_pass"] == 1


def test_calibrate_controls_separation():
    rng = np.random.default_rng(3)
    rows = []
    # ceiling: clearly higher iptm/quality
    for i in range(6):
        rows.append({"name": f"ceil_{i}", "role": "ceiling",
                     "foldx_ddg": rng.normal(-2.5, 0.4),
                     "esm_naturalness": rng.normal(0.7, 0.2),
                     "iptm": rng.normal(0.85, 0.03)})
    for i in range(6):
        rows.append({"name": f"floor_{i}", "role": "floor",
                     "foldx_ddg": rng.normal(1.0, 0.4),
                     "esm_naturalness": rng.normal(-0.3, 0.2),
                     "iptm": rng.normal(0.35, 0.05)})
    feats = ["foldx_ddg", "esm_naturalness"]
    X = candidates_to_matrix(rows, feats)
    y = np.array([r["iptm"] for r in rows])
    pipe = EnsemblePipeline(feats, hidden=6, n_ensembles=3, seed=0)
    pipe.train_phase1(X, y, lr=0.02, epochs=2000, weight_decay=0.01,
                      batch=16, patience=300, verbose=False)
    rep = calibrate_controls(pipe, rows)
    assert rep["n_ceiling"] == 6 and rep["n_floor"] == 6
    assert rep["ceiling_mean"] > rep["floor_mean"]
    assert rep["separation_z"] > 1.0
    assert all("ensemble_score" in c for c in rep["controls"])
