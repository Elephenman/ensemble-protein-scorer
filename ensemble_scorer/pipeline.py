# -*- coding: utf-8 -*-
"""
pipeline.py — ensemble scoring pipeline (assemble / normalize / train / rank)
============================================================================

Two-phase training (the "automated evaluation + screening reinforcement" loop):

  Phase 1 — pseudo-label distillation (bootstrap, self-training)
      Train the 1–2 layer net to predict an *expensive* structure-prediction
      score (default: AF3/Boltz ipTM) from *cheap* intrinsic features
      (FoldX / APBS / ESM / LigandMPNN / RFdiffusion / Rosetta).
      Payoff: after distillation, new candidates get an ipTM estimate without
      re-running AF3/Boltz on a GPU. Analogous to the Claude binder workflow's
      "ensemble of co-folding predictors", but reversed (cheap -> expensive).

  Phase 2 — experimental-label fine-tuning (screening reinforcement)
      When wet-lab labels arrive (EMSA Kd, binder 0/1, activity), fine-tune the
      net so the ranking aligns with real outcomes. This is the closed loop:
      each batch of experiments flows back and strengthens the scorer. Matches
      the 2026 Nature BoNT result that computational metrics predict experiment
      only "modestly" — so we learn the residual from data.

Extras for precision:
  * multi-seed ensembling (report mean ± std),
  * temperature scaling of binder probabilities,
  * Pareto-front ranking (multi-objective, no ad-hoc weights),
  * uncertainty sampling for the next wet-lab batch (active learning).
"""
from __future__ import annotations
import json
import math
import numpy as np
from . import schema
from .model import EnsembleScorerNet, fit_temperature
from .normalize import make_scaler, orient_features


# ----------------------- candidate table I/O -----------------------
def candidates_to_matrix(cands, feature_names):
    X = np.full((len(cands), len(feature_names)), np.nan)
    for i, c in enumerate(cands):
        for j, fn in enumerate(feature_names):
            X[i, j] = c.get(fn, np.nan)
    return X


def read_candidates_csv(path):
    import csv
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            for k, v in list(r.items()):
                try:
                    r[k] = float(v) if v not in ("", "nan", "None") else np.nan
                except ValueError:
                    pass
            rows.append(r)
    return rows


def write_candidates_csv(path, rows, cols=None):
    import csv
    if cols is None:
        cols = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def merge_sources(sources: list, on: str = "name"):
    """Merge several lists of dicts (parsed tool outputs) on a shared key.
    Generic — no project-specific string matching."""
    out = {}
    for src in sources:
        for row in src:
            key = row.get(on)
            if key is None:
                continue
            key = str(key)
            out.setdefault(key, {on: key})
            out[key].update(row)
    return list(out.values())


# ----------------------- NaN imputation -----------------------
def impute_median(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float).copy()
    for j in range(X.shape[1]):
        med = np.nanmedian(X[:, j])
        if math.isnan(med):
            med = 0.0
        X[np.isnan(X[:, j]), j] = med
    return X


# ----------------------- pipeline -----------------------
class EnsemblePipeline:
    def __init__(self, feature_names, hidden: int = 12, act: str = "tanh",
                 scaler_kind: str = "zscore", n_ensembles: int = 1, seed: int = 0):
        self.feature_names = list(feature_names)
        self.hidden = hidden
        self.act = act
        self.scaler_kind = scaler_kind
        self.n_ensembles = max(1, n_ensembles)
        self.seed = seed
        self.scaler = make_scaler(scaler_kind)
        self.nets = []
        self.temperature = 1.0
        self.trained_phase1 = False
        self.trained_phase2 = False

    def _prepare(self, X, fit: bool):
        X = np.asarray(X, dtype=float)
        hib = schema.higher_is_better_list(self.feature_names)
        Xo = orient_features(X, hib)                 # higher == better
        Xo = impute_median(Xo)                        # fill NaN before scaling
        if fit:
            self.scaler.fit(Xo)
        Z = self.scaler.transform(Xo)
        return Z

    # ---- Phase 1 ----
    def train_phase1(self, X, y, X_val=None, y_val=None, **kw):
        Z = self._prepare(X, fit=True)
        Zv = self._prepare(X_val, fit=False) if X_val is not None else None
        self.nets = []
        for s in range(self.n_ensembles):
            net = EnsembleScorerNet(len(self.feature_names), self.hidden, self.act,
                                    seed=self.seed + s)
            net.train(Z, y, Zv, y_val, loss="mse", **kw)
            self.nets.append(net)
        self.trained_phase1 = True
        return {"nets": self.n_ensembles, "trained": True}

    # ---- Phase 2 (fine-tune from Phase-1 weights) ----
    def train_phase2(self, X, y_exp, X_val=None, y_val=None, **kw):
        if not self.nets:
            raise RuntimeError("Call train_phase1 before train_phase2.")
        Z = self._prepare(X, fit=False)
        Zv = self._prepare(X_val, fit=False) if X_val is not None else None
        kw.setdefault("loss", "bce")
        for net in self.nets:
            net.train(Z, y_exp, Zv, y_val, **kw)
        # temperature on val (falls back to 1.0 if no val)
        if Zv is not None and y_val is not None:
            self.temperature = fit_temperature(self.nets[0], Zv, y_val)
        self.trained_phase2 = True
        return {"temperature": self.temperature, "trained": True}

    # ---- inference ----
    def score(self, X) -> np.ndarray:
        Z = self._prepare(X, fit=False)
        return np.mean([net.predict_score(Z) for net in self.nets], axis=0)

    def uncertainty(self, X):
        Z = self._prepare(X, fit=False)
        preds = np.stack([net.predict_score(Z) for net in self.nets], axis=0)
        return preds.mean(axis=0), preds.std(axis=0)

    def predict_binder_prob(self, X) -> np.ndarray:
        Z = self._prepare(X, fit=False)
        return np.mean([net.predict_prob(Z, self.temperature) for net in self.nets], axis=0)

    def feature_importance(self):
        avg = np.mean([net.feature_importance() for net in self.nets], axis=0)
        return dict(zip(self.feature_names, avg.tolist()))

    # ---- persistence ----
    def export(self, path):
        json.dump({
            "feature_names": self.feature_names,
            "hidden": self.hidden, "act": self.act,
            "n_hidden": int(getattr(self, "n_hidden", 1)),
            "scaler_kind": self.scaler_kind, "n_ensembles": self.n_ensembles,
            "temperature": self.temperature,
            "nets": [n.export_weights() for n in self.nets],
            "scaler": self.scaler.to_dict(),
            "trained_phase1": self.trained_phase1,
            "trained_phase2": self.trained_phase2,
        }, open(path, "w"), indent=2)

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        p = cls(d["feature_names"], hidden=d["hidden"], act=d["act"],
                scaler_kind=d.get("scaler_kind", "zscore"),
                n_ensembles=len(d["nets"]))
        n_hidden = int(d.get("n_hidden", 1))
        p.nets = [EnsembleScorerNet.from_weights(w, d["hidden"], d["act"],
                                                 n_hidden=n_hidden)
                  for w in d["nets"]]
        p.scaler = type(p.scaler).from_dict(d["scaler"])
        p.temperature = d.get("temperature", 1.0)
        p.trained_phase1 = d.get("trained_phase1", False)
        p.trained_phase2 = d.get("trained_phase2", False)
        return p


# ----------------------- ranking -----------------------
def _oriented_z(cands, names):
    X = candidates_to_matrix(cands, names)
    hib = schema.higher_is_better_list(names)
    Xo = orient_features(X, hib)
    Xo = np.where(np.isnan(Xo), np.nanmedian(Xo, axis=0), Xo)
    mu = np.nanmean(Xo, axis=0); sd = np.nanstd(Xo, axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    return (Xo - mu) / sd, dict(zip(names, range(len(names))))


def composite_rank(cands, ensemble_score=None, weights: dict = None,
                   mode: str = "weighted", objectives: list = None, top_n: int = None):
    """Transparent cold-start / explainable ranking.

    mode='weighted' : oriented z-scores weighted by `weights` (or 1.0 each).
    mode='pareto'   : non-dominated sorting on `objectives` (higher better);
                      returns Pareto rank (0 = best front). Use when objectives
                      conflict (e.g. stability vs specificity) and you refuse to
                      fix weights a priori.
    `ensemble_score`: optional NN score; if given, its z is added with weight
                      `weights.get('__ensemble__', 1.0)`.
    """
    if ensemble_score is not None:
        ens = np.asarray(ensemble_score, float)
        ens_z = (ens - np.mean(ens)) / (np.std(ens) + 1e-9)
    else:
        ens_z = None

    if mode == "pareto":
        objs = objectives or schema.INTRINSIC_NAMES + schema.STRUCTURE_NAMES
        Z, idx = _oriented_z(cands, objs)
        if ens_z is not None:
            Z = np.column_stack([Z, ens_z])
            objs = objs + ["__ensemble__"]
        ranks = _pareto_front(Z)  # 0 = best
        out = []
        for i, c in enumerate(cands):
            cc = dict(c)
            cc["pareto_rank"] = int(ranks[i])
            if ens_z is not None:
                cc["ensemble_score"] = float(ens_z[i])
            out.append(cc)
        out.sort(key=lambda x: x["pareto_rank"])
        return out[:top_n] if top_n else out

    # weighted
    w = weights or {}
    used = [n for n in (schema.INTRINSIC_NAMES + schema.STRUCTURE_NAMES) if w.get(n)]
    Z, idx = _oriented_z(cands, used) if used else (np.zeros((len(cands), 0)), {})
    comp = np.zeros(len(cands))
    for n in used:
        comp += w[n] * Z[:, idx[n]]
    if ens_z is not None:
        comp += w.get("__ensemble__", 1.0) * ens_z
    out = []
    for i, c in enumerate(cands):
        cc = dict(c)
        cc["composite_score"] = float(comp[i])
        if ens_z is not None:
            cc["ensemble_score"] = float(ens_z[i])
        out.append(cc)
    out.sort(key=lambda x: x["composite_score"], reverse=True)
    return out[:top_n] if top_n else out


def _pareto_front(Z: np.ndarray) -> np.ndarray:
    """Return Pareto rank (0 = non-dominated) for a (n, m) matrix, higher better."""
    Z = np.asarray(Z, float)
    n = Z.shape[0]
    rank = np.zeros(n, dtype=int)
    dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # j dominates i if j >= i in all objs and > in at least one
            if np.all(Z[j] >= Z[i]) and np.any(Z[j] > Z[i]):
                dominated[i] = True
                break
    rank[dominated] = 1
    # simple iterative refinement for deeper fronts
    remaining = dominated.copy()
    r = 1
    while remaining.any():
        cur = np.where(remaining)[0]
        new_dom = np.zeros(n, dtype=bool)
        for i in cur:
            for j in cur:
                if i == j:
                    continue
                if np.all(Z[j] >= Z[i]) and np.any(Z[j] > Z[i]):
                    new_dom[i] = True
                    break
        rank[np.where(remaining)[0][new_dom[remaining]]] = r + 1
        remaining = remaining & ~new_dom
        r += 1
        if r > n:
            break
    return rank


def suggest_next_batch(cands, scores, stds, k: int = 5, key: str = "name"):
    """Active learning: return the k candidates with highest prediction std
    (least confident) to send to the next wet-lab batch."""
    order = np.argsort(-np.asarray(stds, float))
    return [cands[i] for i in order[:k]]


# ----------------------- pose gate & controls calibration -----------------------
def apply_pose_gate(cands, dockq_key: str = "sc_dockq",
                    threshold: float = 0.23, out_key: str = "pose_pass"):
    """Add a mechanical pose-PASS column to candidate rows.

    pose_pass = 1 iff sc_dockq is present and >= threshold (default 0.23,
    the 'acceptable' DockQ cutoff). Missing/NaN DockQ -> 0, never a blank,
    so downstream ranking can order by pose_PASS DESC like the campaign prompt.
    """
    out = []
    for c in cands:
        cc = dict(c)
        v = cc.get(dockq_key)
        try:
            vf = float(v)
            cc[out_key] = 1 if (not np.isnan(vf) and vf >= threshold) else 0
        except (TypeError, ValueError):
            cc[out_key] = 0
        out.append(cc)
    return out


def calibrate_controls(pipe, controls, score_key: str = "ensemble_score",
                       role_key: str = "role"):
    """Score labeled controls through a trained pipeline and report separation.

    controls : list of candidate dicts with a `role` ('ceiling' or 'floor').
    ceiling  : native/known-positive complexes (e.g. the wild-type complex).
    floor    : constructed negatives (scrambled sequence, OFF-state pair, ...).

    Returns a dict with per-control scores, ceiling/floor means and a
    separation z = (mean_ceiling - mean_floor) / pooled_std. Use the separation
    as a calibration sanity check for every design wave: it should stay clearly
    positive and stable across waves, and is reported alongside every ranked
    sheet (matches the 'ceiling/floor band' discipline of the campaign prompt).
    """
    X = candidates_to_matrix(controls, pipe.feature_names)
    s = pipe.score(X)
    for c, v in zip(controls, s):
        c[score_key] = float(v)
    ceil = [c[score_key] for c in controls if c.get(role_key) == "ceiling"]
    floor = [c[score_key] for c in controls if c.get(role_key) == "floor"]
    pooled = ceil + floor
    sep = float("nan")
    if len(pooled) >= 4 and np.std(pooled) > 1e-12:
        sep = (np.mean(ceil) - np.mean(floor)) / float(np.std(pooled))
    return {
        "controls": controls,
        "n_ceiling": len(ceil),
        "n_floor": len(floor),
        "ceiling_mean": float(np.mean(ceil)) if ceil else None,
        "floor_mean": float(np.mean(floor)) if floor else None,
        "separation_z": sep,
        "note": "separation_z = (mean_ceiling - mean_floor)/pooled_std; "
                "expect clearly positive and stable across waves.",
    }
