# -*- coding: utf-8 -*-
"""
model.py — lightweight ensemble-scoring network (pure NumPy, no CUDA)
====================================================================

Architecture (config-controlled, satisfies the "1–2 layer" constraint):
    hidden = 0  -> single linear layer (interpretable weighted sum):
                    s = w · z + b
    hidden > 0  -> two layers:
                    h = act(W1 · z + b1);  s = w2 · h + b2
  where z is the oriented+scaled feature vector.

Why pure NumPy (not PyTorch):
  * Target machines are 8 GB RAM / no NVIDIA GPU. A 1–2 layer net with a few
    hundred parameters trains and infers in microseconds on CPU.
  * The model is a genuine gradient-trained network (Adam), so it captures
    non-linear interactions between scorers — more flexible than a fixed
    weighted sum (e.g. the ipSAE : sc-DockQ ≈ 4:1 rule from the Claude binder
    workflow), while remaining auditable.

"More precise" additions over a plain MLP:
  * Multi-seed ensembling  — train k seeds, average predictions, report std
    (uncertainty-aware scoring; see EnsemblePipeline.nets).
  * Temperature scaling     — calibrate the binder probability on a held-out set
    so P(binder) is comparable across projects (fit_temperature).
"""
from __future__ import annotations
import numpy as np


def _adam_step(params, grads, m, v, t, lr=1e-2, b1=0.9, b2=0.999, eps=1e-8):
    for k in params:
        m[k] = b1 * m[k] + (1 - b1) * grads[k]
        v[k] = b2 * v[k] + (1 - b2) * (grads[k] ** 2)
        mhat = m[k] / (1 - b1 ** t)
        vhat = v[k] / (1 - b2 ** t)
        params[k] -= lr * mhat / (np.sqrt(vhat) + eps)


class EnsembleScorerNet:
    def __init__(self, d_in: int, hidden: int = 12, act: str = "tanh",
                 seed: int = 0, n_hidden: int = 1):
        """1–K layer net. `hidden=0` -> single linear layer (interpretable).
        `hidden>0` -> `n_hidden` hidden layers of width `hidden` followed by a
        linear output. K = n_hidden + 1 layers total (n_hidden=1 is the classic
        2-layer MLP)."""
        self.d_in = int(d_in)
        self.hidden = int(hidden)
        self.act = act
        self.n_hidden = max(0, int(n_hidden))
        rng = np.random.default_rng(seed)
        self.params: dict = {}
        if self.hidden > 0 and self.n_hidden > 0:
            # n_hidden hidden layers + linear output
            self.params["W1"] = rng.normal(0.0, 0.1, (self.hidden, self.d_in))
            self.params["b1"] = np.zeros(self.hidden)
            for k in range(2, self.n_hidden + 1):
                self.params[f"W{k}"] = rng.normal(0.0, 0.1, (self.hidden, self.hidden))
                self.params[f"b{k}"] = np.zeros(self.hidden)
            self.params[f"W{self.n_hidden + 1}"] = rng.normal(0.0, 0.1, (1, self.hidden))
            self.params[f"b{self.n_hidden + 1}"] = np.zeros(1)
        else:
            # linear
            self.params["W1"] = rng.normal(0.0, 0.1, (1, self.d_in))
            self.params["b1"] = np.zeros(1)

    # ---------- forward ----------
    def _activate(self, x):
        if self.act == "tanh":
            return np.tanh(x)
        if self.act == "relu":
            return np.maximum(0.0, x)
        return x

    def forward(self, z):
        z = np.asarray(z, dtype=float)
        if self.hidden > 0 and self.n_hidden > 0:
            h = z
            for k in range(1, self.n_hidden + 1):
                h = self._activate(h @ self.params[f"W{k}"].T + self.params[f"b{k}"])
            s = h @ self.params[f"W{self.n_hidden + 1}"].T + self.params[f"b{self.n_hidden + 1}"]
        else:
            s = z @ self.params["W1"].T + self.params["b1"]
        return s

    def predict_score(self, z) -> np.ndarray:
        return self.forward(z).ravel()

    def predict_prob(self, z, temperature: float = 1.0) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.forward(z).ravel() / max(temperature, 1e-6)))

    # ---------- training ----------
    def train(self, Z, y, Z_val=None, y_val=None, loss: str = "mse",
              lr: float = 1e-2, epochs: int = 3000, weight_decay: float = 1e-3,
              batch: int = 64, seed: int = 0, verbose: bool = True,
              patience: int = 200):
        Z = np.asarray(Z, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n = Z.shape[0]
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        best_val = np.inf
        best_params = {k: v.copy() for k, v in self.params.items()}
        best_epoch = 0
        t = 0
        bs = batch if (batch and batch < n) else n
        bs = max(1, bs)

        for epoch in range(1, epochs + 1):
            perm = rng.permutation(n)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                t += 1
                grads = self._backward(Z[idx], y[idx], loss)
                for k in grads:
                    grads[k] += weight_decay * self.params[k]
                _adam_step(self.params, grads, m, v, t, lr=lr)
            epoch_train_loss = self._loss(self.forward(Z).ravel(), y, loss)
            val_loss = self._loss(self.forward(Z_val).ravel(), y_val, loss) if Z_val is not None else None
            if val_loss is not None and val_loss < best_val - 1e-9:
                best_val = val_loss
                best_params = {k: v.copy() for k, v in self.params.items()}
                best_epoch = epoch
            if verbose and (epoch % max(1, epochs // 10) == 0):
                vl = f"{val_loss:.4f}" if val_loss is not None else "—"
                print(f"  epoch {epoch:5d}  train={epoch_train_loss:.4f}  val={vl}")
            if val_loss is not None and (epoch - best_epoch) >= patience:
                if verbose:
                    print(f"  early-stop at epoch {epoch} (best val={best_val:.4f} @ {best_epoch})")
                break
        # restore best (only meaningful when a val set was used)
        if Z_val is not None:
            self.params = best_params
        return {"epochs": best_epoch or epoch, "train_loss": float(epoch_train_loss),
                "val_loss": (float(best_val) if Z_val is not None else None),
                "converged": True}

    # ---------- losses / grads ----------
    def _loss(self, s, y, loss: str) -> float:
        if loss == "mse":
            return float(np.mean((s - y) ** 2))
        p = np.clip(1.0 / (1.0 + np.exp(-s)), 1e-6, 1 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def _backward(self, z, y, loss: str) -> dict:
        n = z.shape[0]
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        if self.hidden > 0 and self.n_hidden > 0:
            # forward, caching pre-activations and activations per layer
            acts = [z]
            for k in range(1, self.n_hidden + 1):
                a = acts[-1] @ self.params[f"W{k}"].T + self.params[f"b{k}"]
                acts.append(self._activate(a))
            h = acts[-1]
            s = h @ self.params[f"W{self.n_hidden + 1}"].T + self.params[f"b{self.n_hidden + 1}"]
        else:
            acts = [z]
            s = z @ self.params["W1"].T + self.params["b1"]
        if loss == "mse":
            ds = 2.0 * (s.ravel() - y) / n
        else:
            p = np.clip(1.0 / (1.0 + np.exp(-s.ravel())), 1e-6, 1 - 1e-6)
            ds = (p - y) / n
        ds = ds.reshape(-1, 1)
        if self.hidden > 0 and self.n_hidden > 0:
            # output layer
            grads[f"W{self.n_hidden + 1}"] = ds.T @ h
            grads[f"b{self.n_hidden + 1}"] = ds.sum(axis=0)
            dh = ds @ self.params[f"W{self.n_hidden + 1}"]
            # hidden layers back-to-front
            for k in range(self.n_hidden, 0, -1):
                hk = acts[k]
                dact = (1.0 - hk ** 2) if self.act == "tanh" else (
                    (hk > 0).astype(float) if self.act == "relu" else 1.0)
                dhb = dh * dact
                grads[f"W{k}"] = dhb.T @ acts[k - 1]
                grads[f"b{k}"] = dhb.sum(axis=0)
                if k > 1:
                    dh = dhb @ self.params[f"W{k}"]
        else:
            grads["W1"] = ds.T @ z
            grads["b1"] = ds.sum(axis=0)
        return grads

    # ---------- interpretability ----------
    def feature_importance(self) -> np.ndarray:
        """Linearized effective input weight (length d_in)."""
        if self.hidden > 0 and self.n_hidden > 0:
            w = np.abs(self.params[f"W{self.n_hidden + 1}"].ravel())
            for k in range(self.n_hidden, 0, -1):
                w = w @ np.abs(self.params[f"W{k}"])
            return w
        return self.params["W1"].ravel().copy()

    # ---------- (de)serialization ----------
    def export_weights(self) -> dict:
        return {k: v.tolist() for k, v in self.params.items()}

    @classmethod
    def from_weights(cls, weights: dict, hidden: int, act: str, n_hidden: int = 1):
        first = weights.get("W1", weights.get("W2"))
        d = len(first[0])
        net = cls(d_in=d, hidden=hidden, act=act, seed=0, n_hidden=n_hidden)
        net.params = {k: np.array(v, dtype=float) for k, v in weights.items()}
        return net


def fit_temperature(net, Z_val, y_val, temps=(0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)):
    """Grid-search a temperature that minimizes BCE on the val set.
    Returns the best temperature (1.0 if no val set)."""
    if Z_val is None or y_val is None:
        return 1.0
    Z_val = np.asarray(Z_val, float)
    y_val = np.asarray(y_val, float).ravel()
    s = net.forward(Z_val).ravel()
    best_t, best_loss = 1.0, np.inf
    for T in temps:
        p = np.clip(1.0 / (1.0 + np.exp(-s / T)), 1e-6, 1 - 1e-6)
        loss = -np.mean(y_val * np.log(p) + (1 - y_val) * np.log(1 - p))
        if loss < best_loss:
            best_loss, best_t = loss, T
    return float(best_t)
