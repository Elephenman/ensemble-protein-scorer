# -*- coding: utf-8 -*-
"""
sequence.py — sequence-quality features for the ensemble scorer
===============================================================
Lightweight, dependency-free sequence metrics:

  lcp_score        Local Composition Perplexity (windowed composition entropy).
                   Penalizes homopolymer / biased-composition stretches; higher
                   = more diverse local composition (2^H of the amino-acid
                   composition in a sliding window; 1 = homopolymer, up to 20
                   = fully diverse). Mirrors the LCP restraint used by the
                   Claude multi-target binder campaign.
  max_homopolymer  longest run of a repeated amino acid (liability).
  cys_parity       odd cysteine count flag (liability: unpaired Cys).
  sequence_quality bundled: lcp_score + max_homopolymer + cys_parity in one call.
"""
from __future__ import annotations
import math


def lcp_score(seq: str, window: int = 11) -> float:
    """Windowed local-composition perplexity (higher = better / more diverse).

    For every position i, take the window of up to `window` residues centered
    at i, compute the Shannon entropy H (bits) of the amino-acid composition,
    and average 2**H over all positions. A poly-glycine run scores ~1.0; a
    sequence sampling all 20 amino acids uniformly in every window scores ~20.
    """
    seq = "".join(seq.split()).upper()
    n = len(seq)
    if n == 0:
        return float("nan")
    w = max(2, min(window, n))
    half = w // 2
    acc = 0.0
    cnt = 0
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, lo + w)
        if hi - lo < 2:
            lo = max(0, i - half)
            hi = min(n, lo + w)
            hi = max(hi, lo + 2)
        piece = seq[lo:hi]
        counts = {}
        for aa in piece:
            counts[aa] = counts.get(aa, 0) + 1
        m = len(piece)
        H = -sum((c / m) * math.log2(c / m) for c in counts.values())
        acc += 2.0 ** H
        cnt += 1
    return float(acc / cnt) if cnt else float("nan")


def max_homopolymer(seq: str) -> int:
    """Longest run of a single amino acid (e.g. poly-A length)."""
    seq = "".join(seq.split()).upper()
    best, cur, prev = 0, 0, None
    for aa in seq:
        cur = cur + 1 if aa == prev else 1
        best = max(best, cur)
        prev = aa
    return best


def cys_parity(seq: str) -> int:
    """Number of cysteines; odd count flags a likely unpaired-Cys liability."""
    return "".join(seq.split()).upper().count("C")


def sequence_quality(seq: str, window: int = 11) -> dict:
    """Bundled sequence-quality features for one row of the candidate table."""
    return {
        "lcp_score": lcp_score(seq, window),
        "max_homopolymer": float(max_homopolymer(seq)),
        "cys_parity": float(cys_parity(seq)),
    }
