# -*- coding: utf-8 -*-
"""Tests for sequence-quality features (sequence.py)."""
import numpy as np
import pytest

from ensemble_scorer import sequence


def test_lcp_homopolymer_low():
    assert sequence.lcp_score("GGGGGGGGGGGGGGGGGGGG") < 1.5


def test_lcp_diverse_high():
    diverse = "ACDEFGHIKLMNPQRSTVWY" * 3
    assert sequence.lcp_score(diverse) > 5.0


def test_lcp_higher_is_better_ordering():
    homo = sequence.lcp_score("AAAAAAAAAAAAAAAAAAAA")
    div = sequence.lcp_score("ACDEFGHIKLMNPQRSTVWY" * 3)
    assert homo < div


def test_lcp_ignores_gaps_and_case():
    a = sequence.lcp_score("AAAA AAAA AAAA")
    b = sequence.lcp_score("aaaaaaaaaaaaaaaa")
    assert a == pytest.approx(b)


def test_lcp_empty_nan():
    assert np.isnan(sequence.lcp_score(""))


def test_max_homopolymer():
    assert sequence.max_homopolymer("AAABBBBBCC") == 5
    assert sequence.max_homopolymer("ABCDEF") == 1
    assert sequence.max_homopolymer("") == 0


def test_cys_parity():
    assert sequence.cys_parity("ACC") == 2
    assert sequence.cys_parity("ACCC") == 3
    assert sequence.cys_parity("AAA") == 0


def test_sequence_quality_bundle():
    r = sequence.sequence_quality("ACDEFGHIKLMNPQRSTVWY" * 3)
    assert set(["lcp_score", "max_homopolymer", "cys_parity"]).issubset(r.keys())
    assert r["max_homopolymer"] == 1
