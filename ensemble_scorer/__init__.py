# -*- coding: utf-8 -*-
"""ensemble_scorer — lightweight deep-learning ensemble scorer for protein designs.

Integrates heterogeneous intrinsic scores (FoldX, APBS, ESM, LigandMPNN,
RFdiffusion, Rosetta) with structure-prediction confidence (AF3/Boltz ipTM/pTM)
via a 1–2 layer neural net. CPU-only, config-driven, reusable across projects.
"""
from .schema import (DEFAULT_FEATURES, INTRINSIC_NAMES, STRUCTURE_NAMES,
                     DEFAULT_PSEUDO_LABEL, Feature, get_feature,
                     higher_is_better_list, registry_to_yaml, coverage_report)
from .model import EnsembleScorerNet, fit_temperature
from .normalize import (orient_features, ZScorer, RobustZScorer, make_scaler)
from .pipeline import (candidates_to_matrix, read_candidates_csv, write_candidates_csv,
                       merge_sources, impute_median, EnsemblePipeline,
                       composite_rank, suggest_next_batch, apply_pose_gate,
                       calibrate_controls)
from . import pose, sequence

__version__ = "0.3.0"
__all__ = ["DEFAULT_FEATURES", "INTRINSIC_NAMES", "STRUCTURE_NAMES",
           "DEFAULT_PSEUDO_LABEL", "Feature", "get_feature",
           "higher_is_better_list", "registry_to_yaml", "coverage_report",
           "EnsembleScorerNet", "fit_temperature",
           "orient_features", "ZScorer", "RobustZScorer", "make_scaler",
           "candidates_to_matrix", "read_candidates_csv", "write_candidates_csv",
           "merge_sources", "impute_median", "EnsemblePipeline",
           "composite_rank", "suggest_next_batch", "apply_pose_gate",
           "calibrate_controls", "pose", "sequence"]
