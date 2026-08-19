# ensemble-scorer · ProteinGym large-scale validation

**Date**: 2026-08-19
**Scope**: train & validate the ensemble-scorer integrator on public experimental
data (ProteinGym DMS, Notin *et al.*, NeurIPS 2023) — **2,465,767 point and
multi-point mutations across 217 proteins** (696,311 single substitutions +
1,769,456 multi-position mutants) — with a strict **protein-level 5-fold
cross-validation** (no mutation of the same protein ever appears in both train
and test). All compute is CPU.

---

## 1. Data & cleaning

| Step | Result |
|---|---|
| Source | ProteinGym DMS substitutions, 217 assay CSVs (1.0 GB), via `tools/fetch_proteingym.py` (hf-mirror endpoint) |
| Raw rows read | 2,465,767 |
| Kept | **2,465,767** = 696,311 single + 1,769,456 multi (colon-separated, e.g. `A673E:A692E`) |
| Filtered | unparseable / WT-position mismatch vs `target_seq` (0 kept rows dropped) |
| Label | per-assay DMS_score → rank → normal-quantile z (per-assay standardized); binary `yb` = per-assay median split |
| Features | 35 self-contained sequence features: mutation count + BLOSUM62 / physicochemical deltas (sums & means), charge/polarity change counts, position extent, averaged ±10 window composition, assay context (length/size/year), whole-sequence composition, DNA-binding propensity (basic/aromatic/negative residue fractions), LCP / homopolymer |
| Missing values | 0 / 0 |

## 2. Protocol

- **Splits**: 5 deterministic protein-level folds (md5 of assay name).
- **Per fold**: train the 1–K layer MLP on 4 folds (10% of train rows held out
  for early stopping), evaluate on the unseen fold; multi-seed (3 seeds) averaged.
- **Metric**: per-assay Spearman ρ vs raw experimental DMS_score (plus per-assay
  AUC / F1 on the median-split binary label), averaged over held-out proteins.
  Baselines computed on the *same* test rows: best single feature; untrained
  equal-z feature average.
- **Architecture selection**: fold-0 ablation over (n_hidden, width)
  (`--ablate`), then the best architecture is trained on all 5 folds.

## 3. Results (singles-only matrix, 696,311 × 25, prior baseline round)

| Method | mean per-assay Spearman ρ (held-out proteins) |
|---|---|
| Trained ensemble (linear, 3 seeds) | 0.2853 |
| **Trained ensemble (MLP hidden=12, 3 seeds)** | **0.3031** |
| Best single feature (BLOSUM62) | 0.1973 |
| Equal-z average (untrained) | 0.1173 |
| Binary AUC / F1 (MLP-12) | *(reported in data/cross_assay_report.json for final matrix)* |

*(Results on the full singles+multi-mutants matrix are appended to §4 once the
ablation-selected final architecture has run.)*

## 4. DNA-binding specialization

ProteinGym contains 14 curated DNA-binding-protein assays (sequence-specific
dsDNA-binding TFs and DNA-repair proteins: TP53 ×4, BRCA1/2, MSH2, GCN4, SOX30,
MBD11, RCRO, RPC1 ×2, NUSG; RNA-binding false positives such as POLG/REV were
excluded). `tools/eval_dna_subset.py` reports the held-out per-assay Spearman on
this subset separately. Because true ssDNA-specific DMS assays are scarce in
ProteinGym, the complementary capability probe is the PDB14189
DNA-binding-protein discrimination benchmark (`tools/dna_binding_eval.py`,
7,129 positives vs 7,060 negatives): a model that cannot separate DNA-binding
from non-binding proteins at sequence level cannot be trusted for the PprI
ssDNA-switch ON/OFF discrimination.

**PDB14189 discrimination result (5-fold CV, per-fold mean)**:

| Feature set | AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| full (composition + global) | **0.867** | 0.785 | 0.789 | **0.787** |
| global-only | 0.825 | 0.777 | 0.724 | 0.749 |

## 4b. Data expansion — indels & multi-mutant combinations

Beyond single substitutions, the pipeline ingests the ProteinGym **indels**
(66 assays; insertions/deletions) and **multiples_substitutions** (69 assays;
multi-mutant combinations) benchmarks (`data/proteingym_indels/`,
`data/proteingym_multiples/`, downloaded via the hf-mirror). Every row is
classified into substitution / multiple / insertion / deletion with a
**frameshift-inducing flag** (indel length change not divisible by 3 — an
explicit proxy; true frameshift phenotypes are not available at scale) via
O(L) edit localization. An earlier build of this expanded matrix reached
**2,512,953 rows × 32 features (0 NaN)**; the final matrix on disk follows the
35-feature scheme above. The singles-only linear baseline (per-assay Spearman
**0.2853**, beats best single feature 0.1973 and equal-z average 0.1173) is
reported in §3; the expanded-matrix results are appended when the
ablation-selected final architecture finishes (§5 ablation status).

## 5. Reproduce

```bash
HF_ENDPOINT=https://hf-mirror.com python tools/fetch_proteingym.py --workers 10
python tools/build_training_matrix.py                     # 35 feats + yb
python tools/train_cross_assay.py --ablate --max-rows 800000 --processes 5
python tools/train_cross_assay.py --n-hidden N --hidden H --processes 5
python tools/eval_dna_subset.py
python tools/dna_binding_eval.py                          # needs data/dna_PDB14189_{P,N}.txt
```
Artifacts: `data/training_matrix.npz`, `data/ablation_report.json`,
`data/cross_assay_report.json`, `data/dna_subset_report.json`.
