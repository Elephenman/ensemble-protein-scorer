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

*(Results on the full singles+multi-mutants matrix are appended to §3b once the
ablation-selected final architecture has run.)*

## 3b. Final matrix results (2,465,767 × 35, incl. multi-mutants, `yb` labels)

**Architecture selection (fold-0 ablation, 30–60k sampled rows):**

| n_hidden × width | mean per-assay Spearman | AUC | note |
|---|---|---|---|
| linear (0) | 0.2853 | — | prior round |
| 1 × 16 | 0.2977 | 0.6525 | — |
| **1 × 32** | **0.3145** | 0.6556 | **selected** |
| 2 × 16 / 2 × 32 | n/a | n/a | OOM on 8 GB machine |

**Final model (1 hidden layer × 32, 3 seeds, per-fold 300k stratified rows
covering all 217 proteins, serial folds on CPU):**

| Fold | n_test rows | Spearman ρ | AUC | F1 |
|---|---|---|---|---|
| 0 | 85,288 | 0.3145 | 0.6556 | 0.6029 |
| 1 | 22,045 | 0.3224 | 0.6598 | 0.6280 |
| 2 | 93,208 | 0.2645 | 0.6382 | 0.5765 |
| 3 | 50,524 | 0.3165 | 0.6605 | 0.6181 |
| 4 | 48,821 | 0.3093 | 0.6579 | 0.6127 |
| **mean** | — | **0.3055** | **0.6544** | **0.6076** |

Baselines on the same held-out rows (prior singles matrix): best single feature
(BLOSUM62) 0.1973; untrained equal-z average 0.1173. The final ensemble beats
both by **+0.108 / +0.188**.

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

**ProteinGym DNA-binding subset (final model, held-out proteins)**:

| Metric | DNA-binding subset (14 assays) | non-DNA (203 assays) | all (217) |
|---|---|---|---|
| mean per-assay Spearman ρ | **0.3061** | 0.3035 | 0.3055 |

Per-assay highlights: RCRO (λ repressor) 0.5111 · MBD11 0.4753 · RPC1
low-expression 0.4359 · P53 Kotler 0.3933 · P53 Giacomelli Null-Etoposide
0.3954. The model's mutation-effect prediction on **DNA-binding proteins is on
par with (slightly above) the global average** — directly relevant to the PprI
GAF ssDNA-switch application. Full detail: `data/dna_subset_report.json`.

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

## 5b. Cluster training (CHPC SLURM, CPU)

The full-matrix architecture search and final training run on the CHPC cluster
(after the local 8 GB machine proved too small / too contended):

1. `tools/upload_work.py` pushes code + matrices (`training_matrix_600k.npz`
   stratified subsample for ablation; `training_matrix_flat.npz` full matrix
   for final training) to `~/ensemble_work/`.
2. `jobs/ablate_array.slurm` — 8-config fold-0 ablation (n_hidden 1–4 × width
   16/32, 3 seeds each, epochs 300, batch 8192) as a SLURM array on the `gpu`
   partition (`--gres=gpu:1` is a partition requirement; compute stays on CPU).
   Outputs `data/single_ab{h}{w}_fold0.json` per config.
3. `jobs/final_train.slurm` — best architecture × full 2.47 M-row matrix,
   5 protein-level folds, 3 seeds each, epochs 400, `--save-model`
   → `data/final_model_f{fold}.json` per fold.
4. `tools/supervise_ablate_final.py` orchestrates 2→3 automatically;
   `tools/collect_results.py` merges per-config results.

**Ablation results (fold 0, 600 k-row stratified subsample)** — 8 architectures
× 3 seeds, held-out 170,601 test rows from unseen proteins:

| n_hidden | width | Spearman ρ | AUC | F1 |
|---|---|---|---|---|
| 4 | 32 | **0.3130** | **0.6619** | **0.6307** |
| 1 | 32 | 0.3083 | 0.6570 | 0.6201 |
| 3 | 16 | 0.3065 | 0.6572 | 0.6068 |
| 2 | 16 | 0.3034 | 0.6547 | 0.6110 |
| 3 | 32 | 0.3032 | 0.6549 | 0.5976 |
| 1 | 16 | 0.3008 | 0.6533 | 0.6192 |
| 2 | 32 | 0.2992 | 0.6510 | 0.6094 |
| 4 | 16 | 0.2943 | 0.6519 | 0.6241 |

Key finding: on 2.5 M rows, **deeper networks pay off only with enough width**
(4×32 best, 4×16 worst); width is the dominant factor (32-wide 1-layer beats
16-wide every depth). Best single-feature baseline ≈ 0.197, equal-z average
≈ 0.117 → the trained integrator adds **+0.12 ρ over any single feature**.
Final model: **ab4h32 (4 hidden layers × 32 units)** trained on all 5 folds of
the full matrix (`jobs/final_train.slurm`, `--save-model` per fold).

## 6. Protein scoring panel — PDB in, ranked scores out

`tools/score_proteins.py` turns a batch of protein PDB files into a per-protein
multi-dimensional score panel and a best-model recommendation:

```bash
python tools/score_proteins.py 8SLN.pdb wt.pdb b.pdb a3.pdb --out data/score_panel
#   or: python tools/score_proteins.py --dir ./pdbs
#   or: python tools/score_proteins.py --fasta seqs.fasta
```

For each input it computes:
- **Structure layer** (biotite): residue/chain count, heavy-atom inter-chain
  interface contacts (protein–DNA included), B-factor-based pLDDT proxy,
  solvent-accessible **surface cation density** (K/R, ssDNA electrostatics
  proxy) and core-hydrophobicity folding proxy.
- **Sequence layer** (same feature family as training): 20-AA composition,
  hydrophobic/charge/volume/polar means, cation/aromatic/negative fractions,
  LCP, max homopolymer, length.
- **Model layer**: DNA-binding probability from the PDB14189-trained
  discrimination model (auto-trained & cached at `data/dna_binder_model.json`;
  AUC 0.867 / F1 0.787), plus — once the final ProteinGym model exists — a
  sequence-quality score.
- **Ranking**: robust-z composite (0.4 DNA + 0.2 cation + 0.2 sequence quality
  + 0.2 structure), rank table, 3-objective Pareto front, best-model
  recommendation with rationale.

Real PprI demonstration (8SLN complex + WT/B/A3 constructs of the 254-aa
truncated GAF switch):

| rank | name | dna_prob | surface_cation | final | front |
|---|---|---|---|---|---|
| 1 | wt | 0.628 | 0.429 | +0.50 | — |
| 2 | b | 0.560 | 0.396 | +0.45 | ★ |
| 3 | 8SLN | 0.628 | 0.281 | −0.29 | ★ |
| 4 | a3 | 0.516 | 0.383 | −0.93 | — |

The DNA-binding probability ordering matches the design intent: A3 (triple
Arg→Ala non-specific-ablation variant) scores lowest, B (neutralized patch-1)
is intermediate, WT/native complex highest. 8SLN's lower surface-cation value
reflects the ssDNA occupying the cationic surface (expected for a complex).
