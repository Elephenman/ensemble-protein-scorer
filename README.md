# ensemble-scorer

**A reusable, CPU-only ensemble scoring tool that fuses heterogeneous protein /
protein–DNA design scores into one calibrated, uncertainty-aware rank — built for
iterative *design → wet-lab → re-score* loops.**

`ensemble-scorer` takes the individual scores your pipeline already produces
(FoldX ΔΔG, APBS binding free energy, ESM naturalness, LigandMPNN confidence,
RFdiffusion confidence, Rosetta ΔΔG, plus structure-prediction confidence such as
AF3/Boltz ipTM/pTM) and learns how to combine them into a single, defensible
ranking. It is deliberately lightweight (pure NumPy, 1–2 layer network, Adam, no
CUDA) so it runs anywhere — including the 8 GB / no-GPU machines common in an
academic setting — and is **fully generic**: no project-specific variant names or
hard-coded authority numbers are baked in.

---

## Why this exists

Computational protein-design workflows produce *many* heterogeneous scores, each
measuring a different facet (stability, electrostatics, sequence naturalness,
interface confidence). Combining them is usually done with an ad-hoc weighted sum
whose weights are chosen by hand and never calibrated. That approach has three
problems:

1. **Sign errors** — stability scores (ΔΔG) are "lower is better" while language-model
   naturalness is "higher is better"; mixing axes by hand is error-prone.
2. **No uncertainty** — a single number hides how confident the model is, so you
   cannot tell which candidates are worth the next wet-lab batch.
3. **No learning loop** — the combination never improves from experimental outcomes.

`ensemble-scorer` addresses all three with a small, auditable network plus a
two-phase training scheme, and ships with a public-dataset validation harness.

---

## Scoring architecture

### Two-phase training (the automated evaluation + screening-reinforcement loop)

```
Phase 1 — pseudo-label distillation (bootstrap / self-training)
    Train the 1–2 layer net to predict an EXPENSIVE structure-prediction score
    (default: AF3/Boltz ipTM) from CHEAP intrinsic features
    (FoldX / APBS / ESM / LigandMPNN / RFdiffusion / Rosetta).
    Payoff: after distillation, new candidates get an ipTM estimate WITHOUT
    re-running AF3/Boltz on a GPU.

Phase 2 — experimental-label fine-tuning (screening reinforcement)
    When wet-lab labels arrive (EMSA Kd, binder 0/1, activity), fine-tune the net
    so the ranking aligns with real outcomes. Each batch of experiments flows back
    and strengthens the scorer. This is the closed loop.
```

### Self-designed "more precise" scoring logic

Beyond a plain MLP, the package adds:

| Component | What it does | Why it matters |
|---|---|---|
| **Orientation normalization** | Every feature is flipped so that *higher = better* before combination (`orient_features`). | Eliminates sign errors when mixing ΔΔG (lower=better) with ESM naturalness (higher=better). |
| **Robust scaler** (median / MAD) | `RobustZScorer` scales by `(x − median) / (1.4826·MAD)` instead of mean/std. | Resilient to small-cohort outliers and to all-NaN columns when a scorer was not run. |
| **Multi-seed ensembling + uncertainty** | Trains `k` seeds, reports mean ± std across them. | Turns the score into an *uncertainty-aware* rank; high-std candidates are exactly the ones to send to the next batch (active learning). |
| **Temperature scaling** | Grid-searches a calibration temperature on a held-out set (`fit_temperature`). | Makes `P(binder)` comparable across projects. |
| **Pareto-front ranking** | Non-dominated sorting on objectives (`composite_rank(mode="pareto")`). | Multi-objective ranking (stability vs specificity) with **no ad-hoc weights**. |
| **NaN-safe imputation** | Median-fills missing features per column before fit/score. | A scorer that wasn't run for some candidates no longer breaks the pipeline. |
| **Pose self-consistency gate (DockQ)** | Clean-room DockQ between the designed complex and the seed-best predicted complex (`pose.py`, `enscore pose`); `pose_pass` = DockQ ≥ 0.23. | Directly answers "does the co-folder reproduce the pose I designed?" — the strongest zero-shot binding evidence; pose_FAIL rows sort to the bottom. |
| **Controls calibration** | Score ceiling/floor controls through a trained model and report separation z (`calibrate_controls`, `enscore calibrate`). | Every design wave is sanity-checked against native-positive (ceiling) and constructed-negative (floor) bands; separation must stay clearly positive and stable. |

---

## Feature registry

The tool consumes a **candidate table** (CSV or list of dicts) with any subset of
the columns below. Unknown columns are ignored; missing columns are imputed.

### Intrinsic features (produced by your own pipeline)

| Key | Meaning | Orientation (raw) | Source tool & official mechanism | Reference |
|---|---|---|---|---|
| `foldx_ddg` | ΔΔG of mutation (mutant − WT) | lower better | **FoldX `BuildModel`** — empirical force field; ΔΔG = ΔG(mut) − ΔG(wt) | Schymkowitz *et al.*, *NAR* 2005; Guerois *et al.*, *JMB* 2002 |
| `foldx_total_energy` | Total folding free energy ΔG | lower better | **FoldX `Stability`** | — |
| `apbs_dg_bind` | Electrostatic binding free energy ΔG_bind = G_complex − G_protein − G_DNA | lower better | **APBS** — Poisson–Boltzmann implicit solvent; ΔΔbG = ΔΔsG + ΔΔcG | Baker *et al.*, *PNAS* 2001; apbs.readthedocs.io |
| `apbs_dddg_bind` | ΔΔG_bind between two states | lower better | **APBS** (three-state cycle) | — |
| `esm_naturalness` | Sequence "naturalness" = −mean log-likelihood (NLL) | higher better | **ESM-2 / ESM-1v** — pseudo-log-likelihood under the protein language model | Lin *et al.*, *Science* 2023; Meier *et al.*, 2021 |
| `esm_min_dll` | Min ΔNLL (mutant − WT) — deleteriousness | lower better | **ESM** — log-likelihood ratio (LLR) | — |
| `ligmpnn_seqrec` | Sequence recovery of inverse-folded design | higher better | **LigandMPNN** — recovers native seq given structure | Dauparas *et al.*, *Science* 2022 |
| `ligmpnn_ligconf` | Ligand confidence = conditional log-likelihood of design given backbone+ligand | higher better | **LigandMPNN** | — |
| `rfdiff_conf` | RFdiffusion confidence (pLDDT / motif-scaffold score) | higher better | **RFdiffusion** — diffusion-generated structure confidence | Watson *et al.*, *Nature* 2023 |
| `rfdiff_scrmsd` | Self-consistency RMSD after inverse-folding | lower better | **RFdiffusion** eval | — |
| `rosetta_ddg` | Rosetta ΔΔG (cartesian_ddg) | lower better | **Rosetta** — ddG protocol | Kellogg *et al.*, *JCTC* 2011 |
| `lcp_score` | Local Composition Perplexity (windowed composition entropy) | higher better | **LCP** (own implementation, `sequence.py`) — 2^H of the amino-acid composition in a sliding window; 1 = homopolymer, ~20 = fully diverse | Shuai (Adaptyv); Claude multi-target campaign |
| `interface_cation_count` | R/K residues contacting the ligand (DNA) in the designed complex | lower better | **PoseAnalysis** (own) — non-specific electrostatics liability | — |
| `selectivity_delta_apbs` | APBS ΔG_bind(ON) − ΔG_bind(OFF) — switch selectivity | higher better | **APBS** (derived) — positive = ON > OFF | — |

### Structure-prediction confidence (Phase-1 labels / expensive scores)

| Key | Meaning | Orientation | Source & official mechanism | Reference |
|---|---|---|---|---|
| `iptm` | Interface predicted TM-score | higher better | **AF3 / Boltz-1** — from PAE bins over inter-chain residues | Abramson *et al.*, *Nature* 2024; Wohlwend *et al.*, 2024 |
| `ptm` | Predicted TM-score (global) | higher better | **AF3 / Boltz-1** | Jumper *et al.*, *Nature* 2021 |
| `plddt_avg` | Mean per-residue pLDDT | higher better | **AF3 / Boltz-1 / ESMFold** | — |
| `chain_ptm_dna` | Per-chain pTM for the DNA chain | higher better | **AF3 / Boltz-1** chain-level metric | — |
| `has_clash` | Binary clash flag | lower better | **AF3** `has_clash` output | — |
| `sc_dockq` | Self-consistency DockQ: designed complex vs seed-best predicted complex | higher better | **DockQ** (clean-room, `pose.py`) — fnat + scaled iRMSD/lRMSD, d0 = 8.5 Å | Basu & Wallner, *Bioinformatics* 2016 |
| `pose_pass` | Pose gate PASS at frozen threshold (default 0.23) | higher better | **DockQ** gate | — |
| `selectivity_delta_iptm` | ipTM(ON) − ipTM(OFF) — switch selectivity | higher better | **AF3 / Boltz-1** (derived) — positive = ON > OFF | — |

> **AF3 / Boltz ranking note.** The official AF3 model-ranking score is
> `0.8·ipTM + 0.2·pTM` (plus disorder-favouring and clash-penalising terms);
> Boltz-1 and Chai-1 use the same `0.8·ipTM + 0.2·pTM` weighting. `ensemble-scorer`
> treats `iptm`/`ptm` as independent orientation-normalized inputs and lets the
> network learn the optimal combination for *your* task, rather than hard-coding
> those weights.

---

## Installation

```bash
# CPU-only, pure NumPy — no CUDA needed
pip install -e .
# or, without an editable install:
pip install numpy
python -m pip install .
# optional: pose self-consistency (DockQ) needs the pure-Python parser biotite
pip install biotite
```

The `enscore` command-line entry point is installed automatically.

---

## Usage

### 1. As a library

```python
from ensemble_scorer import EnsemblePipeline, candidates_to_matrix
from ensemble_scorer.pipeline import composite_rank

# candidates: list of dicts with any subset of registry columns
pipe = EnsemblePipeline(feature_names, hidden=12, act="tanh",
                        scaler_kind="robust", n_ensembles=5, seed=0)

# Phase 1: distil intrinsic -> ipTM (pseudo-labels)
pipe.train_phase1(X_intrinsic, y_ipTM, lr=0.01, epochs=3000, patience=300)

# (later) Phase 2: fine-tune on wet-lab binder labels 0/1
pipe.train_phase2(X_intrinsic, y_binder)

# Score new candidates + report uncertainty
mean, std = pipe.uncertainty(X_new)        # active-learning signal
probs     = pipe.predict_binder_prob(X_new)

# Pose self-consistency: does AF3 reproduce the designed pose?
from ensemble_scorer.pose import self_consistency, compute_dockq
r = self_consistency("designed.pdb", "af3_seed_best.cif")   # dockq + pose_pass

# Sequence quality (LCP, homopolymer, Cys parity)
from ensemble_scorer.sequence import sequence_quality
sq = sequence_quality("ACDEFGHIKLMNPQRSTVWY" * 3)

# Controls calibration: ceiling/floor separation through a trained model
from ensemble_scorer.pipeline import calibrate_controls, apply_pose_gate
report = calibrate_controls(pipe, controls)                 # separation_z
rows   = apply_pose_gate(cands)                             # pose_pass column

# Two ranking modes
ranked = composite_rank(cands, ensemble_score=mean, mode="weighted",
                        weights={"foldx_ddg": 1.0, "__ensemble__": 1.0})
front  = composite_rank(cands, ensemble_score=mean, mode="pareto",
                        objectives=["foldx_ddg", "esm_naturalness", "iptm"])
```

### 2. CLI (`enscore`)

```bash
enscore train   candidates.csv  --target iptm  --out model.json   # Phase 1
enscore finetune model.json candidates.csv --target binder        # Phase 2
enscore score   model.json candidates.csv --out scored.csv
enscore rank    scored.csv --mode pareto --objectives foldx_ddg,esm_naturalness,iptm
enscore validate --dataset proteingym --dms dms.csv --nll nll.csv
enscore pose    --designed designed.pdb --predicted af3_seed_best.cif   # DockQ
enscore calibrate --model model.json --controls controls.csv           # ceiling/floor
```

### 3. Config-driven project integration (example)

`examples/ppri_build.py` shows how to wire the tool into a real project **without
hard-coding anything**. Mapping between raw scorer outputs and registry columns
lives in a JSON config (`ligandmpnn_system_map`, etc.), so the same tool serves any
future design. Run it against your own data paths; the PprI-specific application
stays in the private project directory.

---

## Validation

### Synthetic design demo (`examples/synthetic_demo.py`)

Self-contained, 60 designs across 4 variants:

- **Phase 1** distillation intrinsic → ipTM: **in-sample R² = 0.973, Pearson r = 0.987**.
- **Phase 2** screening reinforcement: designed binders separated cleanly
  (P(binder) ≈ 0.99 for the intended binder cluster).

### Public dataset — ProteinGym DMS (`examples/run_proteingym_validation.py`)

To validate the *integration logic* on public experimental data without needing a
GPU to compute ESM NLL for millions of mutants, we use the **ProteinGym**
deep-mutational-scanning benchmark (Notin *et al.*, *NeurIPS* 2023):

- Real target landscape: each DMS assay gives experimental fitness for hundreds of
  single mutants of a real protein — used as the supervised target.
- *Method mode* (default, when no precomputed ESM-NLL file is supplied): intrinsic
  features are synthesized from the **real** DMS landscape (some informative, some
  pure noise) and the ensemble is checked via leave-assay-out CV.

**Result (4 assays, leave-assay-out, robust scaler, 3 seeds, 1000 epochs):**

| Metric | Value |
|---|---|
| mean Spearman ρ | **0.825** |
| mean R² | **0.687** |
| per-assay Spearman range | 0.75 – 0.90 |

> **Network note.** The live ProteinGym download is blocked in some environments
> (e.g. behind the GFW). The script honours `HF_ENDPOINT` (set it to
> `https://hf-mirror.com` with a browser User-Agent for a reachable mirror) and
> fails over to a locally-generated real-format DMS stand-in after a short
> timeout. The training pipeline below downloads the real data via the mirror.

---

## Large-scale training on public data (ProteinGym DMS)

`tools/` implements an end-to-end, CPU-only training & validation pipeline on the
**ProteinGym** deep-mutational-scanning benchmark (Notin *et al.*, *NeurIPS* 2023;
217 proteins; **2,465,767 point & multi-point mutants** with experimental fitness —
696,311 single substitutions + 1,769,456 colon-separated multi-mutants):

```bash
HF_ENDPOINT=https://hf-mirror.com python tools/fetch_proteingym.py --workers 10
python tools/build_training_matrix.py            # -> data/training_matrix.npz (35-D)
python tools/final_train.sh                      # serial 5-fold final training
python tools/merge_single_folds.py --tag final   # -> data/cross_assay_report.json
python tools/eval_dna_subset.py                  # DNA-binding-specialized eval
```

1. **fetch** — threaded downloader with retries; all 217 DMS assay CSVs into
   `data/proteingym_dms/` (browser User-Agent; `HF_ENDPOINT` selects the mirror).
2. **build** — clean + featurize: parse single (`A1V`) and multi-mutant
   (`A673E:A692E`, ≤6 sites) forms, WT-validate every position against the
   reference sequence, drop synonyms/unparseable rows, then compute a
   **self-contained 35-feature vector** per mutant (BLOSUM62, physicochemical
   deltas & change counts, position extent, ±10 window composition, position /
   assay / year context, whole-sequence composition, LCP / homopolymer, and
   DNA-binding-propensity residue fractions). Labels: per-assay rank →
   normal-quantile z, plus a binary `yb` (per-assay median split) for AUC/F1.
   Proteins split into **5 deterministic protein-level folds** (no leakage).
3. **train** — architecture selected by fold-0 ablation (1 hidden layer × 32
   wins: 0.3145 vs linear 0.2853); final = serial 5-fold, per-fold 300 k
   stratified rows covering all 217 proteins, 3 seeds, early stopping.
   Reports **per-assay Spearman vs raw DMS** (plus AUC/F1 on `yb`) vs two honest
   baselines (each single feature; untrained equal-z average).

**Results (final model, held-out proteins): mean per-assay Spearman ρ = 0.3055
(folds 0.2645–0.3224), mean AUC 0.6544, mean F1 0.6076** — vs best single
feature 0.1973 and untrained equal-z average 0.1173. The DNA-binding-protein
subset (14 curated assays) scores **0.3061**, on par with the global mean —
directly relevant to DNA-binding design applications (e.g. the PprI GAF
ssDNA-switch project). Full breakdown: `VALIDATION.md`,
`data/cross_assay_report.json`, `data/dna_subset_report.json`.

---

## Repository layout

```
ensemble_scorer/
  normalize.py     orientation + NaN-safe scalers (zscore / robust)
  schema.py        generic feature registry + orientation metadata
  model.py         EnsembleScorerNet (1–2 layer, Adam) + temperature scaling
  pipeline.py      EnsemblePipeline, composite_rank, pareto, active learning,
                   pose gate, controls calibration
  pose.py          clean-room DockQ self-consistency (designed vs predicted)
  sequence.py      LCP / homopolymer / Cys-parity sequence-quality features
  parsers.py       format-driven parsers (AF3 csv, ESM tsv, APBS, LigandMPNN, FoldX, RFdiffusion)
  datasets.py      ProteinGym loaders + validation harness
  cli.py           `enscore` command
tools/
  fetch_proteingym.py        threaded ProteinGym DMS downloader (mirror-capable)
  fetch_supervisor.sh        retry loop until all 217 assays are present
  build_training_matrix.py   clean + featurize + protein-level folds
  train_cross_assay.py       CPU-parallel 5-fold cross-assay training + baselines
  blosum62.json              frozen BLOSUM62 (no runtime biopython dep)
examples/
  synthetic_demo.py        self-contained demo
  ppri_build.py            config-driven real-project integration (no hard-coding)
  run_proteingym_validation.py
tests/                     32 unit tests (model / normalize / pipeline / pose / sequence)
```

---

## License & citation

MIT License. If you use `ensemble-scorer` in published work, please cite the tool
and the underlying scorers listed in the feature table above.

Primary scorer references:
- FoldX — Schymkowitz J, *Nucleic Acids Res.* 33:W382 (2005); Guerois R, *J Mol Biol* 320:369 (2002).
- APBS — Baker NA, *PNAS* 98:10037 (2001).
- ESM — Lin Z, *Science* 379:1123 (2023); Meier J, 2021 (ESM-1v).
- LigandMPNN — Dauparas J, *Science* 378:49 (2022).
- RFdiffusion — Watson JL, *Nature* 620:1089 (2023).
- Rosetta ddG — Kellogg EH, *JCTC* 8:816 (2011).
- DockQ — Basu S, Wallner B, *Bioinformatics* 32:3339 (2016).
- AF3 / Boltz-1 / ipTM — Abramson J, *Nature* 630:493 (2024); Wohlwend J, 2024; Jumper J, *Nature* 596:583 (2021).
- ProteinGym — Notin P, *NeurIPS* 2023.
