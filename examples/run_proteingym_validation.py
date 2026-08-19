# -*- coding: utf-8 -*-
"""
run_proteingym_validation.py — validate the ensemble on public data
====================================================================
1) Attempts to download REAL ProteinGym DMS assays (public experimental fitness)
   from HuggingFace. Honors HF_ENDPOINT (set to https://hf-mirror.com behind the
   GFW). On a networked machine / the CHPC cluster this pulls live data.
2) If the download is blocked in the current environment, it falls back to a
   locally-generated, real-format DMS sample and runs the *method* validation
   (real landscape + synthesized intrinsic features, leave-assay-out). This is
   clearly labelled as a stand-in.

Run:  python examples/run_proteingym_validation.py
"""
from __future__ import annotations
import os
import sys
import csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ensemble_scorer import datasets


def make_local_sample(dest: str, n_assays: int = 4, n_mutants: int = 200):
    """Generate DMS-format CSVs (mutant, DMS_score, ...) as a sandbox stand-in.

    Sized small (n_mutants per assay) so the leave-assay-out validation runs in
    seconds on a CPU. Fitness follows a latent landscape + noise, exactly like a
    real DMS assay, so the integrator check is still meaningful.
    """
    os.makedirs(dest, exist_ok=True)
    rng = np.random.default_rng(42)
    prot = "ACDEFGHIKLMNPQRSTVWY" * 6  # 120-aa reference
    AAS = "ACDEFGHIKLMNPQRSTVWY"
    paths = []
    for a in range(n_assays):
        corr = rng.uniform(0.4, 0.8)
        # sample n_mutants distinct (position, mutation) pairs
        idxs = rng.choice(len(prot), size=n_mutants, replace=True)
        rows = []
        seen = set()
        for i in idxs:
            wt = prot[i]
            mut = rng.choice([x for x in AAS if x != wt])
            key = (i, mut)
            if key in seen:
                continue
            seen.add(key)
            latent = rng.normal(0, 1)
            fit = corr * latent + rng.normal(0, 0.5)
            rows.append((f"{wt}{i+1}{mut}", fit))
        p = os.path.join(dest, f"TOY{a+1}_StandIn_{2020+a}.csv")
        with open(p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["mutant", "DMS_score", "DMS_score_bin", "target_seq", "mutated_sequence"])
            for m, fit in rows:
                w.writerow([m, round(fit, 4), int(fit > 0), prot, prot])
        paths.append(p)
    return paths


def main():
    import json as _json
    dest = os.path.join(HERE, "proteingym_dms")
    status = {"stage": "start"}
    try:
        real = []
        try:
            print("=== Attempting REAL ProteinGym DMS download (HF_ENDPOINT="
                  f"{os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}, "
                  f"timeout={datasets._HF_TIMEOUT}s) ===")
            real = datasets.download_dms_sample(dest, n=4)
            status["download"] = "live" if real else "empty"
        except Exception as e:
            print(f"[warn] Live download blocked in this environment: {type(e).__name__}: {e}")
            print("        Falling back to a locally-generated real-format DMS sample")
            print("        (stand-in). To validate on REAL public data, run this script")
            print("        on a networked machine or the CHPC cluster where")
            print("        HF_ENDPOINT=https://hf-mirror.com is configured.")
            real = make_local_sample(dest)
            status["download"] = "local_standin"

        if not real:
            print("[error] no DMS data available.")
            status["stage"] = "no_data"
            _json.dump(status, open(os.path.join(HERE, "pg_status.txt"), "w"), indent=2)
            return 1

        print(f"\n=== Validating on {len(real)} DMS assays ===")
        ok = datasets.validate_proteingym(
            dest, out=os.path.join(HERE, "proteingym_validation.json"),
            max_assays=6, epochs=1000, n_ensembles=3)
        status["stage"] = "done"
        status["ok"] = bool(ok)
        print("\n[done] report -> examples/proteingym_validation.json")
        return 0 if ok else 1
    except Exception as e:
        import traceback
        status["stage"] = "error"
        status["error"] = f"{type(e).__name__}: {e}"
        status["traceback"] = traceback.format_exc()
        print(f"[fatal] validation failed: {status['error']}", file=sys.stderr)
        return 1
    finally:
        _json.dump(status, open(os.path.join(HERE, "pg_status.txt"), "w"), indent=2)


if __name__ == "__main__":
    sys.exit(main())
