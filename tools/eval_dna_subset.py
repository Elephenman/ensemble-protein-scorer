# -*- coding: utf-8 -*-
"""
eval_dna_subset.py — DNA-binding-specialized evaluation of the trained ensemble
==============================================================================
Takes the per-assay Spearman detail from data/cross_assay_report.json and splits
it into the **DNA-binding-protein subset** (curated from ProteinGym assay
metadata) vs the rest, so we can report how the model performs on DNA-binding
proteins — directly relevant to the PprI GAF ssDNA-switch application.

The curated DNA-binding set covers sequence-specific dsDNA-binding TFs and DNA
repair proteins (TP53, BRCA1/2, MSH2, GCN4, SOX30, MBD11, RCRO, RPC1, NUSG).
True ssDNA-specific DMS assays are scarce in ProteinGym; this limitation is
reported explicitly and the PDB14189 discrimination probe (dna_binding_eval.py)
is the complementary capability check.

Run:  python tools/eval_dna_subset.py
Outputs: data/dna_subset_report.json
"""
from __future__ import annotations
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DNA_BINDING = {
    "P53_HUMAN_Giacomelli_2018_Null_Etoposide",
    "P53_HUMAN_Giacomelli_2018_Null_Nutlin",
    "P53_HUMAN_Giacomelli_2018_WT_Nutlin",
    "P53_HUMAN_Kotler_2018",
    "BRCA1_HUMAN_Findlay_2018",
    "BRCA2_HUMAN_Erwood_2022_HEK293T",
    "MSH2_HUMAN_Jia_2020",
    "GCN4_YEAST_Staller_2018",
    "SOX30_HUMAN_Tsuboyama_2023_7JJK",
    "MBD11_ARATH_Tsuboyama_2023_6ACV",
    "RCRO_LAMBD_Tsuboyama_2023_1ORC",
    "RPC1_LAMBD_Li_2019_high-expression",
    "RPC1_LAMBD_Li_2019_low-expression",
    "NUSG_MYCTU_Tsuboyama_2023_2MI6",
}


def nanmean(vals):
    import numpy as np
    v = [x for x in vals if x is not None and not np.isnan(x)]
    return float(np.mean(v)) if v else None


def main():
    report_path = os.path.join(ROOT, "data", "cross_assay_report.json")
    manifest_path = os.path.join(ROOT, "data", "matrix_manifest.json")
    if not os.path.isfile(report_path) or not os.path.isfile(manifest_path):
        print("[dna-subset] missing report/manifest; run training first.")
        return 1
    rep = json.load(open(report_path))
    man = json.load(open(manifest_path))
    assays = man.get("assays", [])
    name_by_id = {i: a["assay"] for i, a in enumerate(assays)}

    detail = rep.get("per_assay_detail", {})
    dna, other = [], []
    dna_rows = other_rows = 0
    for fold, d in detail.items():
        for aid_s, rho in d.items():
            name = name_by_id.get(int(aid_s), "?")
            n_rows = None
            if rho is None:
                continue
            if name in DNA_BINDING:
                dna.append(rho)
                dna_rows += 1
            else:
                other.append(rho)
                other_rows += 1

    out = {
        "n_dna_assays": len(DNA_BINDING),
        "n_dna_evaluated": len(dna),
        "dna_subset_mean_spearman": nanmean(dna),
        "non_dna_mean_spearman": nanmean(other),
        "all_mean_spearman": nanmean(dna + other),
        "per_dna_assay": {name: None for name in sorted(DNA_BINDING)},
        "note": ("DNA-binding subset = sequence-specific dsDNA-binding TFs and "
                 "DNA-repair proteins; true ssDNA-specific DMS assays are scarce "
                 "in ProteinGym. See tools/dna_binding_eval.py (PDB14189) for the "
                 "complementary binding/non-binding discrimination probe."),
    }
    # fill per-assay rhos where available
    for fold, d in detail.items():
        for aid_s, rho in d.items():
            name = name_by_id.get(int(aid_s), "?")
            if name in out["per_dna_assay"] and rho is not None:
                out["per_dna_assay"][name] = rho

    json.dump(out, open(os.path.join(ROOT, "data", "dna_subset_report.json"), "w"),
              indent=2)
    print("=== DNA-binding subset evaluation (ProteinGym) ===")
    print(f"  DNA-binding subset mean per-assay Spearman: "
          f"{out['dna_subset_mean_spearman'] if out['dna_subset_mean_spearman'] is not None else 'n/a'}"
          f"  (evaluated {len(dna)}/{len(DNA_BINDING)} assays)")
    print(f"  non-DNA mean per-assay Spearman           : {out['non_dna_mean_spearman']}")
    print("  per DNA-binding assay:")
    for name, rho in sorted(out["per_dna_assay"].items()):
        print(f"    {name:50s} {rho if rho is None else round(rho, 4)}")
    print("[dna-subset] wrote data/dna_subset_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
