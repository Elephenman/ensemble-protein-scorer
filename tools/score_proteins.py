# -*- coding: utf-8 -*-
"""
score_proteins.py — 蛋白打分面板 (Protein Scoring Panel)
================================================================
输入一组蛋白 PDB（或 FASTA），对每个蛋白输出多维度打分：
  1. 结构层  — biotite 从 PDB 直接计算（链数/残基数/链间界面/B-factor 代理
               pLDDT/表面阳离子密度/核心疏水折叠代理）
  2. 序列层  — 20 氨基酸组成 + 疏水/电荷/体积/极性 + 阳离子/芳香/酸性密度
               + LCP + 同聚物 + 长度（与 ProteinGym 训练特征同源）
  3. 模型层  — DNA 结合判别模型概率（PDB14189 训练，自动训练/缓存）+
               ProteinGym 综合质量模型评分（若存在 final_model.json）
  4. 综合评选 — z 分加权综合分 + 排名 + Pareto 前沿（DNA 结合 vs 序列质量
               vs 结构完整性）+ 每蛋白评述，输出最优模型推荐

用法:
  python tools/score_proteins.py pdb1.pdb pdb2.pdb ...
  python tools/score_proteins.py --dir ./pdbs
  python tools/score_proteins.py --fasta seqs.fasta
  python tools/score_proteins.py pdb/*.pdb --out data/panel

输出 (--out 前缀):
  <out>.csv   每蛋白 × 全维度打分表
  <out>.json  完整报告（特征 + 排名 + Pareto + 最优评选理由）
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from ensemble_scorer.model import EnsembleScorerNet   # noqa: E402
from ensemble_scorer import sequence as seqmod        # noqa: E402

# ---------------- sequence physico-chemistry (shared with training) ----------
AAS = "ACDEFGHIKLMNPQRSTVWY"
_HYD = {"I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "W": -0.9,
        "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8, "Y": -1.3, "P": -1.6, "H": -3.2,
        "D": -3.5, "E": -3.5, "Q": -3.5, "N": -3.5, "K": -3.9, "R": -4.5}
_CHG = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1}
_VOL = {"G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1, "P": 112.7,
        "N": 114.1, "T": 116.1, "E": 138.4, "V": 140.0, "Q": 143.8, "H": 153.2,
        "M": 162.9, "I": 166.7, "L": 166.7, "K": 168.6, "R": 173.4, "F": 189.9,
        "Y": 193.6, "W": 227.8}
_POL = {"R": 52.0, "N": 63.0, "D": 65.0, "Q": 68.0, "E": 65.0, "H": 73.0,
        "S": 57.0, "T": 66.0, "Y": 55.0, "K": 49.0, "W": 13.0, "A": 0.0,
        "G": 0.0, "I": 0.0, "L": 0.0, "P": 0.0, "F": 0.0, "M": 1.4, "C": 1.5, "V": 0.0}
_AAMAP = {a: i for i, a in enumerate(AAS)}
# PDB 3-letter -> 1-letter
_AA3 = {r.upper(): AAS[i] for i, r in enumerate(
    ["ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS", "LEU",
     "MET", "ASN", "PRO", "GLN", "ARG", "SER", "THR", "VAL", "TRP", "TYR"])}

DNA_MODEL_PATH = os.path.join(ROOT, "data", "dna_binder_model.json")
DNA_DATA_POS = os.path.join(ROOT, "data", "dna_PDB14189_P.txt")
DNA_DATA_NEG = os.path.join(ROOT, "data", "dna_PDB14189_N.txt")


# ------------------------------ sequence features ----------------------------
def featurize_seq(seq: str):
    """30-dim sequence features (identical to dna_binding_eval.py)."""
    f = []
    counts = np.zeros(20)
    for c in seq:
        if c in _AAMAP:
            counts[_AAMAP[c]] += 1
    fracs = counts / max(len(seq), 1)
    f += fracs.tolist()
    n = len(seq)
    f += [np.mean([_HYD.get(c, 0.0) for c in seq]) if n else 0.0,
          np.mean([_CHG.get(c, 0.0) for c in seq]) if n else 0.0,
          np.mean([_VOL.get(c, 0.0) for c in seq]) / 100.0 if n else 0.0,
          np.mean([_POL.get(c, 0.0) for c in seq]) / 100.0 if n else 0.0,
          sum(1 for c in seq if c in "KR") / n if n else 0.0,
          sum(1 for c in seq if c in "DE") / n if n else 0.0,
          sum(1 for c in seq if c in "FWY") / n if n else 0.0,
          float(seqmod.lcp_score(seq)),
          float(seqmod.max_homopolymer(seq)) / 10.0,
          float(np.log1p(n))]
    return f


# ------------------------------ structure features ---------------------------
def extract_structure(pdb_path: str) -> dict:
    """Structural features from a PDB file via biotite."""
    import biotite.structure as struc
    from biotite.structure.io.pdb import PDBFile

    f = PDBFile.read(pdb_path)
    arr = f.get_structure(model=1)
    chains = sorted(set(arr.chain_id))
    seqs = []
    for ch in chains:
        sub = arr[arr.chain_id == ch]
        # walk residues in order
        res_order = []
        seen = set()
        for rn in sub.res_id:
            if rn not in seen:
                seen.add(rn)
                res_order.append(rn)
        s = []
        for rn in res_order:
            res_atoms = sub[sub.res_id == rn]
            name = _AA3.get(str(res_atoms.res_name[0]).strip().upper())
            if name:
                s.append(name)
        if s:
            seqs.append("".join(s))
    seq = "".join(seqs) if seqs else ""

    n_res = int(sum(len(s) for s in seqs))
    n_chains = len(chains)

    # B-factor as pLDDT proxy (only when the annotation exists and looks like 0-100)
    bf_ok = 0.0
    mean_bf = np.nan
    if "b_factor" in arr.get_annotation_categories():
        bf = np.asarray(arr.b_factor, float)
        if len(bf):
            bf_ok = float(np.mean((bf >= 0) & (bf <= 100)))
            mean_bf = float(np.nanmean(bf))

    # inter-chain interface: heavy-atom pairs < 4.5 Å across different chains
    # (heavy-atom criterion also catches protein-DNA contacts, which have no Cα)
    heavy = arr[arr.element != "H"]
    n_interface = 0
    n_interface_res = 0
    if len(heavy) > 1 and n_chains > 1:
        coords = heavy.coord
        ch_ids = np.asarray(heavy.chain_id)
        res_keys = np.asarray(list(zip(heavy.chain_id, heavy.res_id)), dtype=object)
        # chunked pairwise to bound memory
        step = 500
        contact = []
        for i in range(0, len(heavy), step):
            d = np.linalg.norm(coords[i:i + step, None, :] - coords[None, :, :], axis=-1)
            m = d < 4.5
            m &= (ch_ids[i:i + step, None] != ch_ids[None, :])
            contact.append(np.argwhere(m))
        if contact:
            pairs = np.concatenate(contact)
            n_interface = int(len(pairs))
            res_pair = set()
            for i, j in pairs:
                res_pair.add((res_keys[i][0], int(res_keys[i][1])))
                res_pair.add((res_keys[j][0], int(res_keys[j][1])))
            n_interface_res = len(res_pair)

    # solvent-accessible surface analysis (per-residue SASA)
    surface_cation_frac = np.nan
    surface_cation_count = np.nan
    core_hydro_frac = np.nan
    try:
        sasa_arr = struc.sasa(arr, probe_radius=1.4, vdw_radii="Single")
        # per-residue max SASA over atoms
        resid_keys = list(zip(arr.chain_id, arr.res_id))
        res_sasa = {}
        res_names = {}
        for i, key in enumerate(resid_keys):
            res_sasa[key] = max(res_sasa.get(key, 0.0), float(sasa_arr[i]))
            res_names[key] = str(arr.res_name[i]).strip().upper()
        keys = list(res_sasa.keys())
        total_surface = 0
        surf_cation = 0
        core_res = 0
        core_hydro = 0
        for k in keys:
            s = res_sasa[k]
            aa1 = _AA3.get(res_names[k])
            if not aa1 or aa1 not in _AAMAP:
                continue
            if s >= 40.0:                       # exposed residue
                total_surface += 1
                if aa1 in "KR":
                    surf_cation += 1
            if s < 10.0:                        # buried residue
                core_res += 1
                if _HYD.get(aa1, 0.0) > 0.5:
                    core_hydro += 1
        if total_surface > 0:
            surface_cation_frac = surf_cation / total_surface
            surface_cation_count = int(surf_cation)
        if core_res > 0:
            core_hydro_frac = core_hydro / core_res
    except Exception as e:                      # SASA can fail on odd PDBs
        print(f"    [warn] SASA failed for {os.path.basename(pdb_path)}: {type(e).__name__}")

    return {
        "file": os.path.basename(pdb_path),
        "sequence": seq,
        "n_residues": n_res,
        "n_chains": n_chains,
        "bf_proxy_frac_ok": bf_ok,
        "mean_b_factor": mean_bf,
        "n_interface_contacts": n_interface,
        "n_interface_residues": n_interface_res,
        "surface_cation_frac": surface_cation_frac,
        "surface_cation_count": surface_cation_count,
        "core_hydro_frac": core_hydro_frac,
    }


# ------------------------------ DNA-binding model ----------------------------
def _load_fasta(path: str):
    seqs, cur = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                cur = []
            else:
                cur.append(line.upper())
        if cur:
            seqs.append("".join(cur))
    return seqs


def _train_dna_model() -> dict:
    """Train (and cache) the DNA-binding discrimination model on PDB14189."""
    if not (os.path.isfile(DNA_DATA_POS) and os.path.isfile(DNA_DATA_NEG)):
        print("    [warn] PDB14189 data not found; DNA model skipped.")
        return None
    pos = [s for s in _load_fasta(DNA_DATA_POS) if 50 <= len(s) <= 1000]
    neg = [s for s in _load_fasta(DNA_DATA_NEG) if 50 <= len(s) <= 1000]
    rng = np.random.default_rng(0)
    if len(neg) > len(pos):
        neg = list(rng.choice(neg, size=len(pos), replace=False))
    seqs = pos + neg
    y = np.array([1] * len(pos) + [0] * len(neg), np.int8)
    X = np.array([featurize_seq(s) for s in seqs], np.float32)
    # 90/10 train/val split (deterministic)
    idx = rng.permutation(len(y))
    nv = max(1, int(0.1 * len(y)))
    v, t = idx[:nv], idx[nv:]
    med = np.median(X[t], axis=0)
    mad = 1.4826 * np.median(np.abs(X[t] - med), axis=0)
    scale = np.where(mad < 1e-9, 1.0, mad)
    Zt = np.clip((X[t] - med) / scale, -10, 10)
    Zv = np.clip((X[v] - med) / scale, -10, 10)
    net = EnsembleScorerNet(X.shape[1], hidden=16, act="tanh", seed=0, n_hidden=2)
    net.train(Zt, y[t], Z_val=Zv, y_val=y[v], loss="bce", lr=0.02,
              epochs=1500, weight_decay=0.02, batch=512, patience=300,
              verbose=False)
    model = {"med": med.tolist(), "scale": scale.tolist(),
             "hidden": 16, "n_hidden": 2, "act": "tanh",
             "weights": net.export_weights(),
             "trained_on": f"PDB14189 P={len(pos)} N={len(neg)}"}
    json.dump(model, open(DNA_MODEL_PATH, "w"))
    print(f"    [dna] model trained on PDB14189 (P={len(pos)}, N={len(neg)}) -> "
          f"{os.path.relpath(DNA_MODEL_PATH, ROOT)}")
    return model


def _load_dna_model() -> dict:
    if os.path.isfile(DNA_MODEL_PATH):
        return json.load(open(DNA_MODEL_PATH))
    print("    [dna] no cached model; training on PDB14189 ...")
    return _train_dna_model()


def _dna_prob(model: dict, feats) -> float:
    if model is None:
        return np.nan
    x = np.clip((np.asarray(feats, float) - np.array(model["med"]))
                / np.array(model["scale"]), -10, 10)
    net = EnsembleScorerNet.from_weights(model["weights"], model["hidden"],
                                         model["act"], model["n_hidden"])
    s = float(net.predict_score(x.reshape(1, -1))[0])
    return float(1.0 / (1.0 + np.exp(-s)))


# ------------------------------ panel assembly -------------------------------
_PANEL_COLS = ["name", "file", "n_residues", "n_chains", "mean_b_factor",
               "n_interface_contacts", "surface_cation_frac",
               "core_hydro_frac", "lcp", "max_homopolymer",
               "cation_seq_frac", "aromatic_frac", "dna_prob",
               "z_dna", "z_cation", "z_seq_quality", "z_structure",
               "final_score", "rank", "pareto_front"]


def _z(vals):
    a = np.asarray(vals, float)
    m, s = np.nanmedian(a), 1.4826 * np.nanmedian(np.abs(a - np.nanmedian(a)))
    s = s if s > 1e-9 else 1.0
    return np.where(np.isnan(a), 0.0, (a - m) / s)


def build_panel(rows: list) -> dict:
    """rows: list of per-protein dicts (structure + seq + model features)."""
    n = len(rows)
    for r in rows:
        r["seq_quality"] = (r["lcp"] / 20.0) * 0.7 - (r["max_homopolymer"] / 10.0) * 0.3
        r["struct_quality"] = 0.6 * (1.0 - (r["mean_b_factor"] / 100.0)
                                     if not np.isnan(r["mean_b_factor"]) else 0.5) \
                              + 0.4 * min(1.0, r["n_interface_contacts"] / 50.0)
    z_dna = _z([r["dna_prob"] for r in rows]) if n else np.array([])
    z_cat = _z([r["surface_cation_frac"] if not np.isnan(r["surface_cation_frac"]) else 0.0
                for r in rows])
    z_seq = _z([r["seq_quality"] for r in rows])
    z_str = _z([r["struct_quality"] for r in rows])
    for i, r in enumerate(rows):
        r["z_dna"] = float(z_dna[i]); r["z_cation"] = float(z_cat[i])
        r["z_seq_quality"] = float(z_seq[i]); r["z_structure"] = float(z_str[i])
        r["final_score"] = float(0.4 * z_dna[i] + 0.2 * z_cat[i]
                                 + 0.2 * z_seq[i] + 0.2 * z_str[i])
    rows.sort(key=lambda r: -r["final_score"])
    for i, r in enumerate(rows):
        r["rank"] = i + 1
    # Pareto front on 3 objectives (all higher=better)
    objs = np.array([[r["z_dna"], r["z_seq_quality"], r["z_structure"]]
                     for r in rows])
    is_front = np.ones(n, bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if all(objs[j] >= objs[i]) and any(objs[j] > objs[i]):
                is_front[i] = False
                break
    for i, r in enumerate(rows):
        r["pareto_front"] = int(is_front[i])

    best = rows[0]
    best["rationale"] = (
        f"综合分最高 (final={best['final_score']:.3f})；DNA 结合概率 "
        f"{best['dna_prob']:.3f}、表面阳离子密度 {best['surface_cation_frac']:.3f}、"
        f"LCP {best['lcp']:.1f}、同聚物 {best['max_homopolymer']}；"
        f"{'处于 Pareto 前沿' if best['pareto_front'] else '非 Pareto 前沿（可在前沿候选中另行权衡）'}")
    return {"n_proteins": n, "rows": rows, "best": best,
            "front_count": int(is_front.sum())}


# ------------------------------ main -----------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Protein scoring panel (PDB in -> scores out)")
    ap.add_argument("pdbs", nargs="*", help="PDB files")
    ap.add_argument("--dir", default=None, help="directory of PDB files (*.pdb)")
    ap.add_argument("--fasta", default=None, help="FASTA file (sequence-only mode)")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "score_panel"),
                    help="output prefix (writes .csv and .json)")
    ap.add_argument("--no-dna-model", action="store_true",
                    help="skip DNA model training/loading")
    args = ap.parse_args()

    paths = list(args.pdbs)
    if args.dir:
        paths += [os.path.join(args.dir, f) for f in sorted(os.listdir(args.dir))
                  if f.lower().endswith((".pdb", ".ent"))]
    if not paths and args.fasta:
        paths = ["FASTA:" + args.fasta]
    if not paths:
        print("[panel] no inputs. Provide PDB paths, --dir, or --fasta.")
        return 1
    print(f"[panel] {len(paths)} input(s)")

    model = None if args.no_dna_model else _load_dna_model()

    rows = []
    for p in paths:
        t0 = time.time()
        if p.startswith("FASTA:"):
            seqs = _load_fasta(p[6:])
            struct = {"file": os.path.basename(p[6:]),
                      "sequence": "".join(seqs) if seqs else "",
                      "n_residues": sum(len(s) for s in seqs),
                      "n_chains": len(seqs),
                      "mean_b_factor": np.nan, "n_interface_contacts": 0,
                      "surface_cation_frac": np.nan,
                      "surface_cation_count": np.nan, "core_hydro_frac": np.nan}
        else:
            struct = extract_structure(p)
        name = struct["file"].rsplit(".", 1)[0]
        seq = struct["sequence"]
        feats = featurize_seq(seq) if seq else None
        r = dict(struct)
        r["name"] = name
        r["lcp"] = float(seqmod.lcp_score(seq)) if seq else np.nan
        r["max_homopolymer"] = float(seqmod.max_homopolymer(seq)) if seq else np.nan
        r["cation_seq_frac"] = (sum(1 for c in seq if c in "KR") / len(seq)
                                if seq else np.nan)
        r["aromatic_frac"] = (sum(1 for c in seq if c in "FWY") / len(seq)
                              if seq else np.nan)
        r["dna_prob"] = _dna_prob(model, feats) if feats is not None else np.nan
        rows.append(r)
        print(f"  [{len(rows)}/{len(paths)}] {name:24s} res={r['n_residues']:5d} "
              f"chains={r['n_chains']} dna_prob={r['dna_prob']:.3f} "
              f"({time.time()-t0:.1f}s)")

    report = build_panel(rows)
    out = args.out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".csv", "w", newline="") as f:
        import csv
        w = csv.DictWriter(f, fieldnames=_PANEL_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in _PANEL_COLS})
    json.dump({"panel": [{k: v for k, v in r.items() if k != "sequence"}
                         for r in rows],
               "best": report["best"]}, open(out + ".json", "w"), indent=2)

    print("\n=== 蛋白打分面板 (排名) ===")
    print(f"{'rank':>4} {'name':<28} {'res':>5} {'dna_prob':>8} "
          f"{'cation':>7} {'lcp':>6} {'homo':>4} {'final':>7} {'front':>5}")
    for r in rows:
        print(f"{r['rank']:>4} {r['name']:<28} {r['n_residues']:>5} "
              f"{r['dna_prob']:>8.3f} {r['surface_cation_frac'] if not np.isnan(r['surface_cation_frac']) else float('nan'):>7.3f} "
              f"{r['lcp']:>6.1f} {int(r['max_homopolymer']):>4d} {r['final_score']:>7.3f} "
              f"{'★' if r['pareto_front'] else '':>5}")
    print(f"\n=== 最优模型 ===\n{report['best']['name']} — {report['best']['rationale']}")
    print(f"[panel] wrote {out}.csv / {out}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
