# -*- coding: utf-8 -*-
"""
pose.py — clean-room DockQ self-consistency scoring (no native deps)
====================================================================
Computes the DockQ quality measure (Basu & Wallner, Bioinformatics 2016)
between a **designed** complex and a **predicted** complex (e.g. the AF3/Boltz
seed-best output) to answer: "does the co-folder reproduce the pose I designed?"

    DockQ = ( fnat + 1/(1+(iRMSD/d0)^2) + 1/(1+(lRMSD/d0)^2) ) / 3 ,  d0 = 8.5 Å

  fnat    fraction of reference interface contacts (<5 Å heavy-atom pairs)
          also present in the model,
  iRMSD   interface backbone RMSD (reference vs model),
  lRMSD   ligand backbone RMSD after receptor superposition.

Why not the `DockQ` PyPI package? It is a Cython/C++ source build; on machines
without a full C++ toolchain (e.g. many Windows academic boxes) it cannot be
installed. This module is a pure NumPy/biotite re-implementation with the same
formulas and a symmetry-aware chain mapping (try every bijective relabeling of
designed -> predicted chains, keep the maximum DockQ), so it runs anywhere.

Works for protein-only and protein-nucleic-acid complexes (DNA/RNA backbone
atoms P, O5', C5', C4', C3', O3' are handled for the ligand RMSD term).
"""
from __future__ import annotations
import math
import itertools
import numpy as np

D0 = 8.5                # DockQ scaling distance (Å)
CONTACT_CUTOFF = 5.0    # heavy-atom contact threshold for fnat (Å)
INTERFACE_CUTOFF = 10.0 # residue is 'interface' if any atom within (Å)

_PROTEIN_BACKBONE = {"N", "CA", "C", "O"}
_NUCLEIC_BACKBONE = {"P", "O5'", "C5'", "C4'", "C3'", "O3'"}
_STD_AA = set("ACDEFGHIKLMNPQRSTVWY")
_NUC_RES = {"DA", "DC", "DG", "DT", "A", "C", "G", "U"}


# --------------------------- structure loading ---------------------------
def _load_atoms(path: str):
    """Load model 1 of a PDB/CIF file as a biotite AtomArray (heavy atoms only)."""
    try:
        import biotite.structure as struc  # noqa: F401  (used implicitly by readers)
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "pose.DockQ requires 'biotite' (pure Python: pip install biotite)") from e

    lower = str(path).lower()
    if lower.endswith(".cif") or lower.endswith(".mmcif"):
        from biotite.structure.io.cif import CIFFile
        f = CIFFile.read(path)
    else:
        from biotite.structure.io.pdb import PDBFile
        f = PDBFile.read(path)
    array = f.get_structure(model=1)
    return array[array.element != "H"]


def _residue_groups(array):
    """Group heavy-atom indices by (chain_id, res_id)."""
    groups = {}
    for i in range(array.array_length()):
        key = (str(array.chain_id[i]), int(array.res_id[i]))
        groups.setdefault(key, []).append(i)
    return groups


def _bb_mask(array, groups, key):
    """List of atom indices of residue `key` that are backbone atoms."""
    res_name = str(array.res_name[groups[key][0]])
    if res_name in _STD_AA or (len(res_name) == 3 and res_name[0] in _STD_AA):
        names = _PROTEIN_BACKBONE
    elif res_name in _NUC_RES:
        names = _NUCLEIC_BACKBONE
    else:
        return None
    return [i for i in groups[key] if str(array.atom_name[i]) in names]


# --------------------------- geometry helpers ---------------------------
def _min_pairwise(coords_a, coords_b, chunk: int = 2048):
    """Minimum distance from each atom in A to any atom in B (Å)."""
    out = np.full(len(coords_a), np.inf)
    for i in range(0, len(coords_a), chunk):
        d = coords_a[i:i + chunk, None, :] - coords_b[None, :, :]
        out[i:i + chunk] = np.sqrt(np.einsum("ijk,ijk->ij", d, d).min(axis=1))
    return out


def _kabsch_rmsd(P, Q):
    """RMSD of P onto Q under the optimal (Kabsch) rigid superposition."""
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    aligned = Pc @ R
    return float(np.sqrt(np.mean(np.sum((aligned - Qc) ** 2, axis=1)))), R


# --------------------------- per-chain-map DockQ ---------------------------
def _matched_backbone(ref, gref, mod, gmod, chain_map, keys):
    """Matched backbone coordinates (ref, mod) for residue keys, under chain_map."""
    P, Q = [], []
    for (chain, res) in keys:
        if (chain, res) not in gref:
            continue
        dkey = (chain_map.get(chain), res)
        if dkey not in gmod:
            continue
        mk = _bb_mask(ref, gref, (chain, res))
        nk = _bb_mask(mod, gmod, dkey)
        if not mk or not nk or len(mk) != len(nk):
            continue
        P.append(ref.coord[mk])
        Q.append(mod.coord[nk])
    if not P:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.vstack(P), np.vstack(Q)


def _dockq_under_map(ref, gref, mod, gmod, chain_map):
    """DockQ between two complexes under a fixed designed->predicted chain map."""
    # ---- reference interface contacts & interface residues
    ref_contacts, interf = set(), set()
    for (ca, ra), atoms_a in gref.items():
        for (cb, rb), atoms_b in gref.items():
            if ca == cb or (cb, rb) <= (ca, ra):
                continue
            if chain_map.get(ca) != cb and chain_map.get(cb) != ca:
                continue                      # pair not in the mapped interface
            dmin = float(_min_pairwise(ref.coord[atoms_a],
                                       ref.coord[atoms_b]).min())
            if dmin < CONTACT_CUTOFF:
                ref_contacts.add((ca, ra, cb, rb))
            if dmin < INTERFACE_CUTOFF:
                interf.add((ca, ra))
                interf.add((cb, rb))

    fnat = 0.0
    if ref_contacts:
        hit = 0
        for (ca, ra, cb, rb) in ref_contacts:
            ka = (chain_map.get(ca), ra)
            kb = (chain_map.get(cb), rb)
            if ka in gmod and kb in gmod:
                d = float(_min_pairwise(mod.coord[gmod[ka]],
                                        mod.coord[gmod[kb]]).min())
                if d < CONTACT_CUTOFF:
                    hit += 1
        fnat = hit / len(ref_contacts)

    # ---- iRMSD over interface backbone
    Pi, Qi = _matched_backbone(ref, gref, mod, gmod, chain_map, interf)
    i_rmsd = _kabsch_rmsd(Pi, Qi)[0] if len(Pi) >= 3 else float("nan")

    # ---- lRMSD: ligand chain backbone, superposed via the receptor chain
    chains_ref = sorted({k[0] for k in gref})
    if len(chains_ref) >= 2:
        receptor, ligand = chains_ref[0], chains_ref[-1]
        Pr, Qr = _matched_backbone(ref, gref, mod, gmod, chain_map,
                                   {(receptor, r) for (c, r) in gref if c == receptor})
        Pl, Ql = _matched_backbone(ref, gref, mod, gmod, chain_map,
                                   {(ligand, r) for (c, r) in gref if c == ligand})
        l_rmsd = float("nan")
        if len(Pr) >= 3 and len(Pl) >= 3:
            _, R = _kabsch_rmsd(Pr, Qr)                    # superpose receptor
            Plc, Qlc = Pl - Pl.mean(axis=0), Ql - Ql.mean(axis=0)
            l_rmsd = float(np.sqrt(np.mean(np.sum((Plc @ R - Qlc) ** 2, axis=1))))
    else:
        l_rmsd = float("nan")

    if math.isnan(i_rmsd) or math.isnan(l_rmsd):
        dockq = float("nan")
    else:
        dockq = (fnat + 1.0 / (1.0 + (i_rmsd / D0) ** 2) +
                 1.0 / (1.0 + (l_rmsd / D0) ** 2)) / 3.0
    return {"fnat": float(fnat), "i_rmsd": i_rmsd, "l_rmsd": l_rmsd,
            "dockq": float(dockq), "chain_map": dict(chain_map)}


# --------------------------- public API ---------------------------
def compute_dockq(designed: str, predicted: str,
                  chain_map: dict = None) -> dict:
    """DockQ between a designed complex and a predicted complex.

    designed / predicted : paths to PDB or CIF files.
    chain_map : optional fixed mapping {designed_chain: predicted_chain}.
                If None, every injective relabeling designed->predicted is tried
                and the maximum DockQ is kept (symmetry-aware chain mapping).
    Returns dict with fnat, i_rmsd, l_rmsd, dockq, chain_map.
    """
    ref = _load_atoms(designed)
    mod = _load_atoms(predicted)
    gref = _residue_groups(ref)
    gmod = _residue_groups(mod)
    chains_ref = sorted({k[0] for k in gref})
    chains_mod = sorted({k[0] for k in gmod})

    if chain_map is None:
        if len(chains_mod) < len(chains_ref):
            chain_map = dict(zip(chains_ref, chains_mod))
            return _dockq_under_map(ref, gref, mod, gmod, chain_map)
        best, best_dq = None, -1.0
        for perm in itertools.permutations(chains_mod, len(chains_ref)):
            m = dict(zip(chains_ref, perm))
            r = _dockq_under_map(ref, gref, mod, gmod, m)
            if r["dockq"] > best_dq:
                best, best_dq = r, r["dockq"]
            if best_dq > 0.9999:
                break
        return best

    return _dockq_under_map(ref, gref, mod, gmod, chain_map)


def pose_gate(dockq: float, threshold: float = 0.23) -> int:
    """1 if DockQ >= threshold (near-native pose reproduced), else 0.
    Default threshold 0.23 = 'acceptable' quality in the DockQ paper."""
    if dockq is None or (isinstance(dockq, float) and math.isnan(dockq)):
        return 0
    return 1 if dockq >= threshold else 0


def self_consistency(designed: str, predicted: str, threshold: float = 0.23) -> dict:
    """One-call pose check: DockQ + pose_pass for a designed/predicted pair."""
    r = compute_dockq(designed, predicted)
    r["pose_pass"] = pose_gate(r["dockq"], threshold)
    r["threshold"] = threshold
    return r
