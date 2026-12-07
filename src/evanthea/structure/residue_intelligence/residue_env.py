"""Phase 15.3 Residue-Level 3D Environment Intelligence Engine."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from evanthea.structure.metrics import DEFAULT_VDW, VDW_RADII
from evanthea.structure.registry.structure_registry import RegisteredStructureRecord
from evanthea.structure.schemas import ResidueEnvironment, StructuralEvidenceClass

HYDROPHOBIC_RESIDUES = {"A", "V", "L", "I", "P", "F", "M", "W"}

# Tien et al. (2013) theoretical max solvent accessible surface area (A^2)
MAX_ASA_TIEN: Dict[str, float] = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

CHARGED_RES = {"D", "E", "K", "R", "H"}
POLAR_RES = {"S", "T", "N", "Q", "Y", "C"}


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = np.linalg.norm(b1)
    if b1_norm < 1e-8:
        return 0.0
    b1 = b1 / b1_norm
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return float(np.degrees(np.arctan2(y, x)))


def _assign_ss(phi: Optional[float], psi: Optional[float]) -> str:
    if phi is None or psi is None:
        return "C"
    # Canonical Ramachandran basins: alpha helix vs beta strand
    if -115.0 <= phi <= -30.0 and -75.0 <= psi <= 15.0:
        return "H"
    if -175.0 <= phi <= -55.0 and (psi >= 85.0 or psi <= -120.0):
        return "E"
    return "C"


class ResidueEnvironmentEngine:
    """Computes standardized per-residue 3D microenvironment descriptors anchored to canonical coordinates."""

    def __init__(self, sasa_points: int = 36, probe_radius: float = 1.4) -> None:
        self.sasa_points = sasa_points
        self.probe_radius = probe_radius
        indices = np.arange(0, sasa_points, dtype=np.float64) + 0.5
        phi = np.arccos(1.0 - 2.0 * indices / sasa_points)
        theta = math.pi * (1.0 + math.sqrt(5.0)) * indices
        self._sphere_pts = np.column_stack([
            np.cos(theta) * np.sin(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(phi),
        ])

    def compute(self, record: RegisteredStructureRecord, canonical_sequence: str) -> Dict[int, ResidueEnvironment]:
        prov = record.provenance
        if record.bundle is None or record.mapping is None or prov.evidence_class == StructuralEvidenceClass.UNAVAILABLE:
            return {
                i + 1: ResidueEnvironment(
                    canonical_pos_1based=i + 1,
                    residue_aa=aa,
                    is_mapped=False,
                    evidence_class=StructuralEvidenceClass.UNAVAILABLE,
                )
                for i, aa in enumerate(canonical_sequence)
            }

        bundle = record.bundle
        mapping = record.mapping
        cid = mapping.chain_id
        bio_chain = bundle.bio_structure[0][cid]

        # Collect heavy atoms per structure residue ID + hetero ligand coordinates
        struct_res_lookup: Dict[int, object] = {}
        ligand_coords: List[np.ndarray] = []
        for chain in bundle.bio_structure[0]:
            for res in chain:
                if res.id[0] != " ":
                    if res.get_resname().strip() not in {"HOH", "DOD", "WAT"}:
                        for a in res:
                            ligand_coords.append(np.asarray(a.get_coord(), dtype=np.float64))
                elif chain.id == cid:
                    struct_res_lookup[int(res.id[1])] = res

        mapped_entries = [e for e in mapping.entries if e.is_mapped and e.structure_res_id in struct_res_lookup]
        n_map = len(mapped_entries)
        all_coords_list: List[np.ndarray] = []
        all_radii_list: List[float] = []
        atom_res_owner: List[int] = []  # index into mapped_entries
        ca_coords = np.zeros((n_map, 3), dtype=np.float64)
        bb_atoms: List[Dict[str, np.ndarray]] = []

        for m_idx, ent in enumerate(mapped_entries):
            res_obj = struct_res_lookup[int(ent.structure_res_id)]  # type: ignore[arg-type]
            bb: Dict[str, np.ndarray] = {}
            for atom in res_obj:  # type: ignore[attr-defined]
                elem = atom.element.strip().upper() if atom.element else atom.get_name()[0].upper()
                if elem == "H":
                    continue
                coord = np.asarray(atom.get_coord(), dtype=np.float64)
                aname = atom.get_name().strip()
                if aname in {"N", "CA", "C", "O"}:
                    bb[aname] = coord
                all_coords_list.append(coord)
                all_radii_list.append(VDW_RADII.get(elem, DEFAULT_VDW) + self.probe_radius)
                atom_res_owner.append(m_idx)
            ca_coords[m_idx] = bb.get("CA", np.zeros(3, dtype=np.float64))
            bb_atoms.append(bb)

        # Vectorized Shrake-Rupley SASA per residue
        res_sasa = np.zeros(n_map, dtype=np.float64)
        if all_coords_list:
            coords_np = np.asarray(all_coords_list, dtype=np.float64)
            radii_np = np.asarray(all_radii_list, dtype=np.float64)
            owner_np = np.asarray(atom_res_owner, dtype=np.int32)
            # Chunk over atoms for fast vectorized neighbor filtering
            d_atom = np.linalg.norm(coords_np[:, None, :] - coords_np[None, :, :], axis=2)
            max_r = radii_np[:, None] + radii_np[None, :]
            for ai in range(len(coords_np)):
                nbr_idx = np.where((d_atom[ai] < max_r[ai]) & (np.arange(len(coords_np)) != ai))[0]
                pts = coords_np[ai] + radii_np[ai] * self._sphere_pts
                if len(nbr_idx) > 0:
                    nbr_c = coords_np[nbr_idx]
                    nbr_r2 = (radii_np[nbr_idx] ** 2)[None, :]
                    dist2 = np.sum((pts[:, None, :] - nbr_c[None, :, :]) ** 2, axis=2)
                    exposed = ~np.any(dist2 < nbr_r2, axis=1)
                    frac = float(np.mean(exposed))
                else:
                    frac = 1.0
                res_sasa[owner_np[ai]] += 4.0 * math.pi * (radii_np[ai] ** 2) * frac

        # Pairwise CA distances + ligand distances + 5A heavy-atom contact matrix
        ca_dists = np.linalg.norm(ca_coords[:, None, :] - ca_coords[None, :, :], axis=2) if n_map > 0 else np.empty((0, 0))
        lig_np = np.asarray(ligand_coords, dtype=np.float64) if ligand_coords else np.empty((0, 3))

        # Per-residue min inter-residue heavy-atom distance for <=5A neighborhood
        heavy_nbr_counts = np.zeros(n_map, dtype=int)
        if all_coords_list and n_map > 1:
            owner_np = np.asarray(atom_res_owner, dtype=np.int32)
            for m_idx in range(n_map):
                # Quick CA prefilter <= 14A then exact heavy atom check <= 5.0A
                ca_cands = np.where((ca_dists[m_idx] <= 14.0) & (np.arange(n_map) != m_idx))[0]
                my_atoms = coords_np[owner_np == m_idx]
                cnt = 0
                for j in ca_cands:
                    other_atoms = coords_np[owner_np == j]
                    if my_atoms.size and other_atoms.size:
                        dmin = float(np.min(np.linalg.norm(my_atoms[:, None, :] - other_atoms[None, :, :], axis=2)))
                        if dmin <= 5.0:
                            cnt += 1
                heavy_nbr_counts[m_idx] = cnt

        # Compute exposed anchor coords for residue depth approximation
        rsas = [float(res_sasa[i] / MAX_ASA_TIEN.get(mapped_entries[i].canonical_aa, 180.0)) for i in range(n_map)]
        exposed_ca = np.asarray([ca_coords[i] for i in range(n_map) if rsas[i] >= 0.35], dtype=np.float64)
        if exposed_ca.size == 0 and n_map > 0:
            exposed_ca = ca_coords

        feat_ev = StructuralEvidenceClass.COMPUTED_FEATURE if prov.evidence_class in {
            StructuralEvidenceClass.EXPERIMENTAL_STRUCTURE,
            StructuralEvidenceClass.PREDICTED_STRUCTURE,
        } else StructuralEvidenceClass.INFERRED_FEATURE

        env_map: Dict[int, ResidueEnvironment] = {}
        entry_by_pos = {e.canonical_pos_1based: e for e in mapping.entries}
        mapped_idx_by_pos = {mapped_entries[i].canonical_pos_1based: i for i in range(n_map)}

        for pos1, aa in enumerate(canonical_sequence, start=1):
            if pos1 not in mapped_idx_by_pos:
                env_map[pos1] = ResidueEnvironment(
                    canonical_pos_1based=pos1,
                    residue_aa=aa,
                    is_mapped=False,
                    evidence_class=StructuralEvidenceClass.UNAVAILABLE,
                )
                continue

            mi = mapped_idx_by_pos[pos1]
            phi_v: Optional[float] = None
            psi_v: Optional[float] = None
            omega_v: Optional[float] = None

            if mi > 0 and all(k in bb_atoms[mi - 1] for k in ("C",)) and all(k in bb_atoms[mi] for k in ("N", "CA", "C")):
                if abs(mapped_entries[mi].canonical_pos_1based - mapped_entries[mi - 1].canonical_pos_1based) == 1:
                    phi_v = _dihedral_deg(bb_atoms[mi - 1]["C"], bb_atoms[mi]["N"], bb_atoms[mi]["CA"], bb_atoms[mi]["C"])
                    if "CA" in bb_atoms[mi - 1]:
                        omega_v = _dihedral_deg(bb_atoms[mi - 1]["CA"], bb_atoms[mi - 1]["C"], bb_atoms[mi]["N"], bb_atoms[mi]["CA"])
            if mi + 1 < n_map and all(k in bb_atoms[mi] for k in ("N", "CA", "C")) and "N" in bb_atoms[mi + 1]:
                if abs(mapped_entries[mi + 1].canonical_pos_1based - mapped_entries[mi].canonical_pos_1based) == 1:
                    psi_v = _dihedral_deg(bb_atoms[mi]["N"], bb_atoms[mi]["CA"], bb_atoms[mi]["C"], bb_atoms[mi + 1]["N"])

            ss = _assign_ss(phi_v, psi_v)
            rsa = float(np.clip(rsas[mi], 0.0, 1.5))
            exp_cls = "buried" if rsa < 0.20 else ("intermediate" if rsa < 0.45 else "exposed")
            depth = float(np.min(np.linalg.norm(exposed_ca - ca_coords[mi], axis=1))) if exposed_ca.size else 0.0

            nbrs_8 = np.where((ca_dists[mi] <= 8.0) & (np.arange(n_map) != mi))[0]
            if len(nbrs_8) > 0:
                nbr_aas = [mapped_entries[j].canonical_aa for j in nbrs_8]
                sep_list = [abs(mapped_entries[j].canonical_pos_1based - pos1) for j in nbrs_8]
                co = float(np.mean(sep_list))
                h_frac = float(sum(1 for a in nbr_aas if a in HYDROPHOBIC_RESIDUES) / len(nbr_aas))
                p_frac = float(sum(1 for a in nbr_aas if a in POLAR_RES) / len(nbr_aas))
                c_frac = float(sum(1 for a in nbr_aas if a in CHARGED_RES) / len(nbr_aas))
            else:
                co, h_frac, p_frac, c_frac = 0.0, 0.0, 0.0, 0.0

            near_lig = bool(lig_np.size and float(np.min(np.linalg.norm(lig_np - ca_coords[mi], axis=1))) <= 6.5)
            plddt_val = entry_by_pos[pos1].bfactor_or_plddt if prov.evidence_class == StructuralEvidenceClass.PREDICTED_STRUCTURE else None

            env_map[pos1] = ResidueEnvironment(
                canonical_pos_1based=pos1,
                residue_aa=aa,
                is_mapped=True,
                evidence_class=feat_ev,
                phi_deg=phi_v,
                psi_deg=psi_v,
                omega_deg=omega_v,
                secondary_structure=ss,  # type: ignore[arg-type]
                sasa_angstrom2=float(res_sasa[mi]),
                relative_sasa=rsa,
                exposure_class=exp_cls,  # type: ignore[arg-type]
                residue_depth_angstrom=depth,
                ca_neighbors_8a=int(len(nbrs_8)),
                heavy_neighbors_5a=int(heavy_nbr_counts[mi]),
                local_contact_order=co,
                hydrophobic_neighbor_fraction=h_frac,
                polar_neighbor_fraction=p_frac,
                charged_neighbor_fraction=c_frac,
                near_ligand_or_cofactor=near_lig,
                confidence_plddt=plddt_val,
            )

        return env_map
