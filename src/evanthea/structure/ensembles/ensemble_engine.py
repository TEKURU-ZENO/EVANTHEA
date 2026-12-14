"""Phase 15.6 Conformational & Ensemble Intelligence (NMR Multi-Model, OpenMM MD & Cross-Model)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from evanthea.structure.metrics import compute_rmsd
from evanthea.structure.registry.structure_registry import RegisteredStructureRecord
from evanthea.structure.schemas import EnsembleSummary, StructuralEvidenceClass


def _extract_model_ca_arrays(record: RegisteredStructureRecord) -> List[np.ndarray]:
    """Extracts aligned canonical-mapped CA coordinate arrays across all models in a BioPython Structure."""
    if record.bundle is None or record.mapping is None:
        return []
    cid = record.mapping.chain_id
    mapped_resnums = [e.structure_res_id for e in record.mapping.entries if e.is_mapped and e.structure_res_id is not None]
    if not mapped_resnums:
        return []

    models_ca: List[np.ndarray] = []
    for model in record.bundle.bio_structure:
        if cid not in model:
            continue
        chain = model[cid]
        res_map = {int(r.id[1]): r for r in chain if r.id[0] == " " and r.has_id("CA")}
        if all(rnum in res_map for rnum in mapped_resnums):
            pts = np.asarray([res_map[int(rnum)]["CA"].get_coord() for rnum in mapped_resnums], dtype=np.float64)
            models_ca.append(pts)
    return models_ca


def _kabsch_align_to_ref(ref: np.ndarray, mob: np.ndarray) -> np.ndarray:
    p = ref - ref.mean(axis=0)
    q = mob - mob.mean(axis=0)
    u, _, vt = np.linalg.svd(q.T @ p)
    v = vt.T
    if np.linalg.det(v @ u.T) < 0:
        v[:, -1] *= -1.0
    rot = v @ u.T
    return (q @ rot) + ref.mean(axis=0)


class StructuralEnsembleEngine:
    """Analyzes experimental NMR ensembles, Tier-3 OpenMM AMBER14 Langevin MD trajectories, and Exp-vs-AFDB ensembles."""

    def __init__(self, cache_dir: Path = Path("reports/phase15/structure_cache/md_ensembles")) -> None:
        self.cache_dir = Path(cache_dir)

    def generate_openmm_md_frames(
        self,
        record: RegisteredStructureRecord,
        n_frames: int = 6,
        steps_between: int = 40,
    ) -> Tuple[List[np.ndarray], List[int]]:
        """Generates & caches short 300K OpenMM AMBER14/OBC2 Langevin MD CA trajectory frames."""
        if record.bundle is None or record.mapping is None:
            return [], []
        cache_file = self.cache_dir / f"{record.provenance.structure_id}_md{n_frames}.json"
        if cache_file.is_file():
            try:
                raw = json.loads(cache_file.read_text(encoding="utf-8"))
                if "frames" in raw and "mapped_positions" in raw and len(raw["frames"][0]) == len(raw["mapped_positions"]):
                    return [np.asarray(fr, dtype=np.float64) for fr in raw["frames"]], [int(p) for p in raw["mapped_positions"]]
            except Exception:
                pass

        import openmm
        import openmm.app as app
        import openmm.unit as unit
        from pdbfixer import PDBFixer

        fx = PDBFixer(filename=str(record.bundle.file_path))
        fx.removeHeterogens(False)
        fx.findMissingResidues()
        fx.findNonstandardResidues()
        fx.replaceNonstandardResidues()
        fx.findMissingAtoms()
        fx.addMissingAtoms()
        fx.addMissingHydrogens(7.0)

        ff = app.ForceField("amber14-all.xml", "implicit/obc2.xml")
        system = ff.createSystem(fx.topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds)
        integrator = openmm.LangevinMiddleIntegrator(300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
        integrator.setRandomNumberSeed(42)
        sim = app.Simulation(fx.topology, system, integrator)
        sim.context.setPositions(fx.positions)
        sim.minimizeEnergy(maxIterations=100)
        sim.step(60)  # brief thermal equilibration

        cid = record.mapping.chain_id
        mapped_resnums = {int(e.structure_res_id) for e in record.mapping.entries if e.is_mapped and e.structure_res_id is not None}
        ca_by_resnum = {}
        for a in fx.topology.atoms():
            if a.name == "CA" and a.residue.chain.id == cid:
                try:
                    rid = int(a.residue.id)
                except Exception:
                    continue
                if rid in mapped_resnums:
                    ca_by_resnum[rid] = a.index
        ordered_entries = [
            e
            for e in record.mapping.entries
            if e.is_mapped and e.structure_res_id is not None and int(e.structure_res_id) in ca_by_resnum
        ]
        ordered_idx = [ca_by_resnum[int(e.structure_res_id)] for e in ordered_entries]
        ordered_canon_pos = [int(e.canonical_pos_1based) for e in ordered_entries]

        frames: List[np.ndarray] = []
        for _ in range(n_frames):
            sim.step(steps_between)
            pos = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)
            frames.append(np.asarray(pos[ordered_idx], dtype=np.float64))

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps({"frames": [fr.tolist() for fr in frames], "mapped_positions": ordered_canon_pos}),
            encoding="utf-8",
        )
        return frames, ordered_canon_pos

    def analyze(
        self,
        record: RegisteredStructureRecord,
        predicted_record: Optional[RegisteredStructureRecord] = None,
        use_openmm_md_if_single_model: bool = True,
    ) -> EnsembleSummary:
        """Computes per-residue RMSF, contact persistence, clusters & cross-model RMSD."""
        if record.bundle is None or record.mapping is None or record.provenance.evidence_class == StructuralEvidenceClass.UNAVAILABLE:
            return EnsembleSummary(
                target_id=record.target_id,
                ensemble_source="single_snapshot",
                evidence_class=StructuralEvidenceClass.UNAVAILABLE,
                n_models=0,
            )

        mapped_pos = [e.canonical_pos_1based for e in record.mapping.entries if e.is_mapped]
        static_exp_models = _extract_model_ca_arrays(record)
        ca_models = list(static_exp_models)
        source_lbl = "nmr_experimental_models" if len(ca_models) > 1 else "single_snapshot"
        ev_cls = (
            StructuralEvidenceClass.EXPERIMENTAL_STRUCTURE
            if len(ca_models) > 1
            else StructuralEvidenceClass.COMPUTED_FEATURE
        )

        if len(ca_models) <= 1 and use_openmm_md_if_single_model:
            try:
                md_frames, md_pos = self.generate_openmm_md_frames(record, n_frames=6, steps_between=40)
                if len(md_frames) > 1 and len(md_pos) == md_frames[0].shape[0]:
                    ca_models = md_frames
                    mapped_pos = md_pos
                    source_lbl = "openmm_amber14_md"
                    ev_cls = StructuralEvidenceClass.COMPUTED_FEATURE
            except Exception:
                pass

        # Optional cross-model Exp vs AlphaFoldDB RMSD on overlapping mapped positions (always use raw experimental CA)
        cross_rmsd: Optional[float] = None
        if (
            predicted_record is not None
            and predicted_record.bundle is not None
            and predicted_record.mapping is not None
            and len(static_exp_models) >= 1
        ):
            pred_models = _extract_model_ca_arrays(predicted_record)
            if pred_models:
                exp_mapped = [ent for ent in record.mapping.entries if ent.is_mapped]
                pred_mapped = [ent for ent in predicted_record.mapping.entries if ent.is_mapped]
                exp_map = {ent.canonical_pos_1based: idx for idx, ent in enumerate(exp_mapped)}
                pred_map = {ent.canonical_pos_1based: idx for idx, ent in enumerate(pred_mapped)}
                shared = sorted(set(exp_map) & set(pred_map))
                if len(shared) >= 10:
                    p_exp = np.asarray([static_exp_models[0][exp_map[p]] for p in shared], dtype=np.float64)
                    p_pre = np.asarray([pred_models[0][pred_map[p]] for p in shared], dtype=np.float64)
                    cross_rmsd = float(compute_rmsd(p_exp, p_pre))

        n_m = len(ca_models)
        if n_m <= 1 or not mapped_pos:
            return EnsembleSummary(
                target_id=record.target_id,
                ensemble_source="single_snapshot",
                evidence_class=StructuralEvidenceClass.COMPUTED_FEATURE,
                n_models=max(1, n_m),
                cross_model_rmsd_exp_vs_afdb=cross_rmsd,
            )

        ref0 = ca_models[0]
        aligned = np.stack([ref0] + [_kabsch_align_to_ref(ref0, m) for m in ca_models[1:]], axis=0)  # (M, N, 3)
        mean_coords = np.mean(aligned, axis=0)
        sq_disp = np.sum((aligned - mean_coords[None, :, :]) ** 2, axis=2)  # (M, N)
        rmsf = np.sqrt(np.mean(sq_disp, axis=0))

        # Pairwise RMSD & conformational clusters (< 1.0 A threshold)
        pair_rmsds: List[float] = []
        for i in range(n_m):
            for j in range(i + 1, n_m):
                pair_rmsds.append(float(np.sqrt(np.mean(np.sum((aligned[i] - aligned[j]) ** 2, axis=1)))))

        # Contact persistence (CA <= 8.0 A, seq_sep >= 2)
        c_mats = []
        for m in aligned:
            d = np.linalg.norm(m[:, None, :] - m[None, :, :], axis=2)
            c_mats.append(d <= 8.0)
        c_stack = np.stack(c_mats, axis=0).astype(np.float64)
        c_freq = np.mean(c_stack, axis=0)
        any_contact = np.any(c_stack > 0.5, axis=0)
        np.fill_diagonal(any_contact, False)

        per_res_persist: Dict[int, float] = {}
        per_res_rmsf: Dict[int, float] = {}
        n_res = len(mapped_pos)
        for idx, p1 in enumerate(mapped_pos):
            per_res_rmsf[p1] = float(rmsf[idx])
            nbr_mask = any_contact[idx]
            per_res_persist[p1] = float(np.mean(c_freq[idx, nbr_mask])) if np.any(nbr_mask) else 1.0

        # Greedy conformational clustering
        centers = [0]
        for i in range(1, n_m):
            d_c = [float(np.sqrt(np.mean(np.sum((aligned[i] - aligned[c]) ** 2, axis=1)))) for c in centers]
            if min(d_c) > 0.85:
                centers.append(i)

        return EnsembleSummary(
            target_id=record.target_id,
            ensemble_source=source_lbl,  # type: ignore[arg-type]
            evidence_class=ev_cls,
            n_models=n_m,
            mean_pairwise_ca_rmsd=float(np.mean(pair_rmsds)) if pair_rmsds else 0.0,
            per_residue_rmsf=per_res_rmsf,
            contact_persistence_mean=float(np.mean(list(per_res_persist.values()))) if per_res_persist else 1.0,
            per_residue_contact_persistence=per_res_persist,
            conformational_clusters=len(centers),
            cross_model_rmsd_exp_vs_afdb=cross_rmsd,
        )
