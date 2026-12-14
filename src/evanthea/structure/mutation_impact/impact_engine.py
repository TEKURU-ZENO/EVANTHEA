"""Phase 15.4 Mutation-Aware Structural Impact Engine & Tier-3 OpenMM AMBER14 Physics Relaxation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple
import numpy as np

from evanthea.data.schemas import Mutation
from evanthea.predictors.features import KYTE_DOOLITTLE_HYDROPATHY, PHYSIOLOGICAL_CHARGE, RESIDUE_VDW_VOLUME
from evanthea.structure.residue_intelligence.residue_env import HYDROPHOBIC_RESIDUES
from evanthea.structure.interactions.interaction_graph import InteractionPerturbationEngine
from evanthea.structure.predictor import AA1_TO_AA3
from evanthea.structure.registry.structure_registry import RegisteredStructureRecord
from evanthea.structure.schemas import (
    MutationImpactReport,
    ResidueEnvironment,
    StructuralEvidenceClass,
)

CHARGED_AA = {"D", "E", "K", "R", "H"}
HELIX_DISFAVORED = {"P", "G"}
STRAND_DISFAVORED = {"P"}


class OpenMMTier3MutantRelaxer:
    """Tier-3 physics-based mutant side-chain reconstruction (PDBFixer) + AMBER14/OBC2 minimization (OpenMM)."""

    def __init__(
        self,
        pdb_path: Path,
        chain_id: str,
        canonical_to_struct_resnum: Dict[int, int],
        canonical_seq: str,
        max_iterations: int = 120,
        cache_path: Optional[Path] = None,
    ) -> None:
        self.pdb_path = Path(pdb_path)
        self.chain_id = chain_id
        self.c2s = canonical_to_struct_resnum
        self.canonical_seq = canonical_seq
        self.max_iterations = max_iterations
        self.cache_path = cache_path or Path("reports/phase15/structure_cache/amber14_mutants.json")
        self._cache: Dict[str, Dict[str, float]] = {}
        if self.cache_path.is_file():
            try:
                self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}
        self._wt_energy: Optional[float] = None
        self._wt_ca: Optional[np.ndarray] = None
        self._wt_relaxed_pdb: Optional[str] = None
        self._ff = None

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache, indent=2), encoding="utf-8")

    def _minimize_fx(self, fx: object, max_iters: int) -> Tuple[float, np.ndarray, str]:
        import io
        import openmm
        import openmm.app as app
        import openmm.unit as unit

        if self._ff is None:
            self._ff = app.ForceField("amber14-all.xml", "implicit/obc2.xml")
        ff = self._ff
        system = ff.createSystem(fx.topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds)  # type: ignore[attr-defined]
        integrator = openmm.LangevinMiddleIntegrator(300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
        integrator.setRandomNumberSeed(42)
        try:
            plat = openmm.Platform.getPlatformByName("OpenCL")
            sim = app.Simulation(fx.topology, system, integrator, plat)  # type: ignore[attr-defined]
        except Exception:
            sim = app.Simulation(fx.topology, system, integrator)  # type: ignore[attr-defined]
        sim.context.setPositions(fx.positions)  # type: ignore[attr-defined]
        sim.minimizeEnergy(maxIterations=max_iters)
        state = sim.context.getState(getEnergy=True, getPositions=True)
        energy = float(state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
        pos_ang = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        ca_idx = [a.index for a in fx.topology.atoms() if a.name == "CA" and a.residue.chain.id == self.chain_id]  # type: ignore[attr-defined]
        ca_coords = np.asarray(pos_ang[ca_idx], dtype=np.float64) if ca_idx else np.empty((0, 3))
        buf = io.StringIO()
        app.PDBFile.writeFile(fx.topology, state.getPositions(), buf, keepIds=True)  # type: ignore[attr-defined]
        return energy, ca_coords, buf.getvalue()

    def _ensure_wt_relaxed(self) -> None:
        if self._wt_relaxed_pdb is not None and self._wt_energy is not None and self._wt_ca is not None:
            return
        from pdbfixer import PDBFixer

        fx = PDBFixer(filename=str(self.pdb_path))
        fx.removeHeterogens(False)
        fx.missingResidues = {}
        fx.findNonstandardResidues()
        fx.replaceNonstandardResidues()
        fx.findMissingAtoms()
        fx.addMissingAtoms()
        fx.addMissingHydrogens(7.0)
        e_wt, ca_wt, pdb_str = self._minimize_fx(fx, max_iters=150)
        self._wt_energy = e_wt
        self._wt_ca = ca_wt
        self._wt_relaxed_pdb = pdb_str

    def _run_amber_minimization(self, mut_tuples: Sequence[Tuple[int, str, str]]) -> Tuple[float, np.ndarray]:
        import io
        from pdbfixer import PDBFixer

        self._ensure_wt_relaxed()
        assert self._wt_relaxed_pdb is not None
        if not mut_tuples:
            assert self._wt_energy is not None and self._wt_ca is not None
            return self._wt_energy, self._wt_ca

        fx = PDBFixer(pdbfile=io.StringIO(self._wt_relaxed_pdb))
        fx.missingResidues = {}
        mut_strs = [f"{AA1_TO_AA3[ref]}-{s_num}-{AA1_TO_AA3[alt]}" for s_num, ref, alt in mut_tuples]
        fx.applyMutations(mut_strs, self.chain_id)
        fx.findMissingAtoms()
        fx.addMissingAtoms()
        fx.addMissingHydrogens(7.0)
        e_mut, ca_mut, _ = self._minimize_fx(fx, max_iters=min(self.max_iterations, 80))
        return e_mut, ca_mut

    def evaluate_mutant(self, mutations: Sequence[Mutation], cache_prefix: str = "") -> Optional[Dict[str, float]]:
        """Returns cached or freshly relaxed AMBER14 delta-energy (kJ/mol) and Kabsch local CA RMSD."""
        mut_key = f"{cache_prefix}|{self.pdb_path.stem}:{','.join(m.to_string() for m in sorted(mutations, key=lambda x: x.position_1based))}"
        if mut_key in self._cache:
            return self._cache[mut_key]

        mapped_muts: list[Tuple[int, str, str]] = []
        for m in mutations:
            if m.position_1based in self.c2s:
                mapped_muts.append((self.c2s[m.position_1based], m.ref_residue, m.mut_residue))
        if not mapped_muts:
            return None

        if self._wt_energy is None or self._wt_ca is None:
            wt_key = f"{cache_prefix}|{self.pdb_path.stem}:WT"
            if wt_key in self._cache:
                self._wt_energy = float(self._cache[wt_key]["energy_kj_mol"])
            e_wt, ca_wt = self._run_amber_minimization([])
            self._wt_energy = e_wt
            self._wt_ca = ca_wt
            self._cache[wt_key] = {"energy_kj_mol": e_wt}

        e_mut, ca_mut = self._run_amber_minimization(mapped_muts)
        delta_e = float(e_mut - self._wt_energy)
        rmsd = 0.0
        if self._wt_ca is not None and ca_mut.shape == self._wt_ca.shape and ca_mut.size > 0:
            from evanthea.structure.metrics import compute_rmsd
            rmsd = float(compute_rmsd(self._wt_ca, ca_mut))

        res = {
            "amber_delta_e_kj_mol": delta_e,
            "relaxed_ca_rmsd": rmsd,
            "energy_kj_mol": e_mut,
        }
        self._cache[mut_key] = res
        self._save_cache()
        return res


class MutationStructuralImpactEngine:
    """Evaluates variant structural consequences distinguishing WT-context vs OpenMM AMBER14 relaxed models."""

    def __init__(
        self,
        record: RegisteredStructureRecord,
        residue_envs: Dict[int, ResidueEnvironment],
        perturbation_engine: Optional[InteractionPerturbationEngine] = None,
        relaxer: Optional[OpenMMTier3MutantRelaxer] = None,
    ) -> None:
        self.record = record
        self.residue_envs = residue_envs
        self.perturbation_engine = perturbation_engine
        self.relaxer = relaxer

    def evaluate(
        self,
        mutations: Sequence[Mutation],
        variant_id: str = "VAR",
        run_amber_relaxation: bool = False,
        amber_cache_lookup: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> MutationImpactReport:
        prov = self.record.provenance
        mut_strs = [m.to_string() for m in mutations]
        if prov.evidence_class == StructuralEvidenceClass.UNAVAILABLE:
            return MutationImpactReport(
                variant_id=variant_id,
                mutations=mut_strs,
                scoring_regime="UNAVAILABLE",
                evidence_class=StructuralEvidenceClass.UNAVAILABLE,
                structural_plausibility=0.0,
                structural_uncertainty=1.0,
                limitations=["No qualified structure available for target."],
            )

        if not mutations:
            return MutationImpactReport(
                variant_id=variant_id,
                mutations=[],
                scoring_regime="wt_context_scoring",
                evidence_class=StructuralEvidenceClass.COMPUTED_FEATURE,
                mapped_mutation_fraction=1.0,
                packing_compatibility_score=1.0,
                secondary_structure_compatibility=1.0,
                structural_plausibility=1.0,
                structural_uncertainty=0.1,
            )

        vol_deltas, hyd_deltas, bur_strains, clashes, ss_pens, exp_mismatches = [], [], [], [], [], []
        mapped_cnt = 0
        for m in mutations:
            env = self.residue_envs.get(m.position_1based)
            dv = RESIDUE_VDW_VOLUME.get(m.mut_residue, 130.0) - RESIDUE_VDW_VOLUME.get(m.ref_residue, 130.0)
            dh = KYTE_DOOLITTLE_HYDROPATHY.get(m.mut_residue, 0.0) - KYTE_DOOLITTLE_HYDROPATHY.get(m.ref_residue, 0.0)
            vol_deltas.append(dv)
            hyd_deltas.append(dh)

            if env is None or not env.is_mapped:
                continue
            mapped_cnt += 1
            rsa = env.relative_sasa if env.relative_sasa is not None else 0.30
            burial_w = float(np.clip(1.0 - rsa / 0.45, 0.1, 1.0))

            # Buried large volume expansion creates steric strain; cavity creation reduces packing
            b_strain = abs(dv) / 100.0 * burial_w
            clash_p = max(0.0, dv) / 60.0 * burial_w + (0.4 if m.mut_residue == "P" and env.secondary_structure == "H" else 0.0)
            bur_strains.append(b_strain)
            clashes.append(clash_p)

            # Hydrophobic/charge exposure mismatch
            mismatch = 0.0
            if rsa < 0.15 and m.mut_residue in CHARGED_AA and m.ref_residue not in CHARGED_AA:
                mismatch += 1.0  # burying uncompensated charge in hydrophobic core
            if rsa > 0.50 and m.mut_residue in HYDROPHOBIC_RESIDUES and m.ref_residue not in HYDROPHOBIC_RESIDUES:
                mismatch += 0.45  # hydrophobic patch exposure
            exp_mismatches.append(mismatch)

            ss_pen = 0.0
            if env.secondary_structure == "H" and m.mut_residue in HELIX_DISFAVORED:
                ss_pen = 0.85 if m.mut_residue == "P" else 0.35
            elif env.secondary_structure == "E" and m.mut_residue in STRAND_DISFAVORED:
                ss_pen = 0.70
            ss_pens.append(ss_pen)

        mapped_frac = float(mapped_cnt / len(mutations))
        if mapped_cnt == 0:
            return MutationImpactReport(
                variant_id=variant_id,
                mutations=mut_strs,
                scoring_regime="UNAVAILABLE",
                evidence_class=StructuralEvidenceClass.UNAVAILABLE,
                mapped_mutation_fraction=0.0,
                structural_plausibility=0.0,
                structural_uncertainty=1.0,
                limitations=[f"All {len(mutations)} mutated positions lie in unmapped structural regions."],
            )

        abs_dq = float(
            abs(sum(PHYSIOLOGICAL_CHARGE.get(m.mut_residue, 0.0) - PHYSIOLOGICAL_CHARGE.get(m.ref_residue, 0.0) for m in mutations))
        )
        mean_strain = float(np.mean(bur_strains))
        mean_clash = float(np.mean(clashes))
        mean_ss_pen = float(np.mean(ss_pens))
        mean_exp_mis = float(np.mean(exp_mismatches))
        packing_compat = float(np.clip(math.exp(-0.75 * mean_strain - 0.55 * mean_exp_mis), 0.0, 1.0))
        ss_compat = float(np.clip(1.0 - mean_ss_pen, 0.0, 1.0))

        hb_risk = 0.0
        sb_risk = 0.0
        net_pres = 1.0
        if self.perturbation_engine is not None:
            p_rep = self.perturbation_engine.evaluate_mutations(mutations)
            hb_risk = float(p_rep.estimated_hbonds_perturbed)
            sb_risk = float(p_rep.estimated_salt_bridges_perturbed)
            net_pres = float(p_rep.network_preservation_score)

        amber_de: Optional[float] = None
        rel_rmsd: Optional[float] = None
        regime = "wt_context_scoring"
        ev_cls = (
            StructuralEvidenceClass.COMPUTED_FEATURE
            if prov.evidence_class == StructuralEvidenceClass.EXPERIMENTAL_STRUCTURE
            else StructuralEvidenceClass.INFERRED_FEATURE
        )
        lims = list(prov.limitations)

        if amber_cache_lookup is not None:
            # Fast single-mutation additive or exact lookup for cached Tier-3 OpenMM AMBER14 terms
            exact_k = ",".join(sorted(mut_strs))
            if exact_k in amber_cache_lookup:
                amber_de = float(amber_cache_lookup[exact_k]["amber_delta_e_kj_mol"])
                rel_rmsd = float(amber_cache_lookup[exact_k]["relaxed_ca_rmsd"])
                regime = "relaxed_mutant_model"
                ev_cls = StructuralEvidenceClass.TEMPLATE_DERIVED
            elif all(m.to_string() in amber_cache_lookup for m in mutations):
                amber_de = float(sum(amber_cache_lookup[m.to_string()]["amber_delta_e_kj_mol"] for m in mutations))
                rel_rmsd = float(np.mean([amber_cache_lookup[m.to_string()]["relaxed_ca_rmsd"] for m in mutations]))
                regime = "relaxed_mutant_model"
                ev_cls = StructuralEvidenceClass.TEMPLATE_DERIVED
        elif run_amber_relaxation and self.relaxer is not None:
            r_res = self.relaxer.evaluate_mutant(mutations)
            if r_res is not None:
                amber_de = r_res["amber_delta_e_kj_mol"]
                rel_rmsd = r_res["relaxed_ca_rmsd"]
                regime = "relaxed_mutant_model"
                ev_cls = StructuralEvidenceClass.TEMPLATE_DERIVED

        if regime == "wt_context_scoring":
            lims.append("WT-context scoring on fixed backbone; lacks relaxed mutant side-chain rotamers.")
        else:
            lims.append("Tier-3 OpenMM AMBER14/OBC2 energy minimization is a local template relaxation, not an experimental mutant crystal structure.")

        amber_bonus = 0.0
        if amber_de is not None:
            # Lower AMBER energy delta is physically gentler; normalize smoothly without claiming experimental ddG
            amber_bonus = float(0.15 * np.tanh(-amber_de / 60.0))

        plausibility = float(
            np.clip(
                0.40 * packing_compat + 0.30 * net_pres + 0.20 * ss_compat + 0.10 * math.exp(-0.5 * mean_clash) + amber_bonus,
                0.0,
                1.0,
            )
        )
        unc = float(np.clip((1.0 - mapped_frac) * 0.75 + (0.20 if prov.evidence_class == StructuralEvidenceClass.PREDICTED_STRUCTURE else 0.10), 0.05, 1.0))

        return MutationImpactReport(
            variant_id=variant_id,
            mutations=mut_strs,
            scoring_regime=regime,  # type: ignore[arg-type]
            evidence_class=ev_cls,
            mapped_mutation_fraction=mapped_frac,
            volume_delta_mean=float(np.mean(vol_deltas)),
            hydrophobicity_delta_mean=float(np.mean(hyd_deltas)),
            abs_charge_delta=abs_dq,
            buried_volume_strain=mean_strain,
            packing_compatibility_score=packing_compat,
            hbond_disruption_risk=hb_risk,
            salt_bridge_disruption_risk=sb_risk,
            steric_clash_score=mean_clash,
            secondary_structure_compatibility=ss_compat,
            exposure_mismatch_score=mean_exp_mis,
            amber_energy_delta_kj_mol=amber_de,
            relaxed_local_rmsd_angstrom=rel_rmsd,
            structural_plausibility=plausibility,
            structural_uncertainty=unc,
            limitations=lims,
        )
