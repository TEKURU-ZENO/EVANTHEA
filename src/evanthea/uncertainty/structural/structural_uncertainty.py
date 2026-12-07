"""Phase 16.2 Structural Uncertainty Engine Extending Phase 15 Provenance & Ensembles."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import spearmanr

from evanthea.data.schemas import Mutation
from evanthea.structure.integration.structural_context import TargetStructuralProfile
from evanthea.structure.schemas import StructuralEvidenceClass
from evanthea.uncertainty.schemas import StructuralUncertaintyReport


class StructuralUncertaintyEngine:
    """Computes typed structural uncertainty & tests correlation against Exp-vs-AFDB discrepancy."""

    def __init__(self, profile: Optional[TargetStructuralProfile]) -> None:
        self.profile = profile
        self._assess_cache: Dict[Tuple[Tuple[int, str], ...], StructuralUncertaintyReport] = {}

    def assess(self, mutations: Sequence[Mutation]) -> StructuralUncertaintyReport:
        ckey = tuple(sorted((m.position_1based, m.mut_residue) for m in mutations))
        if ckey in self._assess_cache:
            return self._assess_cache[ckey]
        prof = self.profile
        if prof is None or not prof.is_usable or prof.record.provenance.evidence_class == StructuralEvidenceClass.UNAVAILABLE:
            return StructuralUncertaintyReport(
                overall_structural_uncertainty=None,
                coverage_uncertainty=1.0,
                evidence_status=StructuralEvidenceClass.UNAVAILABLE.value,
                source_availability="unavailable",
                limitations=["No qualified target structure available; structural uncertainty cannot be scored."],
            )

        if not mutations:
            rmsf_vals = list(prof.ensemble_summary.per_residue_rmsf.values())
            ens_u = float(np.clip(np.mean(rmsf_vals) / 2.5, 0.0, 1.0)) if rmsf_vals else None
            cross_u = (
                float(np.clip(prof.ensemble_summary.cross_model_rmsd_exp_vs_afdb / 5.0, 0.0, 1.0))
                if prof.ensemble_summary.cross_model_rmsd_exp_vs_afdb is not None
                else None
            )
            cov_u = float(1.0 - prof.qc_report.coverage_fraction)
            overall = float(np.clip(0.35 * cov_u + (0.35 * ens_u if ens_u is not None else 0.10) + 0.05, 0.05, 1.0))
            return StructuralUncertaintyReport(
                overall_structural_uncertainty=overall,
                coverage_uncertainty=cov_u,
                ensemble_rmsf_uncertainty=ens_u,
                cross_model_disagreement=cross_u,
                confidence_uncertainty=0.10 if prof.qc_report.confidence_kind == "plddt" else 0.15,
                mutation_impact_uncertainty=0.05,
                evidence_status=prof.record.provenance.evidence_class.value,
                source_availability="partial" if prof.qc_report.coverage_fraction < 0.90 else "available",
                limitations=list(prof.qc_report.warnings),
            )

        mapped = [
            prof.residue_envs[m.position_1based]
            for m in mutations
            if m.position_1based in prof.residue_envs and prof.residue_envs[m.position_1based].is_mapped
        ]
        mapped_frac = len(mapped) / len(mutations)
        if mapped_frac == 0.0:
            return StructuralUncertaintyReport(
                overall_structural_uncertainty=None,
                coverage_uncertainty=1.0,
                evidence_status=StructuralEvidenceClass.UNAVAILABLE.value,
                source_availability="unavailable",
                limitations=["All queried mutation sites lie outside mapped structural coordinates."],
            )

        cov_u = float(np.clip((1.0 - mapped_frac) * 0.85 + (0.15 if prof.qc_report.coverage_fraction < 0.25 else 0.0), 0.0, 1.0))

        rmsf_vals = [
            prof.ensemble_summary.per_residue_rmsf[m.position_1based]
            for m in mutations
            if m.position_1based in prof.ensemble_summary.per_residue_rmsf
        ]
        pers_vals = [
            prof.ensemble_summary.per_residue_contact_persistence[m.position_1based]
            for m in mutations
            if m.position_1based in prof.ensemble_summary.per_residue_contact_persistence
        ]
        ens_u: Optional[float] = None
        if rmsf_vals:
            r_term = float(np.clip(np.mean(rmsf_vals) / 2.5, 0.0, 1.0))
            p_term = float(1.0 - np.mean(pers_vals)) if pers_vals else 0.2
            ens_u = float(np.clip(0.65 * r_term + 0.35 * p_term, 0.0, 1.0))

        cross_u = (
            float(np.clip(prof.ensemble_summary.cross_model_rmsd_exp_vs_afdb / 5.0, 0.0, 1.0))
            if prof.ensemble_summary.cross_model_rmsd_exp_vs_afdb is not None
            else None
        )

        # Distinguish AlphaFold pLDDT vs experimental B-factor resolution cleanly
        if prof.record.provenance.evidence_class == StructuralEvidenceClass.PREDICTED_STRUCTURE:
            plddts = [e.confidence_plddt for e in mapped if e.confidence_plddt is not None]
            conf_u = float(np.clip((100.0 - float(np.mean(plddts))) / 100.0, 0.05, 1.0)) if plddts else 0.40
        else:
            res_a = prof.qc_report.resolution_angstrom
            conf_u = float(np.clip((res_a - 1.0) / 4.0, 0.08, 0.45)) if res_a is not None else 0.25

        imp = prof.impact_engine.evaluate(mutations)
        mut_imp_u = float(np.clip(imp.structural_uncertainty + 0.12 * min(2.0, imp.buried_volume_strain), 0.05, 1.0))

        parts = [cov_u, conf_u, mut_imp_u]
        if ens_u is not None:
            parts.append(ens_u)
        if cross_u is not None:
            parts.append(cross_u)
        overall = float(np.clip(np.mean(parts), 0.05, 1.0))

        lims = list(imp.limitations)
        avail = "available" if (mapped_frac == 1.0 and prof.qc_report.coverage_fraction >= 0.85) else "partial"
        res_rep = StructuralUncertaintyReport(
            overall_structural_uncertainty=overall,
            coverage_uncertainty=cov_u,
            ensemble_rmsf_uncertainty=ens_u,
            cross_model_disagreement=cross_u,
            confidence_uncertainty=conf_u,
            mutation_impact_uncertainty=mut_imp_u,
            evidence_status=imp.evidence_class.value,
            source_availability=avail,
            limitations=lims,
        )
        self._assess_cache[ckey] = res_rep
        return res_rep

    @staticmethod
    def audit_structural_uncertainty_vs_discrepancy(profile: TargetStructuralProfile) -> Dict[str, Optional[float]]:
        """Tests whether local RMSF and AFDB pLDDT uncertainty correlate with real Exp-vs-AFDB per-residue CA shifts."""
        exp_rec = profile.record
        pred_rec = profile.predicted_record
        if (
            exp_rec.bundle is None
            or exp_rec.mapping is None
            or pred_rec is None
            or pred_rec.bundle is None
            or pred_rec.mapping is None
        ):
            return {"n_shared_residues": 0, "rmsf_vs_ca_shift_rho": None, "inv_plddt_vs_ca_shift_rho": None}

        exp_c = exp_rec.bundle.bio_structure[0][exp_rec.mapping.chain_id]
        pre_c = pred_rec.bundle.bio_structure[0][pred_rec.mapping.chain_id]
        exp_l = {int(r.id[1]): np.asarray(r["CA"].get_coord(), dtype=np.float64) for r in exp_c if r.id[0] == " " and r.has_id("CA")}
        pre_l = {int(r.id[1]): np.asarray(r["CA"].get_coord(), dtype=np.float64) for r in pre_c if r.id[0] == " " and r.has_id("CA")}
        e_map = {e.canonical_pos_1based: e for e in exp_rec.mapping.entries if e.is_mapped and e.structure_res_id in exp_l}
        p_map = {e.canonical_pos_1based: e for e in pred_rec.mapping.entries if e.is_mapped and e.structure_res_id in pre_l}
        shared = sorted(set(e_map) & set(p_map))
        if len(shared) < 15:
            return {"n_shared_residues": len(shared), "rmsf_vs_ca_shift_rho": None, "inv_plddt_vs_ca_shift_rho": None}

        P = np.asarray([exp_l[int(e_map[p].structure_res_id)] for p in shared], dtype=np.float64)
        Q = np.asarray([pre_l[int(p_map[p].structure_res_id)] for p in shared], dtype=np.float64)
        p0, q0 = P - P.mean(axis=0), Q - Q.mean(axis=0)
        u, _, vt = np.linalg.svd(q0.T @ p0)
        v = vt.T
        if np.linalg.det(v @ u.T) < 0:
            v[:, -1] *= -1.0
        Q_al = (q0 @ (v @ u.T)) + P.mean(axis=0)
        ca_shifts = np.linalg.norm(P - Q_al, axis=1)

        rmsf_vec = np.asarray([profile.ensemble_summary.per_residue_rmsf.get(p, 0.0) for p in shared], dtype=np.float64)
        inv_plddt = np.asarray(
            [100.0 - (p_map[p].bfactor_or_plddt if p_map[p].bfactor_or_plddt is not None else 50.0) for p in shared],
            dtype=np.float64,
        )
        rmsf_rho = float(spearmanr(rmsf_vec, ca_shifts).statistic) if np.std(rmsf_vec) > 1e-9 else None
        plddt_rho = float(spearmanr(inv_plddt, ca_shifts).statistic) if np.std(inv_plddt) > 1e-9 else None
        return {
            "n_shared_residues": len(shared),
            "rmsf_vs_ca_shift_rho": None if (rmsf_rho is None or np.isnan(rmsf_rho)) else rmsf_rho,
            "inv_plddt_vs_ca_shift_rho": None if (plddt_rho is None or np.isnan(plddt_rho)) else plddt_rho,
        }
