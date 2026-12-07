"""Phase 15.3–15.6 tests: 3D residue environments, interaction networks, mutation impact, OpenMM & ensembles."""

from __future__ import annotations

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.data.schemas import Mutation
from evanthea.structure.ensembles import StructuralEnsembleEngine
from evanthea.structure.interactions import InteractionPerturbationEngine, StructuralInteractionGraph
from evanthea.structure.mutation_impact import MutationStructuralImpactEngine
from evanthea.structure.registry import DEFAULT_STRUCTURE_REGISTRY_PATH, StructureRegistry
from evanthea.structure.residue_intelligence import ResidueEnvironmentEngine
from evanthea.structure.schemas import StructuralEvidenceClass


def test_residue_environments_interactions_and_mutation_impact():
    reg = StructureRegistry.load(DEFAULT_STRUCTURE_REGISTRY_PATH)
    ds_reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    gb1_ds = ds_reg.load_dataset("SPG1_STRSG_Olson_2014")
    wt_seq = gb1_ds.protein.wildtype_sequence

    rec = reg.get_structure("SPG1_STRSG_Olson_2014", wt_seq)
    envs = ResidueEnvironmentEngine().compute(rec, wt_seq)
    assert len(envs) == len(wt_seq)
    mapped_envs = [e for e in envs.values() if e.is_mapped]
    assert len(mapped_envs) >= 50
    assert any(e.exposure_class == "buried" for e in mapped_envs)
    assert any(e.secondary_structure in {"H", "E"} for e in mapped_envs)

    igraph = StructuralInteractionGraph.build(rec, envs)
    assert igraph.summary()["total_edges"] > 40
    assert igraph.summary().get("hbond", 0) > 0

    pert_eng = InteractionPerturbationEngine(igraph, envs)
    imp_eng = MutationStructuralImpactEngine(rec, envs, pert_eng)

    # Pick a mapped core or structured position from GB1 domain
    buried_pos = next(e.canonical_pos_1based for e in mapped_envs if e.exposure_class == "buried")
    ref_aa = wt_seq[buried_pos - 1]
    alt_aa = "D" if ref_aa != "D" else "K"
    rep = imp_eng.evaluate([Mutation(position_1based=buried_pos, ref_residue=ref_aa, mut_residue=alt_aa)])
    assert rep.scoring_regime == "wt_context_scoring"
    assert rep.evidence_class == StructuralEvidenceClass.COMPUTED_FEATURE
    assert rep.amber_energy_delta_kj_mol is None
    assert 0.0 <= rep.structural_plausibility <= 1.0

    # Test Tier-3 OpenMM AMBER14 relaxation cache separation (TEMPLATE_DERIVED regime)
    amber_lookup = {
        f"{ref_aa}{buried_pos}{alt_aa}": {
            "amber_delta_e_kj_mol": 32.5,
            "relaxed_ca_rmsd": 0.14,
            "energy_kj_mol": -6750.0,
        }
    }
    rel_rep = imp_eng.evaluate(
        [Mutation(position_1based=buried_pos, ref_residue=ref_aa, mut_residue=alt_aa)],
        amber_cache_lookup=amber_lookup,
    )
    assert rel_rep.scoring_regime == "relaxed_mutant_model"
    assert rel_rep.evidence_class == StructuralEvidenceClass.TEMPLATE_DERIVED
    assert rel_rep.amber_energy_delta_kj_mol == 32.5


def test_nmr_and_cross_model_ensembles():
    reg = StructureRegistry.load(DEFAULT_STRUCTURE_REGISTRY_PATH)
    ds_reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    yap_ds = ds_reg.load_dataset("YAP1_HUMAN_Araya_2012")
    wt_seq = yap_ds.protein.wildtype_sequence

    exp_rec = reg.get_structure("YAP1_HUMAN_Araya_2012", wt_seq, source_preference="experimental_first")
    pred_rec = reg.get_structure("YAP1_HUMAN_Araya_2012", wt_seq, source_preference="predicted_first")

    ens_eng = StructuralEnsembleEngine()
    summary = ens_eng.analyze(exp_rec, predicted_record=pred_rec, use_openmm_md_if_single_model=False)
    assert summary.ensemble_source == "nmr_experimental_models"
    assert summary.n_models == 20
    assert summary.mean_pairwise_ca_rmsd > 0.0
    assert summary.cross_model_rmsd_exp_vs_afdb is not None and summary.cross_model_rmsd_exp_vs_afdb < 10.0
    assert len(summary.per_residue_rmsf) > 20
