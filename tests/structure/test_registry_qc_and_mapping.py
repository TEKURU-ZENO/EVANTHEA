"""Phase 15.1 & 15.2 tests: StructureRegistry, coordinate mapping, and multi-dimensional structural QC."""

from __future__ import annotations

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.structure.quality import StructuralQCEngine
from evanthea.structure.registry import DEFAULT_STRUCTURE_REGISTRY_PATH, StructureRegistry
from evanthea.structure.schemas import StructuralEvidenceClass


def test_structure_registry_and_missing_alphafold_fallback():
    reg = StructureRegistry.load(DEFAULT_STRUCTURE_REGISTRY_PATH)
    assert reg.has_target("GFP_AEQVI_Sarkisyan_2016")
    assert reg.has_target("SPG1_STRSG_Olson_2014")
    assert reg.has_target("YAP1_HUMAN_Araya_2012")
    assert reg.has_target("FireProtDB_P00720")

    ds_reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    fp = ds_reg.load_dataset("FireProtDB_ddG_v2")
    t4_seq = fp.subset_by_uniprot("P00720").protein.wildtype_sequence

    # P00720 is absent from AlphaFoldDB: predicted_first cleanly falls back to experimental 2LZM.pdb (never fabricates AFDB)
    pred_fallback = reg.get_structure("FireProtDB_P00720", t4_seq, source_preference="predicted_first")
    assert pred_fallback.provenance.evidence_class == StructuralEvidenceClass.EXPERIMENTAL_STRUCTURE
    assert "2LZM" in pred_fallback.provenance.structure_id

    # Unknown target resolves explicitly to UNAVAILABLE without fabrication
    unavail = reg.get_structure("NONEXISTENT_PROTEIN", "MKTLL")
    assert unavail.provenance.evidence_class == StructuralEvidenceClass.UNAVAILABLE
    assert unavail.bundle is None

    # Default experimental_first resolves real 2LZM.pdb with full SHA-256 provenance
    exp_rec = reg.get_structure("FireProtDB_P00720", t4_seq, source_preference="experimental_first")
    assert exp_rec.provenance.evidence_class == StructuralEvidenceClass.EXPERIMENTAL_STRUCTURE
    assert exp_rec.provenance.file_sha256 is not None and len(exp_rec.provenance.file_sha256) == 64
    assert exp_rec.mapping is not None and exp_rec.mapping.coverage_fraction > 0.90


def test_partial_domain_coverage_and_qc_engine():
    reg = StructureRegistry.load(DEFAULT_STRUCTURE_REGISTRY_PATH)
    ds_reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    qc = StructuralQCEngine()

    # GB1 1PGA covers B1 domain (~56 aa) out of full streptococcal protein G (~448 aa)
    gb1_ds = ds_reg.load_dataset("SPG1_STRSG_Olson_2014")
    gb1_rec = reg.get_structure("SPG1_STRSG_Olson_2014", gb1_ds.protein.wildtype_sequence)
    assert gb1_rec.provenance.evidence_class == StructuralEvidenceClass.EXPERIMENTAL_STRUCTURE
    gb1_qc = qc.assess(gb1_rec)
    assert gb1_qc.suitability_status in {"ACCEPT", "WARN"}
    assert 0.08 < gb1_qc.coverage_fraction < 0.25
    assert gb1_qc.sequence_identity >= 0.95
    # Verify X-ray B-factors are never labeled as pLDDT
    assert gb1_qc.confidence_kind == "bfactor_only"
    assert gb1_qc.mean_confidence is None

    # YAP1 1JMQ (20-model NMR ensemble) covers WW1 domain (~35-50 aa) of 504 aa YAP1
    yap_ds = ds_reg.load_dataset("YAP1_HUMAN_Araya_2012")
    yap_rec = reg.get_structure("YAP1_HUMAN_Araya_2012", yap_ds.protein.wildtype_sequence)
    yap_qc = qc.assess(yap_rec)
    assert yap_rec.bundle is not None and yap_rec.bundle.n_models == 20
    assert yap_qc.sequence_identity >= 0.90

    # AlphaFold predicted check separates confidence kind properly
    gfp_ds = ds_reg.load_dataset("GFP_AEQVI_Sarkisyan_2016")
    gfp_af = reg.get_structure("GFP_AEQVI_Sarkisyan_2016", gfp_ds.protein.wildtype_sequence, source_preference="predicted_first")
    assert gfp_af.provenance.evidence_class == StructuralEvidenceClass.PREDICTED_STRUCTURE
    af_qc = qc.assess(gfp_af)
    assert af_qc.confidence_kind == "plddt"
    assert af_qc.mean_confidence is not None and af_qc.mean_confidence > 70.0
