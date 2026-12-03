"""Unit tests for Phase 11.3 standardized split protocols and leakage isolation."""

import pytest

from evanthea.benchmark.adapters import FireProtDBAdapter, ProteinGymAdapter
from evanthea.benchmark.protocols import UnsupportedProtocolError
from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.protein.sequence import compute_sequence_hash


def test_yap1_all_single_protein_protocols_and_frozen_reference():
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    yap1 = ProteinGymAdapter().load(reg.get("YAP1_HUMAN_Araya_2012"))

    # 1. external_frozen_reference reproduces exact Phase 10 308 / 54 / 9713 split
    tr_f, va_f, te_f, mf_f = yap1.get_split("external_frozen_reference", seed=42)
    assert len(tr_f) == 308
    assert len(va_f) == 54
    assert len(te_f) == 9713
    assert mf_f.leakage_verification["order_boundary_overlap"] == 0

    # 2. position_held_out enforces zero position overlap
    tr_p, va_p, te_p, mf_p = yap1.get_split("position_held_out", seed=42)
    assert mf_p.leakage_verification["position_overlap"] == 0
    tr_pos = {m.position_1based for v in tr_p for m in v.mutations}
    te_pos = {m.position_1based for v in te_p for m in v.mutations}
    assert tr_pos.isdisjoint(te_pos)

    # 3. replicate_grouped & random
    _, _, _, mf_rep = yap1.get_split("replicate_grouped", seed=42)
    assert mf_rep.leakage_verification["replicate_key_overlap"] == 0
    _, _, _, mf_rnd = yap1.get_split("random", seed=42)
    assert mf_rnd.leakage_verification["train_test_hash_overlap"] == 0

    # 4. Single-protein dataset explicitly rejects family_held_out
    with pytest.raises(UnsupportedProtocolError):
        yap1.get_split("family_held_out", seed=42)


def test_tem1_rejects_mutation_order_and_fireprotdb_supports_family_held_out():
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    tem1 = ProteinGymAdapter().load(reg.get("BLAT_ECOLX_Firnberg_2014"))
    with pytest.raises(UnsupportedProtocolError, match="does not support protocol 'mutation_order'"):
        tem1.get_split("mutation_order", seed=42)

    fp_ddg = FireProtDBAdapter().load(reg.get("FireProtDB_ddG_v2"))
    tr, va, te, mf = fp_ddg.get_split("family_held_out", seed=42)
    assert mf.leakage_verification["family_overlap"] == 0
    tr_g = {v.protein_id for v in tr}
    va_g = {v.protein_id for v in va}
    te_g = {v.protein_id for v in te}
    assert tr_g.isdisjoint(te_g) and tr_g.isdisjoint(va_g) and va_g.isdisjoint(te_g)
    tr_h = {compute_sequence_hash(v.mutated_sequence) for v in tr}
    te_h = {compute_sequence_hash(v.mutated_sequence) for v in te}
    assert tr_h.isdisjoint(te_h)
