"""Phase 18 Ablation Tests: Manifest Parity & All 15 Factorial Arms Verification."""

from __future__ import annotations

from evanthea.validation import ALL_ABLATION_ARMS, ValidationRegistry


def test_ablation_manifest_matches_factorial_arms() -> None:
    reg = ValidationRegistry()
    abl = reg.load_submanifest("ablations")
    arm_ids = {arm[0] for arm in ALL_ABLATION_ARMS}
    for cond in abl["conditions"]:
        assert cond["id"] in arm_ids
    for pint in abl["pairwise_interactions"]:
        assert pint["off_a"] in arm_ids
        assert pint["off_b"] in arm_ids
        assert pint["off_both"] in arm_ids
    assert len(abl["pairwise_interactions"]) == 6


def test_interaction_matrix_has_holm_bonferroni_adjusted_pvalues() -> None:
    import csv
    from pathlib import Path

    with open(Path("reports/phase18/18_4_ablations/interaction_matrix.csv"), "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 24
    for r in rows:
        hp_c = float(r["holm_p_cell"])
        hp_g = float(r["holm_p_global"])
        raw_p = float(r["paired_t_p"])
        assert hp_c >= raw_p - 1e-6
        assert hp_g >= hp_c - 1e-6
        if hp_c >= 0.05:
            assert r["interaction_regime"] == "ADDITIVE_INDEPENDENT"
