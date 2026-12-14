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
