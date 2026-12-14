"""Phase 18 Leakage Tests: Split Disjointness, Hindsight Boundary & Role Reclassification Lock."""

from __future__ import annotations

from evanthea.validation import LeakageIntegrityAuditor


def test_split_disjointness_hindsight_and_role_locks() -> None:
    rows = LeakageIntegrityAuditor().audit_all()
    assert len(rows) >= 16
    assert all(r["leakage_free"] for r in rows), f"Leakage failures: {[r for r in rows if not r['leakage_free']]}"
    # Verify P53, YAP1, and TEM-1 role locks are explicitly verified
    ids = {r["audit_check_id"] for r in rows}
    assert "ROLE_LOCK__P53_HUMAN_Giacomelli_NULL_Nutlin_2018" in ids
    assert "ROLE_LOCK__YAP1_HUMAN_Araya_2012" in ids
    assert "CALIBRATOR_CONFIRMATORY_FIT_GUARD" in ids
    assert "UCAL_HINDSIGHT_SCHEMA_GUARD" in ids
