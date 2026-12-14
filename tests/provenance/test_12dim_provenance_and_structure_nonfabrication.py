"""Phase 18 Provenance Tests: 3D Structure Resolution, FireProtDB P00648 Mapping & UNAVAILABLE Honesty."""

from __future__ import annotations

from evanthea.validation import StructureIntegrityAuditor


def test_structure_integrity_and_unavailable_non_fabrication() -> None:
    rows = StructureIntegrityAuditor().audit_all()
    by_id = {r["target_id"]: r for r in rows}
    assert by_id["FireProtDB_ddG_v2__P00648"]["evidence_class"] == "EXPERIMENTAL_STRUCTURE"
    assert by_id["FireProtDB_ddG_v2__P00648"]["observed_usable"] is True
    assert by_id["P53_HUMAN_Giacomelli_NULL_Nutlin_2018"]["evidence_class"] == "UNAVAILABLE"
    assert by_id["P53_HUMAN_Giacomelli_NULL_Nutlin_2018"]["non_fabrication_verified"] is True
    assert by_id["FireProtDB_ddG_v2__P01053"]["evidence_class"] == "UNAVAILABLE"
    assert all(r["integrity_passed"] for r in rows)
