"""Phase 17.6–17.8 & P17-G tests: All 11 fault-injection & human-oversight invariants (FI-01..FI-11)."""

from __future__ import annotations

from pathlib import Path

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.rl.policies.heuristics import StaticPolicyBaseline
from evanthea.structure.integration import build_target_structural_profile
from evanthea.uncertainty import MultiModelCommitteeUncertainty, UncertaintyCalibrationEngine
from evanthea.workbench.benchmarks import run_recovery_and_fault_injection_suite
from evanthea.workbench.orchestration.dependency_resolver import build_protocol_aware_target_bundle


def test_all_11_fault_injection_and_recovery_scenarios(tmp_path: Path):
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    bundles = {}
    profiles = {}
    committees = {}
    for tid, role in (
        ("GFP_AEQVI_Sarkisyan_2016", "development"),
        ("SPG1_STRSG_Olson_2014", "development"),
        ("YAP1_HUMAN_Araya_2012", "confirmatory_frozen"),
    ):
        ds = reg.load_dataset(tid)
        b = build_protocol_aware_target_bundle(ds, "mutation_order", role, max_library_size=1500, use_gpu_plm=False)
        bundles[tid] = b
        profiles[tid] = build_target_structural_profile(tid, ds.protein.wildtype_sequence, use_openmm_md=False)
        committees[tid] = MultiModelCommitteeUncertainty(
            ds.protein.wildtype_sequence, wt_logprob_table=b.wt_logprob_table, seed=42
        ).fit_variants(b.train_singles)

    cal = UncertaintyCalibrationEngine(method="uncalibrated", nominal_coverage=0.90)
    rec_rows, fi_rows = run_recovery_and_fault_injection_suite(
        bundles=bundles,
        profiles=profiles,
        committees=committees,
        calibrator=cal,
        policy_factory=lambda: StaticPolicyBaseline("static_moei"),
        work_root=tmp_path / "fi_suite",
        recovery_seeds=(42,),
    )

    assert len(rec_rows) == 6
    assert all(r["duplicate_evaluations"] == 0 and r["hv_abs_diff"] < 1e-9 and r["dossier_hashes_exact_match"] for r in rec_rows)
    assert len(fi_rows) == 11
    failed_fis = [r for r in fi_rows if not r["invariant_passed"]]
    assert not failed_fis, f"Fault injection invariants failed: {failed_fis}"
