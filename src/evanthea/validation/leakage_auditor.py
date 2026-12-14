"""Phase 18.1B Split Disjointness, Hindsight-Boundary & Track-C Zero-Label Leakage Auditor."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from evanthea.active_learning.acquisition_engine import AcquisitionDecisionRecord
from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.benchmark.schemas import PROTOCOL_LEAKAGE_REQUIREMENTS
from evanthea.protein.sequence import compute_sequence_hash
from evanthea.uncertainty.calibration import UncertaintyCalibrationEngine
from evanthea.verification import ExactMatchExperimentalEvaluator
from evanthea.workbench.configuration.config_validator import ConfigurationValidationError, ExperimentConfigValidator
from evanthea.workbench.benchmarks import make_workbench_spec


class LeakageIntegrityAuditor:
    """Verifies zero train/val/test overlap, zero pseudo-oracle fabrication, and strict role/calibration isolation."""

    def __init__(self, repo_root: Path = Path("."), registry_path: Path = DEFAULT_REGISTRY_PATH) -> None:
        self.repo_root = Path(repo_root)
        self.registry = DatasetRegistry.load(self.repo_root / registry_path)

    def audit_all(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        split_targets = [
            ("GFP_AEQVI_Sarkisyan_2016", ("mutation_order", "position_held_out")),
            ("SPG1_STRSG_Olson_2014", ("mutation_order", "position_held_out")),
            ("YAP1_HUMAN_Araya_2012", ("mutation_order", "position_held_out")),
            ("BLAT_ECOLX_Firnberg_2014", ("position_held_out", "replicate_grouped")),
            ("P53_HUMAN_Giacomelli_NULL_Nutlin_2018", ("position_held_out", "replicate_grouped")),
            ("FireProtDB_ddG_v2__P00648", ("position_held_out",)),
            ("FireProtDB_ddG_v2__P01053", ("position_held_out",)),
        ]

        for tid, protocols in split_targets:
            ds = self.registry.load_dataset(tid, repo_root=self.repo_root)
            for prot in protocols:
                tr, va, te, manifest = ds.get_split(prot, seed=42)  # type: ignore[arg-type]
                tr_h = {compute_sequence_hash(v.mutated_sequence) for v in tr}
                va_h = {compute_sequence_hash(v.mutated_sequence) for v in va}
                te_h = {compute_sequence_hash(v.mutated_sequence) for v in te}
                hash_overlap = len(tr_h & te_h) + len(va_h & te_h) + len(tr_h & va_h)

                req_keys = PROTOCOL_LEAKAGE_REQUIREMENTS[prot]  # type: ignore[index]
                prot_violations = sum(int(manifest.leakage_verification.get(k, 0)) for k in req_keys)

                # Verify ExactMatchExperimentalEvaluator returns None on a synthetic unmeasured sequence/mutation key
                exact_ev = ExactMatchExperimentalEvaluator(dataset_id=tid, experimental_records=te[:500])
                synth_seq = "W" * len(ds.protein.wildtype_sequence)
                unmeasured_clean = exact_ev.lookup(compute_sequence_hash(synth_seq), "Z99999W") is None

                rows.append(
                    {
                        "audit_check_id": f"SPLIT__{tid}__{prot}",
                        "category": "dataset_split_disjointness",
                        "target_id": tid,
                        "protocol": prot,
                        "train_n": len(tr),
                        "val_n": len(va),
                        "test_n": len(te),
                        "exact_hash_overlap": hash_overlap,
                        "protocol_violation_count": prot_violations,
                        "unmeasured_returns_none": unmeasured_clean,
                        "split_manifest_sha256_prefix": f"{manifest.train_ids_sha256[:8]}:{manifest.test_ids_sha256[:8]}",
                        "leakage_free": (hash_overlap == 0 and prot_violations == 0 and unmeasured_clean),
                    }
                )

        # Hindsight-free AcquisitionDecisionRecord schema check
        dec_fields = set(AcquisitionDecisionRecord.model_fields.keys())
        forbidden_post_fields = {"realized_score", "realized_abs_error", "posthoc_experimental_score", "DMS_score"}
        hindsight_clean = len(dec_fields & forbidden_post_fields) == 0
        rows.append(
            {
                "audit_check_id": "UCAL_HINDSIGHT_SCHEMA_GUARD",
                "category": "acquisition_hindsight_boundary",
                "target_id": "ALL_TARGETS",
                "protocol": "pre_evaluation_frozen_record",
                "train_n": 0,
                "val_n": 0,
                "test_n": 0,
                "exact_hash_overlap": 0,
                "protocol_violation_count": 0 if hindsight_clean else 1,
                "unmeasured_returns_none": True,
                "split_manifest_sha256_prefix": "schema_frozen",
                "leakage_free": hindsight_clean,
            }
        )

        # Confirmatory calibration leakage guard check
        cal_blocked = False
        try:
            UncertaintyCalibrationEngine(method="split_conformal").fit(
                [1.0, 2.0], [1.1, 1.9], [0.1, 0.1], split_role="confirmatory_frozen"
            )
        except ValueError:
            cal_blocked = True
        rows.append(
            {
                "audit_check_id": "CALIBRATOR_CONFIRMATORY_FIT_GUARD",
                "category": "calibration_leakage_guard",
                "target_id": "CONFIRMATORY_TARGETS",
                "protocol": "dev_only_calibration",
                "train_n": 0,
                "val_n": 0,
                "test_n": 0,
                "exact_hash_overlap": 0,
                "protocol_violation_count": 0 if cal_blocked else 1,
                "unmeasured_returns_none": True,
                "split_manifest_sha256_prefix": "guard_verified",
                "leakage_free": cal_blocked,
            }
        )

        # Locked non-development target role reclassification guard across YAP1, TEM-1, and P53
        validator = ExperimentConfigValidator(registry_path=self.repo_root / DEFAULT_REGISTRY_PATH)
        for locked_tid, s_prot in (
            ("YAP1_HUMAN_Araya_2012", "mutation_order"),
            ("BLAT_ECOLX_Firnberg_2014", "position_held_out"),
            ("P53_HUMAN_Giacomelli_NULL_Nutlin_2018", "position_held_out"),
        ):
            blocked = False
            sp = make_workbench_spec(
                f"leak_chk_{locked_tid}",
                locked_tid,
                "development",
                "blind_library_screening",
                s_prot,  # type: ignore[arg-type]
                42,
                "outputs/leak_check_never_run",
            )
            try:
                validator.validate(sp, registry=self.registry, strict_raise=True)
            except ConfigurationValidationError:
                blocked = True
            rows.append(
                {
                    "audit_check_id": f"ROLE_LOCK__{locked_tid}",
                    "category": "target_role_reclassification_guard",
                    "target_id": locked_tid,
                    "protocol": "non_development_lock",
                    "train_n": 0,
                    "val_n": 0,
                    "test_n": 0,
                    "exact_hash_overlap": 0,
                    "protocol_violation_count": 0 if blocked else 1,
                    "unmeasured_returns_none": True,
                    "split_manifest_sha256_prefix": "role_locked",
                    "leakage_free": blocked,
                }
            )
        return rows
