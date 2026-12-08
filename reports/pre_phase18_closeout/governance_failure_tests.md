# Governance Adversarial Failure Tests (`Audit 4`)

| Failure Test | Scenario | Expected Outcome | Observed Outcome | Status |
|---|---|---|---|---|
| `GOV-FT-01` | Target role tampered at runtime (`development` -> `confirmatory_frozen`) | Blocked via `RestrictedActionApprovalRequiredError` | Blocked | `PASS` |
| `GOV-FT-02` | Approval token from `exp_A` imported into `exp_B` | Blocked (`experiment_id` + `bound_spec_sha256` mismatch) | Blocked | `PASS` |
| `GOV-FT-03` | `disable_hard_biological_constraints=True` on non-dev role | Rejected pre-Gen-0 by `ExperimentConfigValidator` | Rejected | `PASS` |
| `GOV-FT-04` | `autonomous_unrestricted_dev_only` on `confirmatory_frozen` / `external_evaluation` / `reproduction` / `final_validation` | Rejected at both config validation and runtime authorization | Rejected | `PASS` |
| `GOV-FT-05` | Resume requested after approval `REVOKED` (`revoke_approval`) | Blocked via `RestrictedActionApprovalRequiredError` | Blocked | `PASS` |
| `GOV-FT-06` | `ExperimentSpec` modified after approval (`spec_sha256` drift) | Blocked via `authorize_runtime_policy` hash binding check | Blocked | `PASS` |
