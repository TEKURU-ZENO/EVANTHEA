"""Phase 18.8–18.9 CLI Runner: Scientific Synthesis, 24 Acceptance Gates & Final Documentation."""

from __future__ import annotations

import argparse
from evanthea.validation.final_validation_orchestrator import FinalValidationOrchestrator


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 18.8-18.9 synthesis and 24-gate close-out report.")
    parser.add_argument("--pytest-passed", type=int, default=None, help="Verified passing pytest count.")
    args = parser.parse_args()

    res = FinalValidationOrchestrator().synthesize_and_close_out(pytest_passed_count=args.pytest_passed)
    print(
        f"[Phase 18.9] Close-Out Complete: "
        f"{res['passed_gates']}/{res['total_gates']} PASS, "
        f"{res['accepted_with_limitations']} ACCEPTED_WITH_LIMITATIONS, "
        f"{res['failed_gates']} FAIL, "
        f"{res['checksums_recorded']} SHA-256 artifact digests recorded."
    )
    if res["failed_gates"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
