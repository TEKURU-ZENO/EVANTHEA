"""Phase 18.5 CLI Runner: Scientific Stress Suite & Systems Fault-Injection Validation."""

from __future__ import annotations

import time
from evanthea.validation.robustness_engine import RobustnessValidationEngine


def main() -> None:
    t0 = time.perf_counter()
    res = RobustnessValidationEngine().run_and_export()
    dt = time.perf_counter() - t0
    print(f"[Phase 18.5] Robustness & fault-injection suite completed in {dt:.1f}s -> all_passed={res['all_passed']}")
    if not res["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
