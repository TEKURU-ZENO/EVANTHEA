"""Phase 18.2 CLI Runner: Historical Phases 9–17 Reproduction Verification."""

from __future__ import annotations

import time
from evanthea.validation.reproduction_engine import HistoricalReproductionEngine


def main() -> None:
    t0 = time.perf_counter()
    res = HistoricalReproductionEngine().run_and_export()
    dt = time.perf_counter() - t0
    print(
        f"[Phase 18.2] Reproduction verification completed in {dt:.1f}s -> "
        f"all_passed={res['all_passed']} ({res['total_claims'] - res['failed_count']}/{res['total_claims']})"
    )
    if not res["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
