"""Phase 18.6 CLI Runner: Computational Efficiency, Resource Accounting & Scaling Validation."""

from __future__ import annotations

import time
from evanthea.validation.resource_profiler import ComputationalResourceProfiler


def main() -> None:
    t0 = time.perf_counter()
    res = ComputationalResourceProfiler().run_and_export()
    dt = time.perf_counter() - t0
    print(f"[Phase 18.6] Resource & scaling validation completed in {dt:.1f}s -> within_bounds={res['within_bounds']}")
    if not res["within_bounds"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
