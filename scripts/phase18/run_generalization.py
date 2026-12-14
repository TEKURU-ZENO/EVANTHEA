"""Phase 18.3 CLI Runner: Cross-Target & Strict Zero-Label Family-Holdout Generalization (Tracks A, B, C)."""

from __future__ import annotations

import time
from evanthea.validation.generalization_engine import GeneralizationValidationEngine


def main() -> None:
    t0 = time.perf_counter()
    res = GeneralizationValidationEngine().run_and_export()
    dt = time.perf_counter() - t0
    print(f"[Phase 18.3] Generalization validation completed across {res['targets_evaluated']} targets in {dt:.1f}s.")


if __name__ == "__main__":
    main()
