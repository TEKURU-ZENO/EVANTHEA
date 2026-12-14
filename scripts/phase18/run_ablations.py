"""Phase 18.4 CLI Runner: Full-System Ablations (F0..F8) & 6 Pairwise Interactions."""

from __future__ import annotations

import time
from evanthea.validation.ablation_engine import FullSystemAblationEngine


def main() -> None:
    t0 = time.perf_counter()
    res = FullSystemAblationEngine().run_and_export()
    dt = time.perf_counter() - t0
    print(
        f"[Phase 18.4] Ablation & interaction matrix completed in {dt:.1f}s "
        f"({res['ablation_rows_count']} arms, {res['interaction_rows_count']} interactions)."
    )


if __name__ == "__main__":
    main()
