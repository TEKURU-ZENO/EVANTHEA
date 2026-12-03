"""Phase 10 External Computational Generalization Runner (YAP1_HUMAN_Araya_2012).

Modes:
  qualify:
    Executes Phase 10.0 qualification, 8-check leakage audit (exact vs. homologous family),
    split manifest generation, and frozen configuration locking with zero model fitting.

  benchmark:
    Executes Phase 10.1 frozen baseline evaluation (Random, Additive, Ridge, RF, HistGBDT,
    ESM-2 Zero-Shot, PLMClosedLoopSurrogate, TabularBootstrapSurrogate) and matched-budget
    external search evaluation (Greedy, GA, NSGA-II, Memory-NSGA-II, PPO, Adaptive
    memory-free & memory-aware) on the locked YAP1 benchmark.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evanthea.benchmark.external import write_phase10_qualification_artifacts

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase10")


def main() -> None:
    parser = argparse.ArgumentParser(description="EVANTHEA Phase 10 External Generalization CLI")
    parser.add_argument("--mode", choices=["qualify", "benchmark"], default="qualify")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/phase10"))
    args = parser.parse_args()

    if args.mode == "qualify":
        qual, audit, manifest = write_phase10_qualification_artifacts(out_dir=args.out_dir)
        logger.info(
            f"Phase 10.0 Qualification complete: dataset={qual.dataset_id}, qualified={qual.qualified}, "
            f"exact_leakage_passed={audit.exact_leakage_passed}, "
            f"homology_passed={audit.homologous_family_separation_passed}, "
            f"overall_passed={audit.overall_leakage_policy_passed}"
        )
        if not qual.qualified or not audit.overall_leakage_policy_passed:
            raise SystemExit(1)
    elif args.mode == "benchmark":
        from evanthea.benchmark.external_runner import run_phase10_external_benchmark

        run_phase10_external_benchmark(out_dir=args.out_dir)


if __name__ == "__main__":
    main()
