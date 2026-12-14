"""Phase 18.1 CLI Runner: Artifact, Dataset, Leakage & Structure Integrity Audit."""

from __future__ import annotations

import time
from evanthea.validation.artifact_auditor import MasterArtifactIntegrityAuditor


def main() -> None:
    t0 = time.perf_counter()
    res = MasterArtifactIntegrityAuditor().run_and_export()
    dt = time.perf_counter() - t0
    print(f"[Phase 18.1] Integrity audit completed in {dt:.1f}s -> all_passed={res['all_passed']} ({res})")
    if not res["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
