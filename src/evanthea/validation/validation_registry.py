"""Phase 18 Validation Registry: Frozen Manifest Loader, Checksum Verifier & 24-Gate Enforcer."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Literal, Sequence
from pydantic import BaseModel, ConfigDict, model_validator
import yaml

GateStatusType = Literal["PASS", "ACCEPTED_WITH_LIMITATIONS", "FAIL"]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def write_csv_rows(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class AcceptanceGateRecord(BaseModel):
    """Typed Phase 18.9 final acceptance gate record enforcing non-waivable critical integrity rules."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    gate_id: str
    category: str
    title: str
    is_critical: bool
    status: GateStatusType
    evidence_artifact: str
    summary: str

    @model_validator(mode="after")
    def enforce_critical_non_waiver(self) -> "AcceptanceGateRecord":
        if self.is_critical and self.status == "ACCEPTED_WITH_LIMITATIONS":
            raise ValueError(
                f"Critical gate '{self.gate_id}' ({self.title}) cannot use ACCEPTED_WITH_LIMITATIONS; "
                "critical integrity, leakage, recovery, and provenance gates must strictly PASS or FAIL."
            )
        return self


class ValidationRegistry:
    """Loads frozen Phase 18 protocol & YAML manifests with cryptographic SHA-256 verification."""

    def __init__(self, repo_root: Path = Path(".")) -> None:
        self.repo_root = Path(repo_root)
        self.master_manifest_path = self.repo_root / "protocols/PHASE18_VALIDATION_MANIFEST.yaml"

    def load_master_manifest(self) -> Dict[str, Any]:
        return yaml.safe_load(self.master_manifest_path.read_text(encoding="utf-8"))

    def load_submanifest(self, key: str) -> Dict[str, Any]:
        master = self.load_master_manifest()
        rel = master["manifests"][key]
        return yaml.safe_load((self.repo_root / rel).read_text(encoding="utf-8"))

    def compute_manifest_checksums(self) -> Dict[str, str]:
        master = self.load_master_manifest()
        out = {"protocols/PHASE18_VALIDATION_MANIFEST.yaml": file_sha256(self.master_manifest_path)}
        for rel in master.get("manifests", {}).values():
            p = self.repo_root / rel
            if p.is_file():
                out[str(rel)] = file_sha256(p)
        for doc in (
            "protocols/PHASE18_MASTER_PROTOCOL.md",
            "protocols/PHASE18_MASTER_BLUEPRINT.md",
            "protocols/PHASE18_CLAIM_REGISTER.md",
        ):
            p = self.repo_root / doc
            if p.is_file():
                out[doc] = file_sha256(p)
        return out
