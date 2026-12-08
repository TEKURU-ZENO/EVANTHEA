"""Phase 17.6 Atomic SHA-256 Sealed Checkpoint Writer & Reader."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from typing import Union

from evanthea.prospective import compute_canonical_sha256
from evanthea.workbench.schemas.execution_state import CheckpointEnvelope


class CheckpointCorruptionError(RuntimeError):
    """Raised when a persisted checkpoint fails JSON parsing or SHA-256 integrity verification."""


class CheckpointManager:
    """Persists CheckpointEnvelope payloads atomically (.tmp -> fsync -> rotate prev -> os.replace)."""

    def __init__(self, checkpoint_dir: Union[Path, str]) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.latest_path = self.checkpoint_dir / "checkpoint_latest.json"
        self.prev_path = self.checkpoint_dir / "checkpoint_prev.json"

    @staticmethod
    def seal_envelope(envelope: CheckpointEnvelope) -> CheckpointEnvelope:
        payload = envelope.model_dump(mode="json", exclude={"payload_sha256"})
        digest = compute_canonical_sha256(payload)
        return envelope.model_copy(update={"payload_sha256": digest})

    @staticmethod
    def verify_envelope(envelope: CheckpointEnvelope, expected_spec_sha256: str | None = None) -> None:
        payload = envelope.model_dump(mode="json", exclude={"payload_sha256"})
        actual = compute_canonical_sha256(payload)
        if not envelope.payload_sha256 or actual != envelope.payload_sha256:
            raise CheckpointCorruptionError(
                f"Checkpoint SHA-256 integrity mismatch: expected={envelope.payload_sha256}, actual={actual}"
            )
        if expected_spec_sha256 is not None and envelope.spec_sha256 != expected_spec_sha256:
            raise CheckpointCorruptionError(
                f"Checkpoint spec_sha256 mismatch: checkpoint={envelope.spec_sha256}, active_spec={expected_spec_sha256}"
            )

    def save_atomic(self, envelope: CheckpointEnvelope) -> Path:
        sealed = self.seal_envelope(envelope)
        # Preserve dict insertion order on disk while payload_sha256 uses canonical sorted-key JSON
        serialized = json.dumps(sealed.model_dump(mode="json"), indent=2, sort_keys=False)

        gen_path = self.checkpoint_dir / f"checkpoint_gen_{sealed.generation}.json"
        tmp_gen = self.checkpoint_dir / f".checkpoint_gen_{sealed.generation}.json.tmp"
        with open(tmp_gen, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_gen, gen_path)

        if self.latest_path.is_file():
            shutil.copy2(self.latest_path, self.prev_path)

        tmp_latest = self.checkpoint_dir / ".checkpoint_latest.json.tmp"
        with open(tmp_latest, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_latest, self.latest_path)
        return self.latest_path

    def load_file(self, path: Union[Path, str], expected_spec_sha256: str | None = None) -> CheckpointEnvelope:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint file does not exist: {p}")
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            env = CheckpointEnvelope(**raw)
        except Exception as exc:
            raise CheckpointCorruptionError(f"Malformed checkpoint JSON at {p}: {exc}") from exc
        self.verify_envelope(env, expected_spec_sha256=expected_spec_sha256)
        return env
