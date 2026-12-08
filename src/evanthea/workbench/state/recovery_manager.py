"""Phase 17.6 Crash & Corruption Recovery Manager."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

from evanthea.workbench.schemas.execution_state import CheckpointEnvelope
from evanthea.workbench.schemas.experiment_spec import ResumePolicyType
from evanthea.workbench.state.checkpoint_manager import CheckpointCorruptionError, CheckpointManager


class RecoveryManager:
    """Loads verified checkpoints and enforces strict vs fallback corruption policies."""

    def __init__(self, checkpoint_manager: CheckpointManager, resume_policy: ResumePolicyType = "strict") -> None:
        self.ckpt_mgr = checkpoint_manager
        self.resume_policy: ResumePolicyType = resume_policy
        self.recovery_notes: List[str] = []

    def recover(
        self,
        expected_spec_sha256: str,
        explicit_checkpoint: Optional[Union[Path, str]] = None,
    ) -> Tuple[CheckpointEnvelope, bool]:
        """Returns (verified_envelope, used_backup_fallback)."""
        if self.resume_policy == "disabled":
            raise RuntimeError("Cannot recover experiment when resume_policy='disabled'.")

        target_path = Path(explicit_checkpoint) if explicit_checkpoint is not None else self.ckpt_mgr.latest_path
        try:
            env = self.ckpt_mgr.load_file(target_path, expected_spec_sha256=expected_spec_sha256)
            self.recovery_notes.append(f"Recovered cleanly from {target_path.name} (gen={env.generation}).")
            return env, False
        except (CheckpointCorruptionError, FileNotFoundError) as primary_err:
            if (
                self.resume_policy == "allow_fallback"
                and explicit_checkpoint is None
                and self.ckpt_mgr.prev_path.is_file()
            ):
                env_prev = self.ckpt_mgr.load_file(self.ckpt_mgr.prev_path, expected_spec_sha256=expected_spec_sha256)
                self.recovery_notes.append(
                    f"RECOVERY_FALLBACK: Primary checkpoint invalid ({primary_err}); restored {self.ckpt_mgr.prev_path.name} (gen={env_prev.generation})."
                )
                return env_prev, True
            raise
