"""Phase 17.6 Unified Persistent Experiment State Manager."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

from evanthea.data.schemas import Mutation
from evanthea.evolution.individual import Individual
from evanthea.memory.schema import MemoryRecord
from evanthea.memory.storage import PersistentMemoryStore
from evanthea.workbench.schemas.execution_state import CheckpointEnvelope, SerializedIndividualRecord
from evanthea.workbench.schemas.experiment_spec import ResumePolicyType
from evanthea.workbench.state.checkpoint_manager import CheckpointManager
from evanthea.workbench.state.recovery_manager import RecoveryManager


class ExperimentStateManager:
    """Coordinates atomic JSON checkpoints, crash recovery, and optional SQLite PersistentMemoryStore."""

    def __init__(
        self,
        output_dir: Union[Path, str],
        persist_sqlite: bool = True,
        strict_persistence: bool = False,
        resume_policy: ResumePolicyType = "strict",
        sqlite_store_factory: Optional[Callable[[Path], PersistentMemoryStore]] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.output_dir / "checkpoints"
        self.ckpt_mgr = CheckpointManager(self.ckpt_dir)
        self.recovery_mgr = RecoveryManager(self.ckpt_mgr, resume_policy=resume_policy)
        self.strict_persistence = strict_persistence
        self._persist_sqlite = persist_sqlite
        self._sqlite_factory = sqlite_store_factory or (lambda p: PersistentMemoryStore(p))
        self._sqlite_failed = False
        self.degraded_events: List[str] = []
        self.sqlite_store: Optional[PersistentMemoryStore] = None

        if persist_sqlite:
            self._ensure_sqlite_open()

    def _ensure_sqlite_open(self) -> None:
        if not self._persist_sqlite or self._sqlite_failed or self.sqlite_store is not None:
            return
        db_path = self.output_dir / "experiment_memory.sqlite"
        try:
            self.sqlite_store = self._sqlite_factory(db_path)
        except Exception as exc:
            self._sqlite_failed = True
            if self.strict_persistence:
                raise
            self.degraded_events.append(f"SQLITE_INIT_DEGRADED: {exc}")
            self.sqlite_store = None

    def persist_individuals_to_sqlite(self, individuals: List[Individual]) -> None:
        self._ensure_sqlite_open()
        if self.sqlite_store is None:
            return
        try:
            for ind in individuals:
                rec = MemoryRecord(
                    sequence_hash=ind.sequence_hash,
                    variant_id=ind.id,
                    sequence=ind.sequence,
                    mutations=list(ind.mutations),
                    generation=ind.generation,
                    parent_ids=list(ind.parent_ids),
                    fitness_values=dict(ind.fitness_values),
                    objectives_vector=list(ind.objectives_vector) if ind.objectives_vector is not None else None,
                    is_feasible=ind.is_feasible,
                    feasibility_violations=list(ind.feasibility_violations),
                    metadata=dict(ind.metadata),
                )
                self.sqlite_store.save_record(rec)
        except Exception as exc:
            if self.strict_persistence:
                raise
            self.degraded_events.append(f"SQLITE_WRITE_DEGRADED: {exc}")
            self.sqlite_store = None

    def save_checkpoint(self, envelope: CheckpointEnvelope) -> Path:
        if self.degraded_events:
            merged = list(dict.fromkeys(list(envelope.degraded_events) + self.degraded_events))
            envelope = envelope.model_copy(update={"degraded_events": merged})
        return self.ckpt_mgr.save_atomic(envelope)

    def has_checkpoint(self) -> bool:
        return self.ckpt_mgr.latest_path.is_file()

    def load_for_resume(
        self,
        expected_spec_sha256: str,
        explicit_checkpoint: Optional[Union[Path, str]] = None,
    ) -> Tuple[CheckpointEnvelope, bool]:
        return self.recovery_mgr.recover(expected_spec_sha256, explicit_checkpoint=explicit_checkpoint)

    def close(self) -> None:
        if self.sqlite_store is not None:
            try:
                self.sqlite_store.close()
            except Exception:
                pass
            self.sqlite_store = None

    @staticmethod
    def serialize_individual(ind: Individual) -> SerializedIndividualRecord:
        import math

        return SerializedIndividualRecord(
            variant_id=ind.id,
            protein_id=ind.variant.protein_id,
            sequence=ind.sequence,
            sequence_hash=ind.sequence_hash,
            mutations=[m.model_dump(mode="json") for m in ind.mutations],
            generation=ind.generation,
            parent_ids=list(ind.parent_ids),
            origin=str(ind.variant.metadata.get("origin", "workbench")),
            fitness_values={
                k: (None if (v is None or math.isnan(float(v))) else float(v))
                for k, v in ind.fitness_values.items()
            },
            objectives_vector=(
                [None if (x is None or math.isnan(float(x))) else float(x) for x in ind.objectives_vector]
                if ind.objectives_vector is not None
                else None
            ),
            is_evaluated=bool(ind.is_evaluated),
            is_feasible=bool(ind.is_feasible),
            feasibility_violations=list(ind.feasibility_violations),
            rank=ind.rank,
            crowding_distance=(
                None
                if (ind.crowding_distance is None or not math.isfinite(float(ind.crowding_distance)))
                else float(ind.crowding_distance)
            ),
            metadata=dict(ind.metadata),
        )

    @staticmethod
    def deserialize_individual(rec: SerializedIndividualRecord) -> Individual:
        from evanthea.data.schemas import VariantRecord

        muts = [Mutation(**m) for m in rec.mutations]
        var = VariantRecord(
            variant_id=rec.variant_id,
            protein_id=rec.protein_id,
            mutations=muts,
            mutated_sequence=rec.sequence,
            is_wildtype=(len(muts) == 0),
            num_mutations=len(muts),
            metadata={"origin": rec.origin},
        )
        ind = Individual(
            variant=var,
            generation=rec.generation,
            parent_ids=list(rec.parent_ids),
            fitness_values={
                k: (float("nan") if v is None else float(v))
                for k, v in rec.fitness_values.items()
            },
            objectives_vector=(
                [float("nan") if x is None else float(x) for x in rec.objectives_vector]
                if rec.objectives_vector is not None
                else None
            ),
            is_evaluated=rec.is_evaluated,
            is_feasible=rec.is_feasible,
            feasibility_violations=list(rec.feasibility_violations),
            rank=rec.rank,
            crowding_distance=float("inf") if rec.crowding_distance is None else float(rec.crowding_distance),
            metadata=dict(rec.metadata),
        )
        return ind
