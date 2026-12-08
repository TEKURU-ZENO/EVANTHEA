"""Phase 17 Close-Out Canonical Experiment State Serializer & 9-Component SHA-256 Verifier."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence
from pydantic import BaseModel, ConfigDict

from evanthea.prospective import compute_canonical_sha256
from evanthea.workbench.schemas.execution_state import CandidateDossierRecord, CheckpointEnvelope
from evanthea.workbench.schemas.experiment_spec import ExperimentSpec

_VOLATILE_TIMESTAMP_KEYS = frozenset(
    {
        "created_at_utc",
        "timestamp_utc",
        "decided_at_utc",
        "observed_at_utc",
        "wall_time_sec",
        "wall_time_elapsed_sec",
        "cpu_time_sec",
        "gpu_time_sec",
        "model_loading_time_sec",
        "structural_eval_time_sec",
        "embedding_time_sec",
        "peak_ram_used_gb",
        "min_ram_avail_gb",
        "peak_gpu_vram_mb",
        "disk_consumed_mb",
    }
)


def _strip_volatile(obj: Any) -> Any:
    """Recursively strips wall-clock timestamps and host hardware fluctuation counters while keeping 100% of scientific/RNG state."""
    if isinstance(obj, dict):
        return {
            str(k): _strip_volatile(v)
            for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
            if str(k) not in _VOLATILE_TIMESTAMP_KEYS
        }
    if isinstance(obj, list):
        return [_strip_volatile(x) for x in obj]
    return obj


class CanonicalStateHashes(BaseModel):
    """Complete 9-component deterministic SHA-256 verification digest required by Phase 17 Close-Out Audit 1B."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    complete_candidate_dossier_sha256: str
    population_sha256: str
    pareto_archive_sha256: str
    lineage_sha256: str
    memory_state_sha256: str
    evaluation_ledger_sha256: str
    acquisition_history_sha256: str
    checkpoint_envelope_sha256: str
    final_experiment_state_sha256: str


class CanonicalExperimentState(BaseModel):
    """Canonical representation of complete scientific, evolutionary, memory, ledger, RNG, and governance state."""

    model_config = ConfigDict(extra="forbid")

    experiment_spec: Dict[str, Any]
    population: List[Dict[str, Any]]
    pareto_archive: Dict[str, Any]
    lineage_graph: Dict[str, Dict[str, Any]]
    evolutionary_memory: Dict[str, Any]
    evaluation_ledger: Dict[str, Any]
    acquisition_history: Dict[str, Any]
    uncertainty_state: Dict[str, Any]
    structural_state: Dict[str, Any]
    rng_state: Dict[str, Any]
    lifecycle_events: List[Dict[str, Any]]
    human_interventions: Dict[str, Any]
    resource_accounting: Dict[str, Any]
    complete_candidate_dossier: List[Dict[str, Any]]

    def compute_hashes(self) -> CanonicalStateHashes:
        """Computes all 9 deterministic component and full-state SHA-256 checksums."""
        dossier_sha = compute_canonical_sha256(self.complete_candidate_dossier)
        pop_sha = compute_canonical_sha256(self.population)
        arch_sha = compute_canonical_sha256(self.pareto_archive)
        lin_sha = compute_canonical_sha256(self.lineage_graph)
        mem_sha = compute_canonical_sha256(self.evolutionary_memory)
        led_sha = compute_canonical_sha256(self.evaluation_ledger)
        acq_sha = compute_canonical_sha256(self.acquisition_history)
        ckpt_sha = compute_canonical_sha256(
            {
                "experiment_spec": self.experiment_spec,
                "population": self.population,
                "pareto_archive": self.pareto_archive,
                "lineage_graph": self.lineage_graph,
                "evolutionary_memory": self.evolutionary_memory,
                "evaluation_ledger": self.evaluation_ledger,
                "acquisition_history": self.acquisition_history,
                "uncertainty_state": self.uncertainty_state,
                "structural_state": self.structural_state,
                "rng_state": self.rng_state,
            }
        )
        final_sha = compute_canonical_sha256(
            {
                "experiment_spec": self.experiment_spec,
                "population_sha256": pop_sha,
                "pareto_archive_sha256": arch_sha,
                "lineage_sha256": lin_sha,
                "memory_state_sha256": mem_sha,
                "evaluation_ledger_sha256": led_sha,
                "acquisition_history_sha256": acq_sha,
                "uncertainty_state": self.uncertainty_state,
                "structural_state": self.structural_state,
                "rng_state": self.rng_state,
                "complete_candidate_dossier_sha256": dossier_sha,
            }
        )
        return CanonicalStateHashes(
            complete_candidate_dossier_sha256=dossier_sha,
            population_sha256=pop_sha,
            pareto_archive_sha256=arch_sha,
            lineage_sha256=lin_sha,
            memory_state_sha256=mem_sha,
            evaluation_ledger_sha256=led_sha,
            acquisition_history_sha256=acq_sha,
            checkpoint_envelope_sha256=ckpt_sha,
            final_experiment_state_sha256=final_sha,
        )


def build_canonical_experiment_state(
    spec: ExperimentSpec,
    envelope: CheckpointEnvelope,
    dossiers: Sequence[CandidateDossierRecord],
    complete_resource_report: Dict[str, Any],
) -> CanonicalExperimentState:
    """Constructs a normalized, deterministic CanonicalExperimentState from final envelope and dossiers."""
    spec_dict = spec.model_dump(mode="json")
    # Normalize filesystem output_dir so identical experiments run in separate output directories compare faithfully
    if "execution" in spec_dict and isinstance(spec_dict["execution"], dict):
        spec_dict["execution"] = {k: v for k, v in spec_dict["execution"].items() if k != "output_dir"}
    scientific_spec_sha = compute_canonical_sha256(spec_dict)

    pop_list = _strip_volatile([p.model_dump(mode="json") for p in envelope.population_individuals])

    if envelope.archive_individuals:
        arch_inds = [a.model_dump(mode="json") for a in envelope.archive_individuals]
    else:
        arch_inds = [
            envelope.discovered_individuals[sh].model_dump(mode="json")
            for sh in envelope.archive_hashes
            if sh in envelope.discovered_individuals
        ]
    pareto_arch = _strip_volatile(
        {
            "archive_hashes": list(envelope.archive_hashes),
            "archive_individuals": arch_inds,
            "archive_history_hashes": [list(h) for h in envelope.archive_history_hashes],
            "curr_hv": round(float(envelope.curr_hv), 8),
            "best_hv": round(float(envelope.best_hv), 8),
        }
    )

    lineage: Dict[str, Dict[str, Any]] = {}
    for vid in sorted(envelope.by_id_individuals.keys()):
        ind_rec = envelope.by_id_individuals[vid]
        lineage[vid] = {
            "variant_id": ind_rec.variant_id,
            "sequence_hash": ind_rec.sequence_hash,
            "generation": ind_rec.generation,
            "parent_ids": list(ind_rec.parent_ids),
            "origin": ind_rec.origin,
            "mutations": list(ind_rec.mutations),
        }

    rs = dict(envelope.rng_states)
    struct_mem_data = rs.get("struct_mem_data", {})
    al_mem_data = rs.get("al_mem_data", {})
    pure_rng = {k: v for k, v in rs.items() if k not in {"struct_mem_data", "al_mem_data"}}

    evo_mem = _strip_volatile(
        {
            "generation_batches": [gb.model_dump(mode="json") for gb in envelope.generation_batches],
            "discovered_hashes_sorted": sorted(envelope.discovered_individuals.keys()),
            "structural_memory": struct_mem_data,
            "active_learning_memory": al_mem_data,
            "state_engine_state": envelope.state_engine_state,
        }
    )

    sched = dict(envelope.scheduler_state)
    eval_ledger = _strip_volatile(
        {
            "evaluated_hashes": sched.get("evaluated_hashes", []),
            "unique_candidates_evaluated": sched.get("unique_candidates_evaluated", 0),
            "exact_cache_hits": sched.get("exact_cache_hits", 0),
            "surrogate_calls": sched.get("surrogate_calls", 0),
            "plm_calls": sched.get("plm_calls", 0),
            "structural_calls": sched.get("structural_calls", 0),
            "openmm_calls": sched.get("openmm_calls", 0),
            "failed_evaluations": sched.get("failed_evaluations", 0),
            "compute_units_total": round(float(sched.get("compute_units_total", 0.0)), 6),
            "duplicate_submissions_prevented": sched.get("duplicate_submissions_prevented", 0),
            "events": sched.get("evaluation_ledger", []),
        }
    )

    acq_hist = _strip_volatile(
        {
            "acquisition_decisions": [d.model_dump(mode="json") for d in envelope.acquisition_decisions],
            "acquisition_outcomes": [o.model_dump(mode="json") for o in envelope.acquisition_outcomes],
            "coordination_decisions": list(envelope.coordination_decisions),
            "action_history": list(envelope.action_history),
        }
    )

    unc_state = _strip_volatile(
        {
            "ucal_enabled": spec.optimization.ucal_enabled,
            "calibration_method": spec.optimization.calibration_method,
            "acquisition_strategy": spec.optimization.acquisition_strategy,
            "active_learning_memory": al_mem_data,
        }
    )

    struct_state = _strip_volatile(
        {
            "structural_intelligence_mode": spec.optimization.structural_intelligence_mode,
            "structural_memory": struct_mem_data,
        }
    )

    norm_dossiers: List[Dict[str, Any]] = []
    for d in dossiers:
        dd = _strip_volatile(d.model_dump(mode="json"))
        # Bind dossier hash to path-independent scientific_spec_sha so output_dir folder names never mask or spoof parity
        dd["experiment_id"] = f"{spec.experiment_name}__s{spec.seed}__{scientific_spec_sha[:10]}"
        dd["spec_sha256"] = scientific_spec_sha
        norm_dossiers.append(dd)

    return CanonicalExperimentState(
        experiment_spec=spec_dict,
        population=pop_list,
        pareto_archive=pareto_arch,
        lineage_graph=lineage,
        evolutionary_memory=evo_mem,
        evaluation_ledger=eval_ledger,
        acquisition_history=acq_hist,
        uncertainty_state=unc_state,
        structural_state=struct_state,
        rng_state=_strip_volatile(pure_rng),
        lifecycle_events=_strip_volatile([ev.model_dump(mode="json") for ev in envelope.lifecycle_events]),
        human_interventions=_strip_volatile(
            {
                "interventions": [iv.model_dump(mode="json") for iv in envelope.interventions],
                "approval_requests": [ar.model_dump(mode="json") for ar in envelope.approval_requests],
            }
        ),
        resource_accounting=dict(complete_resource_report),
        complete_candidate_dossier=norm_dossiers,
    )
