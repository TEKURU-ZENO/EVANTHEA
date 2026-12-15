"""Phase 17.4 Stateful Autonomous Evolutionary Execution Engine with Bitwise-Exact Checkpoint Restore."""

from __future__ import annotations

from collections import deque
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from evanthea.active_learning.acquisition_engine import AcquisitionDecisionRecord, PostEvaluationOutcome
from evanthea.evolution.crossover import SinglePointCrossover
from evanthea.evolution.individual import Individual
from evanthea.evolution.objectives import MultiObjectiveEvaluator
from evanthea.evolution.population import Population
from evanthea.mutation.point_mutations import UniformRandomMutationGenerator
from evanthea.mutation.proposals import CandidateProposalAPI
from evanthea.optimization.algorithms.moead import MOEADOptimizer
from evanthea.optimization.algorithms.nsga3 import NSGA3Optimizer
from evanthea.optimization.algorithms.spea2 import SPEA2Optimizer
from evanthea.optimization.constraints.engine import BiologicalConstraintEngine
from evanthea.optimization.diversity.population import DiversityPreservationEngine
from evanthea.optimization.objectives.evaluator import TypedMultiObjectiveEvaluator
from evanthea.optimization.objectives.schemas import (
    EvaluatedObjectiveValue,
    ObjectiveProvenance,
    ObjectiveVectorResult,
)
from evanthea.optimization.pareto.archive import ParetoArchiveManager
from evanthea.optimization.selection import AdaptiveSelectionController
from evanthea.rl.actions import ConstraintSafeActionExecutor
from evanthea.rl.evolution_env.env import EvolutionaryStrategyEnv
from evanthea.rl.memory_rl import MemoryRLBridge
from evanthea.structure.schemas import StructuralEvidenceClass
from evanthea.workbench.coordination.decision_router import CoordinationDecision
from evanthea.workbench.coordination.intelligence_coordinator import IntelligenceCoordinator
from evanthea.workbench.execution.evaluation_pipeline import EvaluationPipeline
from evanthea.workbench.monitoring.experiment_monitor import ExperimentMonitor
from evanthea.workbench.monitoring.intervention_controller import HumanInterventionController
from evanthea.workbench.resources.compute_manager import ComputeResourceManager
from evanthea.workbench.schemas.execution_state import (
    CheckpointEnvelope,
    GenerationBatchRecord,
    GenerationTelemetrySnapshot,
)
from evanthea.workbench.schemas.lifecycle import ExperimentLifecycleState, LifecycleTransitionEvent
from evanthea.workbench.state.state_manager import ExperimentStateManager


class AutonomousExecutionEngine:
    """Executes generation steps over EvolutionaryStrategyEnv with lossless JSON checkpoint export/restore."""

    def __init__(
        self,
        experiment_id: str,
        spec_sha256: str,
        env: EvolutionaryStrategyEnv,
        coordinator: IntelligenceCoordinator,
        pipeline: EvaluationPipeline,
        compute_manager: ComputeResourceManager,
        state_manager: ExperimentStateManager,
        monitor: ExperimentMonitor,
        intervention_ctrl: HumanInterventionController,
    ) -> None:
        self.experiment_id = experiment_id
        self.spec_sha256 = spec_sha256
        self.env = env
        self.coordinator = coordinator
        self.pipeline = pipeline
        self.compute_manager = compute_manager
        self.state_manager = state_manager
        self.monitor = monitor
        self.intervention_ctrl = intervention_ctrl

        self.generation_batches: List[GenerationBatchRecord] = []
        self.pomdp_obs: np.ndarray = np.zeros(env.obs_dim, dtype=np.float32)
        self.markov_obs: np.ndarray = np.zeros(env.markov_dim, dtype=np.float32)
        self.latest_info: Dict[str, Any] = {}
        self.stopping_reason: str = ""

    def initialize_generation_zero(self, seed: int) -> None:
        """Initializes Gen 0 cleanly and captures ordered Gen 0 batch for deterministic replay."""
        self.coordinator.reset_episode()
        p_obs, info = self.env.reset(seed=seed)
        self.pomdp_obs = p_obs
        self.markov_obs = info["markov_obs"]
        self.latest_info = info
        self.generation_batches = [
            GenerationBatchRecord(
                generation=0,
                budget_used=self.env.budget_used,
                evaluated_hashes=list(self.env.discovered.keys()),
                population_hashes=[ind.sequence_hash for ind in (self.env.population.individuals if self.env.population else [])],
                archive_hashes=[ind.sequence_hash for ind in (self.env.archive_mgr.archive if self.env.archive_mgr else [])],
                curr_hv=self.env.curr_hv,
            )
        ]
        gen0_inds = list(self.env.discovered.values())
        self.state_manager.persist_individuals_to_sqlite(gen0_inds)
        self._record_telemetry(
            generation=0,
            action_name="gen0_initialization",
            macro_strategy="initialize",
            acq_strategy=self.coordinator.default_acquisition_strategy,
            batch_inds=gen0_inds,
        )

    def step_one_generation(self) -> Tuple[bool, str]:
        """Executes one coordinated generation and returns (is_done, stopping_reason)."""
        next_gen = self.env.generation + 1
        dec = self.coordinator.decide_generation(
            generation=next_gen,
            pomdp_obs=self.pomdp_obs,
            markov_obs=self.markov_obs,
            env_info=self.latest_info,
            intervention_ctrl=self.intervention_ctrl,
            deterministic=True,
        )

        prev_hashes = set(self.env.discovered.keys())
        p_obs, _rew, term, trunc, next_info = self.env.step(dec.final_action_index)
        self.pomdp_obs = p_obs
        self.markov_obs = next_info["markov_obs"]
        self.latest_info = next_info

        new_hashes = [h for h in self.env.discovered.keys() if h not in prev_hashes]
        new_inds = [self.env.discovered[h] for h in new_hashes]
        self.generation_batches.append(
            GenerationBatchRecord(
                generation=self.env.generation,
                budget_used=self.env.budget_used,
                evaluated_hashes=new_hashes,
                population_hashes=[ind.sequence_hash for ind in (self.env.population.individuals if self.env.population else [])],
                archive_hashes=[ind.sequence_hash for ind in (self.env.archive_mgr.archive if self.env.archive_mgr else [])],
                curr_hv=self.env.curr_hv,
            )
        )
        if new_inds:
            self.state_manager.persist_individuals_to_sqlite(new_inds)

        pop_inds = self.env.population.individuals if self.env.population else new_inds
        self._record_telemetry(
            generation=self.env.generation,
            action_name=dec.action_name,
            macro_strategy=dec.macro_strategy,
            acq_strategy=dec.active_acquisition_strategy,
            batch_inds=pop_inds,
        )
        self.compute_manager.release_memory()

        stop_mgr, mgr_reason = self.compute_manager.should_stop()
        if term:
            self.stopping_reason = "unique_candidate_budget_exhausted"
            return True, self.stopping_reason
        if stop_mgr:
            self.stopping_reason = mgr_reason
            return True, self.stopping_reason
        if trunc:
            self.stopping_reason = "max_generations_reached"
            return True, self.stopping_reason
        return False, ""

    def _record_telemetry(
        self,
        generation: int,
        action_name: str,
        macro_strategy: str,
        acq_strategy: str,
        batch_inds: List[Individual],
    ) -> None:
        ev_sum = self.pipeline.summarize_generation_evidence(batch_inds)
        res_snap = self.compute_manager.monitor.snapshot(self.state_manager.output_dir)
        snap = GenerationTelemetrySnapshot(
            generation=generation,
            unique_evaluations=self.env.budget_used,
            cache_hits=self.compute_manager.tracker.exact_cache_hits,
            compute_units_total=round(self.compute_manager.tracker.compute_units_total, 4),
            hypervolume=round(self.env.curr_hv, 6),
            best_hypervolume=round(self.env.best_hv, 6),
            hamming_diversity=round(self.env.curr_div, 6),
            hard_feasible_rate=round(self.env.curr_feas, 6),
            rl_action_name=action_name,
            rl_macro_strategy=macro_strategy,
            acquisition_strategy=acq_strategy,
            mean_epistemic_uncertainty=round(ev_sum["mean_epistemic_uncertainty"], 6),
            ood_candidate_fraction=round(ev_sum["ood_candidate_fraction"], 6),
            structural_coverage_fraction=round(ev_sum["structural_coverage_fraction"], 6),
            active_profile=self.compute_manager.monitor.active_profile,
            wall_time_elapsed_sec=round(self.compute_manager.elapsed_sec(), 4),
        )
        self.monitor.record_generation(
            snap,
            res_snap,
            structural_enabled=(self.env.structural_adapter is not None and self.env.structural_adapter.mode != "none"),
        )

    def _collect_rng_states(self) -> Dict[str, Any]:
        e = self.env
        states: Dict[str, Any] = {
            "env_rng": e.rng.bit_generator.state,
        }
        if e.selector is not None:
            states["selector_rng"] = e.selector.rng.bit_generator.state
            states["selector_crowded_rng"] = e.selector._crowded_selector.rng.bit_generator.state
        if e.crossover is not None:
            states["crossover_rng"] = e.crossover.rng.bit_generator.state
        if e.nsga3_helper is not None:
            states["nsga3_rng"] = e.nsga3_helper.rng.bit_generator.state
        if e.spea2_helper is not None:
            states["spea2_rng"] = e.spea2_helper.rng.bit_generator.state
        if e.moead_helper is not None:
            states["moead_rng"] = e.moead_helper.rng.bit_generator.state
        if e.memory_bridge is not None:
            states["mem_bridge_rng"] = e.memory_bridge.rng.bit_generator.state
            if e.memory_bridge.sem_orch is not None:
                states["sem_orch_rng"] = e.memory_bridge.sem_orch.rng.bit_generator.state
            if e.memory_bridge.mo_policy is not None:
                states["mo_policy_rng"] = e.memory_bridge.mo_policy.rng.bit_generator.state
        if e.structural_memory is not None:
            states["struct_mem_rng"] = e.structural_memory.rng.bit_generator.state
            states["struct_mem_data"] = {
                "scores": dict(e.structural_memory._mut_struct_scores),
                "prov": {k: v.value for k, v in e.structural_memory._mut_struct_provenance.items()},
                "disrupt": {str(k): int(v) for k, v in e.structural_memory._pos_disruption_counts.items()},
            }
        if e.active_learning_memory is not None:
            states["al_mem_rng"] = e.active_learning_memory.rng.bit_generator.state
            states["al_mem_data"] = {
                "epistemic": dict(e.active_learning_memory._decision_epistemic),
                "pred": dict(e.active_learning_memory._decision_pred),
                "cal_std": dict(e.active_learning_memory._decision_cal_std),
                "ood": dict(e.active_learning_memory._decision_ood),
                "pos_gain": {str(k): list(v) for k, v in e.active_learning_memory._pos_info_gain.items()},
                "residuals": list(e.active_learning_memory._std_residuals),
                "last_gain": float(e.active_learning_memory._last_info_gain),
            }
        if e.acquisition_engine is not None:
            states["acq_eng_rng"] = e.acquisition_engine.rng.bit_generator.state
        if hasattr(self.coordinator.policy, "rng") and isinstance(getattr(self.coordinator.policy, "rng"), np.random.Generator):
            states["policy_rng"] = getattr(self.coordinator.policy, "rng").bit_generator.state
        if hasattr(self.coordinator.router, "rng") and isinstance(self.coordinator.router.rng, np.random.Generator):
            states["router_rng"] = self.coordinator.router.rng.bit_generator.state
        return states

    def export_checkpoint_envelope(
        self,
        lifecycle_state: ExperimentLifecycleState,
        lifecycle_events: List[LifecycleTransitionEvent],
    ) -> CheckpointEnvelope:
        e = self.env
        se = e.state_engine
        se_state = {
            "prev_hv": se._prev_hv,
            "prev_mean_fn": se._prev_mean_fn,
            "prev_div": se._prev_div,
            "fn_scale": se._fn_scale,
            "buffer": [vec.tolist() for vec in se._buffer],
            "last_markov": e.last_markov_obs.tolist(),
            "last_pomdp": e.last_pomdp_obs.tolist(),
            "typed_eval_cache_hits": e.typed_eval.cache_hits if e.typed_eval else 0,
            "typed_eval_unique_evals": e.typed_eval.unique_evaluations if e.typed_eval else 0,
            "selector_regime": e.selector.current_regime if e.selector else "pareto_crowded",
            "selector_div_pressure": e.selector.diversity_pressure if e.selector else 0.0,
            "selector_stag": e.selector.stagnation_generations if e.selector else 0,
        }
        disc_ser = {sh: ExperimentStateManager.serialize_individual(ind) for sh, ind in e.discovered.items()}
        by_id_ser = {vid: ExperimentStateManager.serialize_individual(ind) for vid, ind in e.by_id.items()}
        pop_hashes = [ind.sequence_hash for ind in (e.population.individuals if e.population else [])]
        pop_ser = [ExperimentStateManager.serialize_individual(ind) for ind in (e.population.individuals if e.population else [])]
        arch_hashes = [ind.sequence_hash for ind in (e.archive_mgr.archive if e.archive_mgr else [])]
        arch_ser = [ExperimentStateManager.serialize_individual(ind) for ind in (e.archive_mgr.archive if e.archive_mgr else [])]
        arch_hist = [sorted(s) for s in (e.archive_mgr.history_hashes if e.archive_mgr else [])]
        acq_decs: List[AcquisitionDecisionRecord] = (
            list(e.acquisition_engine.decisions) if e.acquisition_engine is not None else []
        )
        acq_outs: List[PostEvaluationOutcome] = (
            list(e.acquisition_engine.outcomes) if e.acquisition_engine is not None else []
        )

        return CheckpointEnvelope(
            experiment_id=self.experiment_id,
            spec_sha256=self.spec_sha256,
            lifecycle_state=lifecycle_state,
            generation=e.generation,
            seed=e.seed_val,
            unique_evaluations=e.budget_used,
            curr_hv=e.curr_hv,
            best_hv=e.best_hv,
            stagnant_gens=e.stagnant_gens,
            curr_div=e.curr_div,
            curr_feas=e.curr_feas,
            stopping_reason=self.stopping_reason,
            action_history=list(e.action_history),
            rng_states=self._collect_rng_states(),
            state_engine_state=se_state,
            scheduler_state=self.compute_manager.export_state(),
            population_hashes=pop_hashes,
            population_individuals=pop_ser,
            archive_hashes=arch_hashes,
            archive_individuals=arch_ser,
            archive_history_hashes=arch_hist,
            discovered_individuals=disc_ser,
            by_id_individuals=by_id_ser,
            generation_batches=list(self.generation_batches),
            coordination_decisions=[d.model_dump(mode="json") for d in self.coordinator.decisions],
            acquisition_decisions=acq_decs,
            acquisition_outcomes=acq_outs,
            lifecycle_events=list(lifecycle_events),
            interventions=list(self.intervention_ctrl.events),
            approval_requests=list(self.intervention_ctrl.approval_requests),
            telemetry_history=list(self.monitor.telemetry),
            degraded_events=list(dict.fromkeys(self.compute_manager.degraded_events + self.state_manager.degraded_events)),
        )

    def restore_from_checkpoint_envelope(self, envelope: CheckpointEnvelope) -> None:
        """Restores exact evolutionary, memory, scheduler, and RNG state with ZERO duplicate evaluations."""
        e = self.env
        ep_seed = int(envelope.seed)
        e.seed_val = ep_seed
        e.t_ep_start = time.perf_counter()
        e.rng = np.random.default_rng(ep_seed)

        # 1. Rebuild sub-engines without executing random Gen 0 evaluations
        e.memory_bridge = MemoryRLBridge(
            target_id=e.dataset.dataset_id,
            assay_property=e.dataset.entry.score_semantics.property_name,
            objective_names=["predicted_function", "esm2_plausibility", "stability_solubility", "sequence_novelty"],
            mode=e.memory_mode,
            enable_exact_cache=e.enable_exact_cache,
            seed=ep_seed,
        )
        e.memory_bridge.seed_training(
            e.train_singles,
            wt_baseline=e.surrogate.wt_baseline,
            scale_std=e.surrogate.score_std,
        )
        landscape_mem = e.memory_bridge.sem_orch.landscape_memory if e.memory_bridge.sem_orch else None
        e.typed_eval = TypedMultiObjectiveEvaluator.for_protein_surrogate(
            target_id=e.dataset.dataset_id,
            wt_sequence=e.wt_seq,
            surrogate=e.surrogate,
            train_scores=e.train_scores,
            wt_logprob_table=e.wt_logprob_table,
            landscape_memory=landscape_mem,
            memory=e.memory_bridge.base_memory,
            include_novelty=True,
            structural_adapter=e.structural_adapter,
        )
        e.n_obj = len(e.typed_eval.specs)
        e.ref_point = [-0.5] * e.n_obj
        e.constraint_engine = BiologicalConstraintEngine(
            wildtype_sequence=e.wt_seq,
            max_mutations=4 if e.track == "unconstrained_de_novo" else 6,
            max_hydrophobic_patch_delta=0.70,
            max_abs_charge_delta=3.0,
            max_epistemic_z=2.5,
            uncertainty_scale=e.surrogate.score_std,
        )
        e.diversity_engine = DiversityPreservationEngine()
        e.archive_mgr = ParetoArchiveManager(capacity=40, require_hard_feasible=True)
        e.selector = AdaptiveSelectionController(adaptive=False, seed=ep_seed)
        e.crossover = SinglePointCrossover(reference_sequence=e.wt_seq, seed=ep_seed)
        e.action_executor = ConstraintSafeActionExecutor(
            max_allowed_mutations=4 if e.track == "unconstrained_de_novo" else 6,
            sem_available=e.memory_bridge.is_active,
        )
        prop_api = CandidateProposalAPI(
            operator=UniformRandomMutationGenerator(seed=ep_seed),
            protein_id=e.dataset.dataset_id,
        )
        evo_objs = e.typed_eval.as_evolution_objectives()
        dummy_mo = MultiObjectiveEvaluator(
            objectives=evo_objs,
            evaluators={o.name: (lambda _ind: 0.0) for o in evo_objs},
        )
        e.nsga3_helper = NSGA3Optimizer(dummy_mo, prop_api, e.wt_seq, population_size=e.population_size, max_generations=e.max_generations, seed=ep_seed)
        e.spea2_helper = SPEA2Optimizer(dummy_mo, prop_api, e.wt_seq, population_size=e.population_size, max_generations=e.max_generations, seed=ep_seed)
        e.moead_helper = MOEADOptimizer(dummy_mo, prop_api, e.wt_seq, population_size=e.population_size, max_generations=e.max_generations, seed=ep_seed)

        # 2. Rehydrate exact e.by_id and e.discovered objects independently (preserving same-gen duplicate distinction)
        import math

        e.by_id = {
            vid: ExperimentStateManager.deserialize_individual(srec)
            for vid, srec in envelope.by_id_individuals.items()
        }

        e.discovered = {}
        e.evaluated_hashes = set()
        for sh, srec in envelope.discovered_individuals.items():
            by_rec = envelope.by_id_individuals.get(srec.variant_id)
            if by_rec is not None and by_rec == srec:
                ind = e.by_id[srec.variant_id]
            else:
                ind = ExperimentStateManager.deserialize_individual(srec)
            e.discovered[sh] = ind
            if ind.id not in e.by_id:
                e.by_id[ind.id] = ind
            e.evaluated_hashes.add(sh)
            if e.memory_bridge.base_memory is not None:
                e.memory_bridge.base_memory.register_candidate(ind)
            vals: Dict[str, EvaluatedObjectiveValue] = {}
            for idx_sp, sp in enumerate(e.typed_eval.specs):
                rv = ind.fitness_values.get(sp.name)
                is_miss = rv is None or math.isnan(float(rv))
                nv = ind.objectives_vector[idx_sp] if (ind.objectives_vector and idx_sp < len(ind.objectives_vector)) else 0.0
                unc_v = ind.fitness_values.get(f"{sp.name}_uncertainty")
                vals[sp.name] = EvaluatedObjectiveValue(
                    name=sp.name,
                    raw_value=None if is_miss else float(rv),
                    normalized_value=None if (nv is None or math.isnan(float(nv))) else float(nv),
                    is_missing=is_miss,
                    uncertainty=unc_v,
                    provenance=ObjectiveProvenance(
                        objective_name=sp.name,
                        evidence_status="UNMEASURED" if is_miss else sp.evidence_status,
                        source_name=f"{sp.source_name}_restored",
                        target_id=e.dataset.dataset_id,
                        units=sp.units,
                        uncertainty=unc_v,
                    ),
                )
            e.typed_eval._local_cache[sh] = ObjectiveVectorResult(
                variant_id=ind.id,
                sequence_hash=sh,
                values=vals,
                ordered_names=[s.name for s in e.typed_eval.specs],
                normalized_vector=list(ind.objectives_vector) if ind.objectives_vector else [0.0] * len(e.typed_eval.specs),
                missing_objectives=[k for k, v in vals.items() if v.is_missing],
            )

        # 3. Replay generation_batches into SEM memory_bridge (zero model calls)
        self.generation_batches = list(envelope.generation_batches)
        for gbatch in self.generation_batches:
            b_inds = [e.discovered[h] for h in gbatch.evaluated_hashes if h in e.discovered]
            a_inds = [e.discovered[h] for h in gbatch.archive_hashes if h in e.discovered]
            p_inds = [e.discovered[h] for h in gbatch.population_hashes if h in e.discovered] if gbatch.population_hashes else (b_inds or a_inds)
            if b_inds:
                e.memory_bridge.observe_batch(
                    individuals=b_inds,
                    parent_lookup=e.by_id,
                    baseline_fitness=e.surrogate.wt_baseline,
                    scale_std=e.surrogate.score_std,
                    generation=gbatch.generation,
                    budget_used=gbatch.budget_used,
                )
            e.memory_bridge.observe_archive(a_inds, gbatch.generation, p_inds, gbatch.curr_hv)

        # 4. Restore exact Population & Pareto archive (preserving shared object identity where equal)
        def _resolve_restored_ind(rec):
            by_rec = envelope.by_id_individuals.get(rec.variant_id)
            if by_rec is not None and by_rec == rec:
                return e.by_id[rec.variant_id]
            disc_rec = envelope.discovered_individuals.get(rec.sequence_hash)
            if disc_rec is not None and disc_rec == rec:
                return e.discovered[rec.sequence_hash]
            return ExperimentStateManager.deserialize_individual(rec)

        if envelope.population_individuals:
            pop_inds = [_resolve_restored_ind(prec) for prec in envelope.population_individuals]
        else:
            pop_inds = [e.discovered[h] for h in envelope.population_hashes if h in e.discovered]
        e.population = Population(individuals=pop_inds, generation=envelope.generation)
        if envelope.archive_individuals:
            e.archive_mgr.archive = [_resolve_restored_ind(arec) for arec in envelope.archive_individuals]
        else:
            e.archive_mgr.archive = [e.discovered[h] for h in envelope.archive_hashes if h in e.discovered]
        e.archive_mgr.history_hashes = [set(hs) for hs in envelope.archive_history_hashes]

        e.generation = int(envelope.generation)
        e.budget_used = int(envelope.unique_evaluations)
        e.curr_hv = float(envelope.curr_hv)
        e.best_hv = float(envelope.best_hv)
        e.stagnant_gens = int(envelope.stagnant_gens)
        e.curr_div = float(envelope.curr_div)
        e.curr_feas = float(envelope.curr_feas)
        e.action_history = list(envelope.action_history)
        self.stopping_reason = envelope.stopping_reason

        ses = envelope.state_engine_state
        e.state_engine._prev_hv = float(ses.get("prev_hv", e.curr_hv))
        e.state_engine._prev_mean_fn = float(ses.get("prev_mean_fn", 0.0))
        e.state_engine._prev_div = float(ses.get("prev_div", e.curr_div))
        e.state_engine._fn_scale = float(ses.get("fn_scale", max(e.surrogate.score_std, 1e-3)))
        e.state_engine._buffer = deque(
            [np.asarray(v, dtype=np.float32) for v in ses.get("buffer", [])],
            maxlen=e.state_engine.history_window,
        )
        e.last_markov_obs = np.asarray(ses.get("last_markov", np.zeros(e.markov_dim)), dtype=np.float32)
        e.last_pomdp_obs = np.asarray(ses.get("last_pomdp", np.zeros(e.obs_dim)), dtype=np.float32)
        self.markov_obs = e.last_markov_obs
        self.pomdp_obs = e.last_pomdp_obs

        e.typed_eval.cache_hits = int(ses.get("typed_eval_cache_hits", 0))
        e.typed_eval.unique_evaluations = int(ses.get("typed_eval_unique_evals", e.budget_used))
        e.selector.current_regime = ses.get("selector_regime", "pareto_crowded")
        e.selector.diversity_pressure = float(ses.get("selector_div_pressure", 0.0))
        e.selector.stagnation_generations = int(ses.get("selector_stag", 0))

        # 5. Restore scheduler, structural memory, active learning memory & acquisition records
        self.compute_manager.restore_state(envelope.scheduler_state)
        rs = envelope.rng_states
        if e.structural_memory is not None and "struct_mem_data" in rs:
            smd = rs["struct_mem_data"]
            e.structural_memory._mut_struct_scores = {k: float(v) for k, v in smd["scores"].items()}
            e.structural_memory._mut_struct_provenance = {
                k: StructuralEvidenceClass(v) for k, v in smd["prov"].items()
            }
            e.structural_memory._pos_disruption_counts = {int(k): int(v) for k, v in smd["disrupt"].items()}
        if e.active_learning_memory is not None and "al_mem_data" in rs:
            amd = rs["al_mem_data"]
            e.active_learning_memory._decision_epistemic = {k: float(v) for k, v in amd["epistemic"].items()}
            e.active_learning_memory._decision_pred = {k: float(v) for k, v in amd["pred"].items()}
            e.active_learning_memory._decision_cal_std = {k: float(v) for k, v in amd["cal_std"].items()}
            e.active_learning_memory._decision_ood = {k: bool(v) for k, v in amd["ood"].items()}
            e.active_learning_memory._pos_info_gain = {int(k): [float(x) for x in v] for k, v in amd["pos_gain"].items()}
            e.active_learning_memory._std_residuals = [float(x) for x in amd["residuals"]]
            e.active_learning_memory._last_info_gain = float(amd["last_gain"])
        if e.acquisition_engine is not None:
            e.acquisition_engine.decisions = list(envelope.acquisition_decisions)
            e.acquisition_engine.outcomes = list(envelope.acquisition_outcomes)
            e.acquisition_engine._decision_by_hash = {d.sequence_hash: d for d in envelope.acquisition_decisions}

        self.monitor.telemetry = list(envelope.telemetry_history)
        self.intervention_ctrl.events = list(envelope.interventions)
        self.intervention_ctrl.approval_requests = list(envelope.approval_requests)
        self.coordinator.decisions = [CoordinationDecision(**x) for x in envelope.coordination_decisions]
        if e.acquisition_engine is not None:
            if self.coordinator.decisions:
                e.acquisition_engine.strategy = self.coordinator.decisions[-1].active_acquisition_strategy  # type: ignore[assignment]
            else:
                e.acquisition_engine.strategy = self.coordinator.default_acquisition_strategy  # type: ignore[assignment]

        # 6. Restore exact NumPy BitGenerator states LAST so no intermediate setup advances RNGs
        if "env_rng" in rs:
            e.rng.bit_generator.state = rs["env_rng"]
        if "selector_rng" in rs and e.selector is not None:
            e.selector.rng.bit_generator.state = rs["selector_rng"]
        if "selector_crowded_rng" in rs and e.selector is not None:
            e.selector._crowded_selector.rng.bit_generator.state = rs["selector_crowded_rng"]
        if "crossover_rng" in rs and e.crossover is not None:
            e.crossover.rng.bit_generator.state = rs["crossover_rng"]
        if "nsga3_rng" in rs and e.nsga3_helper is not None:
            e.nsga3_helper.rng.bit_generator.state = rs["nsga3_rng"]
        if "spea2_rng" in rs and e.spea2_helper is not None:
            e.spea2_helper.rng.bit_generator.state = rs["spea2_rng"]
        if "moead_rng" in rs and e.moead_helper is not None:
            e.moead_helper.rng.bit_generator.state = rs["moead_rng"]
        if "mem_bridge_rng" in rs and e.memory_bridge is not None:
            e.memory_bridge.rng.bit_generator.state = rs["mem_bridge_rng"]
        if "sem_orch_rng" in rs and e.memory_bridge is not None and e.memory_bridge.sem_orch is not None:
            e.memory_bridge.sem_orch.rng.bit_generator.state = rs["sem_orch_rng"]
        if "mo_policy_rng" in rs and e.memory_bridge is not None and e.memory_bridge.mo_policy is not None:
            e.memory_bridge.mo_policy.rng.bit_generator.state = rs["mo_policy_rng"]
        if "struct_mem_rng" in rs and e.structural_memory is not None:
            e.structural_memory.rng.bit_generator.state = rs["struct_mem_rng"]
        if "al_mem_rng" in rs and e.active_learning_memory is not None:
            e.active_learning_memory.rng.bit_generator.state = rs["al_mem_rng"]
        if "acq_eng_rng" in rs and e.acquisition_engine is not None:
            e.acquisition_engine.rng.bit_generator.state = rs["acq_eng_rng"]
        if "policy_rng" in rs and hasattr(self.coordinator.policy, "rng"):
            getattr(self.coordinator.policy, "rng").bit_generator.state = rs["policy_rng"]
        if "router_rng" in rs and hasattr(self.coordinator.router, "rng"):
            self.coordinator.router.rng.bit_generator.state = rs["router_rng"]

        self.latest_info = {
            "markov_obs": self.markov_obs,
            "generation": e.generation,
            "budget_used": e.budget_used,
            "hv": e.curr_hv,
            "div": e.curr_div,
            "feas": e.curr_feas,
            "structural_telemetry": e.structural_memory.extract_rl_telemetry() if e.structural_memory is not None else {},
            "active_learning_telemetry": (
                e.active_learning_memory.extract_rl_telemetry(
                    remaining_budget_frac=float(max(0, e.budget_evaluations - e.budget_used) / max(e.budget_evaluations, 1))
                )
                if e.active_learning_memory is not None
                else {"al_budget_rem_frac": float(max(0, e.budget_evaluations - e.budget_used) / max(e.budget_evaluations, 1))}
            ),
            "cost_summary": self.compute_manager.tracker.summary_dict(),
        }
