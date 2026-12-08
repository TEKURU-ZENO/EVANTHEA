"""Phase 17.2 Dependency Resolver Wiring Registry, Surrogates, SI, SEM, UCAL & RLAE from ExperimentSpec."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from evanthea.active_learning.acquisition_engine import ActiveLearningAcquisitionEngine
from evanthea.active_learning.benchmarks import build_dev_fitted_calibrators
from evanthea.active_learning.integration import ActiveLearningMemoryBridge
from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.memory.storage import PersistentMemoryStore
from evanthea.rl.evolution_env.env import EvolutionaryStrategyEnv
from evanthea.rl.evolution_env.state import MARKOV_OBS_DIM, POMDP_OBS_DIM
from evanthea.rl.hierarchical import HierarchicalRLController
from evanthea.rl.policies import (
    BaseStrategyPolicy,
    ContextualBanditPolicy,
    DQNStrategyPolicy,
    HeuristicAdaptivePolicy,
    PPOStrategyPolicy,
    StaticPolicyBaseline,
)
from evanthea.predictors.closed_loop_plm import TabularBootstrapSurrogate
from evanthea.prospective import compute_canonical_sha256
from evanthea.protein.sequence import compute_sequence_hash
from evanthea.optimization.orchestration import precompute_wt_esm2_logprobs
from evanthea.rl.rlae_runner import PreparedTargetBundle, prepare_target_bundle, train_rlae_policy
from evanthea.verification import ExactMatchExperimentalEvaluator
from evanthea.structure.integration import (
    StructuralMemoryBridge,
    StructuralObjectiveAdapter,
    TargetStructuralProfile,
    build_target_structural_profile,
)
from evanthea.uncertainty import (
    MultiModelCommitteeUncertainty,
    MultiSourceUncertaintyAggregator,
    StructuralUncertaintyEngine,
    UncertaintyCalibrationEngine,
)
from evanthea.workbench.coordination.intelligence_coordinator import IntelligenceCoordinator
from evanthea.workbench.execution.evaluation_pipeline import EvaluationPipeline, FaultSafeStructuralAdapter
from evanthea.workbench.execution.execution_engine import AutonomousExecutionEngine
from evanthea.workbench.monitoring.experiment_monitor import ExperimentMonitor
from evanthea.workbench.monitoring.intervention_controller import HumanInterventionController
from evanthea.workbench.reporting.candidate_dossier import CandidateDossierEngine
from evanthea.workbench.resources.compute_manager import ComputeResourceManager
from evanthea.workbench.schemas.experiment_spec import ExperimentSpec
from evanthea.workbench.state.state_manager import ExperimentStateManager


@dataclass
class DependencyOverrides:
    """Optional pre-resolved caches or fault-injection hooks (zero scientific state alteration)."""

    registry_path: Path = DEFAULT_REGISTRY_PATH
    bundle: Optional[PreparedTargetBundle] = None
    structural_profile: Optional[TargetStructuralProfile] = None
    committee: Optional[MultiModelCommitteeUncertainty] = None
    calibrator: Optional[UncertaintyCalibrationEngine] = None
    pretrained_policy: Optional[BaseStrategyPolicy] = None
    adaptive_coordination: bool = True
    sqlite_store_factory: Optional[Callable[[Path], PersistentMemoryStore]] = None
    fault_hooks: Optional[Dict[str, Callable[[], Any]]] = None


@dataclass
class ResolvedWorkbenchStack:
    """Fully wired runtime stack ready for AutonomousExecutionEngine execution or checkpoint recovery."""

    experiment_id: str
    spec: ExperimentSpec
    spec_sha256: str
    bundle: PreparedTargetBundle
    compute_manager: ComputeResourceManager
    state_manager: ExperimentStateManager
    monitor: ExperimentMonitor
    intervention_ctrl: HumanInterventionController
    pipeline: EvaluationPipeline
    coordinator: IntelligenceCoordinator
    engine: AutonomousExecutionEngine
    dossier_engine: CandidateDossierEngine


def build_protocol_aware_target_bundle(
    dataset: Any,
    split_protocol: str,
    target_role: str,
    max_library_size: int = 25000,
    wt_logprob_table: Optional[Dict[int, Dict[str, float]]] = None,
    use_gpu_plm: bool = True,
) -> PreparedTargetBundle:
    """Builds a leak-free PreparedTargetBundle supporting mutation_order, position_held_out, and random splits."""
    env_role = "development" if target_role == "development" else "confirmatory_frozen"
    all_pos = sorted({m.position_1based for v in dataset.records if v.raw_score is not None for m in v.mutations})
    if wt_logprob_table is None:
        if use_gpu_plm:
            wt_logprob_table = precompute_wt_esm2_logprobs(dataset.protein.wildtype_sequence, all_pos)
        else:
            wt_logprob_table = {p: {aa: 0.0 for aa in "ACDEFGHIKLMNPQRSTVWY"} for p in all_pos}

    if split_protocol == "mutation_order":
        return prepare_target_bundle(
            dataset,
            target_role=env_role,  # type: ignore[arg-type]
            max_library_size=max_library_size,
            wt_logprob_table=wt_logprob_table,
        )

    train_v, val_v, test_v, _ = dataset.get_split(split_protocol, seed=42)
    test_v = list(test_v)[:max_library_size]
    surr = TabularBootstrapSurrogate(dataset.protein.wildtype_sequence, n_estimators=7, seed=42).fit_variants(
        train_v, val_variants=val_v
    )
    exact_eval = ExactMatchExperimentalEvaluator(dataset_id=dataset.dataset_id, experimental_records=test_v)
    cand_lib = [(v.mutated_sequence, list(v.mutations)) for v in test_v]
    lib_hashes = []
    lib_by_pos: Dict[int, list[int]] = {}
    lib_by_pos_aa: Dict[tuple[int, str], list[int]] = {}
    for li, (lseq, lmuts) in enumerate(cand_lib):
        lib_hashes.append(compute_sequence_hash(lseq))
        for m in lmuts:
            lib_by_pos.setdefault(m.position_1based, []).append(li)
            lib_by_pos_aa.setdefault((m.position_1based, m.mut_residue), []).append(li)
    return PreparedTargetBundle(
        dataset=dataset,
        target_role=env_role,  # type: ignore[arg-type]
        train_singles=list(train_v),
        allowed_pos=all_pos,
        surrogate=surr,
        exact_eval=exact_eval,
        cand_lib=cand_lib,
        cand_lib_index=(lib_hashes, lib_by_pos, lib_by_pos_aa),
        wt_logprob_table=wt_logprob_table,
    )


class DependencyResolver:
    """Resolves and initializes all Phase 11–16 subsystems cleanly from a validated ExperimentSpec."""

    @staticmethod
    def _build_policy(spec: ExperimentSpec, bundle: PreparedTargetBundle, overrides: DependencyOverrides) -> BaseStrategyPolicy:
        if overrides.pretrained_policy is not None:
            return overrides.pretrained_policy

        ctrl = spec.optimization.rlae_controller
        if ctrl == "static_moei" or not spec.optimization.moei_enabled:
            return StaticPolicyBaseline("static_moei")
        if ctrl == "heuristic":
            return HeuristicAdaptivePolicy()
        if ctrl == "dqn":
            pol: BaseStrategyPolicy = DQNStrategyPolicy(obs_dim=POMDP_OBS_DIM, seed=spec.seed)
        elif ctrl == "ppo_gru":
            pol = PPOStrategyPolicy(obs_dim=POMDP_OBS_DIM, use_gru=True, use_pomdp_stack=True, seed=spec.seed)
        elif ctrl == "ppo_markov":
            pol = PPOStrategyPolicy(obs_dim=MARKOV_OBS_DIM, use_gru=False, use_pomdp_stack=False, seed=spec.seed)
        elif ctrl == "linucb":
            pol = ContextualBanditPolicy(context_dim=MARKOV_OBS_DIM, seed=spec.seed)
        elif ctrl == "hierarchical":
            pol = HierarchicalRLController(markov_dim=MARKOV_OBS_DIM, pomdp_dim=POMDP_OBS_DIM, seed=spec.seed)
        else:
            return StaticPolicyBaseline("static_moei")

        # Strict confirmatory guard: only train in-place on development targets; never on confirmatory_frozen/external!
        if spec.target.target_role == "development" and pol.is_trainable:
            train_rlae_policy(
                policy=pol,
                dev_bundles=[bundle],
                tracks=(spec.target.evaluation_track,),
                memory_mode=spec.optimization.semantic_memory_mode,
                n_episodes=6,
                budget_evaluations=min(spec.budget.unique_candidates, 80),
                population_size=spec.optimization.population_size,
                max_generations=min(spec.optimization.max_generations, 4),
                seed=spec.seed,
            )
        return pol

    @classmethod
    def resolve(
        cls,
        experiment_id: str,
        spec: ExperimentSpec,
        spec_sha256: str,
        compute_manager: ComputeResourceManager,
        state_manager: ExperimentStateManager,
        monitor: ExperimentMonitor,
        intervention_ctrl: HumanInterventionController,
        overrides: Optional[DependencyOverrides] = None,
    ) -> ResolvedWorkbenchStack:
        ov = overrides or DependencyOverrides()
        hooks = ov.fault_hooks or {}

        # 1. Dataset & Bundle Initialization
        if "dataset_load" in hooks:
            hooks["dataset_load"]()

        env_role = "development" if spec.target.target_role == "development" else "confirmatory_frozen"
        if ov.bundle is not None:
            bundle = ov.bundle
        else:
            reg = DatasetRegistry.load(ov.registry_path)
            ds = reg.load_dataset(spec.target.dataset_id)
            use_gpu_plm = compute_manager.monitor.active_profile == "gpu_full"
            if use_gpu_plm:
                def _gpu_bundle() -> PreparedTargetBundle:
                    if "gpu_init" in hooks:
                        hooks["gpu_init"]()
                    return build_protocol_aware_target_bundle(
                        ds,
                        split_protocol=spec.target.split_protocol,
                        target_role=env_role,
                        max_library_size=spec.target.max_library_size,
                        use_gpu_plm=True,
                    )

                def _cpu_fallback_bundle() -> PreparedTargetBundle:
                    return build_protocol_aware_target_bundle(
                        ds,
                        split_protocol=spec.target.split_protocol,
                        target_role=env_role,
                        max_library_size=spec.target.max_library_size,
                        use_gpu_plm=False,
                    )

                bundle = compute_manager.run_with_safeguards(
                    "esm2_bundle_init",
                    _gpu_bundle,
                    fallback_fn=_cpu_fallback_bundle,
                    timing_bucket="embedding",
                )
            else:
                bundle = build_protocol_aware_target_bundle(
                    ds,
                    split_protocol=spec.target.split_protocol,
                    target_role=env_role,
                    max_library_size=spec.target.max_library_size,
                    use_gpu_plm=False,
                )

        # 2. Model / Surrogate Fault Hook Check
        if "model_init" in hooks:
            if spec.execution.allow_surrogate_fallback:
                compute_manager.run_with_safeguards("model_init", hooks["model_init"], fallback_fn=lambda: None)
            else:
                hooks["model_init"]()

        # 3. Structural Intelligence Wiring
        si_mode = spec.optimization.structural_intelligence_mode
        prof: Optional[TargetStructuralProfile] = None
        s_adapter: Optional[StructuralObjectiveAdapter] = None
        s_mem: Optional[StructuralMemoryBridge] = None
        if si_mode != "none":
            prof = ov.structural_profile or compute_manager.run_with_safeguards(
                "structural_profile_init",
                lambda: build_target_structural_profile(
                    bundle.dataset.dataset_id,
                    bundle.dataset.protein.wildtype_sequence,
                    use_openmm_md=(compute_manager.monitor.active_profile == "gpu_full"),
                ),
                timing_bucket="structural",
            )
            raw_adapter: StructuralObjectiveAdapter = StructuralObjectiveAdapter(prof, mode=si_mode)
            if "structural_eval" in hooks:
                hook_fn = hooks["structural_eval"]

                class _InjectedFaultAdapter(StructuralObjectiveAdapter):
                    def __init__(self, inner: StructuralObjectiveAdapter) -> None:
                        self.profile = inner.profile
                        self.mode = inner.mode
                        self._wt_amber_lookup = inner._wt_amber_lookup

                    def evaluate_mutations(self, mutations, variant_id="VAR"):  # type: ignore[override]
                        hook_fn()
                        return super().evaluate_mutations(mutations, variant_id=variant_id)

                raw_adapter = _InjectedFaultAdapter(raw_adapter)
            s_adapter = FaultSafeStructuralAdapter(raw_adapter, monitor=monitor)
            s_mem = StructuralMemoryBridge(prof, mode="enabled", seed=spec.seed)

        # 4. Uncertainty & Active Learning (UCAL) Wiring
        agg: Optional[MultiSourceUncertaintyAggregator] = None
        acq_eng: Optional[ActiveLearningAcquisitionEngine] = None
        al_mem: Optional[ActiveLearningMemoryBridge] = None
        if spec.optimization.ucal_enabled:
            comm = ov.committee or MultiModelCommitteeUncertainty(
                bundle.dataset.protein.wildtype_sequence,
                wt_logprob_table=bundle.wt_logprob_table,
                seed=spec.seed,
            ).fit_variants(bundle.train_singles)

            cal: Optional[UncertaintyCalibrationEngine] = ov.calibrator
            if cal is None and spec.optimization.calibration_method != "uncalibrated":
                if spec.target.target_role == "development":
                    cals = build_dev_fitted_calibrators([(bundle.dataset, bundle.wt_logprob_table)], seed=spec.seed)
                    cal = cals[spec.optimization.calibration_method]
                else:
                    # Never fit calibrator on confirmatory_frozen/external targets
                    cal = UncertaintyCalibrationEngine(method="uncalibrated", nominal_coverage=0.90)

            s_u_eng = StructuralUncertaintyEngine(prof) if prof is not None else None
            agg = MultiSourceUncertaintyAggregator(
                predictive_estimator=comm,
                structural_engine=s_u_eng,
                calibrator=cal,
                target_score_std=bundle.surrogate.score_std,
                seed=spec.seed,
            )
            acq_eng = ActiveLearningAcquisitionEngine(
                aggregator=agg,
                strategy=spec.optimization.acquisition_strategy,
                diversity_weight=spec.optimization.diversity_weight,
                seed=spec.seed,
            )
            al_mode = "enabled" if spec.optimization.semantic_memory_mode == "enabled" else (
                "shuffled" if spec.optimization.semantic_memory_mode == "shuffled" else "disabled"
            )
            al_mem = ActiveLearningMemoryBridge(mode=al_mode, seed=spec.seed)  # type: ignore[arg-type]

        # 5. Strategy Policy & Environment
        policy = cls._build_policy(spec, bundle, ov)
        pipeline = EvaluationPipeline(
            compute_manager=compute_manager,
            structural_adapter=s_adapter,
            uncertainty_aggregator=agg,
            monitor=monitor,
        )
        effective_router_mode = "disabled" if not ov.adaptive_coordination else spec.optimization.router_mode
        coordinator = IntelligenceCoordinator(
            policy=policy,
            default_acquisition_strategy=spec.optimization.acquisition_strategy,
            ucal_enabled=spec.optimization.ucal_enabled,
            adaptive_coordination=(effective_router_mode != "disabled"),
            router_mode=effective_router_mode,
            seed=spec.seed,
            structural_profile=prof,
            structural_adapter=s_adapter,
            structural_memory=s_mem,
            uncertainty_aggregator=agg,
            acquisition_engine=acq_eng,
            active_learning_memory=al_mem,
        )

        trk = spec.target.evaluation_track
        env = EvolutionaryStrategyEnv(
            dataset=bundle.dataset,
            surrogate=bundle.surrogate,
            train_singles=bundle.train_singles,
            allowed_positions=bundle.allowed_pos,
            wt_logprob_table=bundle.wt_logprob_table,
            exact_eval=bundle.exact_eval,
            candidate_library=bundle.cand_lib if trk == "blind_library_screening" else None,
            candidate_library_index=bundle.cand_lib_index if trk == "blind_library_screening" else None,
            track=trk,
            target_role=env_role,  # type: ignore[arg-type]
            budget_evaluations=spec.budget.unique_candidates,
            population_size=spec.optimization.population_size,
            max_generations=spec.optimization.max_generations,
            memory_mode=spec.optimization.semantic_memory_mode,
            enable_exact_cache=spec.budget.enforce_exact_cache,
            structural_adapter=s_adapter,
            structural_memory=s_mem,
            acquisition_engine=acq_eng,
            active_learning_memory=al_mem,
            evaluation_scheduler=compute_manager.scheduler,
            seed=spec.seed,
        )

        engine = AutonomousExecutionEngine(
            experiment_id=experiment_id,
            spec_sha256=spec_sha256,
            env=env,
            coordinator=coordinator,
            pipeline=pipeline,
            compute_manager=compute_manager,
            state_manager=state_manager,
            monitor=monitor,
            intervention_ctrl=intervention_ctrl,
        )
        raw_ds_sha = bundle.dataset.entry.raw_data_sha256 or compute_canonical_sha256(
            {"dataset_id": bundle.dataset.dataset_id, "wt_seq": bundle.dataset.protein.wildtype_sequence}
        )
        split_manifest_sha = compute_canonical_sha256(
            {
                "dataset_id": bundle.dataset.dataset_id,
                "split_protocol": spec.target.split_protocol,
                "target_role": spec.target.target_role,
                "train_count": len(bundle.train_singles),
                "cand_lib_count": len(bundle.cand_lib),
            }
        )
        st_src_id = prof.record.provenance.structure_id if (prof is not None and prof.is_usable) else None
        st_src_sha = prof.record.provenance.file_sha256 if (prof is not None and prof.is_usable) else None

        dossier_engine = CandidateDossierEngine(
            experiment_id=experiment_id,
            spec_sha256=spec_sha256,
            target_id=spec.target.dataset_id,
            target_role=spec.target.target_role,
            evaluation_track=trk,
            uncertainty_aggregator=agg,
            dataset_sha256=raw_ds_sha,
            split_protocol=spec.target.split_protocol,
            split_manifest_sha256=split_manifest_sha,
            surrogate_model_id=type(bundle.surrogate).__name__,
            structural_source_id=st_src_id,
            structural_source_sha256=st_src_sha,
            default_acquisition_strategy=spec.optimization.acquisition_strategy if spec.optimization.ucal_enabled else None,
        )

        return ResolvedWorkbenchStack(
            experiment_id=experiment_id,
            spec=spec,
            spec_sha256=spec_sha256,
            bundle=bundle,
            compute_manager=compute_manager,
            state_manager=state_manager,
            monitor=monitor,
            intervention_ctrl=intervention_ctrl,
            pipeline=pipeline,
            coordinator=coordinator,
            engine=engine,
            dossier_engine=dossier_engine,
        )
