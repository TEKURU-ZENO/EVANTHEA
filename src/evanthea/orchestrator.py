"""Phase 8: Unified Closed-Loop Protein Evolution Engine (`EvolutionOrchestrator`).

Connects all seven core phases of EVANTHEA into an autonomous, adaptive, memory-informed
closed-loop protein evolution engine without pseudo-oracle contamination:
  1. Protein & DMS/FireProtDB Data Intelligence + Biological Constraint Validation (Phase 1)
  2. Modular Landscape Surrogates (`PLMClosedLoopSurrogate` with ESM-2 LoRA + ESM-2 Conditional
     Log-Odds, or `TabularBootstrapSurrogate`) with Epistemic Uncertainty (Phase 2)
  3. Adaptive Memory-Informed Mutation Proposal Engine with UCB Hotspot Learning (Phase 3)
  4. Unified Optimization Workflow (Adaptive Closed-Loop, NSGA-II, GA, PPO, Greedy, Random) (Phase 4 & 6)
     supporting both Open-Ended De Novo Discovery and Unlabeled Candidate Assay Library Screening
  5. Persistent Evolutionary Memory, Redundancy Bypassing & Lineage Provenance (Phase 5)
  6. Hardened Template-Based Geometric Screening against Experimental PDB Crystals (Phase 7)
  7. Complete Markov-State Checkpointing, Interrupted-Resume Equivalence, Deterministic Replay & Reporting (Phase 8)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import logging
import math
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    from evanthea.memory.semantic.memory_orchestrator import SemanticMemoryOrchestrator
import numpy as np

from evanthea.constants import STANDARD_AMINO_ACIDS
from evanthea.data.schemas import Mutation, ProteinRecord, VariantRecord
from evanthea.evolution.individual import Individual
from evanthea.evolution.lineage import LineageTracker
from evanthea.evolution.objectives import MultiObjectiveEvaluator, Objective, ObjectiveDirection
from evanthea.evolution.population import Population
from evanthea.memory.manager import EvolutionaryMemory
from evanthea.mutation.constraints import ConstraintPipeline
from evanthea.mutation.point_mutations import BLOSUM62_MATRIX, UniformRandomMutationGenerator
from evanthea.mutation.proposals import CandidateProposalAPI
from evanthea.predictors.closed_loop_plm import (
    LandscapeSurrogate,
    PLMClosedLoopSurrogate,
    TabularBootstrapSurrogate,
)
from evanthea.protein.sequence import apply_mutations, compute_sequence_hash, validate_amino_acid_string
from evanthea.rl.agent import RLAgent
from evanthea.rl.environment import ProteinDesignEnv
from evanthea.rl.models import ActorCriticNetwork
from evanthea.rl.ppo import PPOOptimizer
from evanthea.structure.evaluator import StructuralValidator
from evanthea.structure.schema import EvidenceType, StructuralVerdict

logger = logging.getLogger(__name__)

# Backwards-compatible alias pointing strictly to clean bootstrap surrogate (NO pseudo-oracle)
EnsembleSurrogateLandscape = TabularBootstrapSurrogate

AlgorithmMode = Literal[
    "adaptive_closed_loop",
    "memory_nsga2",
    "nsga2",
    "ga",
    "ppo",
    "greedy",
    "random",
]


@dataclass
class OrchestratorConfig:
    """Configuration for a unified closed-loop EVANTHEA protein evolution experiment."""

    protein_id: str = "TARGET_PROTEIN"
    algorithm: AlgorithmMode = "adaptive_closed_loop"
    population_size: int = 24
    max_generations: int = 12
    max_evaluations: int = 200
    max_mutations_per_variant: int = 2
    crossover_rate: float = 0.5
    uncertainty_penalty_weight: float = 0.35
    plm_naturalness_weight: float = 0.08
    ucb_exploration_weight: float = 0.50
    hotspot_temperature: float = 0.40
    convergence_patience: int = 4
    convergence_min_delta: float = 1e-4
    top_k_structural_validation: int = 15
    strict_structural_hardening: bool = True
    enable_memory: bool = True
    seed: int = 42


@dataclass
class CandidateEvidenceCard:
    """Complete multi-modal evidence card for a frozen candidate protein variant.

    Experimental ground-truth fields remain strictly `"UNMEASURED"` (`None`) during search
    and archive generation, and can ONLY be populated post-hoc by an independent exact-match
    experimental evaluator against withheld measurements.
    """

    rank: int
    variant_id: str
    mutation_string: str
    num_mutations: int
    sequence: str
    sequence_hash: str
    generation_discovered: int
    parent_ids: List[str]
    predicted_fitness: float
    epistemic_uncertainty: float
    uncertainty_adjusted_fitness: float
    plm_naturalness_score: float
    structural_verdict: str
    structural_evidence_type: str
    mean_plddt: Optional[float]
    rmsd_to_reference: Optional[float]
    clash_count: Optional[int]
    contact_preservation: Optional[float]
    is_structurally_viable: bool
    evidence_tags: Dict[str, str]
    experimental_measurement_status: Literal["MEASURED", "UNMEASURED"] = "UNMEASURED"
    experimental_measured_fitness: Optional[float] = None
    experimental_dataset_id: Optional[str] = None
    experimental_assay_order: Optional[int] = None
    coordinate_atom_scope: str = "model_defined"
    structural_limitations: List[str] = field(default_factory=list)
    structural_violations: List[str] = field(default_factory=list)


@dataclass
class GenerationTelemetry:
    """Search-time telemetry recorded at each generation of the closed-loop engine."""

    generation: int
    cumulative_unique_evaluations: int
    memory_cache_hits: int
    best_predicted_fitness: float
    mean_predicted_fitness: float
    best_uncertainty_adjusted_fitness: float
    mean_epistemic_uncertainty: float
    best_plm_naturalness: float
    pareto_front_size: int
    hypervolume: float
    sequence_diversity: float
    top_learned_hotspot_positions: List[int]


@dataclass
class EvolutionExperimentReport:
    """Scientific report and frozen candidate archive produced by `EvolutionOrchestrator`."""

    config: Dict[str, Any]
    protein_id: str
    wildtype_length: int
    algorithm: str
    seed: int
    surrogate_model_description: str
    search_mode: str
    total_generations_executed: int
    total_unique_evaluations: int
    memory_evaluations_saved: int
    converged_early: bool
    stopping_reason: str
    final_hypervolume: float
    best_predicted_fitness: float
    best_uncertainty_adjusted_fitness: float
    structural_pass_rate: float
    learned_hotspot_positions: List[int]
    generation_telemetry: List[GenerationTelemetry]
    validated_candidate_archive: List[CandidateEvidenceCard]
    archive_frozen: bool = True
    measured_candidates_count: int = 0
    unmeasured_candidates_count: int = 0
    best_measured_experimental_fitness: Optional[float] = None
    mean_measured_archive_experimental_fitness: Optional[float] = None
    total_proposals: int = 0
    model_eval_time_sec: float = 0.0
    retrieval_time_sec: float = 0.0
    total_runtime_sec: float = 0.0
    semantic_telemetry: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Union[Path, str]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return p

    def render_markdown(self) -> str:
        lines = [
            f"# EVANTHEA Closed-Loop Evolution Report: `{self.protein_id}`",
            "",
            f"- **Algorithm**: `{self.algorithm}` | **Seed**: `{self.seed}` | **Search Mode**: `{self.search_mode}`",
            f"- **Surrogate Backend**: `{self.surrogate_model_description}`",
            f"- **Generations Executed**: `{self.total_generations_executed}` | **Stopping Reason**: `{self.stopping_reason}`",
            f"- **Unique Evaluations Used**: `{self.total_unique_evaluations}` (Memory Cache Hits Saved: `{self.memory_evaluations_saved}`)",
            f"- **Best Uncertainty-Adjusted Fitness (Predicted)**: `{self.best_uncertainty_adjusted_fitness:.4f}` (Raw Predicted: `{self.best_predicted_fitness:.4f}`)",
            f"- **Final Pareto Hypervolume**: `{self.final_hypervolume:.4f}`",
            f"- **Template-Based Geometric Screen Pass Rate (`EvidenceType.INFERRED`)**: `{self.structural_pass_rate * 100.0:.1f}%`",
            f"- **Top Learned UCB Hotspot Positions (1-indexed)**: `{self.learned_hotspot_positions[:10]}`",
        ]
        if self.measured_candidates_count > 0 or self.unmeasured_candidates_count > 0:
            best_m = (
                f"{self.best_measured_experimental_fitness:.4f}"
                if self.best_measured_experimental_fitness is not None
                else "N/A (No Measured Exact Matches)"
            )
            lines.append(
                f"- **Post-Hoc Independent Exact-Match Experimental Verification**: "
                f"`{self.measured_candidates_count}/{len(self.validated_candidate_archive)}` MEASURED "
                f"(`{self.unmeasured_candidates_count}` explicitly UNMEASURED) | "
                f"**Best Exact Measured Experimental Fitness**: `{best_m}`"
            )

        lines.extend([
            "",
            "## 1. Search-Time Generational Trajectory & Adaptive Learning Telemetry",
            "",
            "| Gen | Unique Evals | Cache Hits | Best Adj Pred | Mean Pred | Mean Epistemic σ | Best PLM LLR | Pareto Size | Hypervolume | Top Hotspots |",
            "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|",
        ])
        for g in self.generation_telemetry:
            lines.append(
                f"| {g.generation} | {g.cumulative_unique_evaluations} | {g.memory_cache_hits} | "
                f"**{g.best_uncertainty_adjusted_fitness:.4f}** | {g.mean_predicted_fitness:.4f} | "
                f"{g.mean_epistemic_uncertainty:.4f} | {g.best_plm_naturalness:.3f} | "
                f"{g.pareto_front_size} | {g.hypervolume:.4f} | `{g.top_learned_hotspot_positions[:5]}` |"
            )

        lines.extend([
            "",
            "## 2. Frozen Candidate Archive & Independent Exact-Match Experimental Audit",
            "",
            "| Rank | Mutations | Gen | Adj Pred (±σ) | PLM LLR | Exp Status | Exact Measured Fitness | Screen Verdict | Screen Provenance | RMSD (Å) | Contact Pres. |",
            "|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
        ])
        for c in self.validated_candidate_archive[:15]:
            meas_str = (
                f"**{c.experimental_measured_fitness:.4f}**"
                if c.experimental_measured_fitness is not None
                else "UNMEASURED"
            )
            rmsd_str = f"{c.rmsd_to_reference:.2f}" if c.rmsd_to_reference is not None else "N/A"
            cnt_str = f"{c.contact_preservation:.2f}" if c.contact_preservation is not None else "N/A"
            lines.append(
                f"| {c.rank} | `{c.mutation_string}` | {c.generation_discovered} | "
                f"{c.uncertainty_adjusted_fitness:.4f} (±{c.epistemic_uncertainty:.3f}) | "
                f"{c.plm_naturalness_score:.3f} | `{c.experimental_measurement_status}` | {meas_str} | "
                f"`{c.structural_verdict.upper()}` | `{c.structural_evidence_type}` | {rmsd_str} | {cnt_str} |"
            )
        lines.append("")
        return "\n".join(lines)


class AdaptiveMemoryProposalOperator:
    """Closed-loop mutation operator updating UCB position & substitution posteriors from memory."""

    def __init__(
        self,
        wildtype_sequence: str,
        allowed_positions_1based: Optional[Sequence[int]] = None,
        ucb_weight: float = 0.50,
        temperature: float = 0.40,
        seed: int = 42,
    ) -> None:
        self.wildtype_sequence = validate_amino_acid_string(wildtype_sequence)
        self.seq_len = len(self.wildtype_sequence)
        self.allowed_positions = (
            sorted(set(allowed_positions_1based))
            if allowed_positions_1based
            else list(range(1, self.seq_len + 1))
        )
        self.ucb_weight = ucb_weight
        self.temperature = max(temperature, 0.05)
        self.rng = np.random.default_rng(seed)

        self.pos_rewards: Dict[int, List[float]] = {p: [] for p in self.allowed_positions}
        self.sub_rewards: Dict[Tuple[int, str], List[float]] = {}
        self.visited_hashes: set[str] = set()
        self.total_updates: int = 0

    def get_state_dict(self) -> Dict[str, Any]:
        return {
            "pos_rewards": {str(k): list(v) for k, v in self.pos_rewards.items()},
            "sub_rewards": {f"{k[0]}:{k[1]}": list(v) for k, v in self.sub_rewards.items()},
            "visited_hashes": sorted(self.visited_hashes),
            "total_updates": self.total_updates,
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.pos_rewards = {int(k): [float(x) for x in v] for k, v in state["pos_rewards"].items()}
        self.sub_rewards = {}
        for k_str, v in state["sub_rewards"].items():
            pos_str, aa = k_str.split(":", 1)
            self.sub_rewards[(int(pos_str), aa)] = [float(x) for x in v]
        self.visited_hashes = set(state["visited_hashes"])
        self.total_updates = int(state["total_updates"])
        self.rng.bit_generator.state = state["rng_state"]

    def update_from_evaluated_individuals(
        self,
        individuals: Sequence[Individual],
        baseline_fitness: float,
        scale_std: float,
    ) -> None:
        """Ingests newly evaluated generation results to update UCB position & substitution posteriors."""
        for ind in individuals:
            self.visited_hashes.add(ind.sequence_hash)
            fit = ind.objectives.get(
                "uncertainty_adjusted_fitness",
                ind.objectives.get("predicted_fitness", baseline_fitness),
            )
            norm_gain = (float(fit) - baseline_fitness) / max(scale_std, 1e-4)
            per_mut_gain = norm_gain / max(len(ind.mutations), 1)
            for m in ind.mutations:
                if m.position_1based in self.pos_rewards:
                    self.pos_rewards[m.position_1based].append(per_mut_gain)
                self.sub_rewards.setdefault((m.position_1based, m.mut_residue), []).append(per_mut_gain)
            self.total_updates += 1

    def get_top_hotspot_positions(self, top_k: int = 10) -> List[int]:
        """Returns 1-indexed residue positions ranked by empirical peak and mean fitness gain."""
        scored = []
        for pos, vals in self.pos_rewards.items():
            if vals:
                peak_score = 0.88 * float(np.max(vals)) + 0.12 * float(np.mean(vals))
                scored.append((peak_score, len(vals), pos))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [pos for _, _, pos in scored[:top_k]]

    def score_mutations_ucb(self, mutations: Sequence[Mutation]) -> float:
        """Scores a sequence's mutation set according to learned UCB hotspot & substitution posteriors."""
        if not mutations:
            return -1e9
        log_total = math.log(self.total_updates + 2.0)
        total = 0.0
        for m in mutations:
            sub_vals = self.sub_rewards.get((m.position_1based, m.mut_residue), [])
            pos_vals = self.pos_rewards.get(m.position_1based, [])
            blosum = float(BLOSUM62_MATRIX.get((m.ref_residue, m.mut_residue), -3.0))
            if sub_vals:
                total += 0.80 * float(np.max(sub_vals)) + 0.15 * float(np.mean(sub_vals)) + 0.05 * blosum
            elif pos_vals:
                total += 0.55 * float(np.max(pos_vals)) + 0.08 * blosum + 0.18 * self.ucb_weight * math.sqrt(log_total / (len(pos_vals) + 1.0))
            else:
                total += 0.12 * blosum + 0.25 * self.ucb_weight * math.sqrt(log_total)
        return float(total / math.sqrt(max(len(mutations), 1)))

    def propose(
        self,
        parent_sequence: str,
        n_candidates: int = 1,
        max_mutations: int = 2,
    ) -> List[Tuple[str, List[Mutation]]]:
        """Generates memory-informed candidate variants balancing UCB hotspot exploitation and novelty."""
        proposals: List[Tuple[str, List[Mutation]]] = []
        parent_muts = [
            Mutation(
                position_1based=i + 1,
                ref_residue=self.wildtype_sequence[i],
                mut_residue=parent_sequence[i],
            )
            for i in range(self.seq_len)
            if parent_sequence[i] != self.wildtype_sequence[i]
        ]
        occupied_pos = {m.position_1based for m in parent_muts}

        pos_list = [p for p in self.allowed_positions if p not in occupied_pos]
        if not pos_list:
            pos_list = list(self.allowed_positions)

        ucb_scores = np.zeros(len(pos_list), dtype=np.float64)
        log_total = math.log(self.total_updates + 2.0)
        for idx, pos in enumerate(pos_list):
            vals = self.pos_rewards.get(pos, [])
            if vals:
                mean_r = float(np.mean(vals))
                max_r = float(np.max(vals))
                ucb = 0.90 * max_r + 0.10 * mean_r + 0.20 * self.ucb_weight * math.sqrt(log_total / (len(vals) + 1.0))
            else:
                ucb = 0.25 * self.ucb_weight * math.sqrt(log_total)
            ucb_scores[idx] = ucb

        top_k_pos = min(16, len(pos_list))
        top_pos_idx = np.argsort(ucb_scores)[-top_k_pos:]
        active_pos_list = [pos_list[i] for i in top_pos_idx]
        active_ucb = ucb_scores[top_pos_idx]

        logits = (active_ucb - np.max(active_ucb)) / max(self.temperature * 0.5, 0.08)
        pos_probs = np.exp(logits)
        pos_probs = pos_probs / np.sum(pos_probs)

        for _ in range(n_candidates):
            base_seq = list(parent_sequence)
            if len(parent_muts) >= max_mutations and parent_muts:
                weakest_m = min(
                    parent_muts,
                    key=lambda m: float(np.mean(self.sub_rewards.get((m.position_1based, m.mut_residue), [0.0]))),
                )
                base_seq[weakest_m.position_1based - 1] = self.wildtype_sequence[weakest_m.position_1based - 1]

            for _attempt in range(15):
                chosen_pos = int(self.rng.choice(active_pos_list, p=pos_probs))
                wt_aa = self.wildtype_sequence[chosen_pos - 1]
                cur_aa = base_seq[chosen_pos - 1]
                candidate_aas = [aa for aa in STANDARD_AMINO_ACIDS if aa != cur_aa and aa != wt_aa]
                if not candidate_aas:
                    continue

                aa_scores = np.zeros(len(candidate_aas), dtype=np.float64)
                for a_idx, aa in enumerate(candidate_aas):
                    sub_vals = self.sub_rewards.get((chosen_pos, aa), [])
                    blosum = float(BLOSUM62_MATRIX.get((wt_aa, aa), -3.0))
                    if sub_vals:
                        aa_scores[a_idx] = float(np.max(sub_vals)) + 0.08 * blosum + 0.15 / (len(sub_vals) + 1.0)
                    else:
                        aa_scores[a_idx] = 0.18 * blosum + self.ucb_weight * 0.35

                top_k_aa = min(4, len(candidate_aas))
                top_aa_idx = np.argsort(aa_scores)[-top_k_aa:]
                short_aas = [candidate_aas[i] for i in top_aa_idx]
                short_scores = aa_scores[top_aa_idx]
                aa_logits = (short_scores - np.max(short_scores)) / max(self.temperature * 0.5, 0.08)
                aa_probs = np.exp(aa_logits)
                aa_probs = aa_probs / np.sum(aa_probs)
                chosen_aa = str(self.rng.choice(short_aas, p=aa_probs))

                new_seq_chars = list(base_seq)
                new_seq_chars[chosen_pos - 1] = chosen_aa
                new_seq = "".join(new_seq_chars)
                new_hash = compute_sequence_hash(new_seq)
                if new_hash not in self.visited_hashes or _attempt == 14:
                    new_muts = [
                        Mutation(
                            position_1based=i + 1,
                            ref_residue=self.wildtype_sequence[i],
                            mut_residue=new_seq[i],
                        )
                        for i in range(self.seq_len)
                        if new_seq[i] != self.wildtype_sequence[i]
                    ]
                    proposals.append((new_seq, new_muts))
                    break

        return proposals


class EvolutionOrchestrator:
    """Unified closed-loop protein evolution engine connecting Phases 1 through 8 without pseudo-oracles."""

    def __init__(
        self,
        protein: ProteinRecord,
        surrogate: LandscapeSurrogate,
        config: Optional[OrchestratorConfig] = None,
        constraint_pipeline: Optional[ConstraintPipeline] = None,
        structural_validator: Optional[StructuralValidator] = None,
        memory: Optional[EvolutionaryMemory] = None,
        allowed_positions_1based: Optional[Sequence[int]] = None,
        checkpoint_dir: Optional[Union[Path, str]] = None,
        candidate_library: Optional[Sequence[Tuple[str, List[Mutation]]]] = None,
        semantic_memory: Optional["SemanticMemoryOrchestrator"] = None,
    ) -> None:
        self.protein = protein
        self.surrogate = surrogate
        self.config = config or OrchestratorConfig(protein_id=protein.id)
        self.constraint_pipeline = constraint_pipeline
        self.structural_validator = structural_validator
        self.memory = memory or EvolutionaryMemory()
        self.semantic_memory = semantic_memory
        self.allowed_positions = (
            list(allowed_positions_1based)
            if allowed_positions_1based
            else list(range(1, len(protein.wildtype_sequence) + 1))
        )
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None

        # Optional unlabeled held-out candidate pool (for Experiment 9.1B blind assay screening)
        self.candidate_library: Optional[List[Tuple[str, List[Mutation]]]] = (
            list(candidate_library) if candidate_library is not None else None
        )
        self._library_hashes: Dict[str, int] = {}
        self._library_by_pos_aa: Dict[Tuple[int, str], List[int]] = {}
        self._library_by_pos: Dict[int, List[int]] = {}
        if self.candidate_library is not None:
            for lib_i, (lseq, lmuts) in enumerate(self.candidate_library):
                self._library_hashes[compute_sequence_hash(lseq)] = lib_i
                for m in lmuts:
                    self._library_by_pos_aa.setdefault((m.position_1based, m.mut_residue), []).append(lib_i)
                    self._library_by_pos.setdefault(m.position_1based, []).append(lib_i)

        self.rng = np.random.default_rng(self.config.seed)
        self.uniform_gen = UniformRandomMutationGenerator(seed=self.config.seed)
        self.proposal_api = CandidateProposalAPI(
            operator=self.uniform_gen,
            protein_id=self.protein.id,
            constraint_pipeline=self.constraint_pipeline,
        )
        self.lineage_tracker = LineageTracker()
        self.adaptive_operator = AdaptiveMemoryProposalOperator(
            wildtype_sequence=protein.wildtype_sequence,
            allowed_positions_1based=self.allowed_positions,
            ucb_weight=self.config.ucb_exploration_weight,
            temperature=self.config.hotspot_temperature,
            seed=self.config.seed,
        )

        # Seed UCB priors from observed single-mutant training substitutions (only when enabled & not in control mode)
        seed_ucb = self.config.enable_memory and (
            self.semantic_memory is None
            or (
                self.semantic_memory.config.enable_mutation_memory
                and self.semantic_memory.config.control_mode == "none"
            )
        )
        if seed_ucb:
            obs_subs = getattr(
                getattr(self.surrogate, "tabular", self.surrogate),
                "observed_substitutions",
                {},
            )
            for (pos, mut_aa), gain in obs_subs.items():
                if pos in self.adaptive_operator.pos_rewards:
                    norm_g = gain / max(self.surrogate.score_std, 1e-4)
                    self.adaptive_operator.pos_rewards[pos].append(0.35 * norm_g)
                    self.adaptive_operator.sub_rewards.setdefault((pos, mut_aa), []).append(0.35 * norm_g)

        self.unique_evaluations: int = 0
        self.total_proposals: int = 0
        self.model_eval_time_sec: float = 0.0
        self._run_start_time: float = time.perf_counter()
        self.evaluated_cache: Dict[str, Dict[str, float]] = {}
        self.all_discovered_individuals: Dict[str, Individual] = {}
        self.by_id_individuals: Dict[str, Individual] = {}
        self.telemetry: List[GenerationTelemetry] = []
        self.current_population: Optional[Population] = None
        self.current_generation: int = -1
        self.best_hv: float = 0.0
        self.stagnant_gens: int = 0
        self.converged_early: bool = False
        self.stopping_reason: str = "max_generations_reached"

    def _use_exact_cache(self) -> bool:
        if self.semantic_memory is not None:
            return bool(self.config.enable_memory and self.semantic_memory.config.enable_exact_cache)
        return bool(self.config.enable_memory)

    def _use_semantic_guidance(self) -> bool:
        if self.semantic_memory is None:
            return True
        return self.semantic_memory.config.mode_label not in {"M0_no_memory", "M1_exact_cache_only"}

    def _use_online_ucb_updates(self) -> bool:
        if self.semantic_memory is None:
            return bool(self.config.enable_memory)
        return bool(
            self.config.enable_memory
            and self.semantic_memory.config.enable_mutation_memory
            and self.semantic_memory.config.online_updates
            and self.semantic_memory.config.control_mode == "none"
        )

    def _evaluate_individuals_batch(
        self,
        individuals: Sequence[Individual],
        penalize_uncertainty: bool = True,
    ) -> None:
        """Evaluates individuals through memory deduplication + batched surrogate/PLM inference."""
        to_eval: List[Individual] = []
        seen_in_batch: Dict[str, Individual] = {}
        use_cache = self._use_exact_cache()

        for ind in individuals:
            self.by_id_individuals[ind.id] = ind
            if ind.is_evaluated:
                continue
            self.total_proposals += 1
            seq_hash = ind.sequence_hash
            if use_cache and seq_hash in self.evaluated_cache:
                ind.objectives = dict(self.evaluated_cache[seq_hash])
                self.memory.stats.total_proposals += 1
                self.memory.stats.cache_hits += 1
                self.memory.stats.evaluations_saved += 1
                continue
            if use_cache and seq_hash in seen_in_batch:
                to_eval.append(ind)  # resolved in second pass after first unique eval
                continue
            seen_in_batch[seq_hash] = ind
            to_eval.append(ind)

        # Assign fallback cleanly if budget already exhausted
        unique_to_run: List[Individual] = []
        unique_hashes: set[str] = set()
        for ind in to_eval:
            sh = ind.sequence_hash
            if use_cache and sh in unique_hashes:
                continue
            if self.unique_evaluations + len(unique_to_run) < self.config.max_evaluations:
                unique_to_run.append(ind)
                unique_hashes.add(sh)

        if unique_to_run:
            items = [(ind.sequence, ind.mutations) for ind in unique_to_run]
            t_eval0 = time.perf_counter()
            pred_means, pred_stds = self.surrogate.predict_batch_with_uncertainty(items)
            plm_nats = self.surrogate.compute_plm_naturalness_batch(items)
            self.model_eval_time_sec += time.perf_counter() - t_eval0

            for idx, ind in enumerate(unique_to_run):
                pred_fit = float(pred_means[idx])
                unc = float(pred_stds[idx])
                plm_nat = float(plm_nats[idx])
                adj_fit = (
                    pred_fit
                    - self.config.uncertainty_penalty_weight * unc
                    + self.config.plm_naturalness_weight * plm_nat * self.surrogate.score_std
                    if penalize_uncertainty
                    else pred_fit
                )
                obj_dict = {
                    "predicted_fitness": pred_fit,
                    "epistemic_uncertainty": unc,
                    "uncertainty_adjusted_fitness": float(adj_fit),
                    "plm_naturalness": plm_nat,
                    "parsimony": -float(len(ind.mutations)),
                }
                sh = ind.sequence_hash
                ind.objectives = obj_dict
                self.all_discovered_individuals[sh] = ind
                self.unique_evaluations += 1
                if use_cache:
                    self.evaluated_cache[sh] = dict(obj_dict)
                    self.memory.register_candidate(ind)
                    self.lineage_tracker.record_individual(ind)

            if self.semantic_memory is not None:
                self.semantic_memory.observe_evaluated_batch(
                    individuals=unique_to_run,
                    parent_lookup=self.by_id_individuals,
                    baseline_fitness=self.surrogate.wt_baseline,
                    scale_std=self.surrogate.score_std,
                    generation=max(self.current_generation + 1, 0),
                    budget_used=self.unique_evaluations,
                )

        # Hydrate duplicates within the same batch or overflow budget gracefully
        for ind in to_eval:
            if ind.is_evaluated:
                continue
            sh = ind.sequence_hash
            if use_cache and sh in self.evaluated_cache:
                ind.objectives = dict(self.evaluated_cache[sh])
                self.memory.stats.total_proposals += 1
                self.memory.stats.cache_hits += 1
                self.memory.stats.evaluations_saved += 1
            else:
                ind.objectives = {
                    "predicted_fitness": self.surrogate.wt_baseline,
                    "epistemic_uncertainty": self.surrogate.score_std,
                    "uncertainty_adjusted_fitness": self.surrogate.wt_baseline - self.surrogate.score_std,
                    "plm_naturalness": -5.0,
                    "parsimony": -float(len(ind.mutations)),
                }

    def _evaluate_individual(
        self,
        ind: Individual,
        penalize_uncertainty: bool = True,
    ) -> None:
        self._evaluate_individuals_batch([ind], penalize_uncertainty=penalize_uncertainty)

    def _make_individual(
        self,
        sequence: str,
        mutations: List[Mutation],
        generation: int,
        parent_ids: List[str],
        origin: str,
    ) -> Individual:
        mut_str = ":".join(str(m) for m in mutations) if mutations else "WT"
        var = VariantRecord(
            variant_id=f"{self.protein.id}_{mut_str}",
            protein_id=self.protein.id,
            mutations=mutations,
            mutated_sequence=sequence,
            metadata={"origin": origin},
        )
        return Individual(variant=var, generation=generation, parent_ids=parent_ids)

    def _individual_from_seq(
        self,
        sequence: str,
        generation: int,
        parent_ids: List[str],
        origin: str,
    ) -> Individual:
        wt_seq = self.protein.wildtype_sequence
        muts = [
            Mutation(position_1based=i + 1, ref_residue=wt_seq[i], mut_residue=sequence[i])
            for i in range(min(len(wt_seq), len(sequence)))
            if sequence[i] != wt_seq[i]
        ]
        return self._make_individual(sequence, muts, generation=generation, parent_ids=parent_ids, origin=origin)

    def _propose_from_library(
        self,
        parent: Optional[Individual],
        strategy: str,
        generation: int,
        origin: str,
    ) -> Optional[Individual]:
        """Selects an unvisited unlabeled candidate from `self.candidate_library` for Experiment 9.1B."""
        assert self.candidate_library is not None and len(self.candidate_library) > 0
        n_lib = len(self.candidate_library)
        unvisited_fn = lambda idx: compute_sequence_hash(self.candidate_library[idx][0]) not in self.evaluated_cache

        chosen_idx: Optional[int] = None

        if strategy == "random" or parent is None or not parent.mutations:
            for _ in range(40):
                cand_i = int(self.rng.integers(0, n_lib))
                if unvisited_fn(cand_i):
                    chosen_idx = cand_i
                    break
        else:
            # Find candidate library members sharing at least one mutation / position with parent
            neighbor_pool: List[int] = []
            for m in parent.mutations:
                neighbor_pool.extend(self._library_by_pos_aa.get((m.position_1based, m.mut_residue), []))
            if not neighbor_pool:
                for m in parent.mutations:
                    neighbor_pool.extend(self._library_by_pos.get(m.position_1based, []))

            # In adaptive mode, also pull candidates from learned top hotspots/substitutions
            if strategy == "adaptive":
                if self.semantic_memory is not None:
                    hotspot_positions = self.semantic_memory.get_top_hotspot_positions(10)
                    for pos in hotspot_positions:
                        neighbor_pool.extend(self._library_by_pos.get(pos, []))
                else:
                    for pos in self.adaptive_operator.get_top_hotspot_positions(10):
                        # Pick best substitution at hotspot
                        sub_cands = [
                            (pos, aa, float(np.max(vals)))
                            for (p, aa), vals in self.adaptive_operator.sub_rewards.items()
                            if p == pos and vals
                        ]
                        if sub_cands:
                            sub_cands.sort(key=lambda x: x[2], reverse=True)
                            for p, aa, _ in sub_cands[:2]:
                                neighbor_pool.extend(self._library_by_pos_aa.get((p, aa), []))
                        else:
                            neighbor_pool.extend(self._library_by_pos.get(pos, []))

            # Deduplicate and filter to unvisited
            if neighbor_pool:
                sample_size = min(96, len(neighbor_pool))
                sampled_indices = self.rng.choice(neighbor_pool, size=sample_size, replace=False)
                unvis = [int(i) for i in sampled_indices if unvisited_fn(int(i))]
                if unvis:
                    if strategy == "adaptive":
                        if self.semantic_memory is not None:
                            parent_bg = parent.mutations if parent is not None else ()
                            scored_unvis = sorted(
                                unvis,
                                key=lambda idx: self.semantic_memory.score_candidate_proposal(
                                    self.candidate_library[idx][1],
                                    parent_background=parent_bg,
                                    candidate_sequence=self.candidate_library[idx][0],
                                ),
                                reverse=True,
                            )
                        else:
                            # Rank sampled library neighbors using learned UCB posterior scores
                            scored_unvis = sorted(
                                unvis,
                                key=lambda idx: self.adaptive_operator.score_mutations_ucb(self.candidate_library[idx][1]),
                                reverse=True,
                            )
                        top_m = min(6, len(scored_unvis))
                        chosen_idx = int(scored_unvis[int(self.rng.integers(0, top_m))])
                    else:
                        chosen_idx = int(self.rng.choice(unvis))

            if chosen_idx is None:
                for _ in range(40):
                    cand_i = int(self.rng.integers(0, n_lib))
                    if unvisited_fn(cand_i):
                        chosen_idx = cand_i
                        break

        if chosen_idx is None:
            chosen_idx = int(self.rng.integers(0, n_lib))

        lseq, lmuts = self.candidate_library[chosen_idx]
        pids = [parent.id] if parent is not None else []
        return self._make_individual(lseq, lmuts, generation=generation, parent_ids=pids, origin=origin)

    @staticmethod
    def _serialize_individual(ind: Individual) -> Dict[str, Any]:
        return {
            "variant_id": ind.variant.variant_id,
            "mutations": [m.model_dump() for m in ind.mutations],
            "sequence": ind.sequence,
            "generation": ind.generation,
            "parent_ids": list(ind.parent_ids),
            "origin": ind.variant.metadata.get("origin", "unknown"),
            "objectives": dict(ind.objectives),
            "rank": ind.rank,
        }

    def _deserialize_individual(self, data: Dict[str, Any]) -> Individual:
        muts = [Mutation(**m) for m in data["mutations"]]
        var = VariantRecord(
            variant_id=data["variant_id"],
            protein_id=self.protein.id,
            mutations=muts,
            mutated_sequence=data["sequence"],
            metadata={"origin": data.get("origin", "restored")},
        )
        ind = Individual(variant=var, generation=int(data["generation"]), parent_ids=list(data["parent_ids"]))
        ind.objectives = {k: float(v) for k, v in data["objectives"].items()}
        ind.rank = int(data["rank"]) if data.get("rank") is not None else None
        return ind

    def save_checkpoint(self, generation: int, population: Population, path: Union[Path, str]) -> Path:
        """Serializes complete Markov state (RNGs, memory, operator posteriors, population) for exact resume."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": asdict(self.config),
            "allowed_positions": list(self.allowed_positions),
            "generation": generation,
            "unique_evaluations": self.unique_evaluations,
            "best_hv": self.best_hv,
            "stagnant_gens": self.stagnant_gens,
            "converged_early": self.converged_early,
            "stopping_reason": self.stopping_reason,
            "rng_state": self.rng.bit_generator.state,
            "uniform_gen_rng_state": self.uniform_gen.rng.bit_generator.state,
            "adaptive_operator_state": self.adaptive_operator.get_state_dict(),
            "evaluated_cache": self.evaluated_cache,
            "memory_stats": self.memory.stats.model_dump(),
            "population_individuals": [self._serialize_individual(ind) for ind in population.individuals],
            "all_discovered_individuals": {
                sh: self._serialize_individual(ind) for sh, ind in self.all_discovered_individuals.items()
            },
            "telemetry": [asdict(t) for t in self.telemetry],
        }
        with open(p, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return p

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Union[Path, str],
        protein: ProteinRecord,
        surrogate: LandscapeSurrogate,
        constraint_pipeline: Optional[ConstraintPipeline] = None,
        structural_validator: Optional[StructuralValidator] = None,
        allowed_positions_1based: Optional[Sequence[int]] = None,
        checkpoint_dir: Optional[Union[Path, str]] = None,
        candidate_library: Optional[Sequence[Tuple[str, List[Mutation]]]] = None,
    ) -> "EvolutionOrchestrator":
        """Reconstructs exact orchestrator Markov state from a saved JSON checkpoint for interrupted resume."""
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        cfg = OrchestratorConfig(**payload["config"])
        orch = cls(
            protein=protein,
            surrogate=surrogate,
            config=cfg,
            constraint_pipeline=constraint_pipeline,
            structural_validator=structural_validator,
            allowed_positions_1based=allowed_positions_1based or payload.get("allowed_positions"),
            checkpoint_dir=checkpoint_dir,
            candidate_library=candidate_library,
        )
        orch.current_generation = int(payload["generation"])
        orch.unique_evaluations = int(payload["unique_evaluations"])
        orch.best_hv = float(payload["best_hv"])
        orch.stagnant_gens = int(payload["stagnant_gens"])
        orch.converged_early = bool(payload["converged_early"])
        orch.stopping_reason = str(payload["stopping_reason"])

        orch.rng.bit_generator.state = payload["rng_state"]
        orch.uniform_gen.rng.bit_generator.state = payload["uniform_gen_rng_state"]
        orch.adaptive_operator.load_state_dict(payload["adaptive_operator_state"])
        orch.evaluated_cache = {k: dict(v) for k, v in payload["evaluated_cache"].items()}

        m_stats = payload.get("memory_stats", {})
        orch.memory.stats.cache_hits = int(m_stats.get("cache_hits", 0))
        orch.memory.stats.evaluations_saved = int(m_stats.get("evaluations_saved", 0))

        orch.all_discovered_individuals = {}
        for sh, idata in payload["all_discovered_individuals"].items():
            ind = orch._deserialize_individual(idata)
            orch.all_discovered_individuals[sh] = ind
            orch.memory.register_candidate(ind)
            orch.lineage_tracker.record_individual(ind)

        pop_inds = [
            orch.all_discovered_individuals.get(
                compute_sequence_hash(d["sequence"]),
                orch._deserialize_individual(d),
            )
            for d in payload["population_individuals"]
        ]
        orch.current_population = Population(individuals=pop_inds, generation=orch.current_generation)
        orch.telemetry = [GenerationTelemetry(**t) for t in payload["telemetry"]]
        return orch

    def run(self, stop_after_generation: Optional[int] = None) -> EvolutionExperimentReport:
        """Executes (or resumes) the closed-loop evolution workflow and returns a frozen archive report."""
        algo = self.config.algorithm
        penalize_unc = algo in {"adaptive_closed_loop", "memory_nsga2"}
        pop_size = self.config.population_size
        wt_seq = self.protein.wildtype_sequence
        allowed_set = set(self.allowed_positions)
        lib_mode = self.candidate_library is not None and len(self.candidate_library) > 0

        # 1. Initialize Gen 0 only if not resuming from a checkpoint
        if self.current_population is None:
            gen0_individuals: List[Individual] = []
            wt_ind = self._make_individual(wt_seq, [], generation=0, parent_ids=[], origin="wildtype")
            gen0_individuals.append(wt_ind)

            while len(gen0_individuals) < pop_size:
                if lib_mode:
                    strat = "adaptive" if (algo == "adaptive_closed_loop" and self._use_semantic_guidance()) else "random"
                    ind = self._propose_from_library(None, strat, generation=0, origin=f"{algo}_init")
                    assert ind is not None
                    # Avoid duplicate proposals in initial batch before evaluation
                    if any(x.sequence_hash == ind.sequence_hash for x in gen0_individuals):
                        strat = "random"
                        ind = self._propose_from_library(None, strat, generation=0, origin=f"{algo}_init")
                        assert ind is not None
                elif algo == "adaptive_closed_loop" and self._use_semantic_guidance():
                    props = self.adaptive_operator.propose(
                        wt_seq, n_candidates=1, max_mutations=self.config.max_mutations_per_variant
                    )
                    if not props:
                        break
                    seq, muts = props[0]
                    ind = self._make_individual(seq, muts, generation=0, parent_ids=[wt_ind.id], origin="adaptive_init")
                else:
                    cand_vars = self.proposal_api.propose_candidates(
                        parent=wt_seq, n_candidates=1, allowed_positions=allowed_set
                    )
                    ind = self._individual_from_seq(
                        cand_vars[0].mutated_sequence, generation=0, parent_ids=[wt_ind.id], origin=algo
                    )
                gen0_individuals.append(ind)
                if len(self.all_discovered_individuals) + len(gen0_individuals) >= self.config.max_evaluations:
                    break

            self._evaluate_individuals_batch(gen0_individuals, penalize_uncertainty=penalize_unc)

            if algo == "adaptive_closed_loop" and self._use_online_ucb_updates():
                self.adaptive_operator.update_from_evaluated_individuals(
                    gen0_individuals,
                    baseline_fitness=self.surrogate.wt_baseline,
                    scale_std=self.surrogate.score_std,
                )

            self.current_population = Population(individuals=gen0_individuals, generation=0)
            self.current_generation = 0
            self._record_telemetry(self.current_population)
            self.best_hv = self.telemetry[-1].hypervolume

            if self.checkpoint_dir:
                self.save_checkpoint(0, self.current_population, self.checkpoint_dir / "checkpoint_gen_0.json")

            if stop_after_generation is not None and stop_after_generation <= 0:
                return self._finalize_report("stopped_at_requested_generation")

        # 2. Optional PPO setup if running RL mode
        ppo_agent: Optional[RLAgent] = None
        ppo_env: Optional[ProteinDesignEnv] = None
        ppo_opt: Optional[PPOOptimizer] = None
        if algo == "ppo":
            rl_eval = MultiObjectiveEvaluator(
                objectives=[Objective(name="predicted_fitness", direction=ObjectiveDirection.MAXIMIZE)],
                evaluators={
                    "predicted_fitness": lambda ind: self.surrogate.predict_with_uncertainty(
                        ind.mutations, sequence=ind.sequence
                    )[0]
                },
            )
            ppo_env = ProteinDesignEnv(
                wildtype_sequence=wt_seq,
                evaluator=rl_eval,
                memory=self.memory,
                allowed_positions=[p - 1 for p in self.allowed_positions[: min(30, len(self.allowed_positions))]],
                max_mutations=self.config.max_mutations_per_variant,
                seed=self.config.seed,
            )
            net = ActorCriticNetwork(obs_dim=ppo_env.obs_dim, action_dim=ppo_env.num_actions, hidden_dim=48)
            ppo_opt = PPOOptimizer(network=net, lr=2e-3, n_epochs=3, batch_size=16)
            ppo_agent = RLAgent(network=net, protein_id=self.protein.id, deterministic=False)

        # 3. Generational Closed-Loop Evolution
        start_gen = self.current_generation + 1
        for gen in range(start_gen, self.config.max_generations + 1):
            if self.unique_evaluations >= self.config.max_evaluations:
                self.stopping_reason = "evaluation_budget_exhausted"
                break

            offspring: List[Individual] = []
            target_batch = min(pop_size, max(1, self.config.max_evaluations - self.unique_evaluations))
            cur_inds = self.current_population.individuals

            if algo == "random":
                for _ in range(target_batch):
                    if lib_mode:
                        ind = self._propose_from_library(None, "random", generation=gen, origin="random")
                        assert ind is not None
                    else:
                        base_parent = wt_seq if self.rng.random() < 0.5 else self.rng.choice(cur_inds).sequence
                        if len([i for i in range(len(wt_seq)) if base_parent[i] != wt_seq[i]]) >= self.config.max_mutations_per_variant:
                            base_parent = wt_seq
                        c_vars = self.proposal_api.propose_candidates(
                            parent=base_parent, n_candidates=1, allowed_positions=allowed_set
                        )
                        ind = self._individual_from_seq(
                            c_vars[0].mutated_sequence, generation=gen, parent_ids=[], origin="random"
                        )
                    offspring.append(ind)
                self._evaluate_individuals_batch(offspring, penalize_uncertainty=False)
                self.current_population = Population(
                    individuals=sorted(
                        cur_inds + offspring,
                        key=lambda x: x.objectives.get("predicted_fitness", -1e9),
                        reverse=True,
                    )[:pop_size],
                    generation=gen,
                )

            elif algo == "greedy":
                best_parent = max(cur_inds, key=lambda x: x.objectives.get("predicted_fitness", -1e9))
                for _ in range(target_batch):
                    if lib_mode:
                        ind = self._propose_from_library(best_parent, "greedy", generation=gen, origin="greedy")
                        assert ind is not None
                    else:
                        p_seq = best_parent.sequence
                        if len(best_parent.mutations) >= self.config.max_mutations_per_variant:
                            p_seq = wt_seq
                        c_vars = self.proposal_api.propose_candidates(
                            parent=p_seq, n_candidates=1, allowed_positions=allowed_set
                        )
                        ind = self._individual_from_seq(
                            c_vars[0].mutated_sequence, generation=gen, parent_ids=[best_parent.id], origin="greedy"
                        )
                    offspring.append(ind)
                self._evaluate_individuals_batch(offspring, penalize_uncertainty=False)
                self.current_population = Population(
                    individuals=sorted(
                        [best_parent] + offspring,
                        key=lambda x: x.objectives.get("predicted_fitness", -1e9),
                        reverse=True,
                    )[:pop_size],
                    generation=gen,
                )

            elif algo == "ga":
                ranked_parents = sorted(cur_inds, key=lambda x: x.objectives.get("predicted_fitness", -1e9), reverse=True)
                elites = ranked_parents[: max(2, pop_size // 5)]
                for _ in range(target_batch):
                    p1 = elites[int(self.rng.integers(0, len(elites)))]
                    if lib_mode:
                        ind = self._propose_from_library(p1, "ga", generation=gen, origin="ga")
                        assert ind is not None
                    else:
                        p_seq = wt_seq if len(p1.mutations) >= self.config.max_mutations_per_variant else p1.sequence
                        c_vars = self.proposal_api.propose_candidates(
                            parent=p_seq, n_candidates=1, allowed_positions=allowed_set
                        )
                        ind = self._individual_from_seq(
                            c_vars[0].mutated_sequence, generation=gen, parent_ids=[p1.id], origin="ga"
                        )
                    offspring.append(ind)
                self._evaluate_individuals_batch(offspring, penalize_uncertainty=False)
                self.current_population = Population(
                    individuals=sorted(
                        elites + offspring,
                        key=lambda x: x.objectives.get("predicted_fitness", -1e9),
                        reverse=True,
                    )[:pop_size],
                    generation=gen,
                )

            elif algo == "ppo":
                assert ppo_opt is not None and ppo_env is not None and ppo_agent is not None
                buf = ppo_opt.collect_rollouts(ppo_env, target_steps=max(8, pop_size // 2))
                ppo_opt.train_step(buf)
                rl_cands = ppo_agent.propose_candidates(ppo_env, n_candidates=target_batch)
                for cv in rl_cands:
                    if lib_mode:
                        # Map RL candidate mutations to matching/nearest unlabeled library variant
                        rl_ind = self._individual_from_seq(cv.mutated_sequence, generation=gen, parent_ids=[], origin="ppo")
                        ind = self._propose_from_library(rl_ind, "ppo", generation=gen, origin="ppo")
                        assert ind is not None
                    else:
                        ind = self._individual_from_seq(
                            cv.mutated_sequence, generation=gen, parent_ids=[], origin="ppo"
                        )
                    offspring.append(ind)
                self._evaluate_individuals_batch(offspring, penalize_uncertainty=False)
                self.current_population = Population(
                    individuals=sorted(
                        cur_inds + offspring,
                        key=lambda x: x.objectives.get("predicted_fitness", -1e9),
                        reverse=True,
                    )[:pop_size],
                    generation=gen,
                )

            elif algo in {"nsga2", "memory_nsga2", "adaptive_closed_loop"}:
                primary_key = (
                    "uncertainty_adjusted_fitness" if algo == "adaptive_closed_loop" else "predicted_fitness"
                )
                sorted_parents = sorted(
                    cur_inds,
                    key=lambda x: (
                        x.objectives.get(primary_key, -1e9),
                        x.objectives.get("plm_naturalness", -1e9),
                    ),
                    reverse=True,
                )
                top_parents = sorted_parents[: max(3, pop_size // 2)]

                for _ in range(target_batch):
                    parent = top_parents[int(self.rng.integers(0, len(top_parents)))]
                    if lib_mode:
                        strat = "adaptive" if (algo == "adaptive_closed_loop" and self._use_semantic_guidance()) else "nsga2"
                        ind = self._propose_from_library(parent, strat, generation=gen, origin=algo)
                        assert ind is not None
                        offspring.append(ind)
                    elif algo == "adaptive_closed_loop" and self._use_semantic_guidance():
                        if len(top_parents) >= 2 and self.rng.random() < self.config.crossover_rate:
                            p2 = top_parents[int(self.rng.integers(0, len(top_parents)))]
                            combined_pos: Dict[int, Mutation] = {m.position_1based: m for m in parent.mutations}
                            for m in p2.mutations:
                                if (
                                    m.position_1based not in combined_pos
                                    and len(combined_pos) < self.config.max_mutations_per_variant
                                ):
                                    combined_pos[m.position_1based] = m
                            rec_muts = sorted(combined_pos.values(), key=lambda m: m.position_1based)
                            rec_seq = apply_mutations(wt_seq, rec_muts)
                            n_prop = 6 if self.semantic_memory is not None else 1
                            props = self.adaptive_operator.propose(
                                rec_seq, n_candidates=n_prop, max_mutations=self.config.max_mutations_per_variant
                            )
                            parent_ids = [parent.id, p2.id]
                        else:
                            n_prop = 6 if self.semantic_memory is not None else 1
                            props = self.adaptive_operator.propose(
                                parent.sequence, n_candidates=n_prop, max_mutations=self.config.max_mutations_per_variant
                            )
                            parent_ids = [parent.id]

                        if not props:
                            continue
                        if self.semantic_memory is not None and len(props) > 1:
                            seq, muts = max(
                                props,
                                key=lambda sm: self.semantic_memory.score_candidate_proposal(
                                    sm[1], parent_background=parent.mutations, candidate_sequence=sm[0]
                                ),
                            )
                        else:
                            seq, muts = props[0]
                        if self.constraint_pipeline is not None:
                            valid_c, _ = self.constraint_pipeline.validate_all(wt_seq, seq, muts)
                            if not valid_c:
                                continue
                        ind = self._make_individual(
                            seq, muts, generation=gen, parent_ids=parent_ids, origin="adaptive_closed_loop"
                        )
                        offspring.append(ind)
                    else:
                        p_seq = wt_seq if len(parent.mutations) >= self.config.max_mutations_per_variant else parent.sequence
                        c_vars = self.proposal_api.propose_candidates(
                            parent=p_seq, n_candidates=1, allowed_positions=allowed_set
                        )
                        ind = self._individual_from_seq(
                            c_vars[0].mutated_sequence, generation=gen, parent_ids=[parent.id], origin=algo
                        )
                        offspring.append(ind)

                self._evaluate_individuals_batch(offspring, penalize_uncertainty=penalize_unc)

                if self._use_online_ucb_updates() and algo == "adaptive_closed_loop" and offspring:
                    self.adaptive_operator.update_from_evaluated_individuals(
                        offspring,
                        baseline_fitness=self.surrogate.wt_baseline,
                        scale_std=self.surrogate.score_std,
                    )

                combined = list({ind.sequence_hash: ind for ind in (cur_inds + offspring)}.values())
                self.current_population = self._select_multi_objective_survivors(combined, pop_size, gen, primary_key)

            self.current_generation = gen
            self._record_telemetry(self.current_population)
            if self.checkpoint_dir:
                self.save_checkpoint(gen, self.current_population, self.checkpoint_dir / f"checkpoint_gen_{gen}.json")

            cur_hv = self.telemetry[-1].hypervolume
            if cur_hv > self.best_hv + self.config.convergence_min_delta:
                self.best_hv = cur_hv
                self.stagnant_gens = 0
            else:
                self.stagnant_gens += 1
                if self.stagnant_gens >= self.config.convergence_patience and gen >= 4:
                    self.converged_early = True
                    self.stopping_reason = f"pareto_hypervolume_converged (patience={self.config.convergence_patience})"
                    break

            if stop_after_generation is not None and gen >= stop_after_generation:
                return self._finalize_report("stopped_at_requested_generation")

        return self._finalize_report(self.stopping_reason)

    def _finalize_report(self, stopping_reason: str) -> EvolutionExperimentReport:
        archive_cards, struct_pass_rate = self._build_validated_candidate_archive()
        wt_seq = self.protein.wildtype_sequence

        best_pred = max(
            (ind.objectives.get("predicted_fitness", -1e9) for ind in self.all_discovered_individuals.values()),
            default=self.surrogate.wt_baseline,
        )
        best_adj = max(
            (
                ind.objectives.get("uncertainty_adjusted_fitness", -1e9)
                for ind in self.all_discovered_individuals.values()
            ),
            default=self.surrogate.wt_baseline,
        )
        search_mode = "blind_library_screening" if self.candidate_library is not None else "unconstrained_de_novo"

        return EvolutionExperimentReport(
            config=asdict(self.config),
            protein_id=self.protein.id,
            wildtype_length=len(wt_seq),
            algorithm=self.config.algorithm,
            seed=self.config.seed,
            surrogate_model_description=getattr(self.surrogate, "model_description", type(self.surrogate).__name__),
            search_mode=search_mode,
            total_generations_executed=max(0, len(self.telemetry) - 1),
            total_unique_evaluations=self.unique_evaluations,
            memory_evaluations_saved=self.memory.stats.evaluations_saved,
            converged_early=self.converged_early,
            stopping_reason=stopping_reason,
            final_hypervolume=self.telemetry[-1].hypervolume if self.telemetry else 0.0,
            best_predicted_fitness=float(best_pred),
            best_uncertainty_adjusted_fitness=float(best_adj),
            structural_pass_rate=struct_pass_rate,
            learned_hotspot_positions=self.adaptive_operator.get_top_hotspot_positions(12),
            generation_telemetry=list(self.telemetry),
            validated_candidate_archive=archive_cards,
            archive_frozen=True,
            measured_candidates_count=0,
            unmeasured_candidates_count=len(archive_cards),
            best_measured_experimental_fitness=None,
            mean_measured_archive_experimental_fitness=None,
            total_proposals=self.total_proposals,
            model_eval_time_sec=float(self.model_eval_time_sec),
            retrieval_time_sec=float(self.semantic_memory.retrieval_time_sec if self.semantic_memory is not None else 0.0),
            total_runtime_sec=float(time.perf_counter() - self._run_start_time),
            semantic_telemetry=self.semantic_memory.telemetry_summary() if self.semantic_memory is not None else None,
        )

    def _select_multi_objective_survivors(
        self,
        candidates: List[Individual],
        target_size: int,
        generation: int,
        primary_key: str,
    ) -> Population:
        """Selects Pareto-optimal and high-fitness survivors preserving naturalness trade-offs."""
        points = np.array(
            [
                [
                    ind.objectives.get(primary_key, -1e9),
                    ind.objectives.get("plm_naturalness", -1e9),
                ]
                for ind in candidates
            ],
            dtype=np.float64,
        )
        n_cands = len(candidates)
        ranks = np.zeros(n_cands, dtype=int)
        for i in range(n_cands):
            dom_count = 0
            for j in range(n_cands):
                if i != j and np.all(points[j] >= points[i]) and np.any(points[j] > points[i]):
                    dom_count += 1
            ranks[i] = dom_count
            candidates[i].rank = dom_count

        ordered = sorted(
            range(n_cands),
            key=lambda i: (
                ranks[i],
                -candidates[i].objectives.get(primary_key, -1e9),
                -candidates[i].objectives.get("plm_naturalness", -1e9),
            ),
        )
        return Population(individuals=[candidates[i] for i in ordered[:target_size]], generation=generation)

    def _record_telemetry(self, population: Population) -> None:
        inds = population.individuals
        preds = [ind.objectives.get("predicted_fitness", self.surrogate.wt_baseline) for ind in inds]
        adjs = [ind.objectives.get("uncertainty_adjusted_fitness", self.surrogate.wt_baseline) for ind in inds]
        uncs = [ind.objectives.get("epistemic_uncertainty", 0.0) for ind in inds]
        nats = [ind.objectives.get("plm_naturalness", 0.0) for ind in inds]

        ref_fit = self.surrogate.wt_baseline - 2.0 * self.surrogate.score_std
        ref_nat = -5.0
        hv_pts = []
        for ind in self.all_discovered_individuals.values():
            f_val = max(
                0.0,
                (ind.objectives.get("uncertainty_adjusted_fitness", ref_fit) - ref_fit) / self.surrogate.score_std,
            )
            n_val = max(0.0, ind.objectives.get("plm_naturalness", ref_nat) - ref_nat)
            hv_pts.append((f_val, n_val))

        hv_pts.sort(key=lambda x: x[0])
        hv = 0.0
        prev_x = 0.0
        pareto_2d = []
        max_y = -1.0
        for x, y in reversed(hv_pts):
            if y > max_y:
                pareto_2d.append((x, y))
                max_y = y
        for x, y in reversed(pareto_2d):
            hv += (x - prev_x) * y
            prev_x = x

        pareto_size = max(1, len(pareto_2d))
        unique_seqs = len({ind.sequence_hash for ind in inds})
        diversity = float(unique_seqs) / max(len(inds), 1)
        if self.semantic_memory is not None:
            self.semantic_memory.observe_population(
                generation=population.generation,
                individuals=inds,
                pareto_front_size=pareto_size,
                hypervolume=float(hv),
            )

        self.telemetry.append(
            GenerationTelemetry(
                generation=population.generation,
                cumulative_unique_evaluations=self.unique_evaluations,
                memory_cache_hits=self.memory.stats.cache_hits,
                best_predicted_fitness=float(max(preds)),
                mean_predicted_fitness=float(np.mean(preds)),
                best_uncertainty_adjusted_fitness=float(max(adjs)),
                mean_epistemic_uncertainty=float(np.mean(uncs)),
                best_plm_naturalness=float(max(nats)),
                pareto_front_size=pareto_size,
                hypervolume=float(hv),
                sequence_diversity=diversity,
                top_learned_hotspot_positions=self.adaptive_operator.get_top_hotspot_positions(8),
            )
        )

    def _build_validated_candidate_archive(self) -> Tuple[List[CandidateEvidenceCard], float]:
        """Ranks discovered candidates and routes top candidates through hardened template geometric screening."""
        all_non_wt = [ind for ind in self.all_discovered_individuals.values() if len(ind.mutations) > 0]
        if not all_non_wt:
            all_non_wt = list(self.all_discovered_individuals.values())

        sort_key = (
            "uncertainty_adjusted_fitness"
            if self.config.algorithm in {"adaptive_closed_loop", "memory_nsga2"}
            else "predicted_fitness"
        )
        ranked = sorted(
            all_non_wt,
            key=lambda ind: (
                ind.objectives.get(sort_key, -1e9),
                ind.objectives.get("plm_naturalness", -1e9),
            ),
            reverse=True,
        )

        top_candidates = ranked[: self.config.top_k_structural_validation]
        cards: List[CandidateEvidenceCard] = []
        passed_count = 0

        fit_ev = getattr(self.surrogate, "fitness_evidence_type", EvidenceType.PREDICTED).value
        nat_ev = getattr(self.surrogate, "naturalness_evidence_type", EvidenceType.PLM_DERIVED).value

        for idx, ind in enumerate(top_candidates):
            mut_str = ":".join(str(m) for m in ind.mutations) if ind.mutations else "WT"
            verdict_str = StructuralVerdict.UNKNOWN.value
            ev_type_str = EvidenceType.UNKNOWN.value
            mean_plddt: Optional[float] = None
            rmsd_val: Optional[float] = None
            clash_cnt: Optional[int] = None
            contact_pres: Optional[float] = None
            is_viable = False
            atom_scope = "unscreened"
            limitations: List[str] = []
            violations: List[str] = []

            if self.structural_validator is not None:
                assess, _ = self.structural_validator.validate_candidate(
                    ind.sequence, variant_id=ind.variant.variant_id
                )
                verdict_str = assess.verdict.value
                ev_type_str = assess.evidence_type.value
                mean_plddt = assess.mean_plddt
                rmsd_val = assess.rmsd_to_reference
                clash_cnt = assess.clash_count
                contact_pres = assess.contact_preservation_ratio
                is_viable = assess.is_structurally_viable
                atom_scope = assess.coordinate_atom_scope
                limitations = list(assess.limitations)
                violations = list(assess.violations)
                if is_viable:
                    passed_count += 1
            else:
                violations = ["No StructuralValidator configured -> structural status UNKNOWN"]

            cards.append(
                CandidateEvidenceCard(
                    rank=idx + 1,
                    variant_id=ind.variant.variant_id,
                    mutation_string=mut_str,
                    num_mutations=len(ind.mutations),
                    sequence=ind.sequence,
                    sequence_hash=ind.sequence_hash,
                    generation_discovered=ind.generation,
                    parent_ids=list(ind.parent_ids),
                    predicted_fitness=float(ind.objectives.get("predicted_fitness", 0.0)),
                    epistemic_uncertainty=float(ind.objectives.get("epistemic_uncertainty", 0.0)),
                    uncertainty_adjusted_fitness=float(ind.objectives.get("uncertainty_adjusted_fitness", 0.0)),
                    plm_naturalness_score=float(ind.objectives.get("plm_naturalness", 0.0)),
                    structural_verdict=verdict_str,
                    structural_evidence_type=ev_type_str,
                    mean_plddt=mean_plddt,
                    rmsd_to_reference=rmsd_val,
                    clash_count=clash_cnt,
                    contact_preservation=contact_pres,
                    is_structurally_viable=is_viable,
                    evidence_tags={
                        "fitness_prediction": fit_ev,
                        "naturalness_score": nat_ev,
                        "structure_screen": ev_type_str,
                        "experimental_ground_truth": EvidenceType.UNKNOWN.value,
                    },
                    experimental_measurement_status="UNMEASURED",
                    experimental_measured_fitness=None,
                    coordinate_atom_scope=atom_scope,
                    structural_limitations=limitations,
                    structural_violations=violations,
                )
            )

        if self.config.algorithm == "adaptive_closed_loop" and self.structural_validator is not None:
            cards.sort(
                key=lambda c: (
                    1 if c.is_structurally_viable else 0,
                    c.uncertainty_adjusted_fitness,
                ),
                reverse=True,
            )
            for new_r, card in enumerate(cards, start=1):
                card.rank = new_r

        pass_rate = float(passed_count) / max(len(top_candidates), 1)
        return cards, pass_rate


def verify_deterministic_replay(
    protein: ProteinRecord,
    surrogate: LandscapeSurrogate,
    config: OrchestratorConfig,
    structural_validator: Optional[StructuralValidator] = None,
    candidate_library: Optional[Sequence[Tuple[str, List[Mutation]]]] = None,
) -> bool:
    """Proves that two independent fresh runs with identical seeds yield bit-identical archives."""
    orch1 = EvolutionOrchestrator(
        protein=protein,
        surrogate=surrogate,
        config=config,
        structural_validator=structural_validator,
        candidate_library=candidate_library,
    )
    rep1 = orch1.run()

    orch2 = EvolutionOrchestrator(
        protein=protein,
        surrogate=surrogate,
        config=config,
        structural_validator=structural_validator,
        candidate_library=candidate_library,
    )
    rep2 = orch2.run()

    hashes1 = [c.sequence_hash for c in rep1.validated_candidate_archive]
    hashes2 = [c.sequence_hash for c in rep2.validated_candidate_archive]
    return (
        hashes1 == hashes2
        and abs(rep1.final_hypervolume - rep2.final_hypervolume) < 1e-9
        and abs(rep1.best_uncertainty_adjusted_fitness - rep2.best_uncertainty_adjusted_fitness) < 1e-9
    )


def verify_checkpoint_recovery_equivalence(
    protein: ProteinRecord,
    surrogate: LandscapeSurrogate,
    config: OrchestratorConfig,
    interrupt_generation: int,
    checkpoint_dir: Union[Path, str],
    structural_validator: Optional[StructuralValidator] = None,
    candidate_library: Optional[Sequence[Tuple[str, List[Mutation]]]] = None,
) -> bool:
    """Proves that interrupting mid-run, saving state, and resuming yields identical final archives."""
    ckpt_path = Path(checkpoint_dir)
    orch_full = EvolutionOrchestrator(
        protein=protein,
        surrogate=surrogate,
        config=config,
        structural_validator=structural_validator,
        candidate_library=candidate_library,
    )
    rep_full = orch_full.run()

    orch_part = EvolutionOrchestrator(
        protein=protein,
        surrogate=surrogate,
        config=config,
        structural_validator=structural_validator,
        checkpoint_dir=ckpt_path,
        candidate_library=candidate_library,
    )
    orch_part.run(stop_after_generation=interrupt_generation)
    saved_ckpt = ckpt_path / f"checkpoint_gen_{orch_part.current_generation}.json"
    if not saved_ckpt.exists():
        return False

    orch_resumed = EvolutionOrchestrator.from_checkpoint(
        checkpoint_path=saved_ckpt,
        protein=protein,
        surrogate=surrogate,
        structural_validator=structural_validator,
        candidate_library=candidate_library,
    )
    rep_resumed = orch_resumed.run()

    hashes_full = [c.sequence_hash for c in rep_full.validated_candidate_archive]
    hashes_resumed = [c.sequence_hash for c in rep_resumed.validated_candidate_archive]
    return (
        hashes_full == hashes_resumed
        and rep_full.total_unique_evaluations == rep_resumed.total_unique_evaluations
        and abs(rep_full.final_hypervolume - rep_resumed.final_hypervolume) < 1e-9
        and abs(rep_full.best_uncertainty_adjusted_fitness - rep_resumed.best_uncertainty_adjusted_fitness) < 1e-9
    )
