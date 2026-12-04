"""Unit tests for Phase 13 algorithms (NSGA2, NSGA3, SPEA2, MOEA/D, WeightedSum, AdaptiveSelection)."""

from evanthea.data.schemas import Mutation, VariantRecord
from evanthea.evolution.individual import Individual
from evanthea.evolution.objectives import MultiObjectiveEvaluator, Objective, ObjectiveDirection
from evanthea.evolution.population import Population
from evanthea.memory.manager import EvolutionaryMemory
from evanthea.memory.policies import MultiObjectiveTradeoffPolicy
from evanthea.memory.semantic import SemanticMemoryConfig, SemanticMemoryOrchestrator
from evanthea.mutation.point_mutations import UniformRandomMutationGenerator
from evanthea.mutation.proposals import CandidateProposalAPI
from evanthea.optimization.algorithms import (
    FeasibilityNSGA2,
    MOEADOptimizer,
    NSGA3Optimizer,
    SPEA2Optimizer,
    WeightedSumBaseline,
)
from evanthea.optimization.selection import AdaptiveSelectionController


def _build_eval():
    objs = [
        Objective(name="o1", direction=ObjectiveDirection.MAXIMIZE, weight=0.5),
        Objective(name="o2", direction=ObjectiveDirection.MAXIMIZE, weight=0.3),
        Objective(name="o3", direction=ObjectiveDirection.MAXIMIZE, weight=0.2),
    ]
    return MultiObjectiveEvaluator(
        objectives=objs,
        evaluators={
            "o1": lambda ind: float(ind.sequence.count("A")),
            "o2": lambda ind: float(ind.sequence.count("V")),
            "o3": lambda ind: float(-len(ind.mutations)),
        },
    )


def test_nsga2_nsga3_spea2_moead_weighted_sum_and_adaptive_selection():
    wt = "ACDEFGHIKLMNPQRSTVWY"
    ev = _build_eval()
    prop = CandidateProposalAPI(operator=UniformRandomMutationGenerator(seed=42), protein_id="T")

    for cls in (FeasibilityNSGA2, NSGA3Optimizer, SPEA2Optimizer, MOEADOptimizer, WeightedSumBaseline):
        opt = cls(
            evaluator=ev,
            proposal_api=prop,
            wildtype_sequence=wt,
            population_size=6,
            max_generations=2,
            max_evaluations=18,
            reference_point=[-5.0, -5.0, -5.0],
            seed=42,
        )
        pop0 = opt.initialize_population()
        opt.evaluate_population(pop0)
        pop1 = opt.step(pop0)
        assert len(pop1.individuals) <= 6

    sel = AdaptiveSelectionController(adaptive=True, seed=42)
    assert sel.update_state(diversity_pressure=0.8, stagnation_generations=3) == "diversity_exploratory"
    assert sel.update_state(diversity_pressure=0.05, stagnation_generations=0) == "pareto_crowded"

    sem = SemanticMemoryOrchestrator(SemanticMemoryConfig.from_ablation_group("M2_full_semantic_memory"), EvolutionaryMemory())
    pol = MultiObjectiveTradeoffPolicy(sem, objective_names=["o1", "o2"])
    pol.observe_tradeoff(
        [Mutation(position_1based=2, ref_residue="C", mut_residue="A")],
        child_objectives={"o1": 2.0, "o2": 0.5},
        parent_objectives={"o1": 1.0, "o2": 1.0},
        is_pareto_member=True,
        evidence_status="PREDICTED",
    )
    assert len(pol.get_tradeoff_summary()) == 1
