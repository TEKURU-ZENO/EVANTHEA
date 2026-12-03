"""Unit tests for Phase 12.4 Lineage & Evolutionary Trajectory Memory."""

from evanthea.data.schemas import Mutation
from evanthea.evolution.lineage import LineageTracker
from evanthea.memory.semantic import LineageTrajectoryMemory


def test_lineage_memory_records_transitions_and_operator_yield():
    tracker = LineageTracker()
    lin = LineageTrajectoryMemory(lineage_tracker=tracker)

    m1 = Mutation(position_1based=15, ref_residue="Y", mut_residue="F")
    m2 = Mutation(position_1based=30, ref_residue="L", mut_residue="V")

    ev1 = lin.record_transition(
        target_id="GFP",
        parent_hash="wt_h",
        child_hash="c1_h",
        parent_mutations=[],
        child_mutations=[m1],
        operator_applied="adaptive_closed_loop",
        parent_fitness=1.0,
        child_fitness=2.2,
        scale_std=0.5,
        is_feasible=True,
        generation=1,
        budget_used=12,
    )
    ev2 = lin.record_transition(
        target_id="GFP",
        parent_hash="wt_h",
        child_hash="c2_h",
        parent_mutations=[],
        child_mutations=[m2],
        operator_applied="random",
        parent_fitness=1.0,
        child_fitness=0.4,
        scale_std=0.5,
        is_feasible=True,
        generation=1,
        budget_used=15,
    )

    assert ev1.outcome_label == "improving"
    assert ev2.outcome_label == "deleterious"
    summary = lin.operator_success_summary("GFP")
    assert summary["adaptive_closed_loop"]["improving_rate"] == 1.0
    assert summary["random"]["improving_rate"] == 0.0

    sig, conf, recs = lin.query_similar_trajectories("GFP", [m1])
    assert sig > 0.0 and conf > 0.0 and len(recs) == 1
