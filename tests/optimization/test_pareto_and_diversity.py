"""Unit tests for Phase 13 Pareto dominance, Das-Dennis points, indicators, archive & diversity."""

from evanthea.data.schemas import Mutation, VariantRecord
from evanthea.evolution.individual import Individual
from evanthea.optimization.diversity import DiversityPreservationEngine, count_sequence_clusters
from evanthea.optimization.pareto import (
    ParetoArchiveManager,
    constraint_dominates,
    evaluate_pareto_indicators,
    generate_das_dennis_reference_points,
)


def _mk(vid: str, seq: str, vec, feasible: bool = True) -> Individual:
    v = VariantRecord(variant_id=vid, protein_id="T", mutations=[], mutated_sequence=seq)
    ind = Individual(variant=v, is_feasible=feasible)
    ind.objectives_vector = list(vec)
    ind.fitness_values = {f"o{i}": x for i, x in enumerate(vec)}
    return ind


def test_constrained_dominance_das_dennis_archive_and_indicators():
    feas_low = _mk("a", "AAAA", [0.1, 0.1], feasible=True)
    infeas_high = _mk("b", "AAAT", [10.0, 10.0], feasible=False)
    assert constraint_dominates(feas_low, infeas_high)
    assert not constraint_dominates(infeas_high, feas_low)

    pts = generate_das_dennis_reference_points(n_objectives=3, p_divisions=3)
    assert pts.shape == (10, 3)

    arch = ParetoArchiveManager(capacity=5, require_hard_feasible=True)
    front_a = _mk("f1", "AACA", [0.9, 0.2], feasible=True)
    front_b = _mk("f2", "AAGA", [0.2, 0.9], feasible=True)
    dom = _mk("dom", "AATA", [0.1, 0.1], feasible=True)
    archived = arch.update([front_a, front_b, dom, infeas_high])
    assert {x.id for x in archived} == {"f1", "f2"}

    inds = evaluate_pareto_indicators([front_a, front_b], reference_point=[0.0, 0.0], reference_front=[front_a, front_b])
    assert inds["hypervolume"] > 0.0
    assert inds["igd_plus"] == 0.0
    assert inds["epsilon_indicator"] <= 1e-9

    assert count_sequence_clusters(["AAAA", "AAAT", "CCCC"], radius=1) == 2
    div = DiversityPreservationEngine().measure([feas_low, front_a, front_b])
    assert div["cluster_count"] >= 1.0
