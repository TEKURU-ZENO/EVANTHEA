"""Unit tests for Phase 12.5A Population Memory diversity & stagnation detection."""

from evanthea.data.schemas import Mutation, VariantRecord
from evanthea.evolution.individual import Individual
from evanthea.memory.semantic import PopulationMemory


def _make_ind(vid: str, seq: str, muts, fit: float, gen: int) -> Individual:
    var = VariantRecord(variant_id=vid, protein_id="P", mutations=muts, mutated_sequence=seq)
    ind = Individual(variant=var, generation=gen)
    ind.objectives = {"predicted_fitness": fit}
    return ind


def test_population_memory_detects_diversity_collapse_and_stagnation():
    pm = PopulationMemory(diversity_collapse_threshold=0.05, entropy_collapse_threshold=0.4, stagnation_trigger=2)
    m1 = [Mutation(position_1based=2, ref_residue="C", mut_residue="A")]

    # Diverse gen 0
    pop0 = [
        _make_ind("v0", "ACDEFG", [], 1.0, 0),
        _make_ind("v1", "AADEFG", [Mutation(position_1based=2, ref_residue="C", mut_residue="A")], 1.2, 0),
        _make_ind("v2", "ACAEFG", [Mutation(position_1based=3, ref_residue="D", mut_residue="A")], 1.1, 0),
    ]
    s0 = pm.record_generation(0, pop0, pareto_front_size=2, hypervolume=1.5)
    assert s0.mean_hamming_diversity > 0.05
    assert not s0.collapse_detected

    # Collapsed homogeneous gen 1 + stagnant gen 2
    clone = _make_ind("v1", "AADEFG", m1, 1.2, 1)
    s1 = pm.record_generation(1, [clone, clone, clone], pareto_front_size=1, hypervolume=1.5)
    assert s1.mean_hamming_diversity == 0.0
    assert s1.collapse_detected
