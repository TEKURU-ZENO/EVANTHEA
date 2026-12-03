"""Unit tests for Phase 12.5B Fitness Landscape Memory."""

from evanthea.data.schemas import Mutation
from evanthea.memory.semantic import LandscapeMemory


def test_landscape_memory_prioritizes_unexplored_sites_over_saturated_regions():
    lm = LandscapeMemory(cluster_radius=2)
    m_hot = [Mutation(position_1based=10, ref_residue="A", mut_residue="V")]
    m_fresh = [Mutation(position_1based=50, ref_residue="G", mut_residue="S")]

    # Saturate site 10 without further gains -> stagnation score rises
    for i in range(5):
        lm.record_visit("GFP", f"h{i}", m_hot, fitness=1.0 - 0.05 * i, uncertainty=0.1, generation=i)

    hot_score, regions = lm.query_novelty_priority("GFP", m_hot)
    fresh_score, _ = lm.query_novelty_priority("GFP", m_fresh)

    assert len(regions) == 1 and regions[0].sample_count == 5
    assert fresh_score > hot_score
