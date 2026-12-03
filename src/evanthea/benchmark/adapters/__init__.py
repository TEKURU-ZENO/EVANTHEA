"""Dataset adapters translating ProteinGym and FireProtDB sources into canonical BenchmarkDatasets."""

from evanthea.benchmark.adapters.base import BaseDatasetAdapter
from evanthea.benchmark.adapters.fireprotdb import FireProtDBAdapter
from evanthea.benchmark.adapters.proteingym import ProteinGymAdapter

__all__ = [
    "BaseDatasetAdapter",
    "FireProtDBAdapter",
    "ProteinGymAdapter",
]
