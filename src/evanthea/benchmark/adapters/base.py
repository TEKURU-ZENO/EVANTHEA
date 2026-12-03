"""Abstract base adapter contract preserving assay semantics and provenance."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

from evanthea.benchmark.schemas import DatasetRegistryEntry

if TYPE_CHECKING:
    from evanthea.benchmark.dataset import BenchmarkDataset


class BaseDatasetAdapter(ABC):
    """Translates source-specific datasets into canonical BenchmarkDataset containers."""

    @abstractmethod
    def load(
        self,
        entry: DatasetRegistryEntry,
        repo_root: Path = Path("."),
    ) -> "BenchmarkDataset":
        """Loads, validates, and packages a registered dataset without altering raw score semantics."""
        raise NotImplementedError
