"""Phase 17.1 Experiment Configuration Loader (YAML / JSON / Dict -> ExperimentSpec + SHA-256)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple, Union
import yaml

from evanthea.workbench.schemas.experiment_spec import ExperimentSpec


class ExperimentConfigLoader:
    """Loads versioned YAML/JSON experiment configurations without implicit scientific defaults."""

    @staticmethod
    def load_dict(raw: Dict[str, Any]) -> Tuple[ExperimentSpec, str]:
        if not isinstance(raw, dict):
            raise ValueError("Experiment configuration payload must be a mapping.")
        payload = raw.get("experiment", raw) if ("experiment" in raw and isinstance(raw["experiment"], dict) and "target" not in raw) else raw
        spec = ExperimentSpec(**payload)
        return spec, spec.compute_spec_sha256()

    @classmethod
    def load_file(cls, path: Union[Path, str]) -> Tuple[ExperimentSpec, str]:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Experiment configuration file not found: {p}")
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".json":
            raw = json.loads(text)
        else:
            raw = yaml.safe_load(text)
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid experiment configuration structure in {p}")
        return cls.load_dict(raw)
