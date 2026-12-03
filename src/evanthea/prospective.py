"""Phase 9.3 Prospective Experimental Validation, Blinding, Unblinding & Round-2 Loop.

Implements the complete prospective experimental validation infrastructure:
  1. Cryptographically hashed protocol specification (`Phase93ProtocolSpec`).
  2. Frozen candidate + control manifest (`FrozenProspectiveManifest`) verified against
     prior experimental datasets (`UNMEASURED` enforcement for prospective candidates).
  3. Algorithm-agnostic randomized blinding & 96-well plate layouts (`BlindedOperatorSheet`
     and `SealedBlindingKey`) concealing algorithm, rank, predictions, uncertainty, and rationale.
  4. Replicate-preserving assay result ingestion and controlled unblinding.
  5. Three-endpoint scientific evaluation distinguishing:
       (a) Prospective validation (accuracy on previously unmeasured candidates),
       (b) Experimental improvement (outperforming WT and single-mutant controls), and
       (c) External generalization (untouched external target lock & replication).
  6. Round-2 dataset versioning (`v2`) and leakage-free retraining comparison against `v1`.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple
import numpy as np
from pydantic import BaseModel, Field
from scipy.stats import pearsonr, spearmanr, ttest_ind

from evanthea.data.schemas import ProteinRecord, VariantRecord
from evanthea.predictors.closed_loop_plm import LandscapeSurrogate, TabularBootstrapSurrogate
from evanthea.protein.sequence import apply_mutations, compute_sequence_hash, parse_mutation_string, validate_amino_acid_string
from evanthea.verification import ExactMatchExperimentalEvaluator, apply_holm_bonferroni, canonical_mutation_key


# ---------------------------------------------------------------------------
# Cryptographic Canonical Hashing Helpers
# ---------------------------------------------------------------------------

def canonical_json_dumps(payload: Any) -> str:
    """Deterministic JSON serialization for cryptographic SHA-256 hashing."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_canonical_sha256(payload: Any) -> str:
    """Computes SHA-256 hex digest over canonical JSON serialization of payload."""
    return hashlib.sha256(canonical_json_dumps(payload).encode("utf-8")).hexdigest()


def verify_sha256_integrity(payload: Any, expected_sha256: str, label: str = "artifact") -> None:
    """Raises ValueError if canonical SHA-256 digest does not match expected_sha256."""
    actual = compute_canonical_sha256(payload)
    if actual != expected_sha256:
        raise ValueError(
            f"SHA-256 integrity check failed for {label}: expected={expected_sha256}, actual={actual}"
        )


# ---------------------------------------------------------------------------
# 1. Protocol Specification & Frozen Candidate/Control Manifests
# ---------------------------------------------------------------------------

EntryRole = Literal[
    "prospective_candidate",
    "wildtype_control",
    "positive_control",
    "negative_control",
    "single_mutant_constituent_control",
]


class Phase93ProtocolSpec(BaseModel):
    """Pre-registered Phase 9.3 prospective validation & assay blinding protocol."""

    protocol_version: str = "phase9_3_v1.0"
    created_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    targets: List[str] = Field(default_factory=lambda: ["GFP", "GB1"])
    replicates_per_variant: int = Field(3, ge=1)
    wt_replicates: int = Field(6, ge=2)
    blinding_seed: int = 20260930
    plate_capacity: int = Field(96, ge=1)
    alpha_significance: float = Field(0.05, gt=0.0, lt=1.0)
    endpoints: Dict[str, str] = Field(
        default_factory=lambda: {
            "endpoint_1_prospective_validation": (
                "Spearman rho, Pearson r, MAE, RMSE, uncertainty-error rho, and top-half enrichment "
                "computed strictly on previously unmeasured prospective_candidate entries."
            ),
            "endpoint_2_experimental_improvement": (
                "Replicate-level assay comparison against measured wildtype_control and single-mutant controls "
                "(delta vs WT, Welch t-test with Holm-Bonferroni FWER control, fraction beating WT and best single control)."
            ),
            "endpoint_3_external_generalization": (
                "Out-of-distribution single-to-multi replication on a locked, previously untouched external protein target."
            ),
        }
    )
    blinding_guarantees: List[str] = Field(
        default_factory=lambda: [
            "Operator-facing sheets exclude entry_id, role, mutation_string, algorithm, rank, predicted_fitness, epistemic_uncertainty, uncertainty_adjusted_fitness, esm2_masked_conditional_llr, and selection_rationale.",
            "Sample ordering and 96-well plate positions are randomized per plate via blinding_seed.",
            "Raw replicate measurements are preserved prior to controlled unblinding.",
        ]
    )
    protocol_sha256: str = ""

    def with_computed_hash(self) -> "Phase93ProtocolSpec":
        payload = self.model_dump(exclude={"protocol_sha256"})
        return self.model_copy(update={"protocol_sha256": compute_canonical_sha256(payload)})


class FrozenProspectiveEntry(BaseModel):
    """Single frozen candidate or control entry in the sealed Phase 9.3 manifest."""

    entry_id: str
    protein_id: str
    role: EntryRole
    mutation_string: str
    num_mutations: int = Field(..., ge=0)
    sequence: str
    sequence_hash: str
    source_dataset_id: str
    prior_known_fitness: Optional[float] = None
    predicted_fitness: Optional[float] = None
    epistemic_uncertainty: Optional[float] = None
    uncertainty_adjusted_fitness: Optional[float] = None
    esm2_masked_conditional_llr: Optional[float] = None
    discovering_algorithms: Optional[str] = None
    discovery_count_across_runs: Optional[int] = None
    selection_rationale: str = ""


class FrozenProspectiveManifest(BaseModel):
    """Immutable cryptographic freeze of prospective candidates and experimental controls."""

    manifest_version: str = "phase9_3_manifest_v1.0"
    created_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    protocol_version: str
    protocol_sha256: str
    entries: List[FrozenProspectiveEntry]
    target_counts: Dict[str, Dict[str, int]] = Field(default_factory=dict)
    manifest_sha256: str = ""

    def compute_digest(self) -> str:
        payload = {
            "manifest_version": self.manifest_version,
            "protocol_version": self.protocol_version,
            "protocol_sha256": self.protocol_sha256,
            "entries": [e.model_dump() for e in sorted(self.entries, key=lambda x: x.entry_id)],
        }
        return compute_canonical_sha256(payload)

    def with_computed_hash(self) -> "FrozenProspectiveManifest":
        return self.model_copy(update={"manifest_sha256": self.compute_digest()})

    def verify_integrity(self) -> None:
        actual = self.compute_digest()
        if actual != self.manifest_sha256:
            raise ValueError(
                f"FrozenProspectiveManifest integrity failed: expected={self.manifest_sha256}, actual={actual}"
            )


def freeze_prospective_manifest(
    protocol: Phase93ProtocolSpec,
    wildtype_sequences: Dict[str, str],
    source_dataset_ids: Dict[str, str],
    shortlist_rows: Sequence[Dict[str, Any]],
    control_specs: Sequence[Dict[str, Any]],
    full_evaluators: Optional[Dict[str, ExactMatchExperimentalEvaluator]] = None,
) -> FrozenProspectiveManifest:
    """Validates, sequence-hashes, and cryptographically freezes prospective candidates and controls."""
    prot = protocol.with_computed_hash() if not protocol.protocol_sha256 else protocol
    entries: List[FrozenProspectiveEntry] = []
    seen_hashes: Dict[Tuple[str, str], str] = {}

    def _canonicalize_seq(prot_id: str, mut_str: str) -> Tuple[str, str, str, int]:
        wt = validate_amino_acid_string(wildtype_sequences[prot_id])
        if mut_str.strip().upper() == "WT":
            return "WT", wt, compute_sequence_hash(wt), 0
        muts = parse_mutation_string(mut_str)
        seq = apply_mutations(wt, muts)
        c_key = canonical_mutation_key(muts)
        return c_key, seq, compute_sequence_hash(seq), len(muts)

    # 1. Prospective candidates (strictly verified UNMEASURED if full_evaluators supplied)
    cand_idx_by_tgt: Dict[str, int] = {}
    for row in shortlist_rows:
        prot_id = str(row["protein_id"])
        c_key, seq, seq_hash, n_mut = _canonicalize_seq(prot_id, str(row["mutation_string"]))
        if row.get("sequence"):
            provided_seq = validate_amino_acid_string(str(row["sequence"]))
            if provided_seq != seq:
                raise ValueError(f"Sequence mismatch for {prot_id} {c_key} during manifest freeze.")
        if row.get("sequence_hash") and str(row["sequence_hash"]) != seq_hash:
            raise ValueError(f"Sequence hash mismatch for {prot_id} {c_key} during manifest freeze.")

        if full_evaluators and prot_id in full_evaluators:
            measured = full_evaluators[prot_id].lookup(seq_hash, c_key)
            if measured is not None:
                raise ValueError(
                    f"Prospective candidate {prot_id} {c_key} already exists in dataset ({measured})!"
                )

        if (prot_id, seq_hash) in seen_hashes:
            continue
        cand_idx_by_tgt[prot_id] = cand_idx_by_tgt.get(prot_id, 0) + 1
        entry_id = f"{prot_id}_PROSP_{cand_idx_by_tgt[prot_id]:03d}"
        seen_hashes[(prot_id, seq_hash)] = entry_id

        entries.append(
            FrozenProspectiveEntry(
                entry_id=entry_id,
                protein_id=prot_id,
                role="prospective_candidate",
                mutation_string=c_key,
                num_mutations=n_mut,
                sequence=seq,
                sequence_hash=seq_hash,
                source_dataset_id=source_dataset_ids[prot_id],
                prior_known_fitness=None,
                predicted_fitness=float(row["predicted_fitness"]),
                epistemic_uncertainty=float(row["epistemic_uncertainty"]),
                uncertainty_adjusted_fitness=float(row["uncertainty_adjusted_fitness"]),
                esm2_masked_conditional_llr=float(row["esm2_masked_conditional_llr"]),
                discovering_algorithms=str(row.get("discovering_algorithms", "")),
                discovery_count_across_runs=int(row.get("discovery_count_across_runs", 1)),
                selection_rationale=str(
                    row.get(
                        "selection_rationale",
                        f"Consensus unmeasured order={n_mut} candidate ({row.get('discovery_count_across_runs', 1)} runs)",
                    )
                ),
            )
        )

    # 2. Experimental controls (WT, positive, negative, single-mutant constituents)
    ctrl_idx_by_tgt: Dict[str, int] = {}
    for ctrl in control_specs:
        prot_id = str(ctrl["protein_id"])
        role: EntryRole = ctrl["role"]
        c_key, seq, seq_hash, n_mut = _canonicalize_seq(prot_id, str(ctrl["mutation_string"]))
        if (prot_id, seq_hash) in seen_hashes:
            continue
        ctrl_idx_by_tgt[prot_id] = ctrl_idx_by_tgt.get(prot_id, 0) + 1
        entry_id = f"{prot_id}_CTRL_{ctrl_idx_by_tgt[prot_id]:03d}"
        seen_hashes[(prot_id, seq_hash)] = entry_id

        entries.append(
            FrozenProspectiveEntry(
                entry_id=entry_id,
                protein_id=prot_id,
                role=role,
                mutation_string=c_key,
                num_mutations=n_mut,
                sequence=seq,
                sequence_hash=seq_hash,
                source_dataset_id=source_dataset_ids[prot_id],
                prior_known_fitness=(
                    float(ctrl["prior_known_fitness"]) if ctrl.get("prior_known_fitness") is not None else None
                ),
                predicted_fitness=(
                    float(ctrl["predicted_fitness"]) if ctrl.get("predicted_fitness") is not None else None
                ),
                epistemic_uncertainty=(
                    float(ctrl["epistemic_uncertainty"]) if ctrl.get("epistemic_uncertainty") is not None else None
                ),
                uncertainty_adjusted_fitness=None,
                esm2_masked_conditional_llr=None,
                discovering_algorithms=None,
                discovery_count_across_runs=None,
                selection_rationale=str(ctrl.get("selection_rationale", f"Experimental control ({role})")),
            )
        )

    target_counts: Dict[str, Dict[str, int]] = {}
    for e in entries:
        tmap = target_counts.setdefault(e.protein_id, {})
        tmap[e.role] = tmap.get(e.role, 0) + 1

    manifest = FrozenProspectiveManifest(
        protocol_version=prot.protocol_version,
        protocol_sha256=prot.protocol_sha256,
        entries=entries,
        target_counts=target_counts,
    ).with_computed_hash()
    return manifest


# ---------------------------------------------------------------------------
# 2. Algorithm-Agnostic Blinding & Randomized 96-Well Plate Layout
# ---------------------------------------------------------------------------

FORBIDDEN_OPERATOR_FIELDS = frozenset(
    {
        "entry_id",
        "role",
        "mutation_string",
        "num_mutations",
        "prior_known_fitness",
        "predicted_fitness",
        "epistemic_uncertainty",
        "uncertainty_adjusted_fitness",
        "esm2_masked_conditional_llr",
        "discovering_algorithms",
        "discovery_count_across_runs",
        "selection_rationale",
        "algorithm",
        "rank",
    }
)


class BlindedSampleRecord(BaseModel):
    """Operator-visible blinded sample well record (strictly algorithm-agnostic)."""

    blind_sample_id: str
    plate_id: str
    well_position: str
    replicate_index: int
    protein_id: str
    sequence: str
    sequence_hash: str


class BlindedOperatorSheet(BaseModel):
    """Operator-facing blinded plate package with zero prediction or algorithm metadata."""

    protocol_version: str
    protocol_sha256: str
    manifest_sha256: str
    total_wells: int
    samples: List[BlindedSampleRecord]
    operator_sheet_sha256: str = ""

    def with_computed_hash(self) -> "BlindedOperatorSheet":
        payload = {
            "protocol_version": self.protocol_version,
            "protocol_sha256": self.protocol_sha256,
            "manifest_sha256": self.manifest_sha256,
            "samples": [s.model_dump() for s in self.samples],
        }
        return self.model_copy(update={"operator_sheet_sha256": compute_canonical_sha256(payload)})


class BlindingKeyMapping(BaseModel):
    """Sealed mapping from blinded sample ID to canonical frozen manifest entry."""

    blind_sample_id: str
    entry_id: str
    protein_id: str
    role: EntryRole
    mutation_string: str
    replicate_index: int
    plate_id: str
    well_position: str


class SealedBlindingKey(BaseModel):
    """Cryptographically bound blinding key stored separately from operator sheets."""

    protocol_version: str
    protocol_sha256: str
    manifest_sha256: str
    operator_sheet_sha256: str
    blinding_seed: int
    mappings: List[BlindingKeyMapping]
    key_sha256: str = ""

    def compute_digest(self) -> str:
        payload = {
            "protocol_version": self.protocol_version,
            "protocol_sha256": self.protocol_sha256,
            "manifest_sha256": self.manifest_sha256,
            "operator_sheet_sha256": self.operator_sheet_sha256,
            "blinding_seed": self.blinding_seed,
            "mappings": [m.model_dump() for m in sorted(self.mappings, key=lambda x: x.blind_sample_id)],
        }
        return compute_canonical_sha256(payload)

    def with_computed_hash(self) -> "SealedBlindingKey":
        return self.model_copy(update={"key_sha256": self.compute_digest()})

    def verify_integrity(self) -> None:
        actual = self.compute_digest()
        if actual != self.key_sha256:
            raise ValueError(f"SealedBlindingKey integrity failed: expected={self.key_sha256}, actual={actual}")


def _plate_well_names(capacity: int = 96) -> List[str]:
    rows = "ABCDEFGH"
    cols = max(1, math.ceil(capacity / len(rows)))
    wells = [f"{r}{c:02d}" for r in rows for c in range(1, cols + 1)]
    return wells[:capacity]


def generate_blinded_plate_package(
    manifest: FrozenProspectiveManifest,
    protocol: Phase93ProtocolSpec,
) -> Tuple[BlindedOperatorSheet, SealedBlindingKey]:
    """Generates randomized, algorithm-agnostic blinded plate layouts and a separate sealed key."""
    manifest.verify_integrity()
    rng = random.Random(protocol.blinding_seed)
    wells_template = _plate_well_names(protocol.plate_capacity)

    # Group by assay target (each target assay runs on dedicated plates while blinding all variants/controls within)
    by_target: Dict[str, List[FrozenProspectiveEntry]] = {}
    for entry in manifest.entries:
        by_target.setdefault(entry.protein_id, []).append(entry)

    operator_samples: List[BlindedSampleRecord] = []
    key_mappings: List[BlindingKeyMapping] = []
    plate_counter = 0

    for prot_id in sorted(by_target.keys()):
        expanded: List[Tuple[FrozenProspectiveEntry, int]] = []
        for entry in sorted(by_target[prot_id], key=lambda x: x.entry_id):
            n_reps = protocol.wt_replicates if entry.role == "wildtype_control" else protocol.replicates_per_variant
            for rep_i in range(1, n_reps + 1):
                expanded.append((entry, rep_i))

        rng.shuffle(expanded)

        for chunk_start in range(0, len(expanded), protocol.plate_capacity):
            plate_counter += 1
            plate_id = f"EV93_{prot_id}_P{plate_counter:02d}"
            chunk = expanded[chunk_start : chunk_start + protocol.plate_capacity]
            for well_idx, (entry, rep_i) in enumerate(chunk):
                well_pos = wells_template[well_idx]
                token = hashlib.sha256(
                    f"{protocol.blinding_seed}:{manifest.manifest_sha256}:{plate_id}:{well_pos}:{entry.entry_id}:{rep_i}".encode(
                        "utf-8"
                    )
                ).hexdigest()[:8].upper()
                blind_id = f"EV93-{prot_id}-S{plate_counter:02d}{well_pos}-{token}"
                operator_samples.append(
                    BlindedSampleRecord(
                        blind_sample_id=blind_id,
                        plate_id=plate_id,
                        well_position=well_pos,
                        replicate_index=rep_i,
                        protein_id=prot_id,
                        sequence=entry.sequence,
                        sequence_hash=entry.sequence_hash,
                    )
                )
                key_mappings.append(
                    BlindingKeyMapping(
                        blind_sample_id=blind_id,
                        entry_id=entry.entry_id,
                        protein_id=prot_id,
                        role=entry.role,
                        mutation_string=entry.mutation_string,
                        replicate_index=rep_i,
                        plate_id=plate_id,
                        well_position=well_pos,
                    )
                )

    operator_sheet = BlindedOperatorSheet(
        protocol_version=protocol.protocol_version,
        protocol_sha256=protocol.protocol_sha256,
        manifest_sha256=manifest.manifest_sha256,
        total_wells=len(operator_samples),
        samples=operator_samples,
    ).with_computed_hash()

    blinding_key = SealedBlindingKey(
        protocol_version=protocol.protocol_version,
        protocol_sha256=protocol.protocol_sha256,
        manifest_sha256=manifest.manifest_sha256,
        operator_sheet_sha256=operator_sheet.operator_sheet_sha256,
        blinding_seed=protocol.blinding_seed,
        mappings=key_mappings,
    ).with_computed_hash()

    return operator_sheet, blinding_key


def export_blinded_operator_csv(operator_sheet: BlindedOperatorSheet, csv_path: Path, include_blank_assay_cols: bool = True) -> Path:
    """Exports the operator-facing blinded plate CSV containing zero prediction/algorithm metadata."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "blind_sample_id",
        "plate_id",
        "well_position",
        "replicate_index",
        "protein_id",
        "sequence",
        "sequence_hash",
    ]
    if include_blank_assay_cols:
        fieldnames.extend(["measured_value", "assay_qc_pass", "operator_notes"])

    if any(f in FORBIDDEN_OPERATOR_FIELDS for f in fieldnames):
        raise AssertionError("Forbidden unblinded metadata leaked into operator CSV columns!")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in operator_sheet.samples:
            row = s.model_dump()
            if include_blank_assay_cols:
                row["measured_value"] = ""
                row["assay_qc_pass"] = ""
                row["operator_notes"] = ""
            writer.writerow(row)
    return csv_path


# ---------------------------------------------------------------------------
# 3. Assay Result Ingestion & Controlled Unblinding
# ---------------------------------------------------------------------------

class RawAssayObservation(BaseModel):
    """Preserved raw replicate-level experimental assay measurement."""

    blind_sample_id: str
    plate_id: str
    well_position: str
    entry_id: str
    protein_id: str
    role: EntryRole
    mutation_string: str
    replicate_index: int
    measured_value: Optional[float] = None
    assay_qc_pass: bool = True
    operator_notes: str = ""


class UnblindedEntrySummary(BaseModel):
    """Replicate-aggregated experimental summary joined cleanly after unblinding."""

    entry_id: str
    protein_id: str
    role: EntryRole
    mutation_string: str
    num_mutations: int
    sequence: str
    sequence_hash: str
    n_expected_replicates: int
    n_valid_replicates: int
    raw_replicate_values: List[float]
    measured_mean: Optional[float] = None
    measured_std: Optional[float] = None
    measured_sem: Optional[float] = None
    predicted_fitness: Optional[float] = None
    epistemic_uncertainty: Optional[float] = None
    uncertainty_adjusted_fitness: Optional[float] = None
    esm2_masked_conditional_llr: Optional[float] = None


class UnblindedAssayDataset(BaseModel):
    """Immutable unblinded experimental dataset retaining raw replicates and provenance hashes."""

    protocol_version: str
    manifest_sha256: str
    key_sha256: str
    unblinded_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    total_expected_wells: int
    total_valid_qc_wells: int
    missing_or_failed_wells: int
    raw_observations: List[RawAssayObservation]
    entry_summaries: List[UnblindedEntrySummary]
    unblinded_sha256: str = ""

    def with_computed_hash(self) -> "UnblindedAssayDataset":
        payload = {
            "protocol_version": self.protocol_version,
            "manifest_sha256": self.manifest_sha256,
            "key_sha256": self.key_sha256,
            "raw_observations": [r.model_dump() for r in sorted(self.raw_observations, key=lambda x: x.blind_sample_id)],
            "entry_summaries": [e.model_dump() for e in sorted(self.entry_summaries, key=lambda x: x.entry_id)],
        }
        return self.model_copy(update={"unblinded_sha256": compute_canonical_sha256(payload)})


def ingest_and_unblind_assay_results(
    assay_csv_path: Path,
    manifest: FrozenProspectiveManifest,
    blinding_key: SealedBlindingKey,
) -> UnblindedAssayDataset:
    """Ingests operator assay CSV, verifies cryptographic hashes, preserves raw replicates, and unblinds."""
    manifest.verify_integrity()
    blinding_key.verify_integrity()
    if blinding_key.manifest_sha256 != manifest.manifest_sha256:
        raise ValueError("SealedBlindingKey manifest_sha256 does not match FrozenProspectiveManifest!")

    key_map = {m.blind_sample_id: m for m in blinding_key.mappings}
    entry_map = {e.entry_id: e for e in manifest.entries}

    raw_by_blind: Dict[str, Dict[str, Any]] = {}
    with open(assay_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            bid = str(row["blind_sample_id"]).strip()
            if bid in raw_by_blind:
                raise ValueError(f"Duplicate blind_sample_id '{bid}' in assay CSV.")
            raw_by_blind[bid] = row

    unknown_ids = sorted(set(raw_by_blind.keys()) - set(key_map.keys()))
    if unknown_ids:
        raise ValueError(f"Assay CSV contains unknown blind_sample_ids: {unknown_ids[:5]}")

    raw_observations: List[RawAssayObservation] = []
    reps_by_entry: Dict[str, List[float]] = {eid: [] for eid in entry_map}
    expected_reps_by_entry: Dict[str, int] = {eid: 0 for eid in entry_map}
    valid_qc = 0
    bad_qc = 0

    for bid, mapping in sorted(key_map.items()):
        expected_reps_by_entry[mapping.entry_id] += 1
        row = raw_by_blind.get(bid)
        if row is None:
            bad_qc += 1
            raw_observations.append(
                RawAssayObservation(
                    blind_sample_id=bid,
                    plate_id=mapping.plate_id,
                    well_position=mapping.well_position,
                    entry_id=mapping.entry_id,
                    protein_id=mapping.protein_id,
                    role=mapping.role,
                    mutation_string=mapping.mutation_string,
                    replicate_index=mapping.replicate_index,
                    measured_value=None,
                    assay_qc_pass=False,
                    operator_notes="MISSING_WELL_RESULT",
                )
            )
            continue

        if str(row.get("plate_id", mapping.plate_id)).strip() != mapping.plate_id:
            raise ValueError(f"Plate ID mismatch for {bid}: {row.get('plate_id')} vs {mapping.plate_id}")
        if str(row.get("well_position", mapping.well_position)).strip() != mapping.well_position:
            raise ValueError(f"Well mismatch for {bid}: {row.get('well_position')} vs {mapping.well_position}")

        qc_raw = str(row.get("assay_qc_pass", "true")).strip().lower()
        qc_ok = qc_raw in {"true", "1", "yes", "pass", "y"}
        val_str = str(row.get("measured_value", "")).strip()
        val_num: Optional[float] = None
        if val_str != "":
            val_num = float(val_str)
            if not math.isfinite(val_num):
                qc_ok = False
                val_num = None
        else:
            qc_ok = False

        if qc_ok and val_num is not None:
            valid_qc += 1
            reps_by_entry[mapping.entry_id].append(val_num)
        else:
            bad_qc += 1

        raw_observations.append(
            RawAssayObservation(
                blind_sample_id=bid,
                plate_id=mapping.plate_id,
                well_position=mapping.well_position,
                entry_id=mapping.entry_id,
                protein_id=mapping.protein_id,
                role=mapping.role,
                mutation_string=mapping.mutation_string,
                replicate_index=mapping.replicate_index,
                measured_value=val_num,
                assay_qc_pass=qc_ok,
                operator_notes=str(row.get("operator_notes", "")).strip(),
            )
        )

    summaries: List[UnblindedEntrySummary] = []
    for eid, entry in sorted(entry_map.items()):
        vals = reps_by_entry[eid]
        arr = np.array(vals, dtype=np.float64) if vals else np.array([], dtype=np.float64)
        mean_v = float(np.mean(arr)) if len(arr) > 0 else None
        std_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else (0.0 if len(arr) == 1 else None)
        sem_v = float(std_v / math.sqrt(len(arr))) if (std_v is not None and len(arr) > 0) else None

        summaries.append(
            UnblindedEntrySummary(
                entry_id=eid,
                protein_id=entry.protein_id,
                role=entry.role,
                mutation_string=entry.mutation_string,
                num_mutations=entry.num_mutations,
                sequence=entry.sequence,
                sequence_hash=entry.sequence_hash,
                n_expected_replicates=expected_reps_by_entry[eid],
                n_valid_replicates=len(vals),
                raw_replicate_values=[float(v) for v in vals],
                measured_mean=mean_v,
                measured_std=std_v,
                measured_sem=sem_v,
                predicted_fitness=entry.predicted_fitness,
                epistemic_uncertainty=entry.epistemic_uncertainty,
                uncertainty_adjusted_fitness=entry.uncertainty_adjusted_fitness,
                esm2_masked_conditional_llr=entry.esm2_masked_conditional_llr,
            )
        )

    return UnblindedAssayDataset(
        protocol_version=manifest.protocol_version,
        manifest_sha256=manifest.manifest_sha256,
        key_sha256=blinding_key.key_sha256,
        total_expected_wells=len(key_map),
        total_valid_qc_wells=valid_qc,
        missing_or_failed_wells=bad_qc,
        raw_observations=raw_observations,
        entry_summaries=summaries,
    ).with_computed_hash()


# ---------------------------------------------------------------------------
# 4. Three-Claim Scientific Evaluation (Validation, Improvement, Generalization)
# ---------------------------------------------------------------------------

class ProspectiveValidationEndpoint(BaseModel):
    """Endpoint 1: Prediction accuracy strictly on previously unmeasured prospective candidates."""

    protein_id: str
    n_candidates: int
    spearman_rho: Optional[float] = None
    pearson_r: Optional[float] = None
    mae: Optional[float] = None
    rmse: Optional[float] = None
    r2: Optional[float] = None
    uncertainty_error_spearman: Optional[float] = None
    top_half_precision: Optional[float] = None


class CandidateImprovementDetail(BaseModel):
    """Replicate-level comparison of one prospective candidate against WT and single-mutant controls."""

    entry_id: str
    mutation_string: str
    measured_mean: float
    measured_std: float
    n_replicates: int
    delta_vs_wt: float
    delta_vs_best_single_control: Optional[float] = None
    beats_wt_mean: bool
    beats_best_single_control: Optional[bool] = None
    welch_p_value_vs_wt: float
    holm_p_value_vs_wt: float
    significantly_beats_wt: bool


class ExperimentalImprovementEndpoint(BaseModel):
    """Endpoint 2: Whether selected variants outperform WT and controls under the specified assay."""

    protein_id: str
    n_prospective_evaluated: int
    wt_mean: float
    wt_std: float
    wt_n_replicates: int
    positive_control_mean: Optional[float] = None
    negative_control_mean: Optional[float] = None
    control_dynamic_range: Optional[float] = None
    best_single_control_mean: Optional[float] = None
    n_beating_wt_mean: int
    fraction_beating_wt_mean: float
    n_significantly_beating_wt: int
    fraction_significantly_beating_wt: float
    n_beating_best_single_control: int
    fraction_beating_best_single_control: Optional[float] = None
    candidate_details: List[CandidateImprovementDetail] = Field(default_factory=list)


class Phase93EvaluationReport(BaseModel):
    """Combined Phase 9.3 report explicitly keeping validation and improvement endpoints distinct."""

    protocol_version: str
    manifest_sha256: str
    unblinded_sha256: str
    endpoint_1_prospective_validation: List[ProspectiveValidationEndpoint]
    endpoint_2_experimental_improvement: List[ExperimentalImprovementEndpoint]


def evaluate_phase93_endpoints(
    unblinded: UnblindedAssayDataset,
    alpha: float = 0.05,
) -> Phase93EvaluationReport:
    """Computes Endpoint 1 (Prospective Validation) and Endpoint 2 (Experimental Improvement) separately."""
    by_target: Dict[str, List[UnblindedEntrySummary]] = {}
    for s in unblinded.entry_summaries:
        by_target.setdefault(s.protein_id, []).append(s)

    ep1_list: List[ProspectiveValidationEndpoint] = []
    ep2_list: List[ExperimentalImprovementEndpoint] = []

    for prot_id, items in sorted(by_target.items()):
        # --- Endpoint 1: Strictly prospective_candidate (excludes all controls) ---
        prosp = [
            s
            for s in items
            if s.role == "prospective_candidate"
            and s.measured_mean is not None
            and s.predicted_fitness is not None
        ]
        if len(prosp) >= 2:
            y_true = np.array([float(s.measured_mean) for s in prosp], dtype=np.float64)
            y_pred = np.array([float(s.predicted_fitness) for s in prosp], dtype=np.float64)
            abs_err = np.abs(y_true - y_pred)
            rho = float(spearmanr(y_true, y_pred)[0]) if np.ptp(y_true) > 0 and np.ptp(y_pred) > 0 else 0.0
            pr = float(pearsonr(y_true, y_pred)[0]) if np.ptp(y_true) > 0 and np.ptp(y_pred) > 0 else 0.0
            mae = float(np.mean(abs_err))
            rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
            ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
            r2 = float(1.0 - np.sum((y_true - y_pred) ** 2) / ss_tot) if ss_tot > 1e-12 else 0.0

            unc_vals = [float(s.epistemic_uncertainty) for s in prosp if s.epistemic_uncertainty is not None]
            unc_rho: Optional[float] = None
            if len(unc_vals) == len(prosp) and np.ptp(unc_vals) > 0 and np.ptp(abs_err) > 0:
                unc_rho = float(spearmanr(unc_vals, abs_err)[0])

            k_half = max(1, len(prosp) // 2)
            pred_top = set(np.argsort(y_pred)[-k_half:].tolist())
            true_top = set(np.argsort(y_true)[-k_half:].tolist())
            top_prec = float(len(pred_top & true_top) / k_half)

            ep1_list.append(
                ProspectiveValidationEndpoint(
                    protein_id=prot_id,
                    n_candidates=len(prosp),
                    spearman_rho=rho,
                    pearson_r=pr,
                    mae=mae,
                    rmse=rmse,
                    r2=r2,
                    uncertainty_error_spearman=unc_rho,
                    top_half_precision=top_prec,
                )
            )
        else:
            ep1_list.append(ProspectiveValidationEndpoint(protein_id=prot_id, n_candidates=len(prosp)))

        # --- Endpoint 2: Experimental improvement vs WT and controls ---
        wt_entries = [s for s in items if s.role == "wildtype_control" and s.raw_replicate_values]
        if not wt_entries:
            raise ValueError(f"Missing valid wildtype_control replicates for target '{prot_id}'.")
        wt_reps = np.array([v for s in wt_entries for v in s.raw_replicate_values], dtype=np.float64)
        wt_mean = float(np.mean(wt_reps))
        wt_std = float(np.std(wt_reps, ddof=1)) if len(wt_reps) > 1 else 0.0

        pos_vals = [float(s.measured_mean) for s in items if s.role == "positive_control" and s.measured_mean is not None]
        neg_vals = [float(s.measured_mean) for s in items if s.role == "negative_control" and s.measured_mean is not None]
        single_vals = [
            float(s.measured_mean)
            for s in items
            if s.role in {"single_mutant_constituent_control", "positive_control"} and s.measured_mean is not None
        ]
        pos_mean = float(np.mean(pos_vals)) if pos_vals else None
        neg_mean = float(np.mean(neg_vals)) if neg_vals else None
        dyn_range = (pos_mean - neg_mean) if (pos_mean is not None and neg_mean is not None) else None
        best_single_mean = float(np.max(single_vals)) if single_vals else None

        prosp_measured = [s for s in items if s.role == "prospective_candidate" and s.raw_replicate_values]
        raw_pvals: List[float] = []
        for s in prosp_measured:
            cand_reps = np.array(s.raw_replicate_values, dtype=np.float64)
            if len(cand_reps) >= 2 and len(wt_reps) >= 2:
                _, p_two = ttest_ind(cand_reps, wt_reps, equal_var=False)
                p_val = float(p_two / 2.0) if np.mean(cand_reps) > wt_mean else float(1.0 - p_two / 2.0)
                if math.isnan(p_val):
                    p_val = 1.0
            else:
                p_val = 1.0
            raw_pvals.append(p_val)

        holm_pvals = apply_holm_bonferroni(raw_pvals) if raw_pvals else []
        details: List[CandidateImprovementDetail] = []
        n_beat_wt = 0
        n_sig_wt = 0
        n_beat_single = 0

        for idx, s in enumerate(prosp_measured):
            c_mean = float(s.measured_mean)
            c_std = float(s.measured_std or 0.0)
            delta_wt = c_mean - wt_mean
            beats_wt = c_mean > wt_mean
            sig_wt = bool(beats_wt and holm_pvals[idx] < alpha)
            delta_single = (c_mean - best_single_mean) if best_single_mean is not None else None
            beats_single = (c_mean > best_single_mean) if best_single_mean is not None else None

            if beats_wt:
                n_beat_wt += 1
            if sig_wt:
                n_sig_wt += 1
            if beats_single:
                n_beat_single += 1

            details.append(
                CandidateImprovementDetail(
                    entry_id=s.entry_id,
                    mutation_string=s.mutation_string,
                    measured_mean=c_mean,
                    measured_std=c_std,
                    n_replicates=s.n_valid_replicates,
                    delta_vs_wt=delta_wt,
                    delta_vs_best_single_control=delta_single,
                    beats_wt_mean=beats_wt,
                    beats_best_single_control=beats_single,
                    welch_p_value_vs_wt=raw_pvals[idx],
                    holm_p_value_vs_wt=holm_pvals[idx],
                    significantly_beats_wt=sig_wt,
                )
            )

        n_p = len(prosp_measured)
        ep2_list.append(
            ExperimentalImprovementEndpoint(
                protein_id=prot_id,
                n_prospective_evaluated=n_p,
                wt_mean=wt_mean,
                wt_std=wt_std,
                wt_n_replicates=len(wt_reps),
                positive_control_mean=pos_mean,
                negative_control_mean=neg_mean,
                control_dynamic_range=dyn_range,
                best_single_control_mean=best_single_mean,
                n_beating_wt_mean=n_beat_wt,
                fraction_beating_wt_mean=float(n_beat_wt / n_p) if n_p > 0 else 0.0,
                n_significantly_beating_wt=n_sig_wt,
                fraction_significantly_beating_wt=float(n_sig_wt / n_p) if n_p > 0 else 0.0,
                n_beating_best_single_control=n_beat_single,
                fraction_beating_best_single_control=(
                    float(n_beat_single / n_p) if (n_p > 0 and best_single_mean is not None) else None
                ),
                candidate_details=details,
            )
        )

    return Phase93EvaluationReport(
        protocol_version=unblinded.protocol_version,
        manifest_sha256=unblinded.manifest_sha256,
        unblinded_sha256=unblinded.unblinded_sha256,
        endpoint_1_prospective_validation=ep1_list,
        endpoint_2_experimental_improvement=ep2_list,
    )


# ---------------------------------------------------------------------------
# 5. Round-2 Dataset Versioning & Leakage-Free Retraining Loop
# ---------------------------------------------------------------------------

class Round2DatasetVersionManifest(BaseModel):
    """Immutable Round-2 dataset version combining v1 baseline with newly assayed Round-1 variants."""

    protein_id: str
    version_tag: str = "v2.0_round1_prospective_integrated"
    parent_dataset_id: str
    parent_version_sha256: str
    unblinded_source_sha256: str
    n_v1_train_records: int
    n_round1_added_records: int
    n_round2_total_train_records: int
    n_untouched_holdout_records: int
    added_sequence_hashes: List[str]
    holdout_sequence_hashes: List[str]
    leakage_hash_overlap: int = 0
    round2_dataset_sha256: str = ""

    def with_computed_hash(self) -> "Round2DatasetVersionManifest":
        payload = self.model_dump(exclude={"round2_dataset_sha256"})
        return self.model_copy(update={"round2_dataset_sha256": compute_canonical_sha256(payload)})


class Round2RetrainingReport(BaseModel):
    """Comparison of v1 vs v2 surrogate generalization on a strictly untouched holdout set."""

    manifest: Round2DatasetVersionManifest
    v1_holdout_spearman: float
    v1_holdout_rmse: float
    v2_holdout_spearman: float
    v2_holdout_rmse: float
    spearman_delta: float
    rmse_delta: float


def build_round2_versioned_dataset_and_retrain(
    protein: ProteinRecord,
    v1_train_variants: Sequence[VariantRecord],
    v1_val_variants: Sequence[VariantRecord],
    unblinded: UnblindedAssayDataset,
    untouched_holdout_variants: Sequence[VariantRecord],
    parent_dataset_id: str,
    parent_version_sha256: str,
    surrogate_factory: Optional[Any] = None,
) -> Round2RetrainingReport:
    """Integrates unblinded Round-1 prospective measurements into v2 and compares v1 vs v2 on untouched holdout."""
    v1_hashes = {compute_sequence_hash(v.mutated_sequence) for v in list(v1_train_variants) + list(v1_val_variants)}
    holdout_hashes = {compute_sequence_hash(v.mutated_sequence) for v in untouched_holdout_variants}
    if v1_hashes & holdout_hashes:
        raise ValueError("Leakage error: untouched_holdout_variants overlaps with v1 train/val!")

    added_variants: List[VariantRecord] = []
    added_hashes: List[str] = []
    for s in unblinded.entry_summaries:
        if s.protein_id != protein.id or s.role != "prospective_candidate" or s.measured_mean is None:
            continue
        if s.sequence_hash in holdout_hashes:
            raise ValueError(f"Leakage error: unblinded variant {s.entry_id} overlaps untouched holdout!")
        if s.sequence_hash in v1_hashes:
            continue
        muts = parse_mutation_string(s.mutation_string)
        added_variants.append(
            VariantRecord(
                variant_id=f"R1_{s.entry_id}",
                protein_id=protein.id,
                mutations=muts,
                mutated_sequence=s.sequence,
                raw_score=float(s.measured_mean),
                is_wildtype=(len(muts) == 0),
                num_mutations=len(muts),
                metadata={
                    "source_unblinded_sha256": unblinded.unblinded_sha256,
                    "n_replicates": s.n_valid_replicates,
                },
            )
        )
        added_hashes.append(s.sequence_hash)

    v2_train = list(v1_train_variants) + added_variants
    v2_hashes = {compute_sequence_hash(v.mutated_sequence) for v in v2_train} | {
        compute_sequence_hash(v.mutated_sequence) for v in v1_val_variants
    }
    overlap = len(v2_hashes & holdout_hashes)
    if overlap != 0:
        raise ValueError(f"Round-2 leakage check failed: overlap={overlap}")

    make_surrogate = surrogate_factory or (
        lambda: TabularBootstrapSurrogate(protein.wildtype_sequence, n_estimators=7, seed=42)
    )
    surr_v1: LandscapeSurrogate = make_surrogate().fit_variants(v1_train_variants, val_variants=v1_val_variants)
    surr_v2: LandscapeSurrogate = make_surrogate().fit_variants(v2_train, val_variants=v1_val_variants)

    holdout_items = [(v.mutated_sequence, v.mutations) for v in untouched_holdout_variants]
    y_true = np.array([float(v.raw_score) for v in untouched_holdout_variants], dtype=np.float64)

    p1, _ = surr_v1.predict_batch_with_uncertainty(holdout_items)
    p2, _ = surr_v2.predict_batch_with_uncertainty(holdout_items)

    rho1 = float(spearmanr(y_true, p1)[0]) if np.ptp(y_true) > 0 and np.ptp(p1) > 0 else 0.0
    rho2 = float(spearmanr(y_true, p2)[0]) if np.ptp(y_true) > 0 and np.ptp(p2) > 0 else 0.0
    rmse1 = float(np.sqrt(np.mean((y_true - p1) ** 2)))
    rmse2 = float(np.sqrt(np.mean((y_true - p2) ** 2)))

    r2_manifest = Round2DatasetVersionManifest(
        protein_id=protein.id,
        parent_dataset_id=parent_dataset_id,
        parent_version_sha256=parent_version_sha256,
        unblinded_source_sha256=unblinded.unblinded_sha256,
        n_v1_train_records=len(v1_train_variants),
        n_round1_added_records=len(added_variants),
        n_round2_total_train_records=len(v2_train),
        n_untouched_holdout_records=len(untouched_holdout_variants),
        added_sequence_hashes=sorted(added_hashes),
        holdout_sequence_hashes=sorted(holdout_hashes),
        leakage_hash_overlap=overlap,
    ).with_computed_hash()

    return Round2RetrainingReport(
        manifest=r2_manifest,
        v1_holdout_spearman=rho1,
        v1_holdout_rmse=rmse1,
        v2_holdout_spearman=rho2,
        v2_holdout_rmse=rmse2,
        spearman_delta=rho2 - rho1,
        rmse_delta=rmse2 - rmse1,
    )


# ---------------------------------------------------------------------------
# 6. Endpoint 3: Untouched External Target Lock & Replication Harness
# ---------------------------------------------------------------------------

PRIOR_TOUCHED_DATASETS: Dict[str, str] = {
    "GFP_AEQVI_Sarkisyan_2016": "Touched in Phase 2, Phase 8, Phase 9, Phase 9.2",
    "SPG1_STRSG_Olson_2014": "Touched in Phase 2 (FireProtDB/1B), Phase 8, Phase 9, Phase 9.2",
    "BLAT_ECOLX_Firnberg_2014": "Touched in Phase 2 cross-target benchmarks (single-mutant only)",
    "BRCA1_HUMAN_Findlay_2018": "Touched in Phase 2 cross-target benchmarks (single-mutant only)",
    "P53_HUMAN_Giacomelli_NULL_Nutlin_2018": "Touched in Phase 2 cross-target benchmarks (single-mutant only)",
}


class ExternalTargetLock(BaseModel):
    """Cryptographic lock reserving an untouched external protein target for Phase 9.3 replication."""

    target_name: str
    dataset_id: str
    uniprot_accession: str
    proteingym_url: str
    expected_assay_type: str
    status: Literal["RESERVED_UNTOUCHED", "REPLICATED"] = "RESERVED_UNTOUCHED"
    prior_touched_datasets_checked: List[str] = Field(default_factory=list)
    dataset_sha256: Optional[str] = None
    wildtype_sequence_sha256: Optional[str] = None
    lock_sha256: str = ""

    def with_computed_hash(self) -> "ExternalTargetLock":
        payload = self.model_dump(exclude={"lock_sha256"})
        return self.model_copy(update={"lock_sha256": compute_canonical_sha256(payload)})


def create_untouched_external_target_lock(
    target_name: str = "YAP1_WW_Domain",
    dataset_id: str = "YAP1_HUMAN_Araya_2012",
    uniprot_accession: str = "P46937",
    proteingym_url: str = (
        "https://huggingface.co/datasets/ICML2022/ProteinGym/resolve/main/"
        "ProteinGym_substitutions/YAP1_HUMAN_Araya_2012.csv"
    ),
    expected_assay_type: str = "Multi-mutant deep mutational scanning (singles + doubles)",
) -> ExternalTargetLock:
    """Creates a locked reservation for an untouched external multi-mutant DMS target."""
    if dataset_id in PRIOR_TOUCHED_DATASETS:
        raise ValueError(
            f"Cannot lock '{dataset_id}' as untouched external target: {PRIOR_TOUCHED_DATASETS[dataset_id]}"
        )
    return ExternalTargetLock(
        target_name=target_name,
        dataset_id=dataset_id,
        uniprot_accession=uniprot_accession,
        proteingym_url=proteingym_url,
        expected_assay_type=expected_assay_type,
        status="RESERVED_UNTOUCHED",
        prior_touched_datasets_checked=sorted(PRIOR_TOUCHED_DATASETS.keys()),
    ).with_computed_hash()


class ExternalGeneralizationEndpoint(BaseModel):
    """Endpoint 3: Zero-tuning generalization on a previously untouched external protein target."""

    dataset_id: str
    target_name: str
    verified_untouched_prior_to_replication: bool
    n_train_singles: int
    n_blind_multis: int
    blind_multi_spearman: float
    blind_multi_pearson: float
    blind_multi_rmse: float
    top_10pct_enrichment: float
    dataset_sha256: str


def evaluate_untouched_external_target(
    lock: ExternalTargetLock,
    protein: ProteinRecord,
    train_singles: Sequence[VariantRecord],
    val_singles: Sequence[VariantRecord],
    blind_multis: Sequence[VariantRecord],
    dataset_sha256: str,
    surrogate_factory: Optional[Any] = None,
) -> Tuple[ExternalGeneralizationEndpoint, ExternalTargetLock]:
    """Runs single-to-multi replication on an untouched locked external target with zero hyperparameter retuning."""
    if lock.dataset_id in PRIOR_TOUCHED_DATASETS:
        raise ValueError(
            f"External target contamination error: '{lock.dataset_id}' was already touched ({PRIOR_TOUCHED_DATASETS[lock.dataset_id]})."
        )
    if lock.status != "RESERVED_UNTOUCHED":
        raise ValueError(f"ExternalTargetLock for '{lock.dataset_id}' is already in state '{lock.status}'.")

    tr_hashes = {compute_sequence_hash(v.mutated_sequence) for v in list(train_singles) + list(val_singles)}
    te_hashes = {compute_sequence_hash(v.mutated_sequence) for v in blind_multis}
    if tr_hashes & te_hashes:
        raise ValueError("Leakage error in external target replication: single/multi sequence hash overlap!")

    make_surrogate = surrogate_factory or (
        lambda: TabularBootstrapSurrogate(protein.wildtype_sequence, n_estimators=7, seed=42)
    )
    surr: LandscapeSurrogate = make_surrogate().fit_variants(train_singles, val_variants=val_singles)
    items = [(v.mutated_sequence, v.mutations) for v in blind_multis]
    y_true = np.array([float(v.raw_score) for v in blind_multis], dtype=np.float64)
    y_pred, _ = surr.predict_batch_with_uncertainty(items)

    rho = float(spearmanr(y_true, y_pred)[0]) if np.ptp(y_true) > 0 and np.ptp(y_pred) > 0 else 0.0
    pr = float(pearsonr(y_true, y_pred)[0]) if np.ptp(y_true) > 0 and np.ptp(y_pred) > 0 else 0.0
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    k_10 = max(1, len(y_true) // 10)
    pred_top = set(np.argsort(y_pred)[-k_10:].tolist())
    true_top = set(np.argsort(y_true)[-k_10:].tolist())
    enrichment = float((len(pred_top & true_top) / k_10) / (k_10 / len(y_true)))

    updated_lock = lock.model_copy(
        update={
            "status": "REPLICATED",
            "dataset_sha256": dataset_sha256,
            "wildtype_sequence_sha256": compute_sequence_hash(protein.wildtype_sequence),
        }
    ).with_computed_hash()

    report = ExternalGeneralizationEndpoint(
        dataset_id=lock.dataset_id,
        target_name=lock.target_name,
        verified_untouched_prior_to_replication=True,
        n_train_singles=len(train_singles),
        n_blind_multis=len(blind_multis),
        blind_multi_spearman=rho,
        blind_multi_pearson=pr,
        blind_multi_rmse=rmse,
        top_10pct_enrichment=enrichment,
        dataset_sha256=dataset_sha256,
    )
    return report, updated_lock
