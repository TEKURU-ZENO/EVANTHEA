"""Phase 9 & 9.1: Independent Exact-Match Experimental Verification & Paired Statistical Benchmarking.

Establishes genuine blind multi-mutant experimental discovery without pseudo-oracles:
  1. Strict Blind Mutation-Order Partitioning (`create_locked_blind_order_partition`):
     - Trains strictly on WT + single mutants (`order <= 1`).
     - Withholds 100% of measured doubles, triples, and higher-order mutants (`order >= 2`).
  2. Independent Exact-Match Evaluator (`ExactMatchExperimentalEvaluator`):
     - Accepts frozen candidate archives from `EvolutionOrchestrator`.
     - Retrieves actual measured experimental DMS / stability values ONLY on exact sequence or
       canonical mutation-set matches.
     - Explicitly leaves unmeasured variants labeled `"UNMEASURED"` (`None`).
  3. Rigorous Paired Seed-Level Statistics with Holm-Bonferroni Multiple-Comparison Correction:
     - Uses paired t-test (`ttest_rel`), Wilcoxon signed-rank, and paired Cohen's d_z across shared seeds.
     - Exact Top-5% quantile threshold (`np.quantile(..., 0.95)`).
     - Surrogate calibration and real measured vs. predicted error auditing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy.stats import pearsonr, spearmanr, ttest_rel, wilcoxon

from evanthea.data.schemas import DatasetSplitManifest, Mutation, ProteinRecord, VariantRecord
from evanthea.orchestrator import (
    AlgorithmMode,
    EvolutionExperimentReport,
    EvolutionOrchestrator,
    OrchestratorConfig,
)
from evanthea.predictors.closed_loop_plm import LandscapeSurrogate
from evanthea.protein.sequence import compute_sequence_hash
from evanthea.structure.evaluator import StructuralValidator
from evanthea.structure.schema import EvidenceType

logger = logging.getLogger(__name__)


@dataclass
class BlindPartitionManifest:
    """Strict mutation-order blind dataset split ensuring zero multi-mutant or replicate leakage."""

    dataset_id: str
    train_single_variants: List[VariantRecord]
    val_single_variants: List[VariantRecord]
    withheld_multi_variants: List[VariantRecord]
    best_single_experimental_score: float
    withheld_multi_q95_threshold: float
    withheld_multi_max_score: float
    split_manifest: Optional[DatasetSplitManifest] = None
    duplicate_single_records_collapsed: int = 0
    duplicate_multi_records_collapsed: int = 0


@dataclass
class AlgorithmBenchmarkStats:
    """Multi-seed paired statistical benchmark metrics across frozen exact-match evaluations."""

    target_protein: str
    search_mode: str
    surrogate_name: str
    algorithm: str
    n_seeds: int
    budget_evaluations: int
    predicted_top10_mean: float
    exact_measured_archive_fraction: float
    measured_top1_mean: Optional[float]
    measured_top1_ci95: Optional[float]
    measured_archive_mean: Optional[float]
    measured_archive_ci95: Optional[float]
    surrogate_error_on_measured_mean: Optional[float]
    screen_pass_rate_mean: float
    memory_evaluations_saved_mean: float
    top5pct_measured_hit_rate: float
    beats_best_single_rate: float
    hypervolume_mean: float
    hypervolume_ci95: float
    p_value_paired_raw: Optional[float]
    p_value_holm_corrected: Optional[float]
    wilcoxon_p_value: Optional[float]
    paired_cohens_dz: Optional[float]
    comparison_scope: str = "unconditional_all_measured"


@dataclass
class CalibrationAndExploitationAudit:
    """Scientific audit of surrogate calibration on held-out single AND blind multi-mutants."""

    target_protein: str
    surrogate_name: str
    n_val_single: int
    n_blind_multi_test: int
    val_single_spearman: float
    blind_multi_spearman: float
    blind_multi_pearson: float
    uncertainty_error_spearman: float
    expected_calibration_error: float


def canonical_mutation_key(mutations: Sequence[Mutation]) -> str:
    """Canonical sorted mutation key identifying an amino acid variant independent of string order."""
    if not mutations:
        return "WT"
    sorted_m = sorted(mutations, key=lambda m: (m.position_1based, m.mut_residue))
    return ":".join(f"{m.ref_residue}{m.position_1based}{m.mut_residue}" for m in sorted_m)


def _group_replicates_by_variant(
    variants: Sequence[VariantRecord],
) -> Tuple[List[VariantRecord], int]:
    """Groups replicate/duplicate measurements sharing identical canonical mutation key & sequence hash.

    Aggregates replicate raw_scores by arithmetic mean so identical variants/replicates can NEVER
    be split across training, validation, and test partitions.
    """
    groups: Dict[str, List[VariantRecord]] = {}
    for v in variants:
        if v.raw_score is None or math.isnan(float(v.raw_score)):
            continue
        key = canonical_mutation_key(v.mutations)
        groups.setdefault(key, []).append(v)

    collapsed = 0
    unique_vars: List[VariantRecord] = []
    for key, recs in groups.items():
        if len(recs) == 1:
            unique_vars.append(recs[0])
        else:
            collapsed += len(recs) - 1
            mean_score = float(np.mean([float(r.raw_score) for r in recs if r.raw_score is not None]))
            base = recs[0]
            meta = dict(base.metadata)
            meta["replicate_count"] = len(recs)
            meta["replicate_raw_scores"] = [float(r.raw_score) for r in recs if r.raw_score is not None]
            unique_vars.append(
                base.model_copy(
                    update={
                        "raw_score": mean_score,
                        "metadata": meta,
                    }
                )
            )
    return unique_vars, collapsed


def create_locked_blind_order_partition(
    dataset_id: str,
    variants: Sequence[VariantRecord],
    val_fraction: float = 0.15,
    seed: int = 42,
) -> BlindPartitionManifest:
    """Partitions variants strictly by mutation order with replicate-aware grouping for Phase 9.2.

    - Replicates sharing the same canonical mutation key / sequence hash are grouped prior to splitting
      so replicate measurements can never cross train/val/test boundaries.
    - Train + Val contain ONLY wild-type and single mutants (`num_mutations <= 1`).
    - Held-out discovery ground truth contains ALL measured multi-mutants (`num_mutations >= 2`).
    - Emits a verifiable `DatasetSplitManifest` documenting zero key & sequence-hash overlap.
    """
    valid = [v for v in variants if v.raw_score is not None and not math.isnan(float(v.raw_score))]
    singles_raw = [v for v in valid if len(v.mutations) <= 1]
    multis_raw = [v for v in valid if len(v.mutations) >= 2]

    singles_or_wt, single_collapsed = _group_replicates_by_variant(singles_raw)
    multis, multi_collapsed = _group_replicates_by_variant(multis_raw)

    if not singles_or_wt or not multis:
        raise ValueError(
            f"Blind multi-mutant partition requires both order<=1 ({len(singles_or_wt)}) and order>=2 ({len(multis)}) variants."
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(singles_or_wt))
    n_val = max(1, int(round(len(singles_or_wt) * val_fraction)))
    val_vars = [singles_or_wt[i] for i in perm[:n_val]]
    train_vars = [singles_or_wt[i] for i in perm[n_val:]]

    # Strict leakage & replicate-isolation assertions
    assert all(len(v.mutations) <= 1 for v in train_vars)
    assert all(len(v.mutations) <= 1 for v in val_vars)
    assert all(len(v.mutations) >= 2 for v in multis)

    train_keys = {canonical_mutation_key(v.mutations) for v in train_vars}
    val_keys = {canonical_mutation_key(v.mutations) for v in val_vars}
    multi_keys = {canonical_mutation_key(v.mutations) for v in multis}
    train_hashes = {compute_sequence_hash(v.mutated_sequence) for v in train_vars}
    val_hashes = {compute_sequence_hash(v.mutated_sequence) for v in val_vars}
    multi_hashes = {compute_sequence_hash(v.mutated_sequence) for v in multis}

    assert len(train_keys & val_keys) == 0, "Replicate/key leakage between train and val!"
    assert len((train_keys | val_keys) & multi_keys) == 0, "Leakage between single-mutant pool and withheld multi-mutants!"
    assert len(train_hashes & val_hashes) == 0, "Sequence hash overlap between train and val!"
    assert len((train_hashes | val_hashes) & multi_hashes) == 0, "Sequence hash overlap with withheld multi-mutants!"

    single_scores = [float(v.raw_score) for v in singles_or_wt if v.raw_score is not None]
    multi_scores = [float(v.raw_score) for v in multis if v.raw_score is not None]

    manifest = DatasetSplitManifest(
        dataset_id=dataset_id,
        split_strategy="locked_blind_mutation_order_replicate_grouped",
        scientific_question="Can models trained solely on WT and replicate-grouped single mutants discover unseen multi-mutants evaluated by exact match?",
        seed=seed,
        train_variant_ids=[v.variant_id for v in train_vars],
        val_variant_ids=[v.variant_id for v in val_vars],
        test_variant_ids=[v.variant_id for v in multis],
        leakage_verification={
            "train_count": len(train_vars),
            "val_count": len(val_vars),
            "withheld_multi_count": len(multis),
            "duplicate_single_records_collapsed": single_collapsed,
            "duplicate_multi_records_collapsed": multi_collapsed,
            "train_val_key_overlap": 0,
            "train_val_hash_overlap": 0,
            "single_vs_multi_key_overlap": 0,
            "single_vs_multi_hash_overlap": 0,
        },
    )

    return BlindPartitionManifest(
        dataset_id=dataset_id,
        train_single_variants=train_vars,
        val_single_variants=val_vars,
        withheld_multi_variants=multis,
        best_single_experimental_score=float(np.max(single_scores)),
        withheld_multi_q95_threshold=float(np.quantile(multi_scores, 0.95)),
        withheld_multi_max_score=float(np.max(multi_scores)),
        split_manifest=manifest,
        duplicate_single_records_collapsed=single_collapsed,
        duplicate_multi_records_collapsed=multi_collapsed,
    )


class ExactMatchExperimentalEvaluator:
    """Independent post-hoc evaluator scoring frozen archives exclusively against exact measured variants.

    Guarantees:
      - Never estimates, extrapolates, or synthesizes a score when a candidate sequence is absent
        from the real experimental assay.
      - Any candidate lacking an exact sequence / canonical mutation match stays `"UNMEASURED"` (`None`).
    """

    def __init__(
        self,
        dataset_id: str,
        experimental_records: Sequence[VariantRecord] = (),
        fast_tuples: Optional[Sequence[Tuple[str, Optional[str], int, float]]] = None,
    ) -> None:
        self.dataset_id = dataset_id
        self._by_seq_hash: Dict[str, Tuple[float, int]] = {}
        self._by_mut_key: Dict[str, Tuple[float, int]] = {}

        for rec in experimental_records:
            if rec.raw_score is None or math.isnan(float(rec.raw_score)):
                continue
            val = float(rec.raw_score)
            order = len(rec.mutations)
            self._by_seq_hash[compute_sequence_hash(rec.mutated_sequence)] = (val, order)
            self._by_mut_key[canonical_mutation_key(rec.mutations)] = (val, order)

        if fast_tuples:
            for mut_key, seq_hash, order, val in fast_tuples:
                if math.isnan(float(val)):
                    continue
                self._by_mut_key[mut_key] = (float(val), int(order))
                if seq_hash is not None:
                    self._by_seq_hash[seq_hash] = (float(val), int(order))

    @property
    def total_measured_records(self) -> int:
        return len(self._by_mut_key)

    @staticmethod
    def canonicalize_mut_str(mut_str: str) -> str:
        if not mut_str or mut_str == "WT":
            return "WT"
        parts = [p.strip() for p in mut_str.split(":") if p.strip()]
        try:
            parts.sort(key=lambda p: (int(p[1:-1]), p[-1]))
        except Exception:
            parts.sort()
        return ":".join(parts)

    def lookup(self, sequence_hash: str, mutation_string: str) -> Optional[Tuple[float, int]]:
        hit = self._by_seq_hash.get(sequence_hash)
        if hit is not None:
            return hit
        return self._by_mut_key.get(self.canonicalize_mut_str(mutation_string))

    def evaluate_frozen_report(self, report: EvolutionExperimentReport) -> EvolutionExperimentReport:
        """Evaluates a frozen archive against actual experimental measurements without modifying search choices."""
        measured_vals: List[float] = []
        measured_cnt = 0
        unmeasured_cnt = 0

        for card in report.validated_candidate_archive:
            hit = self.lookup(card.sequence_hash, card.mutation_string)
            if hit is not None:
                score, order = hit
                card.experimental_measurement_status = "MEASURED"
                card.experimental_measured_fitness = float(score)
                card.experimental_dataset_id = self.dataset_id
                card.experimental_assay_order = int(order)
                card.evidence_tags["experimental_ground_truth"] = EvidenceType.EXPERIMENTAL.value
                measured_vals.append(float(score))
                measured_cnt += 1
            else:
                card.experimental_measurement_status = "UNMEASURED"
                card.experimental_measured_fitness = None
                card.experimental_dataset_id = None
                card.experimental_assay_order = None
                card.evidence_tags["experimental_ground_truth"] = EvidenceType.UNKNOWN.value
                unmeasured_cnt += 1

        report.measured_candidates_count = measured_cnt
        report.unmeasured_candidates_count = unmeasured_cnt
        report.best_measured_experimental_fitness = float(max(measured_vals)) if measured_vals else None
        report.mean_measured_archive_experimental_fitness = float(np.mean(measured_vals)) if measured_vals else None
        return report


@dataclass
class ExhaustiveDatasetAudit:
    """Exhaustive reference-residue, coordinate, and SHA-256 hash audit across every row of an assay."""

    dataset_id: str
    total_rows_scanned: int
    valid_rows: int
    reference_residue_mismatches: int
    out_of_bounds_errors: int
    invalid_residue_errors: int
    unique_single_variants: int
    unique_multi_variants: int
    duplicate_single_records_collapsed: int
    duplicate_multi_records_collapsed: int
    all_records_sequence_hashed: bool
    wildtype_length: int


def audit_and_index_dms_exhaustive(
    dataset_id: str,
    mutant_strings: Sequence[str],
    scores: Sequence[float],
    wildtype_sequence: str,
) -> Tuple[
    List[VariantRecord],
    List[Tuple[str, Optional[str], int, float]],
    ExhaustiveDatasetAudit,
]:
    """Exhaustively verifies every single DMS record against `wildtype_sequence` and computes SHA-256 hashes.

    Checks EVERY record (not a sample) for:
      - valid 1-based positions (`1 <= pos <= len(wt)`)
      - exact wild-type residue agreement (`wt[pos-1] == ref_aa`)
      - replicate/duplicate collapsing across both single (`order <= 1`) and multi (`order >= 2`) groups
      - full sequence SHA-256 hashing (`hashlib.sha256`) for every record in the assay
    """
    from evanthea.constants import STANDARD_AMINO_ACIDS
    from evanthea.protein.sequence import apply_mutations, parse_mutation_string

    wt_len = len(wildtype_sequence)
    valid_aa = STANDARD_AMINO_ACIDS
    ref_mismatches = 0
    oob_errors = 0
    invalid_aa_errors = 0
    valid_count = 0

    single_groups: Dict[str, Tuple[List[Mutation], List[float], str]] = {}
    multi_groups: Dict[str, Tuple[int, List[float], str]] = {}

    for raw_mut, raw_sc in zip(mutant_strings, scores):
        if raw_sc is None or math.isnan(float(raw_sc)):
            continue
        m_str = str(raw_mut).strip()
        if not m_str or m_str.upper() == "WT":
            continue
        parts = m_str.split(":")
        muts_parsed: List[Mutation] = []
        seq_chars = list(wildtype_sequence)
        bad = False

        for part in parts:
            ref_aa = part[0].upper()
            mut_aa = part[-1].upper()
            try:
                pos_1b = int(part[1:-1])
            except ValueError:
                invalid_aa_errors += 1
                bad = True
                break
            if pos_1b < 1 or pos_1b > wt_len:
                oob_errors += 1
                bad = True
                break
            if ref_aa not in valid_aa or mut_aa not in valid_aa or ref_aa == mut_aa:
                invalid_aa_errors += 1
                bad = True
                break
            if wildtype_sequence[pos_1b - 1] != ref_aa:
                ref_mismatches += 1
                bad = True
                break
            seq_chars[pos_1b - 1] = mut_aa
            muts_parsed.append(Mutation(position_1based=pos_1b, ref_residue=ref_aa, mut_residue=mut_aa))

        if bad:
            continue

        valid_count += 1
        mut_seq = "".join(seq_chars)
        seq_hash = hashlib.sha256(mut_seq.encode("utf-8")).hexdigest()
        sorted_parts = sorted(
            [f"{m.ref_residue}{m.position_1based}{m.mut_residue}" for m in muts_parsed],
            key=lambda p: (int(p[1:-1]), p[-1]),
        )
        c_key = ":".join(sorted_parts)

        if len(muts_parsed) <= 1:
            if c_key not in single_groups:
                single_groups[c_key] = (muts_parsed, [float(raw_sc)], mut_seq)
            else:
                single_groups[c_key][1].append(float(raw_sc))
        else:
            if c_key not in multi_groups:
                multi_groups[c_key] = (len(muts_parsed), [float(raw_sc)], seq_hash)
            else:
                multi_groups[c_key][1].append(float(raw_sc))

    single_records: List[VariantRecord] = []
    single_collapsed = 0
    for c_key, (muts, sc_list, mut_seq) in single_groups.items():
        if len(sc_list) > 1:
            single_collapsed += len(sc_list) - 1
        single_records.append(
            VariantRecord(
                variant_id=f"{dataset_id}_{c_key}",
                protein_id=dataset_id,
                mutations=muts,
                mutated_sequence=mut_seq,
                raw_score=float(np.mean(sc_list)),
                is_wildtype=(len(muts) == 0),
                num_mutations=len(muts),
                metadata={"replicate_count": len(sc_list)},
            )
        )

    multi_fast_tuples: List[Tuple[str, Optional[str], int, float]] = []
    multi_collapsed = 0
    for c_key, (order, sc_list, seq_hash) in multi_groups.items():
        if len(sc_list) > 1:
            multi_collapsed += len(sc_list) - 1
        multi_fast_tuples.append((c_key, seq_hash, order, float(np.mean(sc_list))))

    audit = ExhaustiveDatasetAudit(
        dataset_id=dataset_id,
        total_rows_scanned=len(mutant_strings),
        valid_rows=valid_count,
        reference_residue_mismatches=ref_mismatches,
        out_of_bounds_errors=oob_errors,
        invalid_residue_errors=invalid_aa_errors,
        unique_single_variants=len(single_records),
        unique_multi_variants=len(multi_fast_tuples),
        duplicate_single_records_collapsed=single_collapsed,
        duplicate_multi_records_collapsed=multi_collapsed,
        all_records_sequence_hashed=True,
        wildtype_length=wt_len,
    )
    return single_records, multi_fast_tuples, audit


def compute_ci95(values: Sequence[float]) -> Tuple[float, float]:
    """Returns (mean, 95% confidence interval half-width) across random seeds."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) <= 1:
        return float(np.mean(arr)) if len(arr) == 1 else 0.0, 0.0
    mean = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / math.sqrt(len(arr)))
    return mean, 1.96 * se


def apply_holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Applies Holm-Bonferroni step-down family-wise error rate correction across hypotheses."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    corrected = [1.0] * m
    running_max = 0.0
    for rank_idx, (orig_idx, p_val) in enumerate(indexed):
        adj = min(1.0, p_val * (m - rank_idx))
        running_max = max(running_max, adj)
        corrected[orig_idx] = running_max
    return corrected


def audit_surrogate_calibration(
    target_name: str,
    surrogate: LandscapeSurrogate,
    val_single_variants: Sequence[VariantRecord],
    blind_multi_variants: Sequence[VariantRecord],
    max_eval_samples: int = 1200,
) -> CalibrationAndExploitationAudit:
    """Evaluates surrogate calibration strictly on held-out singles AND unseen blind multi-mutants."""
    def _eval_split(vars_seq: Sequence[VariantRecord]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        valid = [v for v in vars_seq if v.raw_score is not None and not math.isnan(float(v.raw_score))]
        if len(valid) > max_eval_samples:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(valid), size=max_eval_samples, replace=False)
            valid = [valid[int(i)] for i in idx]
        items = [(v.mutated_sequence, v.mutations) for v in valid]
        preds, uncs = surrogate.predict_batch_with_uncertainty(items)
        trues = np.array([float(v.raw_score) for v in valid], dtype=np.float64)
        return preds, uncs, trues

    val_p, _, val_t = _eval_split(val_single_variants)
    val_rho = float(spearmanr(val_p, val_t)[0]) if len(val_t) > 2 else 0.0

    preds_arr, uncs_arr, trues_arr = _eval_split(blind_multi_variants)
    errs_arr = np.abs(preds_arr - trues_arr)

    rho = float(spearmanr(preds_arr, trues_arr)[0]) if len(trues_arr) > 2 else 0.0
    r_val = float(pearsonr(preds_arr, trues_arr)[0]) if len(trues_arr) > 2 else 0.0
    unc_rho = float(spearmanr(uncs_arr, errs_arr)[0]) if len(trues_arr) > 2 and np.std(uncs_arr) > 1e-12 else 0.0

    # Expected Calibration Error (ECE) across uncertainty quantiles
    quantiles = np.linspace(0.0, 1.0, 6)
    bins = np.quantile(uncs_arr, quantiles)
    ece_acc = 0.0
    for b_idx in range(5):
        mask = (uncs_arr >= bins[b_idx]) & (uncs_arr <= bins[b_idx + 1])
        if np.any(mask):
            bin_weight = float(np.mean(mask))
            mean_sigma = float(np.mean(uncs_arr[mask]))
            rmse_bin = float(np.sqrt(np.mean(errs_arr[mask] ** 2)))
            ece_acc += bin_weight * abs(mean_sigma - rmse_bin) / max(surrogate.score_std, 1e-4)

    return CalibrationAndExploitationAudit(
        target_protein=target_name,
        surrogate_name=getattr(surrogate, "model_description", type(surrogate).__name__),
        n_val_single=len(val_t),
        n_blind_multi_test=len(trues_arr),
        val_single_spearman=0.0 if np.isnan(val_rho) else val_rho,
        blind_multi_spearman=0.0 if np.isnan(rho) else rho,
        blind_multi_pearson=0.0 if np.isnan(r_val) else r_val,
        uncertainty_error_spearman=0.0 if np.isnan(unc_rho) else unc_rho,
        expected_calibration_error=float(ece_acc),
    )


def run_multi_seed_verification_on_target(
    protein: ProteinRecord,
    surrogate: LandscapeSurrogate,
    structural_validator: StructuralValidator,
    exact_evaluator: ExactMatchExperimentalEvaluator,
    withheld_multi_q95_threshold: float,
    best_single_score: float,
    allowed_positions_1based: Sequence[int],
    seeds: Sequence[int] = (42, 101, 202, 303, 404),
    budget_evaluations: int = 180,
    population_size: int = 20,
    max_generations: int = 9,
    max_mutations_per_variant: int = 2,
    candidate_library: Optional[Sequence[Tuple[str, List[Mutation]]]] = None,
    algorithms: Sequence[AlgorithmMode] = ("random", "greedy", "ga", "nsga2", "ppo", "adaptive_closed_loop"),
    frozen_archive_dir: Optional[Union[Path, str]] = None,
    evaluated_archive_dir: Optional[Union[Path, str]] = None,
    collect_unmeasured_pool: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[AlgorithmBenchmarkStats], Dict[str, EvolutionExperimentReport]]:
    """Benchmarks optimization algorithms across paired seeds, freezes archives, and scores exact experimental matches."""
    import json

    raw_runs: Dict[str, List[EvolutionExperimentReport]] = {a: [] for a in algorithms}
    representative_reports: Dict[str, EvolutionExperimentReport] = {}
    search_mode = "blind_library_screening" if candidate_library is not None else "unconstrained_de_novo"
    surrogate_name = getattr(surrogate, "model_description", type(surrogate).__name__)
    frozen_dir = Path(frozen_archive_dir) if frozen_archive_dir is not None else None
    eval_dir = Path(evaluated_archive_dir) if evaluated_archive_dir is not None else None
    if frozen_dir:
        frozen_dir.mkdir(parents=True, exist_ok=True)
    if eval_dir:
        eval_dir.mkdir(parents=True, exist_ok=True)

    for algo in algorithms:
        frozen_algo_bundle: List[Dict[str, Any]] = []
        eval_algo_bundle: List[Dict[str, Any]] = []
        for s in seeds:
            cfg = OrchestratorConfig(
                protein_id=protein.id,
                algorithm=algo,
                population_size=population_size,
                max_generations=max_generations,
                max_evaluations=budget_evaluations,
                max_mutations_per_variant=max_mutations_per_variant,
                top_k_structural_validation=10,
                seed=s,
            )
            orch = EvolutionOrchestrator(
                protein=protein,
                surrogate=surrogate,
                config=cfg,
                structural_validator=structural_validator,
                allowed_positions_1based=allowed_positions_1based,
                candidate_library=candidate_library,
            )
            # 1. Run search & freeze candidate archive strictly BEFORE exact-match evaluation
            frozen_rep = orch.run()
            if frozen_dir:
                frozen_algo_bundle.append(frozen_rep.to_dict())

            # 2. Evaluate frozen archive independently against exact real experimental measurements
            evaluated_rep = exact_evaluator.evaluate_frozen_report(frozen_rep)
            if eval_dir:
                eval_algo_bundle.append(evaluated_rep.to_dict())

            if collect_unmeasured_pool is not None:
                for card in evaluated_rep.validated_candidate_archive:
                    if card.experimental_measurement_status == "UNMEASURED":
                        collect_unmeasured_pool.append({
                            "protein_id": protein.id,
                            "algorithm": algo,
                            "seed": s,
                            "mutation_string": card.mutation_string,
                            "num_mutations": card.num_mutations,
                            "sequence": card.sequence,
                            "sequence_hash": card.sequence_hash,
                            "predicted_fitness": card.predicted_fitness,
                            "epistemic_uncertainty": card.epistemic_uncertainty,
                            "uncertainty_adjusted_fitness": card.uncertainty_adjusted_fitness,
                            "plm_naturalness_score": card.plm_naturalness_score,
                            "structural_verdict": card.structural_verdict,
                            "coordinate_atom_scope": card.coordinate_atom_scope,
                            "rmsd_to_reference": card.rmsd_to_reference,
                            "clash_count": card.clash_count,
                        })

            raw_runs[algo].append(evaluated_rep)
            if s == seeds[0]:
                representative_reports[algo] = evaluated_rep

        if frozen_dir:
            with open(frozen_dir / f"{protein.id}_{search_mode}_{algo}_frozen.json", "w", encoding="utf-8") as f:
                json.dump(frozen_algo_bundle, f, indent=2)
        if eval_dir:
            with open(eval_dir / f"{protein.id}_{search_mode}_{algo}_evaluated.json", "w", encoding="utf-8") as f:
                json.dump(eval_algo_bundle, f, indent=2)

        logger.info(
            f"[{protein.id} | {search_mode}] Finished {algo} ({len(seeds)} seeds): "
            f"measured_cnt={sum(r.measured_candidates_count for r in raw_runs[algo])}/"
            f"{sum(len(r.validated_candidate_archive) for r in raw_runs[algo])}"
        )

    # Compute seed-paired experimental tests ONLY across seeds where both algorithms have real measured matches
    adaptive_key = "adaptive_closed_loop" if "adaptive_closed_loop" in raw_runs else algorithms[-1]
    adaptive_meas_by_seed = [r.mean_measured_archive_experimental_fitness for r in raw_runs[adaptive_key]]

    baseline_algos = [a for a in algorithms if a != adaptive_key]
    raw_p_map: Dict[str, Optional[float]] = {}
    wilcoxon_p_map: Dict[str, Optional[float]] = {}
    dz_map: Dict[str, Optional[float]] = {}
    testable_baselines: List[str] = []

    for algo in baseline_algos:
        algo_meas_by_seed = [r.mean_measured_archive_experimental_fitness for r in raw_runs[algo]]
        paired_pairs = [
            (float(a_val), float(b_val))
            for a_val, b_val in zip(adaptive_meas_by_seed, algo_meas_by_seed)
            if a_val is not None and b_val is not None
        ]
        if len(paired_pairs) < 3:
            raw_p_map[algo] = None
            wilcoxon_p_map[algo] = None
            dz_map[algo] = None
            continue

        a_arr = np.array([p[0] for p in paired_pairs], dtype=np.float64)
        b_arr = np.array([p[1] for p in paired_pairs], dtype=np.float64)
        diffs = a_arr - b_arr
        diff_std = float(np.std(diffs, ddof=1))
        testable_baselines.append(algo)
        if diff_std > 1e-12:
            _, p_raw = ttest_rel(a_arr, b_arr, alternative="two-sided")
            raw_p_map[algo] = 1.0 if np.isnan(p_raw) else float(p_raw)
            dz_map[algo] = float(np.mean(diffs) / diff_std)
            try:
                if np.any(np.abs(diffs) > 1e-12):
                    _, w_p = wilcoxon(diffs, zero_method="wilcox")
                    wilcoxon_p_map[algo] = float(w_p) if not np.isnan(w_p) else None
                else:
                    wilcoxon_p_map[algo] = 1.0
            except Exception:
                wilcoxon_p_map[algo] = None
        else:
            raw_p_map[algo] = 1.0
            dz_map[algo] = 0.0
            wilcoxon_p_map[algo] = 1.0

    holm_map: Dict[str, Optional[float]] = {a: None for a in baseline_algos}
    if testable_baselines:
        valid_p_list = [float(raw_p_map[a]) for a in testable_baselines if raw_p_map[a] is not None]
        for a, h in zip(testable_baselines, apply_holm_bonferroni(valid_p_list)):
            holm_map[a] = h

    stats_list: List[AlgorithmBenchmarkStats] = []
    for algo in algorithms:
        reps = raw_runs[algo]
        hv_vals = [float(r.final_hypervolume) for r in reps]
        struct_vals = [float(r.structural_pass_rate) for r in reps]
        mem_saved = [float(r.memory_evaluations_saved) for r in reps]
        pred_top10 = [
            float(np.mean([c.predicted_fitness for c in r.validated_candidate_archive]))
            if r.validated_candidate_archive
            else 0.0
            for r in reps
        ]

        measured_fracs = [
            float(r.measured_candidates_count) / max(len(r.validated_candidate_archive), 1)
            for r in reps
        ]
        top1_meas = [r.best_measured_experimental_fitness for r in reps if r.best_measured_experimental_fitness is not None]
        arch_meas = [
            r.mean_measured_archive_experimental_fitness
            for r in reps
            if r.mean_measured_archive_experimental_fitness is not None
        ]

        # Surrogate error evaluated strictly on measured exact-match variants
        seed_errors = []
        top5_hits = []
        beat_single_hits = []
        for r in reps:
            top_cards = r.validated_candidate_archive
            if not top_cards:
                top5_hits.append(0.0)
                beat_single_hits.append(0.0)
                continue
            errs = [
                abs(c.predicted_fitness - c.experimental_measured_fitness)
                for c in top_cards
                if c.experimental_measured_fitness is not None
            ]
            if errs:
                seed_errors.append(float(np.mean(errs)))
            n_top5 = sum(
                1
                for c in top_cards
                if c.experimental_measured_fitness is not None
                and c.experimental_measured_fitness >= withheld_multi_q95_threshold
                and c.is_structurally_viable
            )
            n_beat_single = sum(
                1
                for c in top_cards
                if c.experimental_measured_fitness is not None
                and c.experimental_measured_fitness > best_single_score
            )
            top5_hits.append(float(n_top5) / len(top_cards))
            beat_single_hits.append(float(n_beat_single) / len(top_cards))

        t1_mean, t1_ci = compute_ci95(top1_meas) if top1_meas else (None, None)
        arch_mean, arch_ci = compute_ci95(arch_meas) if arch_meas else (None, None)
        hv_mean, hv_ci = compute_ci95(hv_vals)

        p_raw = 1.0 if algo == adaptive_key else raw_p_map[algo]
        p_holm = 1.0 if algo == adaptive_key else holm_map[algo]
        cov_mean = float(np.mean(measured_fracs))
        adap_cov_mean = float(
            np.mean([
                float(r.measured_candidates_count) / max(len(r.validated_candidate_archive), 1)
                for r in raw_runs[adaptive_key]
            ])
        )
        if cov_mean >= 0.999 and adap_cov_mean >= 0.999:
            comp_scope = "unconditional_100pct_measured"
        elif cov_mean == 0.0 or adap_cov_mean == 0.0:
            comp_scope = "unmeasured_no_comparison"
        else:
            comp_scope = f"conditional_partial_coverage ({cov_mean*100:.0f}% vs {adap_cov_mean*100:.0f}%)"

        stats_list.append(
            AlgorithmBenchmarkStats(
                target_protein=protein.id,
                search_mode=search_mode,
                surrogate_name=surrogate_name,
                algorithm=algo,
                n_seeds=len(seeds),
                budget_evaluations=budget_evaluations,
                predicted_top10_mean=float(np.mean(pred_top10)),
                exact_measured_archive_fraction=cov_mean,
                measured_top1_mean=t1_mean,
                measured_top1_ci95=t1_ci,
                measured_archive_mean=arch_mean,
                measured_archive_ci95=arch_ci,
                surrogate_error_on_measured_mean=float(np.mean(seed_errors)) if seed_errors else None,
                screen_pass_rate_mean=float(np.mean(struct_vals)),
                memory_evaluations_saved_mean=float(np.mean(mem_saved)),
                top5pct_measured_hit_rate=float(np.mean(top5_hits)),
                beats_best_single_rate=float(np.mean(beat_single_hits)),
                hypervolume_mean=hv_mean,
                hypervolume_ci95=hv_ci,
                p_value_paired_raw=p_raw,
                p_value_holm_corrected=p_holm,
                wilcoxon_p_value=1.0 if algo == adaptive_key else wilcoxon_p_map[algo],
                paired_cohens_dz=0.0 if algo == adaptive_key else dz_map[algo],
                comparison_scope=comp_scope,
            )
        )

    return stats_list, representative_reports
