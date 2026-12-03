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

from dataclasses import dataclass
import logging
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import pearsonr, spearmanr, ttest_rel, wilcoxon

from evanthea.data.schemas import Mutation, ProteinRecord, VariantRecord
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
    """Strict mutation-order blind dataset split ensuring zero multi-mutant leakage into training."""

    dataset_id: str
    train_single_variants: List[VariantRecord]
    val_single_variants: List[VariantRecord]
    withheld_multi_variants: List[VariantRecord]
    best_single_experimental_score: float
    withheld_multi_q95_threshold: float
    withheld_multi_max_score: float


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


def create_locked_blind_order_partition(
    dataset_id: str,
    variants: Sequence[VariantRecord],
    val_fraction: float = 0.15,
    seed: int = 42,
) -> BlindPartitionManifest:
    """Partitions variants strictly by mutation order for Phase 9.1 blind multi-mutant discovery.

    - Train + Val contain ONLY wild-type and single mutants (`num_mutations <= 1`).
    - Held-out discovery ground truth contains ALL measured multi-mutants (`num_mutations >= 2`).
    """
    valid = [v for v in variants if v.raw_score is not None and not math.isnan(float(v.raw_score))]
    singles_or_wt = [v for v in valid if len(v.mutations) <= 1]
    multis = [v for v in valid if len(v.mutations) >= 2]

    if not singles_or_wt or not multis:
        raise ValueError(
            f"Blind multi-mutant partition requires both order<=1 ({len(singles_or_wt)}) and order>=2 ({len(multis)}) variants."
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(singles_or_wt))
    n_val = max(1, int(round(len(singles_or_wt) * val_fraction)))
    val_vars = [singles_or_wt[i] for i in perm[:n_val]]
    train_vars = [singles_or_wt[i] for i in perm[n_val:]]

    # Strict leakage assertions
    assert all(len(v.mutations) <= 1 for v in train_vars)
    assert all(len(v.mutations) <= 1 for v in val_vars)
    assert all(len(v.mutations) >= 2 for v in multis)
    train_keys = {canonical_mutation_key(v.mutations) for v in train_vars + val_vars}
    multi_keys = {canonical_mutation_key(v.mutations) for v in multis}
    assert len(train_keys.intersection(multi_keys)) == 0, "Leakage between single-mutant pool and withheld multi-mutants!"

    single_scores = [float(v.raw_score) for v in singles_or_wt if v.raw_score is not None]
    multi_scores = [float(v.raw_score) for v in multis if v.raw_score is not None]

    return BlindPartitionManifest(
        dataset_id=dataset_id,
        train_single_variants=train_vars,
        val_single_variants=val_vars,
        withheld_multi_variants=multis,
        best_single_experimental_score=float(np.max(single_scores)),
        withheld_multi_q95_threshold=float(np.quantile(multi_scores, 0.95)),
        withheld_multi_max_score=float(np.max(multi_scores)),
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
) -> Tuple[List[AlgorithmBenchmarkStats], Dict[str, EvolutionExperimentReport]]:
    """Benchmarks optimization algorithms across paired seeds, freezes archives, and scores exact experimental matches."""
    raw_runs: Dict[str, List[EvolutionExperimentReport]] = {a: [] for a in algorithms}
    representative_reports: Dict[str, EvolutionExperimentReport] = {}
    search_mode = "blind_library_screening" if candidate_library is not None else "unconstrained_de_novo"
    surrogate_name = getattr(surrogate, "model_description", type(surrogate).__name__)

    for algo in algorithms:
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
            # 1. Run search & freeze candidate archive strictly using surrogate/PLM/structural screen
            frozen_rep = orch.run()
            # 2. Evaluate frozen archive independently against exact real experimental measurements
            evaluated_rep = exact_evaluator.evaluate_frozen_report(frozen_rep)
            raw_runs[algo].append(evaluated_rep)
            if s == seeds[0]:
                representative_reports[algo] = evaluated_rep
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

        stats_list.append(
            AlgorithmBenchmarkStats(
                target_protein=protein.id,
                search_mode=search_mode,
                surrogate_name=surrogate_name,
                algorithm=algo,
                n_seeds=len(seeds),
                budget_evaluations=budget_evaluations,
                predicted_top10_mean=float(np.mean(pred_top10)),
                exact_measured_archive_fraction=float(np.mean(measured_fracs)),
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
                p_value_paired_raw=1.0 if algo == adaptive_key else raw_p_map[algo],
                p_value_holm_corrected=1.0 if algo == adaptive_key else holm_map[algo],
                wilcoxon_p_value=1.0 if algo == adaptive_key else wilcoxon_p_map[algo],
                paired_cohens_dz=0.0 if algo == adaptive_key else dz_map[algo],
            )
        )

    return stats_list, representative_reports
