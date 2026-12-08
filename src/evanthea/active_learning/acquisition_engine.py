"""Phase 16.5 & 16.7 Active Learning Acquisition Engine with Immutable Hindsight-Leakage Guard."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
from pydantic import BaseModel, Field

from evanthea.data.schemas import Mutation
from evanthea.protein.sequence import compute_sequence_hash
from evanthea.uncertainty.aggregation import MultiSourceUncertaintyAggregator
from evanthea.uncertainty.schemas import MultiSourceUncertaintyReport
from evanthea.active_learning.acquisition import AcquisitionStrategyName, score_candidate_acquisition
from evanthea.active_learning.scheduler import AdaptiveEvaluationScheduler
from evanthea.active_learning.selection import BatchDiversitySelector


class AcquisitionDecisionRecord(BaseModel):
    """Frozen pre-evaluation decision record (MUST NEVER contain post-evaluation outcomes)."""

    decision_id: str
    round_index: int
    variant_id: str
    sequence_hash: str
    strategy_name: AcquisitionStrategyName
    predicted_mean: float
    calibrated_std: float
    overall_epistemic_score: float
    out_of_distribution: bool
    acquisition_score: float
    estimated_cost_units: float
    uncertainty_vector: Dict[str, Optional[float]] = Field(default_factory=dict)
    rationale: str
    decided_at_utc: str

    model_config = {"frozen": True}


class PostEvaluationOutcome(BaseModel):
    """Appended strictly AFTER oracle/experimental evaluation without altering decision records."""

    decision_id: str
    sequence_hash: str
    realized_score: float
    realized_abs_error: float
    standardized_residual: float
    observed_at_utc: str


class ActiveLearningAcquisitionEngine:
    """Selects informative, diverse, cost-aware batches and preserves strict temporal boundaries."""

    def __init__(
        self,
        aggregator: MultiSourceUncertaintyAggregator,
        strategy: AcquisitionStrategyName = "hybrid_ucal",
        diversity_weight: float = 0.25,
        ucb_beta: float = 1.5,
        seed: int = 42,
    ) -> None:
        self.aggregator = aggregator
        self.strategy: AcquisitionStrategyName = strategy
        self.selector = BatchDiversitySelector(diversity_weight=diversity_weight)
        self.ucb_beta = float(ucb_beta)
        self.rng = np.random.default_rng(seed + 1605)
        self.decisions: List[AcquisitionDecisionRecord] = []
        self.outcomes: List[PostEvaluationOutcome] = []
        self._decision_by_hash: Dict[str, AcquisitionDecisionRecord] = {}

    def score_pool(
        self,
        candidates: Sequence[Tuple[str, Sequence[Mutation], str]],
        best_incumbent: float,
        seen_sequences: Sequence[str],
        scheduler: Optional[AdaptiveEvaluationScheduler] = None,
        structural_plaus_by_hash: Optional[Dict[str, Optional[float]]] = None,
    ) -> Tuple[List[MultiSourceUncertaintyReport], List[float], List[float]]:
        """Scores candidate pool purely from decision-time knowledge."""
        b_frac = (
            float(scheduler.tracker.unique_candidates_evaluated / max(scheduler.stopper.max_unique_candidates, 1))
            if scheduler is not None
            else 0.0
        )
        reports: List[MultiSourceUncertaintyReport] = []
        acq_scores: List[float] = []
        costs: List[float] = []
        for seq, muts, vid in candidates:
            rep = self.aggregator.assess(muts, sequence=seq, variant_id=vid)
            sh = rep.sequence_hash
            st_avail = rep.source_status.get("structural_engine", "unavailable")
            est_cost = (
                scheduler.cost_model.estimate_candidate_cost(
                    use_cache_hit=bool(scheduler and sh in scheduler.evaluated_hashes),
                    use_plm=False,
                    use_structural_wt=(st_avail != "unavailable"),
                    use_structural_ensemble=(st_avail == "available"),
                )
                if scheduler is not None
                else 1.0
            )
            sp = structural_plaus_by_hash.get(sh) if structural_plaus_by_hash else None
            sc = score_candidate_acquisition(
                strategy=self.strategy,
                report=rep,
                sequence=seq,
                mutations=muts,
                best_incumbent=best_incumbent,
                score_std=self.aggregator.target_score_std,
                seen_sequences=seen_sequences,
                eval_cost=est_cost,
                structural_plausibility=sp,
                ucb_beta=self.ucb_beta,
                budget_fraction_used=b_frac,
                rng=self.rng,
            )
            reports.append(rep)
            acq_scores.append(sc)
            costs.append(est_cost)
        return reports, acq_scores, costs

    def select_batch(
        self,
        candidates: Sequence[Tuple[str, Sequence[Mutation], str]],
        evaluated_hashes: Set[str],
        batch_size: int,
        round_index: int,
        best_incumbent: float,
        seen_sequences: Sequence[str],
        scheduler: Optional[AdaptiveEvaluationScheduler] = None,
        structural_plaus_by_hash: Optional[Dict[str, Optional[float]]] = None,
    ) -> List[int]:
        """Selects deduplicated diverse batch and logs immutable pre-evaluation decision records."""
        if not candidates or batch_size <= 0:
            return []
        effective_k = scheduler.allowed_batch_size(batch_size) if scheduler is not None else batch_size
        if effective_k <= 0:
            return []

        reports, acq_scores, costs = self.score_pool(
            candidates=candidates,
            best_incumbent=best_incumbent,
            seen_sequences=seen_sequences,
            scheduler=scheduler,
            structural_plaus_by_hash=structural_plaus_by_hash,
        )
        c_idx = list(range(len(candidates)))
        c_seqs = [c[0] for c in candidates]
        c_hashes = [r.sequence_hash for r in reports]
        chosen = self.selector.select_batch(
            candidate_indices=c_idx,
            candidate_sequences=c_seqs,
            candidate_hashes=c_hashes,
            acquisition_scores=acq_scores,
            evaluated_hashes=evaluated_hashes,
            batch_size=effective_k,
        )

        now_s = datetime.now(timezone.utc).isoformat()
        for ci in chosen:
            rep = reports[ci]
            d_id = f"r{round_index}_{rep.variant_id}_{len(self.decisions)}"
            rec = AcquisitionDecisionRecord(
                decision_id=d_id,
                round_index=round_index,
                variant_id=rep.variant_id,
                sequence_hash=rep.sequence_hash,
                strategy_name=self.strategy,
                predicted_mean=rep.calibrated_mean,
                calibrated_std=rep.calibrated_std,
                overall_epistemic_score=rep.overall_epistemic_score,
                out_of_distribution=rep.out_of_distribution,
                acquisition_score=float(acq_scores[ci]),
                estimated_cost_units=float(costs[ci]),
                uncertainty_vector={str(k): v for k, v in rep.uncertainty_vector.items()},
                rationale=f"{self.strategy}: acq={acq_scores[ci]:.4f}, epi={rep.overall_epistemic_score:.3f}, ood={rep.out_of_distribution}",
                decided_at_utc=now_s,
            )
            self.decisions.append(rec)
            self._decision_by_hash[rep.sequence_hash] = rec
        return chosen

    def record_individual_decision(
        self,
        variant_id: str,
        sequence: str,
        mutations: Sequence[Mutation],
        round_index: int,
        best_incumbent: float,
        budget_fraction_used: float = 0.0,
        est_cost: float = 1.0,
    ) -> AcquisitionDecisionRecord:
        """Records an immutable pre-evaluation decision record for a single proposed candidate."""
        sh = compute_sequence_hash(sequence)
        existing = self._decision_by_hash.get(sh)
        if existing is not None:
            return existing
        rep = self.aggregator.assess(mutations, sequence=sequence, variant_id=variant_id)
        det_rng = np.random.default_rng(int(sh[:8], 16))
        sc = score_candidate_acquisition(
            strategy=self.strategy,
            report=rep,
            sequence=sequence,
            mutations=mutations,
            best_incumbent=best_incumbent,
            score_std=self.aggregator.target_score_std,
            seen_sequences=(),
            eval_cost=est_cost,
            ucb_beta=self.ucb_beta,
            budget_fraction_used=budget_fraction_used,
            rng=det_rng,
        )
        d_id = f"r{round_index}_{variant_id}_{len(self.decisions)}"
        rec = AcquisitionDecisionRecord(
            decision_id=d_id,
            round_index=round_index,
            variant_id=variant_id,
            sequence_hash=sh,
            strategy_name=self.strategy,
            predicted_mean=rep.calibrated_mean,
            calibrated_std=rep.calibrated_std,
            overall_epistemic_score=rep.overall_epistemic_score,
            out_of_distribution=rep.out_of_distribution,
            acquisition_score=float(sc),
            estimated_cost_units=float(est_cost),
            uncertainty_vector={str(k): v for k, v in rep.uncertainty_vector.items()},
            rationale=f"{self.strategy}: acq={sc:.4f}, epi={rep.overall_epistemic_score:.3f}, ood={rep.out_of_distribution}",
            decided_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        self.decisions.append(rec)
        self._decision_by_hash[sh] = rec
        return rec

    def record_post_evaluation(self, sequence: str, realized_score: float, sequence_hash: Optional[str] = None) -> Optional[PostEvaluationOutcome]:
        """Logs realized score strictly AFTER decision; never alters historical AcquisitionDecisionRecord."""
        if not self._decision_by_hash:
            return None
        sh = sequence_hash or compute_sequence_hash(sequence)
        dec = self._decision_by_hash.get(sh)
        if dec is None:
            return None
        abs_err = float(abs(realized_score - dec.predicted_mean))
        std_res = float(abs_err / max(dec.calibrated_std, 1e-5))
        out = PostEvaluationOutcome(
            decision_id=dec.decision_id,
            sequence_hash=sh,
            realized_score=float(realized_score),
            realized_abs_error=abs_err,
            standardized_residual=std_res,
            observed_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        self.outcomes.append(out)
        return out
