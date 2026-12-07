"""Phase 16.1 Committee Disagreement & Applicability-Domain Assessment."""

from __future__ import annotations

from typing import Iterable, Sequence, Set, Tuple
import numpy as np

from evanthea.data.schemas import Mutation


def compute_committee_disagreement(member_preds: Sequence[float]) -> Tuple[float, float, float]:
    """Returns (mean, std_disagreement, iqr_disagreement) over a committee of predictors."""
    if not member_preds:
        return 0.0, 0.0, 0.0
    arr = np.asarray(member_preds, dtype=np.float64)
    if arr.size == 1:
        return float(arr[0]), 0.0, 0.0
    q75, q25 = np.percentile(arr, [75.0, 25.0])
    return float(np.mean(arr)), float(np.std(arr, ddof=1)), float(q75 - q25)


class ApplicabilityDomainAssessor:
    """Quantifies distributional OOD distance from training mutation/position/order support."""

    def __init__(
        self,
        observed_positions: Iterable[int],
        observed_substitutions: Iterable[Tuple[int, str]],
        max_train_order: int = 1,
    ) -> None:
        self.observed_positions: Set[int] = set(observed_positions)
        self.observed_substitutions: Set[Tuple[int, str]] = set(observed_substitutions)
        self.max_train_order: int = max(1, int(max_train_order))

    def assess(self, mutations: Sequence[Mutation]) -> Tuple[float, bool]:
        """Returns (ood_score in [0, 1.5], in_applicability_domain)."""
        if not mutations:
            return 0.0, True
        k = len(mutations)
        unseen_pos = sum(1 for m in mutations if m.position_1based not in self.observed_positions)
        unseen_sub = sum(1 for m in mutations if (m.position_1based, m.mut_residue) not in self.observed_substitutions)
        pos_frac = unseen_pos / k
        sub_frac = unseen_sub / k
        order_shift = max(0, k - self.max_train_order) / 3.0
        ood = float(np.clip(0.45 * pos_frac + 0.35 * sub_frac + 0.25 * order_shift, 0.0, 1.5))
        in_domain = bool(pos_frac < 0.5 and ood < 0.55)
        return ood, in_domain
