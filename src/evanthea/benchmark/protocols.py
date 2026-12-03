"""Phase 11.3 Standardized Split Engine with protocol-specific zero-leakage manifests."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

from evanthea.benchmark.dataset import BenchmarkDataset
from evanthea.benchmark.schemas import BenchmarkSplitManifest, SplitProtocolName
from evanthea.data.schemas import VariantRecord
from evanthea.prospective import compute_canonical_sha256
from evanthea.protein.sequence import apply_mutations, compute_sequence_hash, parse_mutation_string
from evanthea.verification import canonical_mutation_key


class UnsupportedProtocolError(ValueError):
    """Raised explicitly when a dataset does not support a requested split protocol."""


def _ids_sha256(ids: Sequence[str]) -> str:
    return compute_canonical_sha256(list(ids))


def _dedup_by_sequence_hash(records: Sequence[VariantRecord]) -> List[VariantRecord]:
    """Collapses exact duplicate sequences (keeping mean raw_score) so splits never leak duplicates."""
    groups: Dict[str, List[VariantRecord]] = {}
    for v in records:
        if v.raw_score is None or math.isnan(float(v.raw_score)):
            continue
        sh = compute_sequence_hash(v.mutated_sequence)
        groups.setdefault(sh, []).append(v)

    deduped: List[VariantRecord] = []
    for sh, recs in groups.items():
        if len(recs) == 1:
            deduped.append(recs[0])
        else:
            mean_sc = float(np.mean([float(r.raw_score) for r in recs if r.raw_score is not None]))
            base = recs[0]
            deduped.append(
                base.model_copy(
                    update={
                        "raw_score": mean_sc,
                        "metadata": {**base.metadata, "replicate_count": len(recs), "sequence_hash": sh},
                    }
                )
            )
    return deduped


def _materialize_multi_sample(
    dataset: BenchmarkDataset,
    max_test_multis: Optional[int],
    seed: int,
) -> List[VariantRecord]:
    """Materializes held-out multi-mutant records (sampling deterministically only when dataset > 60k like GB1)."""
    if dataset.assay_metadata.get("materialized_all_multis", False) or not dataset.multi_tuples:
        return [v for v in dataset.records if v.num_mutations >= 2 and v.raw_score is not None]

    wt_seq = dataset.protein.wildtype_sequence
    tuples = dataset.multi_tuples
    if max_test_multis is not None and len(tuples) > max_test_multis:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(tuples), size=max_test_multis, replace=False)
        chosen = [tuples[int(i)] for i in sorted(idx)]
    else:
        chosen = list(tuples)

    out: List[VariantRecord] = []
    for c_key, seq_hash, _, sc in chosen:
        muts = parse_mutation_string(c_key)
        seq = apply_mutations(wt_seq, muts)
        out.append(
            VariantRecord(
                variant_id=f"{dataset.dataset_id}_{c_key}",
                protein_id=dataset.dataset_id,
                mutations=muts,
                mutated_sequence=seq,
                raw_score=float(sc),
                score_metric_name=dataset.entry.score_semantics.score_column,
                is_wildtype=False,
                num_mutations=len(muts),
                metadata={"sequence_hash": seq_hash},
            )
        )
    return out


def generate_standardized_split(
    dataset: BenchmarkDataset,
    protocol: SplitProtocolName,
    seed: int = 42,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    max_test_multis: Optional[int] = 10000,
) -> Tuple[List[VariantRecord], List[VariantRecord], List[VariantRecord], BenchmarkSplitManifest]:
    """Partitions BenchmarkDataset under a declared protocol with strict protocol-specific leakage verification."""
    if protocol not in dataset.entry.supported_split_protocols:
        raise UnsupportedProtocolError(
            f"Dataset '{dataset.dataset_id}' does not support protocol '{protocol}'. "
            f"Supported: {dataset.entry.supported_split_protocols}"
        )

    dataset_sha = dataset.get_manifest()["manifest_sha256"]
    scored_records = [v for v in dataset.records if v.raw_score is not None and not math.isnan(float(v.raw_score))]
    rng = np.random.default_rng(seed)

    if protocol in {"random", "replicate_grouped"}:
        # Collapse exact sequence/canonical-key duplicates first so identical variants cannot leak across splits
        unique_vars = _dedup_by_sequence_hash(scored_records)
        if len(unique_vars) < 6:
            raise UnsupportedProtocolError(f"Insufficient scored variants ({len(unique_vars)}) for '{protocol}'.")

        perm = rng.permutation(len(unique_vars))
        n_test = max(1, int(round(len(unique_vars) * test_fraction)))
        n_val = max(1, int(round(len(unique_vars) * val_fraction)))
        if n_test + n_val >= len(unique_vars):
            raise UnsupportedProtocolError(f"Dataset too small ({len(unique_vars)}) for train/val/test split.")

        test_vars = [unique_vars[int(i)] for i in perm[:n_test]]
        val_vars = [unique_vars[int(i)] for i in perm[n_test : n_test + n_val]]
        train_vars = [unique_vars[int(i)] for i in perm[n_test + n_val :]]

        tr_ids = [v.variant_id for v in train_vars]
        va_ids = [v.variant_id for v in val_vars]
        te_ids = [v.variant_id for v in test_vars]
        tr_h = {compute_sequence_hash(v.mutated_sequence) for v in train_vars}
        va_h = {compute_sequence_hash(v.mutated_sequence) for v in val_vars}
        te_h = {compute_sequence_hash(v.mutated_sequence) for v in test_vars}

        if protocol == "random":
            leakage = {
                "train_val_id_overlap": len(set(tr_ids) & set(va_ids)),
                "train_test_id_overlap": len(set(tr_ids) & set(te_ids)),
                "val_test_id_overlap": len(set(va_ids) & set(te_ids)),
                "train_val_hash_overlap": len(tr_h & va_h),
                "train_test_hash_overlap": len(tr_h & te_h),
                "val_test_hash_overlap": len(va_h & te_h),
            }
            rq = "In-distribution interpolation across deduplicated variants."
        else:
            tr_k = {(v.protein_id, canonical_mutation_key(v.mutations)) for v in train_vars}
            va_k = {(v.protein_id, canonical_mutation_key(v.mutations)) for v in val_vars}
            te_k = {(v.protein_id, canonical_mutation_key(v.mutations)) for v in test_vars}
            leakage = {
                "train_val_hash_overlap": len(tr_h & va_h),
                "train_test_hash_overlap": len(tr_h & te_h),
                "val_test_hash_overlap": len(va_h & te_h),
                "replicate_key_overlap": len((tr_k & va_k) | (tr_k & te_k) | (va_k & te_k)),
            }
            rq = "Replicate-grouped interpolation ensuring zero replicate/canonical-key leakage."

        manifest = BenchmarkSplitManifest(
            dataset_id=dataset.dataset_id,
            protocol=protocol,
            research_question=rq,
            train_order=sorted({v.num_mutations for v in train_vars}),
            validation_order=sorted({v.num_mutations for v in val_vars}),
            test_order=sorted({v.num_mutations for v in test_vars}),
            seed=seed,
            dataset_sha256=dataset_sha,
            train_ids_sha256=_ids_sha256(tr_ids),
            validation_ids_sha256=_ids_sha256(va_ids),
            test_ids_sha256=_ids_sha256(te_ids),
            train_variant_ids=tr_ids,
            validation_variant_ids=va_ids,
            test_variant_ids=te_ids,
            leakage_verification=leakage,
        )
        return train_vars, val_vars, test_vars, manifest

    if protocol in {"mutation_order", "external_frozen_reference"}:
        if protocol == "external_frozen_reference":
            if dataset.dataset_id != "YAP1_HUMAN_Araya_2012":
                raise UnsupportedProtocolError(
                    f"external_frozen_reference is reserved for YAP1_HUMAN_Araya_2012 (got {dataset.dataset_id})."
                )
            # Enforce exact Phase 10 frozen split parameters
            seed = 42
            val_fraction = 0.15
            max_test_multis = None

        singles = _dedup_by_sequence_hash([v for v in scored_records if v.num_mutations <= 1])
        multis = _materialize_multi_sample(dataset, max_test_multis=max_test_multis, seed=seed)
        if not singles or not multis:
            raise UnsupportedProtocolError(
                f"Dataset '{dataset.dataset_id}' lacks single ({len(singles)}) or multi ({len(multis)}) mutants for '{protocol}'."
            )

        rng_split = np.random.default_rng(seed)
        perm = rng_split.permutation(len(singles))
        n_val = max(1, int(round(len(singles) * val_fraction)))
        val_vars = [singles[int(i)] for i in perm[:n_val]]
        train_vars = [singles[int(i)] for i in perm[n_val:]]
        test_vars = multis

        tr_ids = [v.variant_id for v in train_vars]
        va_ids = [v.variant_id for v in val_vars]
        te_ids = [v.variant_id for v in test_vars]
        tr_h = {compute_sequence_hash(v.mutated_sequence) for v in train_vars}
        va_h = {compute_sequence_hash(v.mutated_sequence) for v in val_vars}
        te_h = {compute_sequence_hash(v.mutated_sequence) for v in test_vars}

        max_tr_order = max(v.num_mutations for v in train_vars + val_vars)
        min_te_order = min(v.num_mutations for v in test_vars)
        order_boundary_overlap = 0 if max_tr_order < min_te_order else 1

        manifest = BenchmarkSplitManifest(
            dataset_id=dataset.dataset_id,
            protocol=protocol,
            research_question=(
                "Frozen Phase 10 external YAP1 single-to-double reference benchmark."
                if protocol == "external_frozen_reference"
                else "Combinatorial generalization from WT/single mutants (k<=1) to withheld multi-mutants (k>=2)."
            ),
            train_order=sorted({v.num_mutations for v in train_vars}),
            validation_order=sorted({v.num_mutations for v in val_vars}),
            test_order=sorted({v.num_mutations for v in test_vars}),
            seed=seed,
            dataset_sha256=dataset_sha,
            train_ids_sha256=_ids_sha256(tr_ids),
            validation_ids_sha256=_ids_sha256(va_ids),
            test_ids_sha256=_ids_sha256(te_ids),
            train_variant_ids=tr_ids,
            validation_variant_ids=va_ids,
            test_variant_ids=te_ids,
            leakage_verification={
                "train_val_hash_overlap": len(tr_h & va_h),
                "train_test_hash_overlap": len(tr_h & te_h),
                "val_test_hash_overlap": len(va_h & te_h),
                "order_boundary_overlap": order_boundary_overlap,
            },
        )
        return train_vars, val_vars, test_vars, manifest

    if protocol == "position_held_out":
        unique_vars = _dedup_by_sequence_hash(scored_records)
        all_pos = sorted({m.position_1based for v in unique_vars for m in v.mutations})
        if len(all_pos) < 5:
            raise UnsupportedProtocolError(
                f"Insufficient mutated positions ({len(all_pos)}) in '{dataset.dataset_id}' for position_held_out."
            )

        perm_pos = rng.permutation(len(all_pos))
        n_test_pos = max(1, int(round(len(all_pos) * 0.20)))
        n_val_pos = max(1, int(round(len(all_pos) * 0.10)))
        test_pos: Set[int] = {all_pos[int(i)] for i in perm_pos[:n_test_pos]}
        val_pos: Set[int] = {all_pos[int(i)] for i in perm_pos[n_test_pos : n_test_pos + n_val_pos]}
        train_pos: Set[int] = {all_pos[int(i)] for i in perm_pos[n_test_pos + n_val_pos :]}

        train_vars: List[VariantRecord] = []
        val_vars: List[VariantRecord] = []
        test_vars: List[VariantRecord] = []
        for v in unique_vars:
            if not v.mutations:
                continue
            vpos = {m.position_1based for m in v.mutations}
            if vpos.issubset(train_pos):
                train_vars.append(v)
            elif vpos.issubset(val_pos):
                val_vars.append(v)
            elif vpos.issubset(test_pos):
                test_vars.append(v)

        if not train_vars or not val_vars or not test_vars:
            raise UnsupportedProtocolError(
                f"Strict position_held_out partition empty on '{dataset.dataset_id}' "
                f"(train={len(train_vars)}, val={len(val_vars)}, test={len(test_vars)})."
            )

        tr_ids = [v.variant_id for v in train_vars]
        va_ids = [v.variant_id for v in val_vars]
        te_ids = [v.variant_id for v in test_vars]
        tr_h = {compute_sequence_hash(v.mutated_sequence) for v in train_vars}
        va_h = {compute_sequence_hash(v.mutated_sequence) for v in val_vars}
        te_h = {compute_sequence_hash(v.mutated_sequence) for v in test_vars}

        tr_p = {m.position_1based for v in train_vars for m in v.mutations}
        va_p = {m.position_1based for v in val_vars for m in v.mutations}
        te_p = {m.position_1based for v in test_vars for m in v.mutations}

        manifest = BenchmarkSplitManifest(
            dataset_id=dataset.dataset_id,
            protocol="position_held_out",
            research_question="Positional generalization to residue sites strictly absent from training.",
            train_order=sorted({v.num_mutations for v in train_vars}),
            validation_order=sorted({v.num_mutations for v in val_vars}),
            test_order=sorted({v.num_mutations for v in test_vars}),
            seed=seed,
            dataset_sha256=dataset_sha,
            train_ids_sha256=_ids_sha256(tr_ids),
            validation_ids_sha256=_ids_sha256(va_ids),
            test_ids_sha256=_ids_sha256(te_ids),
            train_variant_ids=tr_ids,
            validation_variant_ids=va_ids,
            test_variant_ids=te_ids,
            leakage_verification={
                "train_val_hash_overlap": len(tr_h & va_h),
                "train_test_hash_overlap": len(tr_h & te_h),
                "val_test_hash_overlap": len(va_h & te_h),
                "position_overlap": len((tr_p & va_p) | (tr_p & te_p) | (va_p & te_p)),
            },
        )
        return train_vars, val_vars, test_vars, manifest

    if protocol == "family_held_out":
        unique_vars = _dedup_by_sequence_hash(scored_records)
        by_group: Dict[str, List[VariantRecord]] = {}
        for v in unique_vars:
            grp = str(v.metadata.get("leakage_group") or v.protein_id)
            by_group.setdefault(grp, []).append(v)

        groups = sorted(by_group.keys())
        if len(groups) < 3:
            raise UnsupportedProtocolError(
                f"family_held_out requires >=3 distinct protein/family groups inside '{dataset.dataset_id}' (found {len(groups)})."
            )

        perm_g = rng.permutation(len(groups))
        n_test_g = max(1, int(round(len(groups) * 0.20)))
        n_val_g = max(1, int(round(len(groups) * 0.10)))
        test_g = {groups[int(i)] for i in perm_g[:n_test_g]}
        val_g = {groups[int(i)] for i in perm_g[n_test_g : n_test_g + n_val_g]}
        train_g = {groups[int(i)] for i in perm_g[n_test_g + n_val_g :]}

        train_vars = [v for g in sorted(train_g) for v in by_group[g]]
        val_vars = [v for g in sorted(val_g) for v in by_group[g]]
        test_vars = [v for g in sorted(test_g) for v in by_group[g]]

        tr_ids = [v.variant_id for v in train_vars]
        va_ids = [v.variant_id for v in val_vars]
        te_ids = [v.variant_id for v in test_vars]
        tr_h = {compute_sequence_hash(v.mutated_sequence) for v in train_vars}
        va_h = {compute_sequence_hash(v.mutated_sequence) for v in val_vars}
        te_h = {compute_sequence_hash(v.mutated_sequence) for v in test_vars}

        manifest = BenchmarkSplitManifest(
            dataset_id=dataset.dataset_id,
            protocol="family_held_out",
            research_question="Cross-protein / cross-family generalization holding out entire UniProt families.",
            train_order=sorted({v.num_mutations for v in train_vars}),
            validation_order=sorted({v.num_mutations for v in val_vars}),
            test_order=sorted({v.num_mutations for v in test_vars}),
            seed=seed,
            dataset_sha256=dataset_sha,
            train_ids_sha256=_ids_sha256(tr_ids),
            validation_ids_sha256=_ids_sha256(va_ids),
            test_ids_sha256=_ids_sha256(te_ids),
            train_variant_ids=tr_ids,
            validation_variant_ids=va_ids,
            test_variant_ids=te_ids,
            leakage_verification={
                "train_val_hash_overlap": len(tr_h & va_h),
                "train_test_hash_overlap": len(tr_h & te_h),
                "val_test_hash_overlap": len(va_h & te_h),
                "family_overlap": len((train_g & val_g) | (train_g & test_g) | (val_g & test_g)),
            },
        )
        return train_vars, val_vars, test_vars, manifest

    raise UnsupportedProtocolError(f"Unhandled split protocol: {protocol}")
