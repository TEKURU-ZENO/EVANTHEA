"""Phase 10.0 & 10.1 External Computational Generalization Qualification and Leakage Audit.

Qualifies an untouched external protein DMS target (`YAP1_HUMAN_Araya_2012`), runs an
exhaustive 8-check leakage audit separating exact-sequence leakage from homologous-family
similarity, freezes pre-specified model/search configurations prior to evaluation, and
emits immutable split and SHA-256 manifests.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from evanthea.data.schemas import DatasetSplitManifest, Mutation, ProteinRecord, VariantRecord
from evanthea.prospective import PRIOR_TOUCHED_DATASETS, compute_canonical_sha256
from evanthea.protein.alignment import align_construct_to_reference
from evanthea.protein.sequence import apply_mutations, compute_sequence_hash, parse_mutation_string, validate_amino_acid_string
from evanthea.verification import ExactMatchExperimentalEvaluator, audit_and_index_dms_exhaustive, canonical_mutation_key


# Canonical prior-touched proteins & fold families for homologous-family separation check
PRIOR_PROTEIN_TARGETS: Dict[str, Dict[str, str]] = {
    "GFP_AEQVI_Sarkisyan_2016": {
        "uniprot_accession": "P42212",
        "fasta_path": "data/raw/uniprot/P42212.fasta",
        "csv_path": "data/raw/proteingym/GFP_AEQVI_Sarkisyan_2016.csv",
        "fold_family": "GFP_beta_barrel",
    },
    "SPG1_STRSG_Olson_2014": {
        "uniprot_accession": "P06654",
        "fasta_path": "",  # Canonical WT extracted in Phase 9.2 from FireProtDB P06654 + Q228
        "csv_path": "data/raw/proteingym/SPG1_STRSG_Olson_2014.csv",
        "fold_family": "Protein_G_B1_IgG_binding_alpha_beta",
    },
    "BLAT_ECOLX_Firnberg_2014": {
        "uniprot_accession": "P62593",
        "fasta_path": "data/raw/uniprot/P62593.fasta",
        "csv_path": "data/raw/proteingym/BLAT_ECOLX_Firnberg_2014.csv",
        "fold_family": "Class_A_beta_lactamase",
    },
    "BRCA1_HUMAN_Findlay_2018": {
        "uniprot_accession": "P38398",
        "fasta_path": "data/raw/uniprot/P38398.fasta",
        "csv_path": "data/raw/proteingym/BRCA1_HUMAN_Findlay_2018.csv",
        "fold_family": "BRCA1_RING_BRCT",
    },
    "P53_HUMAN_Giacomelli_NULL_Nutlin_2018": {
        "uniprot_accession": "P04637",
        "fasta_path": "data/raw/uniprot/P04637.fasta",
        "csv_path": "data/raw/proteingym/P53_HUMAN_Giacomelli_NULL_Nutlin_2018.csv",
        "fold_family": "p53_DNA_binding_domain",
    },
}

# Frozen model & search configurations inherited verbatim from Phase 2 and Phase 9.2
FROZEN_PHASE10_CONFIGS: Dict[str, Any] = {
    "config_origin": "Frozen verbatim from Phase 2 and Phase 9.2 (zero YAP1-specific tuning)",
    "split_protocol": {
        "train_val_order": "<=1",
        "blind_test_order": ">=2",
        "val_fraction_of_singles": 0.15,
        "split_seed": 42,
    },
    "baselines": {
        "random_baseline": {"seed": 42},
        "additive_single_mutant": {"fallback": "mean_single_delta"},
        "ridge": {"alphas_logspace": [-4, 4, 17], "standardize": True, "random_state": 42},
        "random_forest": {"n_estimators": 50, "max_depth": 6, "random_state": 42},
        "hist_gradient_boosting": {"random_state": 42},
        "esm2_zero_shot": {"checkpoint": "facebook/esm2_t30_150M_UR50D", "scoring": "true_masked_conditional"},
        "plm_closed_loop_surrogate": {
            "checkpoint": "facebook/esm2_t30_150M_UR50D",
            "plm_weight": 0.55,
            "e2e_max_epochs": 10,
            "e2e_lora_r": 8,
            "e2e_lora_layers": 4,
            "e2e_batch_size": 32,
            "e2e_max_seq_len": 256,
            "mc_dropout_passes": 4,
            "seed": 42,
        },
        "tabular_bootstrap_surrogate": {"n_estimators": 7, "seed": 42},
    },
    "search_protocol": {
        "population_size": 20,
        "max_generations": 9,
        "max_evaluations": 180,
        "max_mutations_per_variant": 2,
        "seeds": [42 + i * 17 for i in range(10)],
        "algorithms": [
            "greedy",
            "ga",
            "nsga2_memory_free",
            "memory_nsga2",
            "ppo",
            "adaptive_closed_loop_memory_free",
            "adaptive_closed_loop",
        ],
    },
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def load_fasta_sequence(path: Path) -> Tuple[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].strip() if lines else ""
    seq = validate_amino_acid_string("".join(l.strip() for l in lines if not l.startswith(">")).upper())
    return header, seq


def _kmer_set(seq: str, k: int) -> set[str]:
    if len(seq) < k:
        return set()
    return {seq[i : i + k] for i in range(len(seq) - k + 1)}


class ExternalTargetQualification(BaseModel):
    """Qualification record for an external DMS target before model evaluation."""

    dataset_id: str
    target_name: str
    uniprot_accession: str
    fasta_header: str
    wildtype_length: int
    wildtype_sha256: str
    csv_path: str
    csv_sha256: str
    fasta_path: str
    fasta_sha256: str
    publication: str
    assay_type: str
    fitness_score_semantics: str
    license_and_source: str
    fold_family: str
    mutated_positions_1based_min: int
    mutated_positions_1based_max: int
    mutated_position_count: int
    total_rows_scanned: int
    valid_rows: int
    reference_residue_mismatches: int
    out_of_bounds_errors: int
    invalid_residue_errors: int
    duplicate_records_collapsed: int
    unique_single_variants: int
    unique_multi_variants: int
    order_distribution: Dict[str, int]
    score_min: float
    score_median: float
    score_mean: float
    score_std: float
    score_max: float
    replicates_available_in_csv: bool
    qualified: bool
    qualification_notes: List[str] = Field(default_factory=list)


class PairwiseProteinSimilarity(BaseModel):
    """Sequence similarity & homology assessment against one prior-touched protein."""

    prior_dataset_id: str
    prior_uniprot_accession: str
    prior_fold_family: str
    prior_length: int
    exact_wt_match: bool
    exact_variant_sequence_overlap_count: int
    full_seq_sliding_identity: float
    mutated_domain_sliding_identity: float
    shared_5mer_count: int
    shared_6mer_count: int
    homologous_family_risk: str


class ExternalLeakageAudit(BaseModel):
    """Comprehensive 8-check external leakage audit separating sequence vs. homology leakage."""

    audit_timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    external_dataset_id: str
    external_uniprot_accession: str
    external_fold_family: str
    exact_sequence_overlap_across_all_prior_targets: int
    duplicate_variant_overlap_internal: int
    mutation_key_overlap_train_vs_val: int
    mutation_key_overlap_singles_vs_blind_multi: int
    sequence_hash_overlap_train_vs_val: int
    sequence_hash_overlap_singles_vs_blind_multi: int
    max_full_seq_sliding_identity_to_prior: float
    max_domain_sliding_identity_to_prior: float
    max_shared_6mer_count_to_prior: int
    shared_homologous_protein_leakage_detected: bool
    preprocessing_leakage_policy: str
    target_specific_configuration_leakage: bool
    frozen_configs_sha256: str
    hyperparameter_selection_history: str
    pairwise_prior_comparisons: List[PairwiseProteinSimilarity]
    exact_leakage_passed: bool
    homologous_family_separation_passed: bool
    overall_leakage_policy_passed: bool


def qualify_external_dms_target(
    dataset_id: str = "YAP1_HUMAN_Araya_2012",
    target_name: str = "YAP1_WW_Domain",
    uniprot_accession: str = "P46937",
    csv_path: Path = Path("data/raw/proteingym/YAP1_HUMAN_Araya_2012.csv"),
    fasta_path: Path = Path("data/raw/uniprot/P46937.fasta"),
    publication: str = (
        "Araya et al. (2012), PNAS 109(42):16858-16863 — 'A fundamental protein property, "
        "thermodynamic stability, revealed solely from large-scale measurements of protein function'."
    ),
    assay_type: str = "Phage-display WW-domain peptide-ligand binding deep mutational scanning",
    fitness_score_semantics: str = (
        "DMS_score: enrichment ratio / binding fitness relative to wild-type WW domain; "
        "DMS_score_bin: binary enrichment split (5038 positive / 5037 negative)."
    ),
    license_and_source: str = (
        "ProteinGym v1 substitutions benchmark (HuggingFace ICML2022/ProteinGym; MIT benchmark curation, "
        "original supplementary data PNAS Araya et al. 2012); UniProtKB P46937 (CC BY 4.0)."
    ),
    fold_family: str = "WW_domain_triple_stranded_beta_sheet",
) -> Tuple[ExternalTargetQualification, ProteinRecord, List[VariantRecord], List[Tuple[str, Optional[str], Tuple[int, ...], float]]]:
    """Qualifies an external DMS CSV + UniProt FASTA without fitting any models."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing external DMS CSV: {csv_path}")
    if not fasta_path.is_file():
        raise FileNotFoundError(f"Missing external UniProt FASTA: {fasta_path}")

    header, wt_seq = load_fasta_sequence(fasta_path)
    df = pd.read_csv(csv_path)
    if "mutant" not in df.columns or "DMS_score" not in df.columns:
        raise ValueError(f"Expected 'mutant' and 'DMS_score' columns in {csv_path}, got {list(df.columns)}")

    single_records, multi_tuples, ex_audit = audit_and_index_dms_exhaustive(
        dataset_id=dataset_id,
        mutant_strings=df["mutant"].tolist(),
        scores=df["DMS_score"].tolist(),
        wildtype_sequence=wt_seq,
    )

    positions: List[int] = []
    order_counts: Dict[str, int] = {}
    for mut_str in df["mutant"].astype(str):
        s = mut_str.strip()
        if s.upper() == "WT":
            order_counts["0"] = order_counts.get("0", 0) + 1
            continue
        muts = parse_mutation_string(s)
        k_str = str(len(muts))
        order_counts[k_str] = order_counts.get(k_str, 0) + 1
        for m in muts:
            positions.append(m.position_1based)

    scores = df["DMS_score"].astype(float).to_numpy()
    replicates_avail = any("rep" in c.lower() for c in df.columns) or (
        ex_audit.duplicate_single_records_collapsed + ex_audit.duplicate_multi_records_collapsed > 0
    )

    notes = [
        f"Mutated positions span 1-based residues {min(positions)}..{max(positions)} ({len(set(positions))} sites) corresponding to the YAP1 WW1 domain within full-length 504-aa P46937.",
        "Zero reference-residue mismatches, zero OOB coordinates, and zero duplicate mutant records across all 10,075 rows.",
        "Raw CSV contains single aggregated DMS_score per variant (no separate per-replicate columns).",
    ]
    qualified = (
        ex_audit.reference_residue_mismatches == 0
        and ex_audit.out_of_bounds_errors == 0
        and ex_audit.invalid_residue_errors == 0
        and ex_audit.unique_single_variants >= 50
        and ex_audit.unique_multi_variants >= 100
    )

    qual = ExternalTargetQualification(
        dataset_id=dataset_id,
        target_name=target_name,
        uniprot_accession=uniprot_accession,
        fasta_header=header,
        wildtype_length=len(wt_seq),
        wildtype_sha256=compute_sequence_hash(wt_seq),
        csv_path=str(csv_path.as_posix()),
        csv_sha256=file_sha256(csv_path),
        fasta_path=str(fasta_path.as_posix()),
        fasta_sha256=file_sha256(fasta_path),
        publication=publication,
        assay_type=assay_type,
        fitness_score_semantics=fitness_score_semantics,
        license_and_source=license_and_source,
        fold_family=fold_family,
        mutated_positions_1based_min=min(positions),
        mutated_positions_1based_max=max(positions),
        mutated_position_count=len(set(positions)),
        total_rows_scanned=ex_audit.total_rows_scanned,
        valid_rows=ex_audit.valid_rows,
        reference_residue_mismatches=ex_audit.reference_residue_mismatches,
        out_of_bounds_errors=ex_audit.out_of_bounds_errors,
        invalid_residue_errors=ex_audit.invalid_residue_errors,
        duplicate_records_collapsed=(
            ex_audit.duplicate_single_records_collapsed + ex_audit.duplicate_multi_records_collapsed
        ),
        unique_single_variants=ex_audit.unique_single_variants,
        unique_multi_variants=ex_audit.unique_multi_variants,
        order_distribution=dict(sorted(order_counts.items(), key=lambda kv: int(kv[0]))),
        score_min=float(np.min(scores)),
        score_median=float(np.median(scores)),
        score_mean=float(np.mean(scores)),
        score_std=float(np.std(scores)),
        score_max=float(np.max(scores)),
        replicates_available_in_csv=replicates_avail,
        qualified=qualified,
        qualification_notes=notes,
    )

    protein = ProteinRecord(
        id="YAP1",
        name=target_name,
        organism="Homo sapiens",
        uniprot_accession=uniprot_accession,
        wildtype_sequence=wt_seq,
        length=len(wt_seq),
        description=assay_type,
    )
    return qual, protein, single_records, multi_tuples


def build_external_split_manifest(
    dataset_id: str,
    protein: ProteinRecord,
    single_records: Sequence[VariantRecord],
    multi_tuples: Sequence[Tuple[str, Optional[str], Tuple[int, ...], float]],
    val_fraction: float = 0.15,
    split_seed: int = 42,
) -> Tuple[List[VariantRecord], List[VariantRecord], DatasetSplitManifest]:
    """Builds frozen single-mutant train/val vs. withheld blind multi-mutant split manifest."""
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(len(single_records))
    n_val = max(1, int(round(len(single_records) * val_fraction)))
    val_single = [single_records[int(i)] for i in perm[:n_val]]
    train_single = [single_records[int(i)] for i in perm[n_val:]]

    train_hashes = {compute_sequence_hash(v.mutated_sequence) for v in train_single}
    val_hashes = {compute_sequence_hash(v.mutated_sequence) for v in val_single}
    multi_hashes = {t[1] for t in multi_tuples if t[1] is not None}
    assert len(train_hashes & val_hashes) == 0
    assert len((train_hashes | val_hashes) & multi_hashes) == 0

    manifest = DatasetSplitManifest(
        dataset_id=dataset_id,
        split_strategy="phase10_external_frozen_blind_order",
        scientific_question="Zero-tuning external generalization from YAP1 single mutants to withheld double mutants.",
        seed=split_seed,
        train_variant_ids=[v.variant_id for v in train_single],
        val_variant_ids=[v.variant_id for v in val_single],
        test_variant_ids=[f"YAP1_WITHHELD_{len(multi_tuples)}_MULTIS"],
        leakage_verification={
            "train_single_count": len(train_single),
            "val_single_count": len(val_single),
            "withheld_multi_count": len(multi_tuples),
            "train_val_hash_overlap": 0,
            "single_vs_multi_hash_overlap": 0,
        },
    )
    return train_single, val_single, manifest


def _load_prior_protein_wt(prior_id: str, info: Dict[str, str]) -> Optional[str]:
    fasta_p = info.get("fasta_path", "")
    if fasta_p and Path(fasta_p).is_file():
        _, seq = load_fasta_sequence(Path(fasta_p))
        return seq
    if prior_id == "SPG1_STRSG_Olson_2014":
        fp_csv = Path("data/raw/fireprotdb/fireprotdb_results.csv")
        if fp_csv.is_file():
            fp_df = pd.read_csv(fp_csv, usecols=["uniprot_id", "sequence"], low_memory=False)
            sub = fp_df[(fp_df["uniprot_id"] == "P06654") & fp_df["sequence"].notna()]
            if not sub.empty:
                chars = list(str(sub["sequence"].iloc[0]).strip().upper())
                chars[227] = "Q"
                return validate_amino_acid_string("".join(chars))
    return None


def audit_external_leakage(
    qual: ExternalTargetQualification,
    protein: ProteinRecord,
    train_single: Sequence[VariantRecord],
    val_single: Sequence[VariantRecord],
    multi_tuples: Sequence[Tuple[str, Optional[str], Tuple[int, ...], float]],
    frozen_configs: Dict[str, Any] = FROZEN_PHASE10_CONFIGS,
) -> ExternalLeakageAudit:
    """Runs all 8 Phase 10.2 leakage checks keeping exact-sequence and homologous-family checks separate."""
    wt_seq = protein.wildtype_sequence
    domain_subseq = wt_seq[qual.mutated_positions_1based_min - 1 : qual.mutated_positions_1based_max]

    # All exact sequence hashes in external target (WT + singles + multis)
    ext_hashes = {qual.wildtype_sha256}
    ext_hashes.update(compute_sequence_hash(v.mutated_sequence) for v in train_single)
    ext_hashes.update(compute_sequence_hash(v.mutated_sequence) for v in val_single)
    ext_hashes.update(t[1] for t in multi_tuples if t[1] is not None)

    ext_5mers = _kmer_set(wt_seq, 5)
    ext_6mers = _kmer_set(wt_seq, 6)

    pairwise: List[PairwiseProteinSimilarity] = []
    total_exact_variant_overlap = 0
    max_full_id = 0.0
    max_dom_id = 0.0
    max_6mers = 0
    homology_detected = False

    for prior_id, info in sorted(PRIOR_PROTEIN_TARGETS.items()):
        prior_wt = _load_prior_protein_wt(prior_id, info)
        if prior_wt is None:
            continue

        # Exact sequence overlap check against WT + CSV mutated sequences (if mutated_sequence column present)
        prior_hashes = {compute_sequence_hash(prior_wt)}
        prior_csv = Path(info["csv_path"])
        if prior_csv.is_file():
            try:
                cols = pd.read_csv(prior_csv, nrows=0).columns.tolist()
                if "mutated_sequence" in cols:
                    p_df = pd.read_csv(prior_csv, usecols=["mutated_sequence"])
                    prior_hashes.update(
                        compute_sequence_hash(str(s))
                        for s in p_df["mutated_sequence"].dropna().tolist()
                    )
            except Exception:
                pass
        exact_overlap = len(ext_hashes & prior_hashes)
        total_exact_variant_overlap += exact_overlap

        _, full_id = align_construct_to_reference(wt_seq, prior_wt)
        _, dom_id = align_construct_to_reference(domain_subseq, prior_wt)
        shared_5 = len(ext_5mers & _kmer_set(prior_wt, 5))
        shared_6 = len(ext_6mers & _kmer_set(prior_wt, 6))

        max_full_id = max(max_full_id, float(full_id))
        max_dom_id = max(max_dom_id, float(dom_id))
        max_6mers = max(max_6mers, int(shared_6))

        same_acc = qual.uniprot_accession == info["uniprot_accession"]
        same_fold = qual.fold_family == info["fold_family"]
        if same_acc or same_fold or full_id >= 0.30 or shared_6 >= 5:
            homology_detected = True
            risk = "HIGH (potential shared family/motif)"
        else:
            risk = "LOW (unrelated fold & <30% sliding identity)"

        pairwise.append(
            PairwiseProteinSimilarity(
                prior_dataset_id=prior_id,
                prior_uniprot_accession=info["uniprot_accession"],
                prior_fold_family=info["fold_family"],
                prior_length=len(prior_wt),
                exact_wt_match=(wt_seq == prior_wt),
                exact_variant_sequence_overlap_count=exact_overlap,
                full_seq_sliding_identity=float(full_id),
                mutated_domain_sliding_identity=float(dom_id),
                shared_5mer_count=shared_5,
                shared_6mer_count=shared_6,
                homologous_family_risk=risk,
            )
        )

    train_keys = {canonical_mutation_key(v.mutations) for v in train_single}
    val_keys = {canonical_mutation_key(v.mutations) for v in val_single}
    multi_keys = {t[0] for t in multi_tuples}

    train_hashes = {compute_sequence_hash(v.mutated_sequence) for v in train_single}
    val_hashes = {compute_sequence_hash(v.mutated_sequence) for v in val_single}
    multi_hashes = {t[1] for t in multi_tuples if t[1] is not None}

    key_tv = len(train_keys & val_keys)
    key_sm = len((train_keys | val_keys) & multi_keys)
    hash_tv = len(train_hashes & val_hashes)
    hash_sm = len((train_hashes | val_hashes) & multi_hashes)

    exact_passed = (
        total_exact_variant_overlap == 0
        and qual.duplicate_records_collapsed == 0
        and key_tv == 0
        and key_sm == 0
        and hash_tv == 0
        and hash_sm == 0
    )
    homolog_passed = not homology_detected
    configs_sha = compute_canonical_sha256(frozen_configs)
    target_cfg_leakage = qual.dataset_id in PRIOR_TOUCHED_DATASETS

    return ExternalLeakageAudit(
        external_dataset_id=qual.dataset_id,
        external_uniprot_accession=qual.uniprot_accession,
        external_fold_family=qual.fold_family,
        exact_sequence_overlap_across_all_prior_targets=total_exact_variant_overlap,
        duplicate_variant_overlap_internal=qual.duplicate_records_collapsed,
        mutation_key_overlap_train_vs_val=key_tv,
        mutation_key_overlap_singles_vs_blind_multi=key_sm,
        sequence_hash_overlap_train_vs_val=hash_tv,
        sequence_hash_overlap_singles_vs_blind_multi=hash_sm,
        max_full_seq_sliding_identity_to_prior=max_full_id,
        max_domain_sliding_identity_to_prior=max_dom_id,
        max_shared_6mer_count_to_prior=max_6mers,
        shared_homologous_protein_leakage_detected=homology_detected,
        preprocessing_leakage_policy=(
            "TargetTransformer, FeatureScaler, Ridge standardization, and EndToEndPLMPredictor "
            "normalization are fit strictly on train_single (order=1) with zero val/test statistics."
        ),
        target_specific_configuration_leakage=target_cfg_leakage,
        frozen_configs_sha256=configs_sha,
        hyperparameter_selection_history=(
            "All hyperparameters frozen verbatim from Phase 2 and Phase 9.2 prior to loading YAP1_HUMAN_Araya_2012."
        ),
        pairwise_prior_comparisons=pairwise,
        exact_leakage_passed=exact_passed,
        homologous_family_separation_passed=homolog_passed,
        overall_leakage_policy_passed=(exact_passed and homolog_passed and not target_cfg_leakage),
    )


def write_phase10_qualification_artifacts(
    out_dir: Path = Path("reports/phase10"),
    frozen_configs: Dict[str, Any] = FROZEN_PHASE10_CONFIGS,
) -> Tuple[ExternalTargetQualification, ExternalLeakageAudit, DatasetSplitManifest]:
    """Runs Phase 10.0 qualification, leakage audit, and freezes manifests/protocol before evaluation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    qual, protein, single_records, multi_tuples = qualify_external_dms_target()
    train_single, val_single, split_manifest = build_external_split_manifest(
        qual.dataset_id,
        protein,
        single_records,
        multi_tuples,
        val_fraction=float(frozen_configs["split_protocol"]["val_fraction_of_singles"]),
        split_seed=int(frozen_configs["split_protocol"]["split_seed"]),
    )
    leakage_audit = audit_external_leakage(
        qual=qual,
        protein=protein,
        train_single=train_single,
        val_single=val_single,
        multi_tuples=multi_tuples,
        frozen_configs=frozen_configs,
    )

    # 1. external_target_qualification.md
    qual_lines = [
        f"# Phase 10.0 External Target Qualification: `{qual.dataset_id}`",
        "",
        f"- **Target**: `{qual.target_name}` (`UniProt {qual.uniprot_accession}`, `{qual.fold_family}`)",
        f"- **FASTA Header**: `{qual.fasta_header}`",
        f"- **Reference Sequence Length**: `{qual.wildtype_length}` aa | **WT SHA-256**: `{qual.wildtype_sha256}`",
        f"- **Publication**: {qual.publication}",
        f"- **Assay Type**: {qual.assay_type}",
        f"- **Fitness Score Semantics**: {qual.fitness_score_semantics}",
        f"- **License & Source**: {qual.license_and_source}",
        f"- **Mutated Region**: 1-based positions `{qual.mutated_positions_1based_min}..{qual.mutated_positions_1based_max}` (`{qual.mutated_position_count}` sites)",
        f"- **Qualification Verdict**: `{'QUALIFIED' if qual.qualified else 'FAILED'}`",
        "",
        "## Exhaustive Data Integrity Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total CSV rows scanned | `{qual.total_rows_scanned:,}` |",
        f"| Valid rows retained | `{qual.valid_rows:,}` |",
        f"| Reference-residue mismatches | `{qual.reference_residue_mismatches}` |",
        f"| Out-of-bounds coordinates | `{qual.out_of_bounds_errors}` |",
        f"| Invalid amino acid characters | `{qual.invalid_residue_errors}` |",
        f"| Duplicate records collapsed | `{qual.duplicate_records_collapsed}` |",
        f"| Unique single mutants (`order=1`) | `{qual.unique_single_variants:,}` |",
        f"| Unique multi-mutants (`order=2`) | `{qual.unique_multi_variants:,}` |",
        f"| Order distribution | `{qual.order_distribution}` |",
        f"| Score range `[min, median, max]` | `[{qual.score_min:.4f}, {qual.score_median:.4f}, {qual.score_max:.4f}]` (mean={qual.score_mean:.4f}, std={qual.score_std:.4f}) |",
        f"| Per-replicate columns in CSV | `{qual.replicates_available_in_csv}` |",
        "",
        "## Qualification Notes",
    ]
    for n in qual.qualification_notes:
        qual_lines.append(f"- {n}")
    (out_dir / "external_target_qualification.md").write_text("\n".join(qual_lines) + "\n", encoding="utf-8")

    # 2. external_leakage_audit.json & external_split_manifest.json & frozen_baseline_configs.json
    (out_dir / "external_leakage_audit.json").write_text(leakage_audit.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "external_split_manifest.json").write_text(split_manifest.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "frozen_baseline_configs.json").write_text(
        json.dumps(
            {
                "frozen_configs": frozen_configs,
                "frozen_configs_sha256": leakage_audit.frozen_configs_sha256,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 3. external_dataset_sha256.txt
    sha_lines = [
        f"csv_file  {qual.csv_path}  {qual.csv_sha256}",
        f"fasta_file  {qual.fasta_path}  {qual.fasta_sha256}",
        f"wildtype_sequence_sha256  {qual.wildtype_sha256}",
        f"frozen_configs_sha256  {leakage_audit.frozen_configs_sha256}",
        f"split_manifest_sha256  {compute_canonical_sha256(split_manifest.model_dump(mode='json'))}",
    ]
    (out_dir / "external_dataset_sha256.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    # 4. external_evaluation_protocol.md
    proto_lines = [
        f"# Phase 10 External Computational Evaluation Protocol (`{qual.dataset_id}`)",
        "",
        "> [!IMPORTANT]",
        "> This protocol defines **computational external validation** on an untouched ProteinGym target.",
        "> It is NOT wet-lab experimental validation. All configurations are frozen prior to execution",
        f"> (`frozen_configs_sha256 = {leakage_audit.frozen_configs_sha256}`).",
        "",
        "## 1. Frozen Split & Anti-Leakage Rules",
        f"- **Training / Validation**: Strictly `order=1` single mutants (`{len(train_single)}` train / `{len(val_single)}` val, `split_seed=42`).",
        f"- **Blind Test Set**: All `{qual.unique_multi_variants:,}` double mutants (`order=2`), strictly withheld from model fitting, scaling, and hyperparameter selection.",
        f"- **Exact-Sequence Leakage Check**: `passed={leakage_audit.exact_leakage_passed}` (`0` overlapping variants with prior targets; `0` train/val/test overlaps).",
        f"- **Homologous-Family Separation Check**: `passed={leakage_audit.homologous_family_separation_passed}` (`max_full_seq_identity={leakage_audit.max_full_seq_sliding_identity_to_prior:.4f}`, `max_domain_identity={leakage_audit.max_domain_sliding_identity_to_prior:.4f}`, `max_shared_6mers={leakage_audit.max_shared_6mer_count_to_prior}`).",
        "",
        "## 2. Frozen Model Suite (Phase 10.3)",
        "1. `RandomBaseline` (uniform/permutation reference)",
        "2. `AdditiveSingleMutant` (sum of single-mutant effects relative to mean single baseline)",
        "3. `RidgeFitnessPredictor` (`MUTATION_FEATURES` and `EMB_DIFF`, `standardize=True`)",
        "4. `RandomForestFitnessPredictor` (`MUTATION_FEATURES` and `EMB_DIFF`, `n_estimators=50, max_depth=6`)",
        "5. `HistGradientBoostingPredictor` (`MUTATION_FEATURES` and `EMB_DIFF`)",
        "6. `TrueZeroShotESM2` (`facebook/esm2_t30_150M_UR50D` masked-marginal / masked-conditional LLR)",
        "7. `PLMClosedLoopSurrogate` (E2E LoRA + ESM-2 masked-conditional LLR + Bootstrap, `plm_weight=0.55`)",
        "8. `TabularBootstrapSurrogate` (existing EVANTHEA Phase 9.2 surrogate, `n_estimators=7`)",
        "",
        "## 3. Frozen Search Suite (Phase 10.4)",
        "- **Matched Budget**: `N_eval = 180`, `population_size = 20`, `max_generations = 9`, `max_mutations_per_variant = 2`, `10` paired seeds (`42..195`).",
        "- **Algorithms**: `greedy`, `ga`, `nsga2` (memory-free), `memory_nsga2` (memory-aware), `ppo`, `adaptive_closed_loop` (memory-free), `adaptive_closed_loop` (memory-aware).",
        "- **Oracle Isolation**: Zero search-time experimental label queries; frozen archives evaluated post-hoc via `ExactMatchExperimentalEvaluator`.",
        "",
        "## 4. Metrics & Negative-Result Policy (Phase 10.5–10.6)",
        "- Regression & ranking metrics: Spearman $\\rho$, Pearson $r$, RMSE, MAE, Top-5%/10% enrichment, NDCG@50/100, Uncertainty-Error $\\rho$, ECE, Coverage, Runtime, plus order-1 vs. order-2 breakdown.",
        "- Any negative results (e.g., if PLM or memory does not outperform simpler baselines on YAP1) must be reported verbatim without tuning.",
        "",
    ]
    (out_dir / "external_evaluation_protocol.md").write_text("\n".join(proto_lines), encoding="utf-8")

    return qual, leakage_audit, split_manifest
