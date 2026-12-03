"""Phase 11.4 Unified Model Registry with explicit capability & protocol declarations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from evanthea.benchmark.dataset import BenchmarkDataset
from evanthea.benchmark.external_runner import _fit_additive_single_mutant_predict
from evanthea.benchmark.schemas import ModelCapabilityDeclaration, SplitProtocolName
from evanthea.constants import ESM2_MAX_SEQUENCE_LENGTH
from evanthea.data.schemas import ProteinRecord, VariantRecord
from evanthea.predictors.closed_loop_plm import PLMClosedLoopSurrogate, TabularBootstrapSurrogate
from evanthea.predictors.features import FeatureConfig, FeatureMatrixBuilder
from evanthea.predictors.gradient_boosting import HistGradientBoostingPredictor
from evanthea.predictors.random_forest import RandomForestFitnessPredictor
from evanthea.predictors.ridge import RidgeFitnessPredictor
from evanthea.predictors.targets import TargetTransformer
from evanthea.protein.sequence import compute_sequence_hash


ALL_PROTOCOLS: List[SplitProtocolName] = [
    "random",
    "replicate_grouped",
    "mutation_order",
    "position_held_out",
    "family_held_out",
    "external_frozen_reference",
]

SINGLE_PROTEIN_PROTOCOLS: List[SplitProtocolName] = [
    "random",
    "replicate_grouped",
    "mutation_order",
    "position_held_out",
    "external_frozen_reference",
]


class BaseBenchmarkModel(ABC):
    """Unified interface for every evaluated model family in Phase 11."""

    declaration: ModelCapabilityDeclaration

    def check_compatibility(
        self,
        dataset: BenchmarkDataset,
        protocol: SplitProtocolName,
        train_vars: Sequence[VariantRecord],
        test_vars: Sequence[VariantRecord],
    ) -> Tuple[bool, Optional[str]]:
        if protocol not in self.declaration.supported_protocols:
            return (
                False,
                f"Model '{self.declaration.model_name}' does not support protocol '{protocol}'.",
            )
        if self.declaration.requires_single_mutants_in_train:
            has_singles = any(v.num_mutations == 1 for v in train_vars)
            if not has_singles:
                return (
                    False,
                    f"Model '{self.declaration.model_name}' requires single-mutant observations in training.",
                )
        return True, None

    @abstractmethod
    def fit_and_predict(
        self,
        dataset: BenchmarkDataset,
        train_vars: Sequence[VariantRecord],
        val_vars: Sequence[VariantRecord],
        test_vars: Sequence[VariantRecord],
        seed: int,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Fits strictly on train/val and returns predictions, optional uncertainties, and compute telemetry."""
        raise NotImplementedError


class RandomBaselineModel(BaseBenchmarkModel):
    declaration = ModelCapabilityDeclaration(
        model_name="RandomBaseline",
        category="non_learning",
        supported_protocols=ALL_PROTOCOLS,
        provides_uncertainty=False,
        notes="Uniform random baseline scaled to train target range.",
    )

    def fit_and_predict(self, dataset, train_vars, val_vars, test_vars, seed, context=None):
        rng = np.random.default_rng(seed)
        y_tr = np.array([float(v.raw_score) for v in train_vars], dtype=np.float64)
        lo, hi = float(np.min(y_tr)), float(np.max(y_tr))
        preds = rng.uniform(lo, hi if hi > lo else lo + 1.0, size=len(test_vars))
        return {
            "y_pred": preds,
            "y_std": None,
            "val_std": None,
            "forward_passes": 0,
            "unique_sequences": len(test_vars),
            "target_transform_mode": "identity",
            "target_transform_params": {},
        }


class AdditiveSingleMutantModel(BaseBenchmarkModel):
    declaration = ModelCapabilityDeclaration(
        model_name="AdditiveSingleMutant",
        category="statistical",
        supported_protocols=["random", "replicate_grouped", "mutation_order", "external_frozen_reference"],
        requires_single_mutants_in_train=True,
        provides_uncertainty=False,
        notes="Additive sum of single-mutant deltas; unsupported on unseen-position or unseen-family splits.",
    )

    def fit_and_predict(self, dataset, train_vars, val_vars, test_vars, seed, context=None):
        preds = _fit_additive_single_mutant_predict(train_vars, test_vars)
        return {
            "y_pred": preds,
            "y_std": None,
            "val_std": None,
            "forward_passes": 0,
            "unique_sequences": len(test_vars),
            "target_transform_mode": "identity",
            "target_transform_params": {},
        }


class _SklearnMutationFeaturesModel(BaseBenchmarkModel):
    def __init__(self, model_name: str, category: str, estimator_factory):
        self.declaration = ModelCapabilityDeclaration(
            model_name=model_name,
            category=category,  # type: ignore[arg-type]
            supported_protocols=ALL_PROTOCOLS,
            provides_uncertainty=False,
        )
        self.estimator_factory = estimator_factory

    def fit_and_predict(self, dataset, train_vars, val_vars, test_vars, seed, context=None):
        y_tr = np.array([float(v.raw_score) for v in train_vars], dtype=np.float64)
        y_va = np.array([float(v.raw_score) for v in val_vars], dtype=np.float64)
        tf = TargetTransformer(mode="standard").fit(y_tr)
        y_tr_s = tf.transform(y_tr)
        y_va_s = tf.transform(y_va)

        fb = FeatureMatrixBuilder(reference_protein=dataset.protein)
        X_tr, _ = fb.build_matrix(list(train_vars), FeatureConfig.MUTATION_FEATURES)
        X_va, _ = fb.build_matrix(list(val_vars), FeatureConfig.MUTATION_FEATURES)
        X_te, _ = fb.build_matrix(list(test_vars), FeatureConfig.MUTATION_FEATURES)

        est = self.estimator_factory(seed)
        est.fit(X_tr, y_tr_s, X_val=X_va, y_val=y_va_s)
        preds = tf.inverse_transform(est.predict(X_te))
        return {
            "y_pred": preds,
            "y_std": None,
            "val_std": None,
            "forward_passes": 0,
            "unique_sequences": len(test_vars),
            "target_transform_mode": "standard",
            "target_transform_params": {"mean": tf.mean_, "scale": tf.scale_},
        }


class ESM2ZeroShotModel(BaseBenchmarkModel):
    declaration = ModelCapabilityDeclaration(
        model_name="ESM2ZeroShot",
        category="plm_zero_shot",
        supported_protocols=ALL_PROTOCOLS,
        requires_embeddings_or_plm=True,
        provides_uncertainty=False,
        notes="True masked-conditional ESM-2 150M LLR aligned linearly to train mean/std (or negated for ddG).",
    )

    def __init__(self, checkpoint: str = "facebook/esm2_t30_150M_UR50D"):
        self.checkpoint = checkpoint

    def fit_and_predict(self, dataset, train_vars, val_vars, test_vars, seed, context=None):
        import torch
        from evanthea.protein.language_model import HuggingFaceESM2Model

        ctx = context if context is not None else {}
        if "hf_plm" not in ctx or ctx["hf_plm"] is None:
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            ctx["hf_plm"] = HuggingFaceESM2Model(
                checkpoint=self.checkpoint,
                device=dev,
                dtype=torch.bfloat16 if dev == "cuda" else torch.float32,
            )
        hf_plm: HuggingFaceESM2Model = ctx["hf_plm"]

        # Cache zero-shot conditional LLR scores across protocols/seeds for identical sequence hashes
        zs_cache: Dict[str, float] = ctx.setdefault("zs_llr_cache", {})
        wt_lp_cache: Dict[Tuple[str, int], Dict[str, float]] = ctx.setdefault("wt_masked_cache", {})

        to_score_multi: List[Tuple[int, str, List[Any], str]] = []
        raw_llr = np.full(len(test_vars), np.nan, dtype=np.float64)
        forward_passes = 0

        for idx, v in enumerate(test_vars):
            sh = compute_sequence_hash(v.mutated_sequence)
            if len(v.mutated_sequence) > ESM2_MAX_SEQUENCE_LENGTH:
                continue  # Explicitly preserved as NaN -> tracked in coverage!
            if sh in zs_cache:
                raw_llr[idx] = zs_cache[sh]
                continue
            if not v.mutations:
                zs_cache[sh] = 0.0
                raw_llr[idx] = 0.0
            elif len(v.mutations) == 1:
                m = v.mutations[0]
                wt_seq = (
                    dataset.proteins_by_uniprot[v.protein_id].wildtype_sequence
                    if v.protein_id in dataset.proteins_by_uniprot
                    else dataset.protein.wildtype_sequence
                )
                w_key = (compute_sequence_hash(wt_seq), m.position_1based)
                if w_key not in wt_lp_cache:
                    lp = hf_plm.get_masked_marginal_logprobs_batch(
                        wt_seq, positions_1based=[m.position_1based], batch_size=32
                    )
                    wt_lp_cache[w_key] = lp[m.position_1based]
                    forward_passes += 1
                pos_d = wt_lp_cache[w_key]
                sc = float(pos_d[m.mut_residue] - pos_d[m.ref_residue])
                zs_cache[sh] = sc
                raw_llr[idx] = sc
            else:
                to_score_multi.append((idx, v.mutated_sequence, list(v.mutations), sh))

        if to_score_multi:
            batch_items = [(s, m) for _, s, m, _ in to_score_multi]
            scores = hf_plm.score_masked_conditional_batch(batch_items, batch_size=32)
            forward_passes += sum(len(m) for _, _, m, _ in to_score_multi)
            for (idx, _, _, sh), sc in zip(to_score_multi, scores):
                zs_cache[sh] = float(sc)
                raw_llr[idx] = float(sc)

        # Orient LLR cleanly to target scale using train mean/std (and direction sign)
        y_tr = np.array([float(v.raw_score) for v in train_vars], dtype=np.float64)
        tr_mean = float(np.mean(y_tr))
        tr_std = float(max(np.std(y_tr), 1e-4))
        sign = -1.0 if dataset.entry.score_semantics.direction == "lower_is_better" else 1.0
        finite_llr = raw_llr[np.isfinite(raw_llr)]
        llr_std = float(max(np.std(finite_llr), 1e-4)) if len(finite_llr) > 1 else 1.0
        preds = tr_mean + sign * (raw_llr / llr_std) * tr_std

        return {
            "y_pred": preds,
            "y_std": None,
            "val_std": None,
            "forward_passes": forward_passes,
            "unique_sequences": len(test_vars),
            "target_transform_mode": "train_moment_aligned_zs",
            "target_transform_params": {"mean": tr_mean, "std": tr_std, "direction_sign": sign},
        }


class TabularBootstrapModel(BaseBenchmarkModel):
    declaration = ModelCapabilityDeclaration(
        model_name="TabularBootstrapSurrogate",
        category="surrogate",
        supported_protocols=SINGLE_PROTEIN_PROTOCOLS,
        provides_uncertainty=True,
        notes="EVANTHEA single-protein substitution+position+BLOSUM62 bootstrap ensemble.",
    )

    def fit_and_predict(self, dataset, train_vars, val_vars, test_vars, seed, context=None):
        surr = TabularBootstrapSurrogate(dataset.protein.wildtype_sequence, n_estimators=7, seed=seed).fit_variants(
            train_vars, val_variants=val_vars
        )
        _, val_std = surr.predict_batch_with_uncertainty([(v.mutated_sequence, v.mutations) for v in val_vars])
        preds, stds = surr.predict_batch_with_uncertainty([(v.mutated_sequence, v.mutations) for v in test_vars])
        return {
            "y_pred": preds,
            "y_std": stds,
            "val_std": val_std,
            "forward_passes": 0,
            "unique_sequences": len(test_vars),
            "target_transform_mode": "identity",
            "target_transform_params": {},
        }


class PLMClosedLoopModel(BaseBenchmarkModel):
    declaration = ModelCapabilityDeclaration(
        model_name="PLMClosedLoopSurrogate",
        category="hybrid_plm_surrogate",
        supported_protocols=SINGLE_PROTEIN_PROTOCOLS,
        requires_embeddings_or_plm=True,
        provides_uncertainty=True,
        notes="Frozen Phase 9.2 ESM-2 150M LoRA + true masked-conditional LLR + Bootstrap surrogate.",
    )

    def __init__(self, checkpoint: str = "facebook/esm2_t30_150M_UR50D", max_epochs: int = 10):
        self.checkpoint = checkpoint
        self.max_epochs = max_epochs

    def fit_and_predict(self, dataset, train_vars, val_vars, test_vars, seed, context=None):
        surr = PLMClosedLoopSurrogate(
            wildtype_sequence=dataset.protein.wildtype_sequence,
            checkpoint=self.checkpoint,
            plm_weight=0.55,
            e2e_max_epochs=self.max_epochs,
            e2e_lora_r=8,
            e2e_lora_layers=4,
            e2e_batch_size=32,
            e2e_max_seq_len=256,
            mc_dropout_passes=4,
            seed=seed,
        ).fit_variants(train_vars, val_variants=val_vars)
        _, val_std = surr.predict_batch_with_uncertainty([(v.mutated_sequence, v.mutations) for v in val_vars])
        preds, stds = surr.predict_batch_with_uncertainty([(v.mutated_sequence, v.mutations) for v in test_vars])
        fwd = len(train_vars) * self.max_epochs + len(test_vars) * 2
        return {
            "y_pred": preds,
            "y_std": stds,
            "val_std": val_std,
            "forward_passes": fwd,
            "unique_sequences": len(test_vars),
            "target_transform_mode": "z_score_internal",
            "target_transform_params": {"mean": surr.train_y_mean, "std": surr.train_y_std},
        }


def get_default_model_registry(include_heavy_plm: bool = True, plm_epochs: int = 10) -> Dict[str, BaseBenchmarkModel]:
    """Returns the standardized Phase 11 model suite ordered from simple baselines to hybrid PLM."""
    models: Dict[str, BaseBenchmarkModel] = {
        "RandomBaseline": RandomBaselineModel(),
        "AdditiveSingleMutant": AdditiveSingleMutantModel(),
        "Ridge": _SklearnMutationFeaturesModel(
            "Ridge", "linear", lambda s: RidgeFitnessPredictor(random_state=s)
        ),
        "RandomForest": _SklearnMutationFeaturesModel(
            "RandomForest", "ensemble", lambda s: RandomForestFitnessPredictor(n_estimators=50, max_depth=6, random_state=s)
        ),
        "HistGradientBoosting": _SklearnMutationFeaturesModel(
            "HistGradientBoosting", "gradient_boosting", lambda s: HistGradientBoostingPredictor(random_state=s)
        ),
        "TabularBootstrapSurrogate": TabularBootstrapModel(),
    }
    if include_heavy_plm:
        models["ESM2ZeroShot"] = ESM2ZeroShotModel()
        models["PLMClosedLoopSurrogate"] = PLMClosedLoopModel(max_epochs=plm_epochs)
    return models
