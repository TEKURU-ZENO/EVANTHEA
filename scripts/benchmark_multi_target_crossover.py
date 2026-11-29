"""High-N Multi-Target Cross-Over Benchmark: End-to-End PLM LoRA vs. Hybrid Tree Ensembles.

Trains and evaluates all 6 models in the High-N regime across BLAT, BRCA1, and P53
(complementing GFP High-N N=5000) to demonstrate that token-level End-to-End PLM LoRA
fine-tuning with mutation-site pooling and dynamic domain windowing crosses over
gradient-boosted hybrid tree ensembles across diverse protein topologies:
  1. GFP (11-stranded beta-barrel, L=238): N_train = 250 -> 1000 -> 2500 -> 5000
  2. BLAT TEM-1 (alpha/beta catalytic enzyme, L=286): N_train = 250 -> 1000 -> 3500
  3. BRCA1 (Multi-domain RING & tandem BRCT, L=1863): N_train = 250 -> 1000 -> 1250
  4. P53 (Ig-like beta-sandwich transcription factor, L=393): N_train = 250 -> 1000 -> 3500
"""

from __future__ import annotations

import csv
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from evanthea.data.ingestion import ProteinGymIngestor
from evanthea.data.schemas import ProteinRecord, VariantRecord
from evanthea.evaluation.metrics import evaluate_predictions
from evanthea.predictors.baselines import TrueZeroShotESM2Predictor
from evanthea.predictors.e2e_plm import EndToEndPLMPredictor
from evanthea.predictors.features import FeatureConfig, FeatureMatrixBuilder
from evanthea.predictors.gradient_boosting import HistGradientBoostingPredictor
from evanthea.predictors.ridge import RidgeFitnessPredictor
from evanthea.predictors.targets import TargetTransformer
from evanthea.protein.sequence import compute_sequence_hash, validate_amino_acid_string

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.multi_target_crossover")


TARGET_SPECS = {
    "BLAT": {
        "name": "TEM-1 β-Lactamase (E. coli)",
        "family": "Hydrolase / Antibiotic resistance",
        "topology": "α/β globular catalytic domain",
        "uniprot": "P62593",
        "fasta": Path("data/raw/uniprot/P62593.fasta"),
        "csv": Path("data/raw/proteingym/BLAT_ECOLX_Firnberg_2014.csv"),
        "cache": Path("data/cache/embeddings_esm2_650m_blat.pt"),
        "n_train_high": 3500,
        "n_val": 250,
        "n_test": 500,
        "max_seq_len": 286,
    },
    "BRCA1": {
        "name": "BRCA1 Tumor Suppressor (H. sapiens)",
        "family": "Zinc-finger / E3 ubiquitin ligase",
        "topology": "Multi-domain RING & tandem BRCT",
        "uniprot": "P38398",
        "fasta": Path("data/raw/uniprot/P38398.fasta"),
        "csv": Path("data/raw/proteingym/BRCA1_HUMAN_Findlay_2018.csv"),
        "cache": Path("data/cache/embeddings_esm2_650m_brca1.pt"),
        "n_train_high": 1250,
        "n_val": 250,
        "n_test": 337,
        "max_seq_len": 256,
    },
    "P53": {
        "name": "Cellular Tumor Antigen p53 (H. sapiens)",
        "family": "Transcription factor / DNA-binding domain",
        "topology": "Ig-like β-sandwich + zinc coordination",
        "uniprot": "P04637",
        "fasta": Path("data/raw/uniprot/P04637.fasta"),
        "csv": Path("data/raw/proteingym/P53_HUMAN_Giacomelli_NULL_Nutlin_2018.csv"),
        "cache": Path("data/cache/embeddings_esm2_650m_p53.pt"),
        "n_train_high": 3500,
        "n_val": 250,
        "n_test": 500,
        "max_seq_len": 256,
    },
}


def load_fasta_sequence(fasta_path: Path) -> str:
    with open(fasta_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if not line.startswith(">")]
    return "".join(lines).replace(" ", "").upper()


def compute_esm2_650m_zero_shot_scores(
    protein: ProteinRecord,
    variants: List[VariantRecord],
    device: str = "cuda",
) -> None:
    logger.info(f"[{protein.id}] Computing ESM-2 650M zero-shot log-odds ({len(variants)} variants)...")
    model_id = "facebook/esm2_t33_650M_UR50D"
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    mlm_model = AutoModelForMaskedLM.from_pretrained(
        model_id,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    mlm_model.eval()

    wt_seq = protein.wildtype_sequence
    inputs = tokenizer(wt_seq, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = mlm_model(**inputs).logits[0].float().cpu()

    aa_to_id = {aa: tokenizer.convert_tokens_to_ids(aa) for aa in "ACDEFGHIKLMNPQRSTVWY"}
    for v in variants:
        score = 0.0
        for m in v.mutations:
            pos_token_idx = m.position_1based
            if 1 <= pos_token_idx < logits.shape[0] - 1:
                ref_id = aa_to_id.get(m.ref_residue)
                mut_id = aa_to_id.get(m.mut_residue)
                if ref_id is not None and mut_id is not None:
                    score += float(logits[pos_token_idx, mut_id] - logits[pos_token_idx, ref_id])
        v.metadata["masked_marginal_score"] = score

    del mlm_model
    torch.cuda.empty_cache()


def extract_esm2_650m_embeddings(
    sequences: List[str],
    cache_path: Path,
    batch_size: int = 32,
    device: str = "cuda",
) -> Dict[str, np.ndarray]:
    embeddings: Dict[str, np.ndarray] = {}
    if cache_path.exists():
        try:
            cached = torch.load(cache_path, weights_only=False)
            embeddings.update(cached)
            logger.info(f"Loaded {len(embeddings)} cached embeddings from {cache_path}.")
        except Exception as e:
            logger.warning(f"Failed to load cache {cache_path}: {e}")

    missing_seqs = [s for s in set(sequences) if compute_sequence_hash(s) not in embeddings]
    if not missing_seqs:
        return embeddings

    logger.info(f"Extracting ESM-2 650M embeddings for {len(missing_seqs)} missing sequences...")
    model_id = "facebook/esm2_t33_650M_UR50D"
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModel.from_pretrained(
        model_id,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()

    t0 = time.time()
    eff_bs = 8 if len(missing_seqs[0]) > 1000 else batch_size
    for i in range(0, len(missing_seqs), eff_bs):
        batch_seqs = missing_seqs[i : i + eff_bs]
        inputs = tokenizer(batch_seqs, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            pooled_np = pooled.float().cpu().numpy()

        for s, emb in zip(batch_seqs, pooled_np):
            embeddings[compute_sequence_hash(s)] = emb

    del model
    torch.cuda.empty_cache()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(embeddings, cache_path)
    logger.info(f"Saved {len(embeddings)} embeddings to {cache_path} ({time.time() - t0:.1f}s).")
    return embeddings


def evaluate_target_high_n(target_key: str, spec: Dict[str, Any], device: str = "cuda") -> List[Dict[str, Any]]:
    wt_seq = validate_amino_acid_string(load_fasta_sequence(spec["fasta"]))
    protein = ProteinRecord(
        id=target_key,
        name=spec["name"],
        organism=spec["family"],
        wildtype_sequence=wt_seq,
    )

    ingestor = ProteinGymIngestor(protein)
    all_vars, summary = ingestor.ingest_csv(spec["csv"])
    variants = [v for v in all_vars if v.raw_score is not None and not np.isnan(v.raw_score)]
    logger.info(f"[{target_key}] Ingested {len(variants)} valid variants (L={len(wt_seq)}, issues={len(summary.issues)}).")

    np.random.seed(42)
    indices = np.random.permutation(len(variants))
    n_test = spec["n_test"]
    n_val = spec["n_val"]
    n_train = min(spec["n_train_high"], len(variants) - n_test - n_val)

    # Preserve identical test/val slice ordering while expanding training set to High-N
    val_vars = [variants[i] for i in indices[1000 : 1000 + n_val]]
    test_vars = [variants[i] for i in indices[1250 : 1250 + n_test]]
    train_pool_indices = np.concatenate([indices[:1000], indices[1250 + n_test :]])
    train_vars = [variants[i] for i in train_pool_indices[:n_train]]

    active_vars = train_vars + val_vars + test_vars
    compute_esm2_650m_zero_shot_scores(protein, active_vars, device=device)

    all_seqs = [protein.wildtype_sequence] + [v.mutated_sequence for v in active_vars]
    embeddings = extract_esm2_650m_embeddings(all_seqs, cache_path=spec["cache"], device=device)

    y_train_raw = np.array([v.raw_score for v in train_vars], dtype=np.float64)
    y_val_raw = np.array([v.raw_score for v in val_vars], dtype=np.float64)
    y_test_raw = np.array([v.raw_score for v in test_vars], dtype=np.float64)

    target_tf = TargetTransformer(mode="standard").fit(y_train_raw)
    y_train = target_tf.transform(y_train_raw)
    y_val = target_tf.transform(y_val_raw)

    wt_hash = compute_sequence_hash(protein.wildtype_sequence)
    wt_emb = embeddings[wt_hash]
    builder = FeatureMatrixBuilder(reference_protein=protein, wt_embedding=wt_emb)

    X_train_mut, _ = builder.build_matrix(train_vars, FeatureConfig.MUTATION_FEATURES)
    X_val_mut, _ = builder.build_matrix(val_vars, FeatureConfig.MUTATION_FEATURES)
    X_test_mut, _ = builder.build_matrix(test_vars, FeatureConfig.MUTATION_FEATURES)

    X_train_hyb, _ = builder.build_matrix(train_vars, FeatureConfig.HYBRID, provided_embeddings=embeddings)
    X_val_hyb, _ = builder.build_matrix(val_vars, FeatureConfig.HYBRID, provided_embeddings=embeddings)
    X_test_hyb, _ = builder.build_matrix(test_vars, FeatureConfig.HYBRID, provided_embeddings=embeddings)

    train_seqs = [v.mutated_sequence for v in train_vars]
    val_seqs = [v.mutated_sequence for v in val_vars]
    test_seqs = [v.mutated_sequence for v in test_vars]

    target_results: List[Dict[str, Any]] = []

    def _record(model_name: str, arch: str, preds_scaled: np.ndarray, elapsed: float, vram: str, inverse: bool = True):
        preds = target_tf.inverse_transform(preds_scaled) if inverse else preds_scaled
        m = evaluate_predictions(y_test_raw, preds)
        row = {
            "target": target_key,
            "family": spec["family"],
            "topology": spec["topology"],
            "n_train": n_train,
            "n_test": n_test,
            "model": model_name,
            "architecture": arch,
            "spearman": float(m.spearman) if m.spearman is not None else 0.0,
            "pearson": float(m.pearson) if m.pearson is not None else 0.0,
            "mae": float(m.mae),
            "rmse": float(m.rmse),
            "top10": float(m.top_k_enrichment) if m.top_k_enrichment is not None else 1.0,
            "train_time_sec": round(elapsed, 2),
            "peak_vram_gb": vram,
        }
        target_results.append(row)
        logger.info(
            f"[{target_key} High-N={n_train}] {model_name} -> "
            f"Spearman: {row['spearman']:.4f} | Pearson: {row['pearson']:.4f} | "
            f"MAE: {row['mae']:.4f} | Top10: {row['top10']:.2f}x | Time: {row['train_time_sec']}s | VRAM: {vram}"
        )

    # 1. ZeroShot ESM-2 650M
    zs_train = np.array([[v.metadata.get("masked_marginal_score", 0.0)] for v in train_vars], dtype=np.float64)
    zs_val = np.array([[v.metadata.get("masked_marginal_score", 0.0)] for v in val_vars], dtype=np.float64)
    zs_test = np.array([[v.metadata.get("masked_marginal_score", 0.0)] for v in test_vars], dtype=np.float64)
    zs_model = TrueZeroShotESM2Predictor(calibrate_sign_on_val=True).fit(zs_train, y_train, X_val=zs_val, y_val=y_val)
    _record("ZeroShot_ESM2_650M", "WT-Marginal Log-Odds", zs_model.predict(zs_test), 0.0, "0.0 GB", inverse=False)

    # 2. Ridge (PhysChem)
    t0 = time.time()
    ridge = RidgeFitnessPredictor().fit(X_train_mut, y_train, X_val=X_val_mut, y_val=y_val)
    _record("Ridge_PhysChem", "Linear L2 + PhysChem", ridge.predict(X_test_mut), time.time() - t0, "CPU")

    # 3. HistGBDT (Mutation)
    t0 = time.time()
    hg_mut = HistGradientBoostingPredictor().fit(X_train_mut, y_train, X_val=X_val_mut, y_val=y_val)
    _record("HistGBDT_Mutation", "Tree Ensemble (PhysChem)", hg_mut.predict(X_test_mut), time.time() - t0, "CPU")

    # 4. HistGBDT (Hybrid)
    t0 = time.time()
    hg_hyb = HistGradientBoostingPredictor().fit(X_train_hyb, y_train, X_val=X_val_hyb, y_val=y_val)
    _record("HistGBDT_Hybrid", "PhysChem + ESM650M + LogOdds", hg_hyb.predict(X_test_hyb), time.time() - t0, "CPU")

    # 5. EndToEnd ESM-2 650M LoRA (Mutation-Site Pooling + Domain Windowing)
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    esm_e2e = EndToEndPLMPredictor(
        model_name="facebook/esm2_t33_650M_UR50D",
        lora_r=8,
        lora_alpha=16.0,
        lora_dropout=0.05,
        target_modules=["query", "value"],
        learning_rate=4e-4,
        batch_size=32,
        max_epochs=6,
        patience=3,
        lambda_rank=0.6,
        device=device,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        max_seq_len=spec["max_seq_len"],
        lora_layers=4,
        wt_sequence=protein.wildtype_sequence,
    )
    t0 = time.time()
    esm_e2e.fit(train_seqs, y_train, X_val=val_seqs, y_val=y_val)
    esm_time = time.time() - t0
    esm_preds = esm_e2e.predict(test_seqs)
    esm_vram = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    _record("E2E_ESM2_650M_LoRA", "Transformer MLM (Site-LoRA r=8)", esm_preds, esm_time, f"{esm_vram:.2f} GB")
    del esm_e2e
    torch.cuda.empty_cache()

    # 6. EndToEnd Ankh T5 LoRA (Mutation-Site Pooling + Domain Windowing)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    ankh_e2e = EndToEndPLMPredictor(
        model_name="ElnaggarLab/ankh-base",
        lora_r=8,
        lora_alpha=16.0,
        lora_dropout=0.05,
        target_modules=["q", "v"],
        learning_rate=4e-4,
        batch_size=32,
        max_epochs=6,
        patience=3,
        lambda_rank=0.6,
        device=device,
        torch_dtype=torch.bfloat16,
        max_seq_len=spec["max_seq_len"],
        lora_layers=4,
        wt_sequence=protein.wildtype_sequence,
    )
    t0 = time.time()
    ankh_e2e.fit(train_seqs, y_train, X_val=val_seqs, y_val=y_val)
    ankh_time = time.time() - t0
    ankh_preds = ankh_e2e.predict(test_seqs)
    ankh_vram = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    _record("E2E_Ankh_T5_LoRA", "T5 Denoising (Site-LoRA r=8)", ankh_preds, ankh_time, f"{ankh_vram:.2f} GB")
    del ankh_e2e
    torch.cuda.empty_cache()

    return target_results


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_high_n_results: List[Dict[str, Any]] = []

    for tgt_key, spec in TARGET_SPECS.items():
        res = evaluate_target_high_n(tgt_key, spec, device=device)
        all_high_n_results.extend(res)

    out_csv = Path("reports/phase2/multi_target_high_n_crossover.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "target",
        "family",
        "topology",
        "n_train",
        "n_test",
        "model",
        "architecture",
        "spearman",
        "pearson",
        "mae",
        "rmse",
        "top10",
        "train_time_sec",
        "peak_vram_gb",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_high_n_results:
            writer.writerow(r)

    logger.info(f"Saved High-N multi-target crossover results to {out_csv}.")
    print("DONE_HIGH_N_CROSSOVER")


if __name__ == "__main__":
    main()
