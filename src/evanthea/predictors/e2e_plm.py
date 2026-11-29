"""End-to-end parameter-efficient fine-tuning (PEFT) predictor for Protein Language Models.

This module provides a genuine token-level end-to-end PLM fine-tuner (supporting ESM-2 and Ankh/T5)
that backpropagates gradients through transformer attention projections via native PyTorch Low-Rank
Adaptation (LoRA), equipped with:
  1. Mutation-site indexed token pooling (eliminating 1/L global sequence mean-pooling dilution).
  2. Dynamic mutation-centered context windowing for long multi-domain proteins (e.g., BRCA1 L=1863).
  3. Differentiable LoRA MLM log-odds and sequence-derived biophysical residual priors.
"""

from __future__ import annotations

from collections import Counter
import copy
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

from evanthea.mutation.point_mutations import BLOSUM62_MATRIX
from evanthea.predictors.base import FitnessPredictor
from evanthea.predictors.features import (
    KYTE_DOOLITTLE_HYDROPATHY,
    PHYSIOLOGICAL_CHARGE,
    RESIDUE_VDW_VOLUME,
)
from evanthea.predictors.plm_finetune import CompositeRankLoss

logger = logging.getLogger(__name__)

CANONICAL_AAS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: idx for idx, aa in enumerate(CANONICAL_AAS)}
AA_1_TO_3 = {
    "A": "Ala", "C": "Cys", "D": "Asp", "E": "Glu", "F": "Phe",
    "G": "Gly", "H": "His", "I": "Ile", "K": "Lys", "L": "Leu",
    "M": "Met", "N": "Asn", "P": "Pro", "Q": "Gln", "R": "Arg",
    "S": "Ser", "T": "Thr", "V": "Val", "W": "Trp", "Y": "Tyr",
}
PRIOR_DIM = 49  # 20 ref one-hot + 20 mut one-hot + 9 biophysical/positional/log-odds priors


class E2ELoRALinear(nn.Module):
    """Native PyTorch LoRA wrapper for an existing nn.Linear layer.

    Computes:
        y = W_0 x + (alpha / r) * B(A(dropout(x)))
    where W_0 is the frozen pre-trained weight matrix, A is initialized with
    Kaiming uniform, and B is initialized to zeros.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base_linear = base_linear
        self.base_linear.weight.requires_grad = False
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad = False

        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        in_features = base_linear.in_features
        out_features = base_linear.out_features
        dtype = base_linear.weight.dtype

        self.lora_A = nn.Parameter(torch.empty(r, in_features, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r, dtype=dtype))
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        # Kaiming uniform initialization for A
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        lora_out = (self.dropout(x) @ self.lora_A.T) @ self.lora_B.T * self.scaling
        return base_out + lora_out


class E2EProteinRegressionModel(nn.Module):
    """Full PyTorch module integrating a LoRA-adapted transformer backbone with mutation-site pooling."""

    def __init__(
        self,
        base_model: nn.Module,
        hidden_dim: int,
        head_hidden_dim: int = 128,
        dropout: float = 0.1,
        lm_head: Optional[nn.Module] = None,
        prior_dim: int = PRIOR_DIM,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.hidden_dim = hidden_dim
        self.prior_dim = prior_dim
        self.lm_head = lm_head
        if self.lm_head is not None:
            for p in self.lm_head.parameters():
                p.requires_grad = False

        # Regression head operates in float32 for numerical stability with LayerNorm and ranking loss
        # Input combines: [norm(h_mut), norm(h_wt), norm(h_mut - h_wt), norm(h_ctx), seq_priors]
        fused_dim = 4 * hidden_dim + prior_dim
        self.site_proj = nn.Sequential(
            nn.Linear(fused_dim, head_hidden_dim),
            nn.LayerNorm(head_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )
        # Residual linear highway from sequence priors + differentiable LoRA MLM log-odds
        self.prior_highway = nn.Linear(prior_dim + 1, 1)
        nn.init.zeros_(self.site_proj[-1].weight)
        nn.init.zeros_(self.site_proj[-1].bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mut_mask: Optional[torch.Tensor] = None,
        wt_site_emb: Optional[torch.Tensor] = None,
        seq_priors: Optional[torch.Tensor] = None,
        ref_token_ids: Optional[torch.Tensor] = None,
        mut_token_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state.float()  # (B, T, D)

        mask = attention_mask.unsqueeze(-1).float()
        h_ctx = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)  # (B, D)

        if mut_mask is not None:
            m_mask = mut_mask.unsqueeze(-1).float()
            m_denom = m_mask.sum(dim=1).clamp(min=1.0)
            h_mut = (hidden * m_mask).sum(dim=1) / m_denom  # (B, D)
        else:
            h_mut = h_ctx

        if wt_site_emb is not None:
            h_wt = wt_site_emb.float()
        else:
            h_wt = h_ctx

        h_diff = h_mut - h_wt

        if seq_priors is None:
            seq_priors = torch.zeros((input_ids.shape[0], self.prior_dim), dtype=torch.float32, device=input_ids.device)
        else:
            seq_priors = seq_priors.float()

        # Differentiable LoRA log-odds via frozen pre-trained MLM head at mutated site
        lora_llr = torch.zeros((input_ids.shape[0], 1), dtype=torch.float32, device=input_ids.device)
        if self.lm_head is not None and ref_token_ids is not None and mut_token_ids is not None:
            head_dtype = next(self.lm_head.parameters()).dtype
            site_logits = self.lm_head(h_mut.to(head_dtype)).float()  # (B, V)
            b_idx = torch.arange(input_ids.shape[0], device=input_ids.device)
            ref_Ids = ref_token_ids.clamp(min=0, max=site_logits.shape[-1] - 1)
            mut_Ids = mut_token_ids.clamp(min=0, max=site_logits.shape[-1] - 1)
            valid_mut = (ref_token_ids >= 0) & (mut_token_ids >= 0) & (ref_token_ids != mut_token_ids)
            diff_logits = (site_logits[b_idx, mut_Ids] - site_logits[b_idx, ref_Ids]).unsqueeze(-1)
            lora_llr = torch.where(valid_mut.unsqueeze(-1), diff_logits * 0.1, lora_llr)

        fused = torch.cat(
            [
                F.layer_norm(h_mut, (self.hidden_dim,)),
                F.layer_norm(h_wt, (self.hidden_dim,)),
                F.layer_norm(h_diff, (self.hidden_dim,)),
                F.layer_norm(h_ctx, (self.hidden_dim,)),
                seq_priors,
            ],
            dim=-1,
        )

        highway_in = torch.cat([seq_priors, lora_llr], dim=-1)
        out = self.site_proj(fused) + self.prior_highway(highway_in)
        return out.squeeze(-1)


class EndToEndPLMPredictor(FitnessPredictor):
    """End-to-End Parameter-Efficient Fine-Tuning (PEFT) Protein Language Model Predictor.

    Fine-tunes transformer attention layers via native PyTorch LoRA adapters directly
    from tokenized amino acid sequence inputs, using mutation-site indexed pooling,
    dynamic windowing for long sequences, and rank-regularized composite loss.
    """

    def __init__(
        self,
        model_name: str = "facebook/esm2_t6_8M_UR50D",
        lora_r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        target_modules: Sequence[str] = ("query", "value"),
        head_hidden_dim: int = 128,
        head_dropout: float = 0.1,
        learning_rate: float = 5e-4,
        weight_decay: float = 1e-2,
        batch_size: int = 32,
        max_epochs: int = 10,
        patience: int = 3,
        lambda_rank: float = 0.5,
        huber_delta: float = 1.0,
        seed: int = 42,
        device: Optional[str] = None,
        torch_dtype: Optional[torch.dtype] = None,
        attn_implementation: Optional[str] = None,
        max_seq_len: int = 256,
        lora_layers: Optional[int] = None,
        wt_sequence: Optional[str] = None,
    ) -> None:
        super().__init__(name=f"E2E_PLM_{model_name.split('/')[-1]}")
        self.model_name = model_name
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = list(target_modules)
        self.head_hidden_dim = head_hidden_dim
        self.head_dropout = head_dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.lambda_rank = lambda_rank
        self.huber_delta = huber_delta
        self.seed = seed
        self.torch_dtype = torch_dtype
        self.attn_implementation = attn_implementation
        self.max_seq_len = max_seq_len
        self.lora_layers = lora_layers
        self.wt_sequence = wt_sequence

        # Device selection: test CUDA tensor execution or fallback to CPU
        if device is not None:
            self.device_str = device
        else:
            self.device_str = self._resolve_device()
        self.device = torch.device(self.device_str)

        self.tokenizer: Optional[Any] = None
        self.model: Optional[E2EProteinRegressionModel] = None
        self.best_val_spearman: float = -1.0
        self.training_history: List[Dict[str, float]] = []

        # Cached wild-type reference tables and prior normalization statistics
        self.wt_hidden_table: Optional[torch.Tensor] = None  # (L, D) on CPU
        self.wt_aa_logits: Optional[Dict[Tuple[int, str], float]] = None
        self.prior_mean: Optional[np.ndarray] = None
        self.prior_std: Optional[np.ndarray] = None

    def _resolve_device(self) -> str:
        if torch.cuda.is_available():
            try:
                t = torch.zeros(1, device="cuda")
                _ = t + 1
                return "cuda"
            except Exception:
                pass
        return "cpu"

    def _is_t5_model(self) -> bool:
        lower = self.model_name.lower()
        return "t5" in lower or "ankh" in lower

    def _tokenize_sequences(self, sequences: List[str]) -> Dict[str, torch.Tensor]:
        assert self.tokenizer is not None
        lower = self.model_name.lower()
        if "prot_t5_base_mt" in lower:
            three_letter = [" ".join(AA_1_TO_3.get(c, "Xaa") for c in s) for s in sequences]
            return self.tokenizer(three_letter, padding=True, return_tensors="pt")
        if "prot_t5" in lower:
            spaced = [" ".join(list(s)) for s in sequences]
            return self.tokenizer(spaced, padding=True, return_tensors="pt")
        if self._is_t5_model():
            tokenized = [list(s) for s in sequences]
            return self.tokenizer(tokenized, is_split_into_words=True, padding=True, return_tensors="pt")
        return self.tokenizer(sequences, padding=True, return_tensors="pt")

    def _load_tokenizer(self, local_only: bool = True) -> Any:
        try:
            return AutoTokenizer.from_pretrained(self.model_name, local_files_only=local_only)
        except Exception:
            return AutoTokenizer.from_pretrained(self.model_name, local_files_only=local_only, use_fast=False)

    def _init_model(self) -> None:
        """Initializes tokenizer, base PLM model (ESM or T5/Ankh), injects LoRA, and builds regression head."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        if self.device_str == "cpu":
            num_cores = os.cpu_count() or 8
            torch.set_num_threads(num_cores)
            load_dtype = torch.float32
            attn_impl = "eager"
        else:
            load_dtype = self.torch_dtype if self.torch_dtype is not None else torch.bfloat16
            attn_impl = self.attn_implementation if self.attn_implementation is not None else "sdpa"

        is_t5 = self._is_t5_model()
        lm_head: Optional[nn.Module] = None

        if is_t5:
            from transformers import T5EncoderModel
            model_cls = T5EncoderModel
            if set(self.target_modules) == {"query", "value"}:
                self.target_modules = ["q", "v"]
            try:
                self.tokenizer = self._load_tokenizer(local_only=True)
                base_esm = model_cls.from_pretrained(
                    self.model_name,
                    local_files_only=True,
                    dtype=load_dtype,
                )
            except Exception:
                self.tokenizer = self._load_tokenizer(local_only=False)
                base_esm = model_cls.from_pretrained(self.model_name, dtype=load_dtype)
        else:
            # Load EsmForMaskedLM when available so we retain the pre-trained lm_head without pooler warnings
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
                try:
                    mlm = AutoModelForMaskedLM.from_pretrained(
                        self.model_name,
                        local_files_only=True,
                        dtype=load_dtype,
                        attn_implementation=attn_impl,
                    )
                except Exception:
                    mlm = AutoModelForMaskedLM.from_pretrained(
                        self.model_name,
                        local_files_only=True,
                        dtype=load_dtype,
                    )
                base_esm = getattr(mlm, "esm", mlm)
                lm_head = getattr(mlm, "lm_head", None)
            except Exception:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                try:
                    mlm = AutoModelForMaskedLM.from_pretrained(
                        self.model_name,
                        dtype=load_dtype,
                        attn_implementation=attn_impl,
                    )
                    base_esm = getattr(mlm, "esm", mlm)
                    lm_head = getattr(mlm, "lm_head", None)
                except Exception:
                    base_esm = AutoModel.from_pretrained(self.model_name, dtype=load_dtype)

        # Freeze all base model parameters
        for p in base_esm.parameters():
            p.requires_grad = False
        if lm_head is not None:
            for p in lm_head.parameters():
                p.requires_grad = False

        # Identify candidate parent modules for LoRA injection
        candidate_modules: List[Tuple[str, nn.Module, str]] = []
        for name, module in base_esm.named_modules():
            for target in self.target_modules:
                if hasattr(module, target) and isinstance(getattr(module, target), nn.Linear):
                    candidate_modules.append((name, module, target))

        # Optionally restrict LoRA injection to the top K layers to bound activation VRAM on large backbones
        if self.lora_layers is not None and self.lora_layers > 0:
            max_candidates = self.lora_layers * len(self.target_modules)
            candidate_modules = candidate_modules[-max_candidates:]

        num_injected = 0
        for _, module, target in candidate_modules:
            orig = getattr(module, target)
            lora_wrap = E2ELoRALinear(
                orig,
                r=self.lora_r,
                alpha=self.lora_alpha,
                dropout=self.lora_dropout,
            )
            setattr(module, target, lora_wrap)
            num_injected += 1

        logger.info(f"Injected LoRA into {num_injected} layers in {self.model_name}.")

        hidden_dim = getattr(base_esm.config, "hidden_size", getattr(base_esm.config, "d_model", 768))
        self.model = E2EProteinRegressionModel(
            base_model=base_esm,
            hidden_dim=hidden_dim,
            head_hidden_dim=self.head_hidden_dim,
            dropout=self.head_dropout,
            lm_head=lm_head,
            prior_dim=PRIOR_DIM,
        ).to(self.device)

    @staticmethod
    def _infer_consensus_wt(sequences: List[str]) -> str:
        """Infers the consensus wild-type sequence by taking the modal residue at each position."""
        if not sequences:
            return ""
        lengths = Counter(len(s) for s in sequences)
        modal_len = lengths.most_common(1)[0][0]
        valid = [s for s in sequences if len(s) == modal_len]
        wt_chars = []
        for i in range(modal_len):
            col = Counter(s[i] for s in valid)
            wt_chars.append(col.most_common(1)[0][0])
        return "".join(wt_chars)

    def _precompute_wt_reference(self, wt_seq: str) -> None:
        """Computes per-residue wild-type hidden states and MLM log-odds in no_grad mode."""
        assert self.model is not None and self.tokenizer is not None
        self.model.eval()
        L = len(wt_seq)
        hidden_dim = self.model.hidden_dim
        is_t5 = self._is_t5_model()
        offset = 0 if is_t5 else 1

        # For full-length reference extraction in no_grad(), batch_size=1 easily handles up to L=2048
        with torch.no_grad():
            enc = self._tokenize_sequences([wt_seq])
            ids = enc["input_ids"].to(self.device)
            mask = enc["attention_mask"].to(self.device)
            out = self.model.base_model(input_ids=ids, attention_mask=mask)
            h_full = out.last_hidden_state[0]  # (T, D)

            wt_hidden = torch.zeros((L, hidden_dim), dtype=torch.float32)
            for i in range(L):
                tok_idx = i + offset
                if tok_idx < h_full.shape[0]:
                    wt_hidden[i] = h_full[tok_idx].float().cpu()
            self.wt_hidden_table = wt_hidden

            self.wt_aa_logits = {}
            if self.model.lm_head is not None:
                head_dtype = next(self.model.lm_head.parameters()).dtype
                logits_full = self.model.lm_head(h_full.to(head_dtype)).float().cpu()  # (T, V)
                aa_tok_ids = {aa: self.tokenizer.convert_tokens_to_ids(aa) for aa in CANONICAL_AAS}
                for i, ref_aa in enumerate(wt_seq):
                    tok_idx = i + offset
                    ref_id = aa_tok_ids.get(ref_aa, -1)
                    if tok_idx < logits_full.shape[0] and isinstance(ref_id, int) and ref_id >= 0:
                        ref_logit = float(logits_full[tok_idx, ref_id])
                        for mut_aa, mut_id in aa_tok_ids.items():
                            if isinstance(mut_id, int) and mut_id >= 0:
                                self.wt_aa_logits[(i, mut_aa)] = float(logits_full[tok_idx, mut_id]) - ref_logit

    def _featurize_sequences(
        self,
        sequences: List[str],
        fit_scaler: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepares cropped token tensors, mutation masks, WT site embeddings, and normalized sequence priors."""
        assert self.tokenizer is not None and self.wt_sequence is not None and self.wt_hidden_table is not None
        wt_seq = self.wt_sequence
        L = len(wt_seq)
        hidden_dim = self.wt_hidden_table.shape[1]
        is_t5 = self._is_t5_model()
        offset = 0 if is_t5 else 1

        aa_tok_ids = {}
        if not is_t5:
            for aa in CANONICAL_AAS:
                tid = self.tokenizer.convert_tokens_to_ids(aa)
                if isinstance(tid, int):
                    aa_tok_ids[aa] = tid

        cropped_seqs: List[str] = []
        rel_mut_positions_list: List[List[int]] = []
        wt_site_embs = torch.zeros((len(sequences), hidden_dim), dtype=torch.float32)
        priors_raw = np.zeros((len(sequences), PRIOR_DIM), dtype=np.float32)
        ref_token_ids = torch.full((len(sequences),), -1, dtype=torch.long)
        mut_token_ids = torch.full((len(sequences),), -1, dtype=torch.long)

        for idx, seq in enumerate(sequences):
            min_len = min(len(seq), L)
            mut_pos = [i for i in range(min_len) if seq[i] != wt_seq[i]]

            # Dynamic mutation-centered window cropping for long sequences
            if self.max_seq_len and len(seq) > self.max_seq_len:
                center = int(round(float(np.mean(mut_pos)))) if mut_pos else (self.max_seq_len // 2)
                w_start = max(0, min(len(seq) - self.max_seq_len, center - self.max_seq_len // 2))
                w_end = w_start + self.max_seq_len
            else:
                w_start, w_end = 0, len(seq)

            cropped = seq[w_start:w_end]
            cropped_seqs.append(cropped)
            rel_pos = [p - w_start for p in mut_pos if w_start <= p < w_end]
            rel_mut_positions_list.append(rel_pos)

            if mut_pos:
                wt_site_embs[idx] = self.wt_hidden_table[mut_pos].mean(dim=0)
                first_p = mut_pos[0]
                ref_token_ids[idx] = aa_tok_ids.get(wt_seq[first_p], -1)
                mut_token_ids[idx] = aa_tok_ids.get(seq[first_p], -1)
            else:
                wt_site_embs[idx] = self.wt_hidden_table[w_start:min(w_end, L)].mean(dim=0)

            # Construct 49-dim sequence-derived biophysical + substitution + log-odds prior vector
            ref_oh = np.zeros(20, dtype=np.float32)
            mut_oh = np.zeros(20, dtype=np.float32)
            d_charge = 0.0
            d_hydro = 0.0
            d_vol = 0.0
            blosum_sum = 0.0
            llr_sum = 0.0

            for p in mut_pos:
                r_aa = wt_seq[p]
                m_aa = seq[p]
                if r_aa in AA_TO_IDX:
                    ref_oh[AA_TO_IDX[r_aa]] += 1.0 / len(mut_pos)
                if m_aa in AA_TO_IDX:
                    mut_oh[AA_TO_IDX[m_aa]] += 1.0 / len(mut_pos)
                d_charge += PHYSIOLOGICAL_CHARGE.get(m_aa, 0.0) - PHYSIOLOGICAL_CHARGE.get(r_aa, 0.0)
                d_hydro += KYTE_DOOLITTLE_HYDROPATHY.get(m_aa, 0.0) - KYTE_DOOLITTLE_HYDROPATHY.get(r_aa, 0.0)
                d_vol += (RESIDUE_VDW_VOLUME.get(m_aa, 0.0) - RESIDUE_VDW_VOLUME.get(r_aa, 0.0)) / 100.0
                blosum_sum += float(BLOSUM62_MATRIX.get((r_aa, m_aa), -4.0))
                if self.wt_aa_logits and (p, m_aa) in self.wt_aa_logits:
                    llr_sum += self.wt_aa_logits[(p, m_aa)]
                else:
                    llr_sum += float(BLOSUM62_MATRIX.get((r_aa, m_aa), -4.0))

            mean_rel_pos = float(np.mean(mut_pos)) / max(L, 1) if mut_pos else 0.5
            scalars = np.array(
                [
                    float(len(mut_pos)),
                    llr_sum,
                    blosum_sum,
                    d_charge,
                    d_hydro,
                    d_vol,
                    mean_rel_pos,
                    math.sin(2.0 * math.pi * mean_rel_pos),
                    math.cos(2.0 * math.pi * mean_rel_pos),
                ],
                dtype=np.float32,
            )
            priors_raw[idx, :20] = ref_oh
            priors_raw[idx, 20:40] = mut_oh
            priors_raw[idx, 40:] = scalars

        if fit_scaler or self.prior_mean is None or self.prior_std is None:
            self.prior_mean = priors_raw.mean(axis=0)
            self.prior_std = np.where(priors_raw.std(axis=0) > 1e-6, priors_raw.std(axis=0), 1.0)

        priors_norm = (priors_raw - self.prior_mean) / self.prior_std
        seq_priors = torch.tensor(priors_norm, dtype=torch.float32)

        enc = self._tokenize_sequences(cropped_seqs)
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        T = input_ids.shape[1]

        mut_mask = torch.zeros((len(sequences), T), dtype=torch.float32)
        for idx, rel_pos in enumerate(rel_mut_positions_list):
            placed = False
            for rp in rel_pos:
                tok_idx = rp + offset
                if 0 <= tok_idx < T:
                    mut_mask[idx, tok_idx] = 1.0
                    placed = True
            if not placed:
                mut_mask[idx] = attention_mask[idx].float()

        return input_ids, attention_mask, mut_mask, wt_site_embs, seq_priors, ref_token_ids, mut_token_ids

    def fit_sequences(
        self,
        train_sequences: List[str],
        train_targets: np.ndarray,
        val_sequences: Optional[List[str]] = None,
        val_targets: Optional[np.ndarray] = None,
    ) -> "EndToEndPLMPredictor":
        """Fits the end-to-end LoRA model directly from sequence strings and continuous fitness targets."""
        self._init_model()
        assert self.model is not None and self.tokenizer is not None

        if not self.wt_sequence:
            self.wt_sequence = self._infer_consensus_wt(train_sequences)

        self._precompute_wt_reference(self.wt_sequence)

        (
            train_ids,
            train_mask,
            train_mut_mask,
            train_wt_emb,
            train_priors,
            train_ref_ids,
            train_mut_ids,
        ) = self._featurize_sequences(train_sequences, fit_scaler=True)
        train_y = torch.tensor(train_targets, dtype=torch.float32)

        train_dataset = TensorDataset(
            train_ids,
            train_mask,
            train_mut_mask,
            train_wt_emb,
            train_priors,
            train_ref_ids,
            train_mut_ids,
            train_y,
        )
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        val_loader = None
        if val_sequences is not None and val_targets is not None and len(val_sequences) > 0:
            (
                val_ids,
                val_mask,
                val_mut_mask,
                val_wt_emb,
                val_priors,
                val_ref_ids,
                val_mut_ids,
            ) = self._featurize_sequences(val_sequences, fit_scaler=False)
            val_y = torch.tensor(val_targets, dtype=torch.float32)
            val_dataset = TensorDataset(
                val_ids,
                val_mask,
                val_mut_mask,
                val_wt_emb,
                val_priors,
                val_ref_ids,
                val_mut_ids,
                val_y,
            )
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)

        criterion = CompositeRankLoss(rank_weight=self.lambda_rank, huber_delta=self.huber_delta)

        lora_params = [p for n, p in self.model.named_parameters() if p.requires_grad and "base_model" in n]
        head_params = [p for n, p in self.model.named_parameters() if p.requires_grad and "base_model" not in n]
        trainable_params = lora_params + head_params

        optimizer = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": self.learning_rate},
                {"params": head_params, "lr": self.learning_rate * 3.0},
            ],
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.max_epochs, eta_min=1e-5)

        best_weights = None
        epochs_without_improvement = 0

        logger.info(
            f"Beginning E2E LoRA fine-tuning for up to {self.max_epochs} epochs "
            f"({len(train_dataset)} samples, window_len={train_ids.shape[1]})..."
        )

        for epoch in range(1, self.max_epochs + 1):
            t_epoch_start = time.time()
            self.model.train()
            total_train_loss = 0.0
            num_batches = 0

            for b_ids, b_mask, b_mut_mask, b_wt_emb, b_priors, b_ref, b_mut, b_targets in train_loader:
                b_ids = b_ids.to(self.device)
                b_mask = b_mask.to(self.device)
                b_mut_mask = b_mut_mask.to(self.device)
                b_wt_emb = b_wt_emb.to(self.device)
                b_priors = b_priors.to(self.device)
                b_ref = b_ref.to(self.device)
                b_mut = b_mut.to(self.device)
                b_targets = b_targets.to(self.device)

                optimizer.zero_grad()
                preds = self.model(b_ids, b_mask, b_mut_mask, b_wt_emb, b_priors, b_ref, b_mut)
                loss = criterion(preds, b_targets)
                loss.backward()
                nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()

                total_train_loss += loss.item()
                num_batches += 1

            scheduler.step()
            avg_train_loss = total_train_loss / max(num_batches, 1)

            val_metrics = self._evaluate_loader(val_loader) if val_loader else {}
            val_spearman = val_metrics.get("spearman", 0.0)
            t_epoch = time.time() - t_epoch_start

            logger.info(
                f"Epoch {epoch}/{self.max_epochs} | Train Loss: {avg_train_loss:.4f} | "
                f"Val Rho: {val_spearman:.4f} | Time: {t_epoch:.1f}s"
            )

            self.training_history.append({
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "val_spearman": val_spearman,
                "val_mae": val_metrics.get("mae", 0.0),
            })

            # Checkpoint tracking on validation Spearman correlation
            if val_loader:
                if val_spearman > self.best_val_spearman:
                    self.best_val_spearman = val_spearman
                    best_weights = copy.deepcopy(self.model.state_dict())
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= self.patience:
                        logger.info(f"Early stopping triggered at epoch {epoch}.")
                        break

        if best_weights is not None:
            self.model.load_state_dict(best_weights)

        self.is_fitted = True
        return self

    def _evaluate_loader(self, loader: Optional[DataLoader]) -> Dict[str, float]:
        if loader is None or self.model is None:
            return {}
        self.model.eval()
        all_preds: List[float] = []
        all_targets: List[float] = []

        with torch.no_grad():
            for b_ids, b_mask, b_mut_mask, b_wt_emb, b_priors, b_ref, b_mut, b_targets in loader:
                b_ids = b_ids.to(self.device)
                b_mask = b_mask.to(self.device)
                b_mut_mask = b_mut_mask.to(self.device)
                b_wt_emb = b_wt_emb.to(self.device)
                b_priors = b_priors.to(self.device)
                b_ref = b_ref.to(self.device)
                b_mut = b_mut.to(self.device)
                preds = self.model(b_ids, b_mask, b_mut_mask, b_wt_emb, b_priors, b_ref, b_mut)
                all_preds.extend(preds.cpu().tolist())
                all_targets.extend(b_targets.cpu().tolist())

        preds_arr = np.array(all_preds)
        targets_arr = np.array(all_targets)

        from scipy.stats import spearmanr
        rho, _ = spearmanr(preds_arr, targets_arr)
        mae = float(np.mean(np.abs(preds_arr - targets_arr)))
        return {"spearman": float(rho) if not np.isnan(rho) else 0.0, "mae": mae}

    def predict_sequences(self, sequences: List[str]) -> np.ndarray:
        """Generates continuous fitness predictions for candidate sequence strings."""
        if not self.is_fitted or self.model is None or self.tokenizer is None:
            raise RuntimeError("EndToEndPLMPredictor must be fitted before predict.")

        self.model.eval()
        (
            ids,
            mask,
            mut_mask,
            wt_emb,
            priors,
            ref_ids,
            mut_ids,
        ) = self._featurize_sequences(sequences, fit_scaler=False)
        dataset = TensorDataset(ids, mask, mut_mask, wt_emb, priors, ref_ids, mut_ids)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        all_preds: List[float] = []
        with torch.no_grad():
            for b_ids, b_mask, b_mut_mask, b_wt_emb, b_priors, b_ref, b_mut in loader:
                b_ids = b_ids.to(self.device)
                b_mask = b_mask.to(self.device)
                b_mut_mask = b_mut_mask.to(self.device)
                b_wt_emb = b_wt_emb.to(self.device)
                b_priors = b_priors.to(self.device)
                b_ref = b_ref.to(self.device)
                b_mut = b_mut.to(self.device)
                preds = self.model(b_ids, b_mask, b_mut_mask, b_wt_emb, b_priors, b_ref, b_mut)
                all_preds.extend(preds.cpu().tolist())

        return np.array(all_preds, dtype=np.float64)

    # Standard FitnessPredictor interface implementation
    def fit(
        self,
        X_train: Union[np.ndarray, List[str]],
        y_train: np.ndarray,
        X_val: Optional[Union[np.ndarray, List[str]]] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "EndToEndPLMPredictor":
        """Fits predictor accepting string sequences or token-id matrices."""
        train_seqs = [str(x) for x in X_train]
        val_seqs = [str(x) for x in X_val] if X_val is not None else None
        return self.fit_sequences(train_seqs, y_train, val_sequences=val_seqs, val_targets=y_val)

    def predict(self, X: Union[np.ndarray, List[str]]) -> np.ndarray:
        """Predicts fitness accepting string sequences or token-id matrices."""
        seqs = [str(x) for x in X]
        return self.predict_sequences(seqs)

    def get_params(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "target_modules": self.target_modules,
            "head_hidden_dim": self.head_hidden_dim,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "lambda_rank": self.lambda_rank,
            "device": self.device_str,
            "best_val_spearman": self.best_val_spearman,
            "max_seq_len": self.max_seq_len,
            "lora_layers": self.lora_layers,
            "wt_sequence": self.wt_sequence,
        }

    def save(self, file_path: Union[str, Path]) -> None:
        """Serializes predictor configuration and trained weights."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Cannot save an unfitted EndToEndPLMPredictor.")
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        trainable_state = {
            name: param.cpu() for name, param in self.model.named_parameters() if param.requires_grad
        }
        checkpoint = {
            "params": self.get_params(),
            "trainable_state": trainable_state,
            "wt_hidden_table": self.wt_hidden_table,
            "wt_aa_logits": self.wt_aa_logits,
            "prior_mean": self.prior_mean,
            "prior_std": self.prior_std,
        }
        torch.save(checkpoint, path)

    def load(self, file_path: Union[str, Path]) -> "EndToEndPLMPredictor":
        """Loads serialized weights into predictor."""
        path = Path(file_path)
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        params = checkpoint["params"]
        self.model_name = params["model_name"]
        self.lora_r = params["lora_r"]
        self.lora_alpha = params["lora_alpha"]
        self.lora_dropout = params["lora_dropout"]
        self.target_modules = params["target_modules"]
        self.head_hidden_dim = params["head_hidden_dim"]
        self.max_seq_len = params.get("max_seq_len", 256)
        self.lora_layers = params.get("lora_layers", None)
        self.wt_sequence = params.get("wt_sequence", None)
        self.wt_hidden_table = checkpoint.get("wt_hidden_table", None)
        self.wt_aa_logits = checkpoint.get("wt_aa_logits", None)
        self.prior_mean = checkpoint.get("prior_mean", None)
        self.prior_std = checkpoint.get("prior_std", None)

        self._init_model()
        assert self.model is not None
        model_state = self.model.state_dict()
        model_state.update(checkpoint["trainable_state"])
        self.model.load_state_dict(model_state)
        self.is_fitted = True
        return self
