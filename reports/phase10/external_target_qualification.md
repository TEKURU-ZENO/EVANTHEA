# Phase 10.0 External Target Qualification: `YAP1_HUMAN_Araya_2012`

- **Target**: `YAP1_WW_Domain` (`UniProt P46937`, `WW_domain_triple_stranded_beta_sheet`)
- **FASTA Header**: `>sp|P46937|YAP1_HUMAN Transcriptional coactivator YAP1 OS=Homo sapiens OX=9606 GN=YAP1 PE=1 SV=2`
- **Reference Sequence Length**: `504` aa | **WT SHA-256**: `1f9731060cb9348220b6f678ebb8f028cd0e938c846a3d0eee6bc3ee788d8bc4`
- **Publication**: Araya et al. (2012), PNAS 109(42):16858-16863 — 'A fundamental protein property, thermodynamic stability, revealed solely from large-scale measurements of protein function'.
- **Assay Type**: Phage-display WW-domain peptide-ligand binding deep mutational scanning
- **Fitness Score Semantics**: DMS_score: enrichment ratio / binding fitness relative to wild-type WW domain; DMS_score_bin: binary enrichment split (5038 positive / 5037 negative).
- **License & Source**: ProteinGym v1 substitutions benchmark (HuggingFace ICML2022/ProteinGym; MIT benchmark curation, original supplementary data PNAS Araya et al. 2012); UniProtKB P46937 (CC BY 4.0).
- **Mutated Region**: 1-based positions `170..203` (`34` sites)
- **Qualification Verdict**: `QUALIFIED`

## Exhaustive Data Integrity Summary

| Metric | Value |
|---|---|
| Total CSV rows scanned | `10,075` |
| Valid rows retained | `10,075` |
| Reference-residue mismatches | `0` |
| Out-of-bounds coordinates | `0` |
| Invalid amino acid characters | `0` |
| Duplicate records collapsed | `0` |
| Unique single mutants (`order=1`) | `362` |
| Unique multi-mutants (`order=2`) | `9,713` |
| Order distribution | `{'1': 362, '2': 9713}` |
| Score range `[min, median, max]` | `[0.0038, 0.6236, 9.8356]` (mean=0.8603, std=0.8119) |
| Per-replicate columns in CSV | `False` |

## Qualification Notes
- Mutated positions span 1-based residues 170..203 (34 sites) corresponding to the YAP1 WW1 domain within full-length 504-aa P46937.
- Zero reference-residue mismatches, zero OOB coordinates, and zero duplicate mutant records across all 10,075 rows.
- Raw CSV contains single aggregated DMS_score per variant (no separate per-replicate columns).
