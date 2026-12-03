# Phase 9.3 Prospective Experimental Validation & External Replication Protocol

- **Protocol Version**: `phase9_3_v1.0`
- **Protocol SHA-256**: `60c82fd7ad65d9f7fa2198d969e0dfa6ddcdf78379b7b1b1244e4e09513fe03d`
- **Frozen Manifest SHA-256**: `cf77e655508cb445102baafe2a26b6a84f42b0b3348ecf801ea2f3b249dfad3c`
- **Blinding Seed**: `20260930` | **Total Randomized Assay Wells**: `141` (`3` replicates/variant, `6` WT replicates/target)

## Separate Scientific Claims & Primary Endpoints
1. **Endpoint 1 — Prospective Validation**: Spearman rho, Pearson r, MAE, RMSE, uncertainty-error rho, and top-half enrichment computed strictly on previously unmeasured prospective_candidate entries.
2. **Endpoint 2 — Experimental Improvement**: Replicate-level assay comparison against measured wildtype_control and single-mutant controls (delta vs WT, Welch t-test with Holm-Bonferroni FWER control, fraction beating WT and best single control).
3. **Endpoint 3 — External Generalization**: Out-of-distribution single-to-multi replication on a locked, previously untouched external protein target.

## Blinding Guarantees (Algorithm-Agnostic Operator Sheets)
- Operator-facing sheets exclude entry_id, role, mutation_string, algorithm, rank, predicted_fitness, epistemic_uncertainty, uncertainty_adjusted_fitness, esm2_masked_conditional_llr, and selection_rationale.
- Sample ordering and 96-well plate positions are randomized per plate via blinding_seed.
- Raw replicate measurements are preserved prior to controlled unblinding.

## Frozen Entry Counts by Target & Role

| Target | Prospective Candidates (`UNMEASURED`) | WT Controls | Positive Controls | Negative Controls | Constituent Single Controls |
|---|:---:|:---:|:---:|:---:|:---:|
| **GB1** | 10 | 1 | 2 | 2 | 10 |
| **GFP** | 10 | 1 | 2 | 2 | 5 |

## Untouched External Replication Target Lock
- **Target**: `YAP1_WW_Domain` (`YAP1_HUMAN_Araya_2012`, UniProt `P46937`)
- **Status**: `RESERVED_UNTOUCHED`
- **Lock SHA-256**: `1779f38f94704b58ef98fc0fb71b1ca6449a0610e17691f1b0a4b7a0393ec097`
- **Verified Excluded from Prior Tuning**: `BLAT_ECOLX_Firnberg_2014, BRCA1_HUMAN_Findlay_2018, GFP_AEQVI_Sarkisyan_2016, P53_HUMAN_Giacomelli_NULL_Nutlin_2018, SPG1_STRSG_Olson_2014`
