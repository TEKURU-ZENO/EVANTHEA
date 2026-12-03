# Phase 9.2 Prospective Wet-Lab Candidate Shortlist

> [!IMPORTANT]
> All candidates below are **computationally proposed (`UNMEASURED`)** variants verified absent from
> the complete ProteinGym experimental datasets (`GFP_AEQVI_Sarkisyan_2016` and `SPG1_STRSG_Olson_2014`).
> Shortlist scope: **GFP** candidates are `order=2` double mutants from the 20 de novo runs (`max_mutations_per_variant=2`),
> while **GB1** candidates are `order=3` triple mutants from the 10-seed prospective `max_mutations_per_variant=3` exploration.
> No wet-lab improvement is claimed prior to physical synthesis and experimental assaying.
> Structural screens evaluate WT crystal-template perturbations (`backbone_N_CA_C_O_plus_CB_only`, `EvidenceType.INFERRED`), not full all-atom side-chain folding.

| Target | Mutations | Order | Discovery Consensus (Runs) | Adj Pred (±σ) | True Masked ESM-2 ΔLLR | Template Screen (RMSD) | Status |
|---|---|:---:|:---:|:---:|:---:|:---:|---|
| **GFP** | `V163I:S175T` | 2 | 15 (adaptive_closed_loop) | **4.0643** (±0.219) | -0.425 | `PASS` (0.01 Å, BB+CB) | `UNMEASURED` |
| **GFP** | `V163I:H231Y` | 2 | 11 (adaptive_closed_loop) | **4.1115** (±0.303) | 0.225 | `PASS` (0.01 Å, BB+CB) | `UNMEASURED` |
| **GFP** | `R73K:H231Y` | 2 | 11 (adaptive_closed_loop) | **4.1041** (±0.261) | 1.376 | `PASS` (0.00 Å, BB+CB) | `UNMEASURED` |
| **GFP** | `S175T:H231Y` | 2 | 11 (adaptive_closed_loop) | **4.0813** (±0.181) | 0.677 | `PASS` (0.00 Å, BB+CB) | `UNMEASURED` |
| **GFP** | `Y39F:H231Y` | 2 | 10 (adaptive_closed_loop) | **4.1358** (±0.410) | 0.743 | `PASS` (0.00 Å, BB+CB) | `UNMEASURED` |
| **GFP** | `L178I:H231Y` | 2 | 10 (adaptive_closed_loop) | **4.0764** (±0.322) | 0.653 | `PASS` (0.00 Å, BB+CB) | `UNMEASURED` |
| **GFP** | `S175T:Q184E` | 2 | 10 (adaptive_closed_loop) | **4.0636** (±0.211) | 0.591 | `PASS` (0.00 Å, BB+CB) | `UNMEASURED` |
| **GFP** | `N105S:H231Y` | 2 | 9 (adaptive_closed_loop) | **4.0711** (±0.265) | 1.309 | `PASS` (0.01 Å, BB+CB) | `UNMEASURED` |
| **GFP** | `S175T:Q204E` | 2 | 9 (adaptive_closed_loop) | **4.0418** (±0.206) | 0.384 | `PASS` (0.00 Å, BB+CB) | `UNMEASURED` |
| **GFP** | `Y39H:H231Y` | 2 | 8 (adaptive_closed_loop) | **4.1465** (±0.251) | 0.780 | `PASS` (0.00 Å, BB+CB) | `UNMEASURED` |
| **GB1** | `E245K:A250E:E268Q` | 3 | 5 (adaptive_closed_loop_order3) | **2.5004** (±0.703) | 3.369 | `PASS` (0.01 Å, BB+CB) | `UNMEASURED` |
| **GB1** | `Q228E:E245K:A250E` | 3 | 4 (adaptive_closed_loop_order3) | **2.6747** (±0.665) | 6.572 | `PASS` (0.01 Å, BB+CB) | `UNMEASURED` |
| **GB1** | `Q228K:E245K:A250E` | 3 | 4 (adaptive_closed_loop_order3) | **2.6536** (±0.653) | 6.208 | `PASS` (0.01 Å, BB+CB) | `UNMEASURED` |
| **GB1** | `E245K:A250E:D273E` | 3 | 4 (adaptive_closed_loop_order3) | **2.4435** (±0.819) | 3.449 | `PASS` (0.01 Å, BB+CB) | `UNMEASURED` |
| **GB1** | `E245K:A250E:V255A` | 3 | 3 (adaptive_closed_loop_order3) | **2.9732** (±0.656) | 9.350 | `PASS` (0.03 Å, BB+CB) | `UNMEASURED` |
| **GB1** | `E245K:A250E:V255I` | 3 | 3 (adaptive_closed_loop_order3) | **2.5385** (±0.685) | 3.825 | `PASS` (0.02 Å, BB+CB) | `UNMEASURED` |
| **GB1** | `E245K:A250E:E268D` | 3 | 3 (adaptive_closed_loop_order3) | **2.5381** (±0.675) | 4.707 | `PASS` (0.01 Å, BB+CB) | `UNMEASURED` |
| **GB1** | `E245K:A250E:E268K` | 3 | 3 (adaptive_closed_loop_order3) | **2.4692** (±0.678) | 4.153 | `PASS` (0.01 Å, BB+CB) | `UNMEASURED` |
| **GB1** | `Q228K:A250E:E268Q` | 3 | 3 (adaptive_closed_loop_order3) | **2.0835** (±0.652) | 1.278 | `PASS` (0.01 Å, BB+CB) | `UNMEASURED` |
| **GB1** | `Q228K:E245K:V255A` | 3 | 2 (adaptive_closed_loop_order3) | **2.4494** (±0.466) | 6.591 | `PASS` (0.02 Å, BB+CB) | `UNMEASURED` |
