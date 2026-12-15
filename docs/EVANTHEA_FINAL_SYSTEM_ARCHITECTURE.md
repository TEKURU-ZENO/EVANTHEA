# EVANTHEA — Final Computational System Architecture

## Layered Modular Architecture (`src/evanthea/`)
1. **Data, Sequences & Protein Language Models (`data/`, `protein/`, `predictors/`, `benchmark/`)**: Canonical 1-based residue indexing, ProteinGym & FireProtDB adapters (`ddG`/`dTm` separated), leakage-verified split engine, ESM-2 150M masked marginals & LoRA fine-tuning.
2. **Semantic Evolutionary Memory (`memory/`)**: SQLite store, exact NumPy vector similarity, and 6 semantic memory modules (`Sequence`, `Mutation`, `Interaction`, `Lineage`, `Population`, `Landscape`) preserving `MEASURED` vs `PREDICTED` provenance.
3. **Multi-Objective Evolutionary Intelligence (`optimization/`, `evolution/`, `mutation/`)**: Typed provenance-aware objectives, hard/soft/uncertain constraints, NSGA-II/NSGA-III/SPEA2/MOEA-D, crowding distance, and Pareto archive management.
4. **Adaptive Strategy Learning (`rl/`)**: POMDP `EvolutionaryStrategyEnv`, constraint-safe discrete/continuous operator actions, and `DQN` / `PPO` / `SAC` / `LinUCB` / `HierarchicalRLController`.
5. **Structural Intelligence (`structure/`)**: 6-class `StructureRegistry`, QC, SASA/dihedral geometry, NetworkX interaction graphs, GPU OpenMM AMBER14 relaxation & ensembles (`UNAVAILABLE` non-fabrication invariant).
6. **Uncertainty & Active Learning (`uncertainty/`, `active_learning/`)**: 7-dim multi-source uncertainty committee, dev-only conformal/temperature calibration, hindsight-free `AcquisitionDecisionRecord`, and cost scheduler.
7. **Autonomous Evolutionary Workbench (`workbench/`)**: SHA-256 `ExperimentSpec`, 10-state FSM `ExperimentOrchestrator`, `DecisionRouter`, canonical 9-hash checkpoint recovery, 13-metric `ComputeResourceManager`, `HumanInterventionController`, and 12-dim `ScientificProvenanceAuditor`.
8. **Independent Final Validation Layer (`validation/`)**: Artifact/leakage/structure/reproduction/generalization/ablation/robustness/efficiency/24-gate verification.
