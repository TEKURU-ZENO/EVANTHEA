# Phase 18.1 Final Report: Artifact, Dataset, Split-Leakage & Structural Evidence Integrity

## 1. Overall Integrity Verdict: **PASS**

- **Datasets Verified (`18.1A`)**: `8/8` passed SHA-256 CSV/FASTA, residue-mapping, and score-sign checks ([`dataset_integrity.csv`](dataset_integrity.csv)).
- **Split & Hindsight Leakage Checks (`18.1B`)**: `17/17` passed zero-overlap, unmeasured-None, calibration-isolation, and target-role lock checks ([`leakage_audit.csv`](leakage_audit.csv)).
- **3D Structure & Non-Fabrication Checks (`18.1C`)**: `7/7` passed PDB/AFDB SHA-256 and `UNAVAILABLE` missingness honesty checks (`P53` and `CI-2` confirmed `UNAVAILABLE`/`None`) ([`structure_integrity.csv`](structure_integrity.csv)).
- **Historical & Protocol Artifact Checks (`18.1D`)**: `14/14` verified present and non-empty ([`model_artifact_audit.csv`](model_artifact_audit.csv)).

## 2. Frozen Phase 18.0 Protocol & Manifest SHA-256 Digest Table

| Frozen Protocol / Manifest File | SHA-256 Digest |
|---|---|
| `configs/validation/ablation_manifest.yaml` | `46cce46f440b2ea9415a322650d0f758a415edbbabeadb017806d8e6d54a2f90` |
| `configs/validation/benchmark_manifest.yaml` | `8ea1ff28936c9d53b8509b5a33d3fa0442cbd6d6997501cd3ca4fe2c0813ea59` |
| `configs/validation/final_validation.yaml` | `5b0fd54ec0cf4673ce26420e8708384e4c613a1c573112e399da05f0bafee91b` |
| `configs/validation/generalization_manifest.yaml` | `cf2857d5b06f74e8cc9a0da22450dbf8f3741b8d33c1b945a8d554a46e20f529` |
| `configs/validation/reproduction_manifest.yaml` | `361a9096564363f68b36973b0ba3fe9bf282b3361961a6f691f4d3035933cbb2` |
| `configs/validation/statistical_manifest.yaml` | `58e193b0b1f707882f108c31ae51cb56611890a64359940d17e2ad2ba4c2e0ce` |
| `configs/validation/target_manifest.yaml` | `e20766a45a3f197f6421d1ecc90b8ee6e9e08f17d8afeb5349106e9e8ac7269e` |
| `protocols/PHASE18_CLAIM_REGISTER.md` | `860ab25076601bcf7533e1937b5593e8e75f501a86cf803cbc29220026994fca` |
| `protocols/PHASE18_MASTER_BLUEPRINT.md` | `92010fda8ca274512489509bb2555b6722d468ca5a1cd4e9b3fa356b05b20ea8` |
| `protocols/PHASE18_MASTER_PROTOCOL.md` | `7585b5e9946836421284772f6c32e880cfb7048ebe207fca2ccbe6e62f85321a` |
| `protocols/PHASE18_VALIDATION_MANIFEST.yaml` | `752774d4c7484c7479134be0b4af20b6ada46b947eb240fd1ac512b5221dd726` |
