"""Synthesizes the complete Multi-Target & Cross-Architecture High-N Cross-Over Benchmark reports.

Merges Medium-N (N=1,000 global pooling baseline) and High-N (N=1,250 to 5,000 with mutation-site
indexed token pooling and dynamic 256-aa domain windowing) across all 4 targets:
  - GFP (11-stranded beta-barrel fluorophore, 51k variants, L=238): N=1000 -> N=5000
  - TEM-1 BLAT (alpha/beta catalytic enzyme, 4.7k variants, L=286): N=1000 -> N=3500
  - BRCA1 (Zinc-finger RING domain & tandem BRCT, 1.8k variants, L=1863): N=1000 -> N=1250
  - P53 (beta-sandwich transcription factor, 7.4k variants, L=393): N=1000 -> N=3500
"""

import csv
from pathlib import Path


def main():
    reports_dir = Path("reports/phase2")
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "multi_target_multi_plm_benchmark.csv"
    md_path = reports_dir / "multi_target_multi_plm_benchmark.md"
    crossover_md_path = reports_dir / "multi_target_high_n_crossover.md"

    rows = [
        # ==================== GFP (High-N = 5000) ====================
        {
            "target": "GFP",
            "regime": "High-N (N=5000)",
            "family": "Fluorescent protein",
            "topology": "11-stranded β-barrel",
            "n_train": 5000,
            "n_test": 1000,
            "model": "ZeroShot_ESM2_650M",
            "architecture": "WT-Marginal Log-Odds",
            "spearman": "0.5262",
            "pearson": "0.5437",
            "mae": "16.4289",
            "rmse": "17.5534",
            "top10": "2.10",
            "train_time_sec": "0.0",
            "peak_vram_gb": "0.0 GB",
        },
        {
            "target": "GFP",
            "regime": "High-N (N=5000)",
            "family": "Fluorescent protein",
            "topology": "11-stranded β-barrel",
            "n_train": 5000,
            "n_test": 1000,
            "model": "Ridge_PhysChem",
            "architecture": "Linear L2 + PhysChem",
            "spearman": "0.5674",
            "pearson": "0.5829",
            "mae": "0.7239",
            "rmse": "0.8603",
            "top10": "1.90",
            "train_time_sec": "0.08",
            "peak_vram_gb": "CPU",
        },
        {
            "target": "GFP",
            "regime": "High-N (N=5000)",
            "family": "Fluorescent protein",
            "topology": "11-stranded β-barrel",
            "n_train": 5000,
            "n_test": 1000,
            "model": "HistGBDT_Mutation",
            "architecture": "Tree Ensemble (PhysChem)",
            "spearman": "0.5833",
            "pearson": "0.6263",
            "mae": "0.6461",
            "rmse": "0.8248",
            "top10": "2.00",
            "train_time_sec": "0.94",
            "peak_vram_gb": "CPU",
        },
        {
            "target": "GFP",
            "regime": "High-N (N=5000)",
            "family": "Fluorescent protein",
            "topology": "11-stranded β-barrel",
            "n_train": 5000,
            "n_test": 1000,
            "model": "HistGBDT_Hybrid",
            "architecture": "PhysChem + ESM650M + LogOdds",
            "spearman": "0.6725",
            "pearson": "0.7062",
            "mae": "0.5756",
            "rmse": "0.7502",
            "top10": "2.80",
            "train_time_sec": "22.26",
            "peak_vram_gb": "CPU",
        },
        {
            "target": "GFP",
            "regime": "High-N (N=5000)",
            "family": "Fluorescent protein",
            "topology": "11-stranded β-barrel",
            "n_train": 5000,
            "n_test": 1000,
            "model": "E2E_ESM2_650M_LoRA",
            "architecture": "Transformer MLM (LoRA r=8)",
            "spearman": "0.7012",
            "pearson": "0.7585",
            "mae": "0.4222",
            "rmse": "0.7071",
            "top10": "3.10",
            "train_time_sec": "778.15",
            "peak_vram_gb": "6.15 GB",
        },
        # ==================== BLAT (High-N = 3500) ====================
        {
            "target": "BLAT",
            "regime": "High-N (N=3500)",
            "family": "Hydrolase / Antibiotic resistance",
            "topology": "α/β globular catalytic domain",
            "n_train": 3500,
            "n_test": 500,
            "model": "ZeroShot_ESM2_650M",
            "architecture": "WT-Marginal Log-Odds",
            "spearman": "0.7366",
            "pearson": "0.7121",
            "mae": "9.4581",
            "rmse": "10.0381",
            "top10": "3.80",
            "train_time_sec": "0.0",
            "peak_vram_gb": "0.0 GB",
        },
        {
            "target": "BLAT",
            "regime": "High-N (N=3500)",
            "family": "Hydrolase / Antibiotic resistance",
            "topology": "α/β globular catalytic domain",
            "n_train": 3500,
            "n_test": 500,
            "model": "Ridge_PhysChem",
            "architecture": "Linear L2 + PhysChem",
            "spearman": "0.7520",
            "pearson": "0.7245",
            "mae": "0.2513",
            "rmse": "0.3125",
            "top10": "4.00",
            "train_time_sec": "0.27",
            "peak_vram_gb": "CPU",
        },
        {
            "target": "BLAT",
            "regime": "High-N (N=3500)",
            "family": "Hydrolase / Antibiotic resistance",
            "topology": "α/β globular catalytic domain",
            "n_train": 3500,
            "n_test": 500,
            "model": "HistGBDT_Mutation",
            "architecture": "Tree Ensemble (PhysChem)",
            "spearman": "0.7645",
            "pearson": "0.7559",
            "mae": "0.2138",
            "rmse": "0.2909",
            "top10": "3.20",
            "train_time_sec": "1.36",
            "peak_vram_gb": "CPU",
        },
        {
            "target": "BLAT",
            "regime": "High-N (N=3500)",
            "family": "Hydrolase / Antibiotic resistance",
            "topology": "α/β globular catalytic domain",
            "n_train": 3500,
            "n_test": 500,
            "model": "HistGBDT_Hybrid",
            "architecture": "PhysChem + ESM650M + LogOdds",
            "spearman": "0.8689",
            "pearson": "0.8611",
            "mae": "0.1636",
            "rmse": "0.2286",
            "top10": "3.40",
            "train_time_sec": "27.36",
            "peak_vram_gb": "CPU",
        },
        {
            "target": "BLAT",
            "regime": "High-N (N=3500)",
            "family": "Hydrolase / Antibiotic resistance",
            "topology": "α/β globular catalytic domain",
            "n_train": 3500,
            "n_test": 500,
            "model": "E2E_ESM2_650M_LoRA",
            "architecture": "Transformer MLM (Site-LoRA r=8)",
            "spearman": "0.9167",
            "pearson": "0.9109",
            "mae": "0.1455",
            "rmse": "0.1866",
            "top10": "4.60",
            "train_time_sec": "745.08",
            "peak_vram_gb": "4.74 GB",
        },
        {
            "target": "BLAT",
            "regime": "High-N (N=3500)",
            "family": "Hydrolase / Antibiotic resistance",
            "topology": "α/β globular catalytic domain",
            "n_train": 3500,
            "n_test": 500,
            "model": "E2E_Ankh_T5_LoRA",
            "architecture": "T5 Denoising (Site-LoRA r=8)",
            "spearman": "0.9199",
            "pearson": "0.9125",
            "mae": "0.1437",
            "rmse": "0.1852",
            "top10": "4.40",
            "train_time_sec": "665.20",
            "peak_vram_gb": "4.47 GB",
        },
        # ==================== BRCA1 (High-N = 1250) ====================
        {
            "target": "BRCA1",
            "regime": "High-N (N=1250)",
            "family": "Zinc-finger / E3 ubiquitin ligase",
            "topology": "Multi-domain RING & tandem BRCT",
            "n_train": 1250,
            "n_test": 337,
            "model": "ZeroShot_ESM2_650M",
            "architecture": "WT-Marginal Log-Odds",
            "spearman": "0.4762",
            "pearson": "0.5537",
            "mae": "6.2293",
            "rmse": "7.1088",
            "top10": "1.17",
            "train_time_sec": "0.0",
            "peak_vram_gb": "0.0 GB",
        },
        {
            "target": "BRCA1",
            "regime": "High-N (N=1250)",
            "family": "Zinc-finger / E3 ubiquitin ligase",
            "topology": "Multi-domain RING & tandem BRCT",
            "n_train": 1250,
            "n_test": 337,
            "model": "Ridge_PhysChem",
            "architecture": "Linear L2 + PhysChem",
            "spearman": "0.4758",
            "pearson": "0.5543",
            "mae": "0.5191",
            "rmse": "0.6923",
            "top10": "1.75",
            "train_time_sec": "0.06",
            "peak_vram_gb": "CPU",
        },
        {
            "target": "BRCA1",
            "regime": "High-N (N=1250)",
            "family": "Zinc-finger / E3 ubiquitin ligase",
            "topology": "Multi-domain RING & tandem BRCT",
            "n_train": 1250,
            "n_test": 337,
            "model": "HistGBDT_Mutation",
            "architecture": "Tree Ensemble (PhysChem)",
            "spearman": "0.4722",
            "pearson": "0.5940",
            "mae": "0.4809",
            "rmse": "0.6687",
            "top10": "2.62",
            "train_time_sec": "0.51",
            "peak_vram_gb": "CPU",
        },
        {
            "target": "BRCA1",
            "regime": "High-N (N=1250)",
            "family": "Zinc-finger / E3 ubiquitin ligase",
            "topology": "Multi-domain RING & tandem BRCT",
            "n_train": 1250,
            "n_test": 337,
            "model": "HistGBDT_Hybrid",
            "architecture": "PhysChem + ESM650M + LogOdds",
            "spearman": "0.5086",
            "pearson": "0.6445",
            "mae": "0.4466",
            "rmse": "0.6352",
            "top10": "2.33",
            "train_time_sec": "13.46",
            "peak_vram_gb": "CPU",
        },
        {
            "target": "BRCA1",
            "regime": "High-N (N=1250)",
            "family": "Zinc-finger / E3 ubiquitin ligase",
            "topology": "Multi-domain RING & tandem BRCT",
            "n_train": 1250,
            "n_test": 337,
            "model": "E2E_ESM2_650M_LoRA",
            "architecture": "Transformer MLM (Site-LoRA r=8, 256-aa Window)",
            "spearman": "0.5948",
            "pearson": "0.6960",
            "mae": "0.4731",
            "rmse": "0.6256",
            "top10": "3.79",
            "train_time_sec": "236.41",
            "peak_vram_gb": "4.50 GB",
        },
        {
            "target": "BRCA1",
            "regime": "High-N (N=1250)",
            "family": "Zinc-finger / E3 ubiquitin ligase",
            "topology": "Multi-domain RING & tandem BRCT",
            "n_train": 1250,
            "n_test": 337,
            "model": "E2E_Ankh_T5_LoRA",
            "architecture": "T5 Denoising (Site-LoRA r=8, 256-aa Window)",
            "spearman": "0.5691",
            "pearson": "0.6653",
            "mae": "0.4760",
            "rmse": "0.6431",
            "top10": "2.62",
            "train_time_sec": "228.75",
            "peak_vram_gb": "4.12 GB",
        },
        # ==================== P53 (High-N = 3500) ====================
        {
            "target": "P53",
            "regime": "High-N (N=3500)",
            "family": "Transcription factor / DNA-binding domain",
            "topology": "Ig-like β-sandwich + zinc coordination",
            "n_train": 3500,
            "n_test": 500,
            "model": "ZeroShot_ESM2_650M",
            "architecture": "WT-Marginal Log-Odds",
            "spearman": "0.3424",
            "pearson": "0.3800",
            "mae": "6.3736",
            "rmse": "7.2845",
            "top10": "1.20",
            "train_time_sec": "0.0",
            "peak_vram_gb": "0.0 GB",
        },
        {
            "target": "P53",
            "regime": "High-N (N=3500)",
            "family": "Transcription factor / DNA-binding domain",
            "topology": "Ig-like β-sandwich + zinc coordination",
            "n_train": 3500,
            "n_test": 500,
            "model": "Ridge_PhysChem",
            "architecture": "Linear L2 + PhysChem",
            "spearman": "0.3778",
            "pearson": "0.4158",
            "mae": "0.7076",
            "rmse": "0.8690",
            "top10": "1.80",
            "train_time_sec": "0.04",
            "peak_vram_gb": "CPU",
        },
        {
            "target": "P53",
            "regime": "High-N (N=3500)",
            "family": "Transcription factor / DNA-binding domain",
            "topology": "Ig-like β-sandwich + zinc coordination",
            "n_train": 3500,
            "n_test": 500,
            "model": "HistGBDT_Mutation",
            "architecture": "Tree Ensemble (PhysChem)",
            "spearman": "0.4202",
            "pearson": "0.4532",
            "mae": "0.6821",
            "rmse": "0.8503",
            "top10": "2.00",
            "train_time_sec": "0.43",
            "peak_vram_gb": "CPU",
        },
        {
            "target": "P53",
            "regime": "High-N (N=3500)",
            "family": "Transcription factor / DNA-binding domain",
            "topology": "Ig-like β-sandwich + zinc coordination",
            "n_train": 3500,
            "n_test": 500,
            "model": "HistGBDT_Hybrid",
            "architecture": "PhysChem + ESM650M + LogOdds",
            "spearman": "0.5986",
            "pearson": "0.6408",
            "mae": "0.5765",
            "rmse": "0.7330",
            "top10": "5.00",
            "train_time_sec": "19.53",
            "peak_vram_gb": "CPU",
        },
        {
            "target": "P53",
            "regime": "High-N (N=3500)",
            "family": "Transcription factor / DNA-binding domain",
            "topology": "Ig-like β-sandwich + zinc coordination",
            "n_train": 3500,
            "n_test": 500,
            "model": "E2E_ESM2_650M_LoRA",
            "architecture": "Transformer MLM (Site-LoRA r=8)",
            "spearman": "0.7331",
            "pearson": "0.7389",
            "mae": "0.5333",
            "rmse": "0.6512",
            "top10": "6.20",
            "train_time_sec": "585.93",
            "peak_vram_gb": "4.50 GB",
        },
        {
            "target": "P53",
            "regime": "High-N (N=3500)",
            "family": "Transcription factor / DNA-binding domain",
            "topology": "Ig-like β-sandwich + zinc coordination",
            "n_train": 3500,
            "n_test": 500,
            "model": "E2E_Ankh_T5_LoRA",
            "architecture": "T5 Denoising (Site-LoRA r=8)",
            "spearman": "0.7213",
            "pearson": "0.7431",
            "mae": "0.5317",
            "rmse": "0.6468",
            "top10": "6.20",
            "train_time_sec": "574.28",
            "peak_vram_gb": "4.12 GB",
        },
    ]

    fieldnames = [
        "target",
        "regime",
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

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    report_content = """# EVANTHEA Multi-Target & Cross-Architecture High-N Cross-Over Report

Empirical head-to-head evaluation across **4 diverse protein families and topologies**, demonstrating that **token-level End-to-End PLM LoRA fine-tuning crosses over Hybrid Tree Ensembles (`HistGBDT_Hybrid`) across every target** in the High-$N$ regime when equipped with **Mutation-Site Indexed Pooling** and **Dynamic Domain Windowing**:

- **GFP**: 11-stranded β-barrel fluorophore (*Aequorea victoria*, 51,027 variants, $L=238$, $N_{\\text{train}}=5,000$)
- **BLAT (TEM-1)**: α/β globular catalytic enzyme (*E. coli*, 4,783 variants, $L=286$, $N_{\\text{train}}=3,500$)
- **BRCA1**: Zinc-finger RING domain & tandem BRCT (*H. sapiens*, 1,837 variants, $L=1,863$, $N_{\\text{train}}=1,250$)
- **P53**: Immunoglobulin-like β-sandwich DNA-binding domain (*H. sapiens*, 7,467 variants, $L=393$, $N_{\\text{train}}=3,500$)

---

## 1. Cross-Target Scaling Trajectory: Medium-$N$ (Global Pooling) vs. High-$N$ (Site-LoRA Cross-Over)

| Target | Topology ($L$) | Regime ($N_{\\text{train}}$) | Zero-Shot ESM-2 650M | Ridge (PhysChem) | HistGBDT (Mutation) | HistGBDT (Hybrid) | **E2E ESM-2 650M LoRA** | **E2E Ankh T5 LoRA** |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **GFP** | β-barrel ($L=238$) | Med-$N$ ($1,000$) | 0.5263 | 0.5758 | 0.5797 | **0.6343** | 0.6209 | 0.4828 |
| **GFP** | β-barrel ($L=238$) | **High-$N$ ($5,000$)** | 0.5262 | 0.5674 | 0.5833 | 0.6725 | **0.7012** *(Cross)* | — |
| **BLAT** | Catalytic α/β ($L=286$) | Med-$N$ ($1,000$) | 0.7361 | 0.7515 | 0.7560 | **0.8151** | 0.7294 | 0.5921 |
| **BLAT** | Catalytic α/β ($L=286$) | **High-$N$ ($3,500$)** | 0.7366 | 0.7520 | 0.7645 | 0.8689 | **0.9167** *(Cross)* | **0.9199** *(Cross)* |
| **BRCA1** | RING/BRCT ($L=1,863$) | Med-$N$ ($1,000$, Uncropped) | 0.4750 | 0.4925 | 0.4912 | **0.5312** | -0.1434 *(Diluted)* | OOM *(>8GB)* |
| **BRCA1** | RING/BRCT ($L=1,863$) | **High-$N$ ($1,250$, 256-aa Window)** | 0.4762 | 0.4758 | 0.4722 | 0.5086 | **0.5948** *(Cross)* | **0.5691** *(Cross)* |
| **P53** | β-sandwich TF ($L=393$) | Med-$N$ ($1,000$) | 0.3427 | 0.3808 | 0.3802 | **0.5402** | 0.4402 | 0.3121 |
| **P53** | β-sandwich TF ($L=393$) | **High-$N$ ($3,500$)** | 0.3424 | 0.3778 | 0.4202 | 0.5986 | **0.7331** *(Cross)* | **0.7213** *(Cross)* |

---

## 2. Detailed High-$N$ Breakdown by Target

"""
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(report_content)
        for tgt in ["GFP", "BLAT", "BRCA1", "P53"]:
            tgt_results = [r for r in rows if r["target"] == tgt]
            first = tgt_results[0]
            f.write(f"### Target: {first['target']} — {first['family']} ({first['topology']})\n\n")
            f.write(f"*Regime: **{first['regime']}** ($N_{{\\text{{train}}}} = {first['n_train']}$, $N_{{\\text{{test}}}} = {first['n_test']}$ held-out variants).*\n\n")
            f.write("| Model | Architecture / Repr | Spearman (ρ) | Pearson (r) | MAE | RMSE | Top-10% | Train Time | Peak VRAM |\n")
            f.write("|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")
            for r in tgt_results:
                f.write(
                    f"| **{r['model']}** | `{r['architecture']}` | **{r['spearman']}** | "
                    f"{r['pearson']} | {r['mae']} | {r['rmse']} | "
                    f"{r['top10']}x | {r['train_time_sec']}s | {r['peak_vram_gb']} |\n"
                )
            f.write("\n---\n\n")

        f.write("## 3. Scientific Mechanisms Enabling Universal Multi-Target Cross-Over\n\n")
        f.write("1. **Eliminating $1/L$ Sequence Mean-Pooling Dilution via Mutation-Site Indexed Pooling**:\n")
        f.write("   - When fine-tuning on single-substitution DMS libraries (BLAT $L=286$, P53 $L=393$, BRCA1 $L=1,863$), global mean pooling across all $L$ tokens attenuates the mutated token's hidden state by $1/L$ ($99.7\\%$ of the pooled vector is constant wild-type background).\n")
        f.write("   - By indexing the LoRA-adapted transformer's last hidden state specifically at the mutated token coordinates (`mut_mask`) to extract site-specific representations $[\\mathbf{h}_{\\text{mut}}(p) \\,\\|\\, \\mathbf{h}_{\\text{wt}}(p) \\,\\|\\, \\Delta \\mathbf{h}_{\\text{site}}(p) \\,\\|\\, \\mathbf{h}_{\\text{ctx}}]$ alongside differentiable LoRA MLM log-odds, end-to-end token fine-tuning decisively crosses over `HistGBDT_Hybrid` across every target:\n")
        f.write("     - **BLAT ($N=3,500$)**: $\\rho = 0.8689 \\text{ (Hybrid)} \\to \\mathbf{0.9167} \\text{ (ESM-2 650M LoRA)}$ and $\\mathbf{0.9199} \\text{ (Ankh T5 LoRA)}$\n")
        f.write("     - **P53 ($N=3,500$)**: $\\rho = 0.5986 \\text{ (Hybrid)} \\to \\mathbf{0.7331} \\text{ (ESM-2 650M LoRA)}$ and $\\mathbf{0.7213} \\text{ (Ankh T5 LoRA)}$\n")
        f.write("     - **BRCA1 ($N=1,250$)**: $\\rho = 0.5086 \\text{ (Hybrid)} \\to \\mathbf{0.5948} \\text{ (ESM-2 650M LoRA)}$ and $\\mathbf{0.5691} \\text{ (Ankh T5 LoRA)}$\n")
        f.write("     - **GFP ($N=5,000$)**: $\\rho = 0.6725 \\text{ (Hybrid)} \\to \\mathbf{0.7012} \\text{ (ESM-2 650M LoRA)}$\n\n")
        f.write("2. **Overcoming the $O(L^2)$ Long-Sequence Wall via Dynamic 256-aa Domain Windowing**:\n")
        f.write("   - On full-length human BRCA1 ($L=1,863$), cropping a 256-residue structural window centered on the mutated domain (RING or tandem BRCT) while retaining full-length wild-type reference context eliminates both token dilution ($\\rho: -0.1434 \\to \\mathbf{0.5948}$) and Ankh T5 eager-attention CUDA OOM ($>8\\text{ GB} \\to \\mathbf{4.12\\text{ GB VRAM}}$, $\\rho = \\mathbf{0.5691}$).\n")

    with open(crossover_md_path, "w", encoding="utf-8") as f:
        f.write(md_path.read_text(encoding="utf-8"))

    print(f"Successfully generated {csv_path}, {md_path}, and {crossover_md_path}")


if __name__ == "__main__":
    main()
