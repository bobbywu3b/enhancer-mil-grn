# Enhancer Attention-MIL for Causal TF–Target Prediction in CD4+ T Cells

A laptop-friendly (CPU-only) ML-for-genomics project investigating why multiome gene regulatory networks (GRNs) achieve high precision on TF binding yet lower precision on causal CRISPR knockouts—and whether **Multiple-Instance Learning (MIL) with Gated Attention over candidate enhancer peaks** improves **causal edge prediction (EPR)**, **activation/repression sign concordance**, and **enhancer attribution**.

## Motivation
In primary human CD4+ T cells, an expressed protein-coding gene has on average **~103 open ATAC-seq peaks** within ±250 kb, and >90% of `(TF, gene)` pairs have at least one motif-bearing open peak nearby—yet only ~9% are true causal targets upon CRISPR knockout. Standard GRN pipelines collapse candidate peaks heuristically (nearest peak, max, or unweighted sum).

Here we model each `(TF, target_gene)` pair as a **bag of up to 20 candidate cis-regulatory peaks** and compare:
1. Unsupervised heuristics (**ABC-Motif**, **Co-expression `|r|`**, **Multiome Peak-Gene × Motif** proxy) and **CollecTRI** (curated literature prior).
2. **LightGBM** on aggregated peak statistics (mean/max/min) + pair context.
3. **PyTorch Mean-MIL** (unweighted peak pooling ablation).
4. **PyTorch Gated Attention-MIL** (Ilse et al., ICML 2018) with multi-task causal-edge and activation/repression sign heads.

All evaluations use **4-fold strict TF-held-out GroupKFold CV** across 12 DNA-binding TFs (`ETS1`, `FOXK1`, `FOXP1`, `GATA3`, `IRF1`, `IRF2`, `IRF4`, `KLF2`, `MYB`, `STAT5A`, `STAT5B`, `YY1`) with **zero sample leakage** (excluding all KO samples of TF *t* when computing correlations for TF *t*, and never using KO ATAC-seq as input features).

---

## Summary of Results (4-Fold Strict Held-Out TF CV, 131,172 Pairs)

| Method | Macro-TF AUROC | Macro-TF EPR@100 | Macro-TF EPR@500 | Sign Concordance (Top-500 TP) |
| :--- | :---: | :---: | :---: | :---: |
| ABC-Motif (unsupervised) | 0.560 | 2.31 | 1.85 | — |
| Co-expression `\|r\|` (unsupervised) | 0.559 | 4.13 | 2.25 | **87.5%** |
| Multiome Peak-Gene × Motif (proxy) | 0.623 | 4.70 | 3.15 | 72.0% |
| CollecTRI (literature prior) | 0.511 | 2.99 | 1.19 | 63.0% |
| LightGBM (aggregated peaks) | 0.788 | **8.57** | 5.81 | 63.2% |
| PyTorch Mean-MIL (ablation) | 0.773 | 8.28 | 5.36 | 75.6% |
| **PyTorch Attention-MIL (ours)** | 0.776 | 8.18 | 5.36 | **75.9%** |
| **Ensemble (LGBM + Attn-MIL)** | **0.790** | 8.40 | **5.92** | 68.5% |

### Key Highlights
- **Zero-leakage mechanistic enhancer validation:** Without ever seeing KO ATAC-seq data during training or inference, Attention-MIL's top-attended peak (`argmax α_k`) exhibits **1.44× larger real unseen KO |ΔATAC|** than its lowest-attended peak (`0.2522` vs. `0.1747`, Wilcoxon $p = 1.63 \times 10^{-130}$, mean signed ΔATAC = `-0.121`) and beats closest-peak-to-TSS (`0.1937`, $p = 1.04 \times 10^{-95}$) across 11,154 causal bags.
- **Confounder audit (`src/audit_confounders.py`):** Target `gene_dynamic_std` alone achieves 0.700 AUROC / 4.11 EPR@100 due to pleiotropic immune-response genes. Dropping all gene/TF expression & variance features, strictly TF-specific cis-regulatory LightGBM still achieves **5.49 EPR@100**, and combining both reaches **8.57 EPR@100 / 0.790 AUROC**.

![Benchmark EPR and Per-TF AUROC](outputs/fig1_benchmark_epr_sign.png)
![Mechanistic Enhancer Validation and Feature Importance](outputs/fig2_attention_mechanistic_validation.png)
![Held-Out KLF2 Case Study](outputs/fig3_klf2_enhancer_case_study.png)

---

## Reproducing on Another Machine

### 1. Environment Setup (CPU-Only)
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Run the Full Pipeline (100% Public Data)
```bash
# 1. Download Freimer et al. (2022) RNA/ATAC counts, CollecTRI, HGNC, and ENCODE V4 cCREs
python src/download_data.py

# 2. Compute donor-adjusted moderated DE ground truth for the 15 DNA-binding TFs
python src/compute_ko_de.py

# 3. Annotate 237,606 CD4+ T cell ATAC peaks with ENCODE V4 cCREs & baseline stats
python src/annotate_peaks.py

# 4. Stream JASPAR 2024 hg38 TFBS tracks onto CD4+ T cell ATAC peaks (~5-10 min, cached per TF)
python src/extract_peak_motifs.py

# 5. Construct 131,172 leakage-free (TF, gene) enhancer bags (~20 sec)
python src/build_features.py

# 6. Train & evaluate LightGBM, Mean-MIL, and Attention-MIL (4-fold held-out TF CV, ~8 min CPU)
python src/train_eval.py

# 7. Run confounder audit & regenerate figures
python src/audit_confounders.py
python src/visualize.py
```

## Public Data Sources
- **Freimer et al. (2022)** (*Nature Genetics*, `GSE171737` — `GSE171677` RNA-seq & `GSE171736` ATAC-seq): Arrayed CRISPR knockouts in primary human CD4+ T cells.
- **CollecTRI** (OmniPath REST API): Curated signed human TF–target interactions.
- **JASPAR 2024** (`mencius-pub.uio.no/JASPAR/JASPAR_TFBSs/2024/hg38`): Genome-wide hg38 TFBS predictions (see `.licenses/jaspar_database_LICENSE.txt`).
- **ENCODE Registry V4** (`GRCh38-cCREs.bed`): Candidate cis-regulatory element annotations.
- **HGNC**: Ensembl gene ID to HGNC symbol & protein-coding mapping.
