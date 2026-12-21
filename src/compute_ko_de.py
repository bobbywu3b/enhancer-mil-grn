"""Compute donor-adjusted moderated differential expression (limma-style) for Freimer 2022 KOs.

Reads:
  - data/raw/GSE171677_RNA_UMI_dedup_counts.txt.gz
  - data/raw/hgnc_complete_set.txt

Writes:
  - data/processed/gene_metadata.parquet  (expressed protein-coding genes with GRCh38 TSS)
  - data/processed/rna_log2cpm.parquet    (donor-normalized log2 CPM expression matrix)
  - data/processed/ko_de_results.parquet  (all TF x gene DE stats: log2fc, t, pval, fdr, is_causal, is_activator)
"""
from __future__ import annotations

import pathlib
import re

import numpy as np
import pandas as pd
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

# 15 sequence-specific DNA-binding TFs (+ CBFB cofactor) knocked out in Freimer et al. (2022)
DNA_BINDING_TFS = [
    "ETS1", "FOXK1", "FOXP1", "GATA3", "HIVEP2",
    "IRF1", "IRF2", "IRF4", "KLF2", "MYB",
    "RELA", "STAT5A", "STAT5B", "YY1", "ZNF217",
]
VALID_CHROMS = {f"chr{i}" for i in range(1, 23)} | {"chrX"}


def parse_sample_meta(cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        m = re.match(r"^(Donor_\d+)_([A-Za-z0-9]+)(?:_(\d+))?$", c)
        if not m:
            raise ValueError(f"Unexpected sample name: {c}")
        rows.append({"sample": c, "donor": m.group(1), "condition": m.group(2)})
    return pd.DataFrame(rows)


def extract_tss(row_chr: str, row_start: str, row_end: str, row_strand: str) -> tuple[str, int, str]:
    chrom = row_chr.split(";")[0]
    strand = row_strand.split(";")[0]
    starts = [int(x) for x in row_start.split(";")]
    ends = [int(x) for x in row_end.split(";")]
    tss = min(starts) if strand == "+" else max(ends)
    return chrom, tss, strand


def limma_moderated_de(
    Y: np.ndarray,
    donors: np.ndarray,
    is_ko: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit donor-adjusted OLS per gene with Empirical Bayes variance moderation (Smyth 2004).

    Args:
        Y: (n_genes, n_samples) log2-CPM matrix (subset to KO + AAVS1 control samples)
        donors: (n_samples,) donor labels
        is_ko: (n_samples,) binary indicator (1 = TF KO, 0 = AAVS1 control)

    Returns:
        log2fc, t_mod, pval, fdr (each shape (n_genes,))
    """
    uniq_donors = np.unique(donors)
    # Design matrix: intercept + donor dummies (drop first) + KO indicator
    X_cols = [np.ones(len(donors), dtype=float)]
    for d in uniq_donors[1:]:
        X_cols.append((donors == d).astype(float))
    X_cols.append(is_ko.astype(float))
    X = np.column_stack(X_cols)  # (N, p)

    n_samples, p = X.shape
    df_resid = n_samples - p
    XtX_inv = np.linalg.pinv(X.T @ X)
    # OLS coefficients: beta = (X^T X)^-1 X^T Y^T -> (p, G)
    beta = XtX_inv @ (X.T @ Y.T)
    resid = Y.T - X @ beta  # (N, G)
    s2 = (resid ** 2).sum(axis=0) / df_resid  # residual variance per gene

    # Empirical Bayes shrinkage of residual variance (limma-trend approximation using median s2 & prior df=4)
    s2_safe = np.maximum(s2, 1e-6)
    s0_sq = float(np.median(s2_safe))
    d0 = 4.0
    s2_post = (d0 * s0_sq + df_resid * s2_safe) / (d0 + df_resid)
    df_total = d0 + df_resid

    log2fc = beta[-1, :]
    se = np.sqrt(s2_post * XtX_inv[-1, -1])
    t_mod = log2fc / np.maximum(se, 1e-8)
    pval = 2.0 * stats.t.sf(np.abs(t_mod), df=df_total)
    fdr = stats.false_discovery_control(np.clip(pval, 0.0, 1.0), method="bh")
    return log2fc, t_mod, pval, fdr


def main() -> None:
    print("Loading HGNC Ensembl -> Symbol map...", flush=True)
    hgnc = pd.read_csv(RAW / "hgnc_complete_set.txt", sep="\t", low_memory=False)
    hgnc = hgnc[hgnc["ensembl_gene_id"].notna() & (hgnc["locus_group"] == "protein-coding gene")].copy()
    ens_to_sym = dict(zip(hgnc["ensembl_gene_id"], hgnc["symbol"]))

    print("Loading Freimer 2022 RNA-seq counts (GSE171677)...", flush=True)
    rna = pd.read_csv(RAW / "GSE171677_RNA_UMI_dedup_counts.txt.gz", sep="\t")
    rna["ensembl_id"] = rna["Geneid"].str.split(".").str[0]
    rna["gene_symbol"] = rna["ensembl_id"].map(ens_to_sym)
    rna = rna[rna["gene_symbol"].notna()].copy()

    # Extract GRCh38 TSS from featureCounts exon columns
    tss_info = [
        extract_tss(c, s, e, st)
        for c, s, e, st in zip(rna["Chr"], rna["Start"], rna["End"], rna["Strand"])
    ]
    rna["chrom"] = [x[0] for x in tss_info]
    rna["tss"] = [x[1] for x in tss_info]
    rna["strand"] = [x[2] for x in tss_info]
    rna = rna[rna["chrom"].isin(VALID_CHROMS)].copy()

    sample_cols = [c for c in rna.columns if c.startswith("Donor_")]
    meta = parse_sample_meta(sample_cols)
    print(f"Parsed {len(meta)} RNA-seq samples across donors {sorted(meta['donor'].unique())}", flush=True)

    # Deduplicate symbols by keeping highest total count
    counts_raw = rna[sample_cols].to_numpy(dtype=float)
    rna["total_counts"] = counts_raw.sum(axis=1)
    rna = rna.sort_values("total_counts", ascending=False).drop_duplicates("gene_symbol").reset_index(drop=True)

    # Compute CPM and log2(CPM + 1)
    counts = rna[sample_cols].to_numpy(dtype=float)
    lib_sizes = counts.sum(axis=0, keepdims=True)
    cpm = counts / lib_sizes * 1e6
    log2cpm = np.log2(cpm + 1.0)

    # Filter to expressed genes in primary CD4+ T cells (mean CPM >= 1.0 in AAVS1 controls)
    ctrl_mask = (meta["condition"] == "AAVS1").to_numpy()
    ctrl_mean_cpm = cpm[:, ctrl_mask].mean(axis=1)
    ctrl_mean_log2cpm = log2cpm[:, ctrl_mask].mean(axis=1)
    ctrl_std_log2cpm = log2cpm[:, ctrl_mask].std(axis=1)

    keep = ctrl_mean_cpm >= 1.0
    rna_expr = rna.loc[keep, ["ensembl_id", "gene_symbol", "chrom", "tss", "strand", "Length"]].copy().reset_index(drop=True)
    rna_expr["ctrl_mean_log2cpm"] = ctrl_mean_log2cpm[keep]
    rna_expr["ctrl_std_log2cpm"] = ctrl_std_log2cpm[keep]
    log2cpm_expr = log2cpm[keep, :]
    print(f"Retained {len(rna_expr)} expressed protein-coding genes (mean AAVS1 CPM >= 1).", flush=True)

    # Run donor-adjusted moderated DE for each DNA-binding TF
    all_de = []
    for tf in DNA_BINDING_TFS:
        ko_mask = (meta["condition"] == tf).to_numpy()
        if ko_mask.sum() < 2:
            print(f"  [warn] Skipping {tf}: only {ko_mask.sum()} KO samples")
            continue
        ko_donors = set(meta.loc[ko_mask, "donor"])
        sub_mask = (ko_mask | ctrl_mask) & meta["donor"].isin(ko_donors).to_numpy()
        sub_meta = meta.loc[sub_mask]
        Y_sub = log2cpm_expr[:, sub_mask]
        is_ko_sub = (sub_meta["condition"] == tf).to_numpy()
        donors_sub = sub_meta["donor"].to_numpy()

        lfc, t_mod, pval, fdr = limma_moderated_de(Y_sub, donors_sub, is_ko_sub)

        df_tf = pd.DataFrame({
            "tf": tf,
            "target_gene": rna_expr["gene_symbol"].to_numpy(),
            "log2fc": lfc,
            "t_stat": t_mod,
            "pval": pval,
            "fdr": fdr,
        })
        # Exclude self-targeting (KO of TF gene itself)
        df_tf = df_tf[df_tf["target_gene"] != tf].copy()
        df_tf["is_causal"] = ((df_tf["fdr"] < 0.05) & (df_tf["log2fc"].abs() >= 0.25)).astype(int)
        # Biological sign: if KO reduces target (log2fc < 0), TF activates target (+1 -> 1)
        df_tf["is_activator"] = np.where(df_tf["log2fc"] < 0, 1.0, 0.0)
        n_pos = int(df_tf["is_causal"].sum())
        n_act = int(((df_tf["is_causal"] == 1) & (df_tf["is_activator"] == 1)).sum())
        print(f"  {tf:7s}: n_KO={ko_mask.sum()}, causal_targets={n_pos:4d} (activators={n_act:4d}, repressors={n_pos-n_act:4d})", flush=True)
        all_de.append(df_tf)

    de_df = pd.concat(all_de, ignore_index=True)

    rna_expr.to_csv(PROC / "gene_metadata.tsv", sep="\t", index=False)
    expr_df = pd.DataFrame(log2cpm_expr, index=rna_expr["gene_symbol"], columns=sample_cols)
    expr_df.to_csv(PROC / "rna_log2cpm.tsv.gz", sep="\t", compression="gzip")
    de_df.to_csv(PROC / "ko_de_results.tsv.gz", sep="\t", index=False, compression="gzip")
    print(f"Saved {len(de_df):,} (TF, target_gene) DE pairs to {PROC / 'ko_de_results.tsv.gz'}", flush=True)


if __name__ == "__main__":
    main()
