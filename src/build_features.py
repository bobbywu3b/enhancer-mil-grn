"""Build leakage-free (TF, target_gene) enhancer peak bags for Attention-MIL & LightGBM.

Strict zero-leakage guarantee:
  For every TF t, all sample-variation features (peak_gene_corr, tf_peak_corr,
  tf_gene_corr, peak_dynamic_std, gene_dynamic_std) are computed exclusively across
  matched RNA+ATAC samples where condition != t (excluding all KO samples of TF t).
  Held-out KO ATAC-seq changes (delta_atac) are NEVER used as model inputs.
"""
from __future__ import annotations

import pathlib
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

TFS = [
    "ETS1", "FOXK1", "FOXP1", "GATA3", "IRF1", "IRF2",
    "IRF4", "KLF2", "MYB", "STAT5A", "STAT5B", "YY1",
]
WINDOW_BP = 250_000
MAX_PEAKS = 20

PEAK_FEATURE_NAMES = [
    "log_abs_dist",
    "signed_dist_norm",
    "abc_decay",
    "is_promoter_2kb",
    "ctrl_atac_mean",
    "ctrl_atac_std",
    "peak_dynamic_std",
    "motif_present_p4",
    "motif_max_rel",
    "motif_max_nlp",
    "motif_log_hits_p4",
    "peak_gene_corr",
    "tf_peak_corr",
    "is_PLS",
    "is_pELS",
    "is_dELS",
    "is_CTCF",
]

PAIR_FEATURE_NAMES = [
    "gene_ctrl_expr_mean",
    "gene_ctrl_expr_std",
    "gene_dynamic_std",
    "tf_ctrl_expr_mean",
    "tf_gene_corr",
    "log_n_motif_peaks_250kb",
    "log_n_motif_peaks_10kb",
    "log_n_all_peaks_250kb",
    "frac_peaks_with_motif",
    "sum_abc_motif_score",
]


def zscore_rows(X: np.ndarray) -> np.ndarray:
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (X - mu) / sd


def main() -> None:
    t0 = time.time()
    print("Loading processed RNA, ATAC, DE, motif, and CollecTRI tables...", flush=True)
    genes = pd.read_csv(PROC / "gene_metadata.tsv", sep="\t")
    rna_df = pd.read_csv(PROC / "rna_log2cpm.tsv.gz", sep="\t", index_col=0)
    de_df = pd.read_csv(PROC / "ko_de_results.tsv.gz", sep="\t")
    de_df = de_df[de_df["tf"].isin(TFS)].copy().reset_index(drop=True)

    peaks = pd.read_csv(PROC / "peak_metadata.tsv.gz", sep="\t")
    atac_npz = np.load(PROC / "atac_log2cpm.npz", allow_pickle=True)
    atac_mat = atac_npz["log2cpm"]  # (N_peaks, N_atac_samples)
    atac_samples = list(atac_npz["samples"])
    atac_conds = list(atac_npz["conditions"])

    motif_npz = np.load(PROC / "peak_jaspar_motifs.npz", allow_pickle=True)
    motif_tfs = list(motif_npz["tfs"])
    assert motif_tfs == TFS, f"TF order mismatch: {motif_tfs} vs {TFS}"
    motif_rel = motif_npz["max_rel_score"]   # (N_peaks, 12)
    motif_nlp = motif_npz["max_neglog10p"]   # (N_peaks, 12)
    motif_cnt = motif_npz["n_hits_p4"]       # (N_peaks, 12)

    # CollecTRI lookup (for benchmarking comparison only)
    col_df = pd.read_csv(RAW / "collectri_human.tsv", sep="\t")
    col_df = col_df[col_df["source_genesymbol"].isin(TFS)].copy()
    collectri_sign_map: dict[tuple[str, str], int] = {}
    for _, r in col_df.iterrows():
        key = (str(r["source_genesymbol"]), str(r["target_genesymbol"]))
        if bool(r.get("consensus_stimulation", False)):
            collectri_sign_map[key] = 1
        elif bool(r.get("consensus_inhibition", False)):
            collectri_sign_map[key] = 0
        else:
            collectri_sign_map.setdefault(key, -1)

    # Match exact paired RNA + ATAC samples
    rna_cols = set(rna_df.columns)
    paired_idx_atac = [i for i, s in enumerate(atac_samples) if s in rna_cols]
    paired_samples = [atac_samples[i] for i in paired_idx_atac]
    paired_conds = np.array([atac_conds[i] for i in paired_idx_atac])
    print(f"Matched {len(paired_samples)} paired RNA+ATAC samples.", flush=True)

    rna_mat = rna_df.loc[genes["gene_symbol"], paired_samples].to_numpy(dtype=np.float32)
    atac_paired = atac_mat[:, paired_idx_atac].astype(np.float32)

    # Map gene_symbol -> index
    gene_to_idx = {g: i for i, g in enumerate(genes["gene_symbol"])}
    gene_chrom = genes["chrom"].to_numpy()
    gene_tss = genes["tss"].to_numpy(dtype=np.int64)
    gene_strand_sign = np.where(genes["strand"].to_numpy() == "+", 1.0, -1.0).astype(np.float32)
    gene_ctrl_mean = genes["ctrl_mean_log2cpm"].to_numpy(dtype=np.float32)
    gene_ctrl_std = genes["ctrl_std_log2cpm"].to_numpy(dtype=np.float32)

    # Pre-index peaks per chromosome (sorted by center)
    peak_centers = peaks["center"].to_numpy(dtype=np.int64)
    peak_ctrl_mean = peaks["ctrl_atac_mean"].to_numpy(dtype=np.float32)
    peak_ctrl_std = peaks["ctrl_atac_std"].to_numpy(dtype=np.float32)
    peak_ccre = peaks[["is_PLS", "is_pELS", "is_dELS", "is_CTCF"]].to_numpy(dtype=np.float32)

    chrom_peaks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ch, grp in peaks.groupby("chrom"):
        g = grp.sort_values("center")
        chrom_peaks[str(ch)] = (
            g["center"].to_numpy(dtype=np.int64),
            g["peak_idx"].to_numpy(dtype=np.int32),
        )

    # Precompute candidate peaks within +/-250 kb for every expressed gene (shared across TFs)
    gene_window_peaks: list[np.ndarray] = []
    for gi in range(len(genes)):
        ch = str(gene_chrom[gi])
        tss = int(gene_tss[gi])
        if ch not in chrom_peaks:
            gene_window_peaks.append(np.empty(0, dtype=np.int32))
            continue
        centers, p_idxs = chrom_peaks[ch]
        lo = int(np.searchsorted(centers, tss - WINDOW_BP, side="left"))
        hi = int(np.searchsorted(centers, tss + WINDOW_BP, side="right"))
        gene_window_peaks.append(p_idxs[lo:hi])

    avg_p = np.mean([len(x) for x in gene_window_peaks])
    print(f"Precomputed +/-250 kb peak windows: avg {avg_p:.1f} CD4+ T cell ATAC peaks per gene.", flush=True)

    n_pairs = len(de_df)
    d_peak = len(PEAK_FEATURE_NAMES)
    d_pair = len(PAIR_FEATURE_NAMES)

    peak_x = np.zeros((n_pairs, MAX_PEAKS, d_peak), dtype=np.float32)
    peak_mask = np.zeros((n_pairs, MAX_PEAKS), dtype=bool)
    peak_idx_arr = np.full((n_pairs, MAX_PEAKS), -1, dtype=np.int32)
    pair_x = np.zeros((n_pairs, d_pair), dtype=np.float32)
    has_motif_p4_arr = np.zeros(n_pairs, dtype=np.int8)
    in_collectri_arr = np.zeros(n_pairs, dtype=np.int8)
    collectri_sign_arr = np.full(n_pairs, -1, dtype=np.int8)

    # Group DE rows by TF so we compute leakage-free sample stats once per TF
    cursor = 0
    ordered_meta_chunks = []
    for tf_i, tf in enumerate(TFS):
        t_tf = time.time()
        sub_de = de_df[de_df["tf"] == tf].copy().reset_index(drop=True)
        n_sub = len(sub_de)

        # STRICT ZERO-LEAKAGE MASK: exclude all KO samples of TF t!
        valid_s = paired_conds != tf
        n_valid_s = int(valid_s.sum())
        R_sub = rna_mat[:, valid_s]
        A_sub = atac_paired[:, valid_s]

        R_z = zscore_rows(R_sub)
        A_z = zscore_rows(A_sub)
        gene_dyn_std = R_sub.std(axis=1).astype(np.float32)
        peak_dyn_std = A_sub.std(axis=1).astype(np.float32)

        tf_gi = gene_to_idx[tf]
        tf_vec_z = R_z[tf_gi]  # (n_valid_s,)
        tf_peak_corr_all = (A_z @ tf_vec_z) / n_valid_s  # (N_peaks,)
        tf_gene_corr_all = (R_z @ tf_vec_z) / n_valid_s  # (N_genes,)
        tf_expr_mean = float(gene_ctrl_mean[tf_gi])

        m_rel_tf = motif_rel[:, tf_i]
        m_nlp_tf = motif_nlp[:, tf_i]
        m_cnt_tf = motif_cnt[:, tf_i]
        max_nlp_tf = float(max(m_nlp_tf.max(), 1.0))
        # Calibrated strong-motif threshold: p <= 1e-4 (nlp >= 4.0), or >= 3.5 for short motifs like MYB
        nlp_thresh = min(4.0, max(3.5, 0.9 * max_nlp_tf))
        m_strong_tf = (m_nlp_tf >= nlp_thresh)
        m_nlp_norm_tf = (m_nlp_tf / max_nlp_tf).astype(np.float32)

        for row_i, tgene in enumerate(sub_de["target_gene"].to_numpy()):
            out_i = cursor + row_i
            gi = gene_to_idx[tgene]
            tss = int(gene_tss[gi])
            ssign = float(gene_strand_sign[gi])
            win_peaks = gene_window_peaks[gi]

            # CollecTRI lookup
            cs = collectri_sign_map.get((tf, tgene), None)
            if cs is not None:
                in_collectri_arr[out_i] = 1
                collectri_sign_arr[out_i] = cs

            n_all = len(win_peaks)
            if n_all > 0:
                dists = (peak_centers[win_peaks] - tss).astype(np.float32)
                abs_dists = np.abs(dists)
                abc = 1.0 / (abs_dists / 5000.0 + 1.0)
                nlps_norm = m_nlp_norm_tf[win_peaks]
                has_p4 = m_strong_tf[win_peaks]
                n_m250 = int(has_p4.sum())
                n_m10 = int((has_p4 & (abs_dists <= 10_000)).sum())
                sum_abc_m = float((abc * (peak_ctrl_mean[win_peaks] + 0.1) * nlps_norm * has_p4).sum())

                # Select up to MAX_PEAKS: prioritize motif-bearing peaks, then closest open peaks
                if n_m250 > 0:
                    has_motif_p4_arr[out_i] = 1
                    m_local = np.where(has_p4)[0]
                    if len(m_local) > MAX_PEAKS:
                        rank_score = abc[m_local] * (peak_ctrl_mean[win_peaks[m_local]] + 0.2) * (0.2 + nlps_norm[m_local])
                        top_k = m_local[np.argsort(-rank_score)[:MAX_PEAKS]]
                    else:
                        top_k = m_local
                    # If room left and < 4 motif peaks, also include top closest promoter/enhancer peaks as context
                    if len(top_k) < 4 and n_all > len(top_k):
                        other_local = np.where(~has_p4)[0]
                        need = min(4 - len(top_k), len(other_local))
                        closest_other = other_local[np.argsort(abs_dists[other_local])[:need]]
                        sel_local = np.concatenate([top_k, closest_other])
                    else:
                        sel_local = top_k
                else:
                    # No strong motif peak: keep up to 6 closest/highest-motif peaks for context
                    need = min(6, n_all)
                    rank_score = abc * (peak_ctrl_mean[win_peaks] + 0.2) * (1.0 + nlps_norm)
                    sel_local = np.argsort(-rank_score)[:need]

                sel_peaks = win_peaks[sel_local]
                k_len = len(sel_peaks)
                sel_dists = dists[sel_local]
                sel_abs = abs_dists[sel_local]
                sel_abc = abc[sel_local]

                # Peak-gene correlation across matched non-TF samples (GLUE-style link!)
                pg_corr = (A_z[sel_peaks] @ R_z[gi]) / n_valid_s

                peak_x[out_i, :k_len, 0] = np.log10(sel_abs + 1.0)
                peak_x[out_i, :k_len, 1] = (sel_dists * ssign) / float(WINDOW_BP)
                peak_x[out_i, :k_len, 2] = sel_abc
                peak_x[out_i, :k_len, 3] = (sel_abs <= 2000.0).astype(np.float32)
                peak_x[out_i, :k_len, 4] = peak_ctrl_mean[sel_peaks]
                peak_x[out_i, :k_len, 5] = peak_ctrl_std[sel_peaks]
                peak_x[out_i, :k_len, 6] = peak_dyn_std[sel_peaks]
                peak_x[out_i, :k_len, 7] = m_strong_tf[sel_peaks].astype(np.float32)
                peak_x[out_i, :k_len, 8] = m_rel_tf[sel_peaks]
                peak_x[out_i, :k_len, 9] = m_nlp_norm_tf[sel_peaks]
                peak_x[out_i, :k_len, 10] = np.log1p(np.maximum(m_cnt_tf[sel_peaks].astype(np.float32), m_strong_tf[sel_peaks].astype(np.float32)))
                peak_x[out_i, :k_len, 11] = pg_corr
                peak_x[out_i, :k_len, 12] = tf_peak_corr_all[sel_peaks]
                peak_x[out_i, :k_len, 13:17] = peak_ccre[sel_peaks]

                peak_mask[out_i, :k_len] = True
                peak_idx_arr[out_i, :k_len] = sel_peaks
            else:
                n_m250 = 0
                n_m10 = 0
                sum_abc_m = 0.0

            pair_x[out_i, 0] = gene_ctrl_mean[gi]
            pair_x[out_i, 1] = gene_ctrl_std[gi]
            pair_x[out_i, 2] = gene_dyn_std[gi]
            pair_x[out_i, 3] = tf_expr_mean
            pair_x[out_i, 4] = tf_gene_corr_all[gi]
            pair_x[out_i, 5] = np.log1p(n_m250)
            pair_x[out_i, 6] = np.log1p(n_m10)
            pair_x[out_i, 7] = np.log1p(n_all)
            pair_x[out_i, 8] = (n_m250 / n_all) if n_all > 0 else 0.0
            pair_x[out_i, 9] = np.log1p(max(sum_abc_m, 0.0))

        ordered_meta_chunks.append(sub_de)
        cursor += n_sub
        print(
            f"  [{tf_i+1:2d}/{len(TFS)}] {tf:7s}: {n_sub:,} pairs, "
            f"{int(has_motif_p4_arr[cursor-n_sub:cursor].sum()):,} with >=1 motif peak ({time.time()-t_tf:.1f}s)",
            flush=True,
        )

    meta_df = pd.concat(ordered_meta_chunks, ignore_index=True)
    meta_df["has_motif_peak_p4"] = has_motif_p4_arr
    meta_df["in_collectri"] = in_collectri_arr
    meta_df["collectri_sign"] = collectri_sign_arr

    meta_df.to_csv(PROC / "dataset_meta.tsv.gz", sep="\t", index=False, compression="gzip")
    np.savez_compressed(
        PROC / "enhancer_bags.npz",
        peak_x=peak_x,
        peak_mask=peak_mask,
        peak_idx=peak_idx_arr,
        pair_x=pair_x,
        peak_feature_names=np.array(PEAK_FEATURE_NAMES),
        pair_feature_names=np.array(PAIR_FEATURE_NAMES),
    )
    print(f"Done in {time.time()-t0:.1f}s! Saved enhancer_bags.npz & dataset_meta.tsv.gz ({n_pairs:,} bags).", flush=True)


if __name__ == "__main__":
    main()
