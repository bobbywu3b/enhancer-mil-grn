"""Annotate Freimer 2022 CD4+ T cell ATAC peaks with ENCODE V4 cCREs and baseline/validation ATAC stats."""
from __future__ import annotations

import pathlib
import re
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

TFS = [
    "ETS1", "FOXK1", "FOXP1", "GATA3", "IRF1", "IRF2",
    "IRF4", "KLF2", "MYB", "STAT5A", "STAT5B", "YY1",
]


def parse_sample_meta(cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        m = re.match(r"^(Donor_\d+)_([A-Za-z0-9]+)(?:_(\d+))?$", c)
        if not m:
            raise ValueError(f"Unexpected ATAC sample name: {c}")
        rows.append({"sample": c, "donor": m.group(1), "condition": m.group(2)})
    return pd.DataFrame(rows)


def annotate_ccres(peaks: pd.DataFrame) -> np.ndarray:
    """Intersect 237,606 ATAC peaks with ENCODE V4 GRCh38-cCREs.bed -> (N_peaks, 5) float32 flags."""
    t0 = time.time()
    print("Loading ENCODE V4 GRCh38-cCREs.bed...", flush=True)
    ccre = pd.read_csv(
        RAW / "GRCh38-cCREs.bed",
        sep="\t",
        header=None,
        usecols=[0, 1, 2, 5],
        names=["chrom", "start", "end", "cls"],
    )
    print(f"  Loaded {len(ccre):,} ENCODE V4 cCREs in {time.time()-t0:.1f}s", flush=True)
    print("  cCRE classes:", ccre["cls"].value_counts().to_dict(), flush=True)

    # 5 binary flags: PLS, pELS, dELS, CTCF (CA-CTCF), CA-TF/TF
    flags = np.zeros((len(peaks), 5), dtype=np.float32)
    cls_map = {
        "PLS": 0,
        "pELS": 1,
        "dELS": 2,
        "CA-CTCF": 3,
        "CA-TF": 4,
        "TF": 4,
    }
    ccre["flag_idx"] = ccre["cls"].map(cls_map)
    ccre = ccre[ccre["flag_idx"].notna()].copy()
    ccre["flag_idx"] = ccre["flag_idx"].astype(np.int8)

    # Index peaks by chrom (peaks are non-overlapping 350bp intervals)
    for ch, grp in peaks.groupby("Chr"):
        sub_c = ccre[ccre["chrom"] == ch]
        if sub_c.empty:
            continue
        p_sorted = grp.sort_values("start")
        p_starts = p_sorted["start"].to_numpy(dtype=np.int64)
        p_ends = p_sorted["end"].to_numpy(dtype=np.int64)
        p_idxs = p_sorted["peak_idx"].to_numpy(dtype=np.int32)

        c_starts = sub_c["start"].to_numpy(dtype=np.int64)
        c_ends = sub_c["end"].to_numpy(dtype=np.int64)
        c_mids = (c_starts + c_ends) >> 1
        c_f = sub_c["flag_idx"].to_numpy(dtype=np.int8)

        # Match cCRE midpoint (and start/end) to peaks
        for pts in (c_mids, c_starts, c_ends):
            pos = np.searchsorted(p_starts, pts, side="right") - 1
            valid = pos >= 0
            pos_v = pos[valid]
            hit = pts[valid] <= p_ends[pos_v]
            if hit.any():
                flags[p_idxs[pos_v[hit]], c_f[valid][hit]] = 1.0

    for idx, name in enumerate(["is_PLS", "is_pELS", "is_dELS", "is_CTCF", "is_CA_TF"]):
        print(f"  ATAC peaks overlapping {name:8s}: {int(flags[:, idx].sum()):6,d} ({100*flags[:, idx].mean():.1f}%)", flush=True)
    return flags


def main() -> None:
    t0 = time.time()
    print("Loading Freimer 2022 ATAC-seq counts (GSE171736)...", flush=True)
    atac = pd.read_csv(RAW / "GSE171736_ATAC_counts.txt.gz", sep="\t")
    atac["peak_idx"] = np.arange(len(atac), dtype=np.int32)
    sample_cols = [c for c in atac.columns if c.startswith("Donor_")]
    meta = parse_sample_meta(sample_cols)
    print(f"Loaded {len(atac):,} peaks x {len(sample_cols)} samples in {time.time()-t0:.1f}s", flush=True)

    counts = atac[sample_cols].to_numpy(dtype=np.float32)
    lib_sizes = counts.sum(axis=0, keepdims=True)
    log2cpm = np.log2(counts / lib_sizes * 1e6 + 1.0).astype(np.float32)

    ctrl_mask = (meta["condition"] == "AAVS1").to_numpy()
    ctrl_mean = log2cpm[:, ctrl_mask].mean(axis=1)
    ctrl_std = log2cpm[:, ctrl_mask].std(axis=1)

    # ENCODE V4 cCRE annotations
    ccre_flags = annotate_ccres(atac[["Chr", "start", "end", "peak_idx"]])

    # Save peak metadata & normalized ATAC matrix
    peak_meta = pd.DataFrame({
        "peak_idx": atac["peak_idx"].to_numpy(dtype=np.int32),
        "peak_name": atac["peakName"].to_numpy(),
        "chrom": atac["Chr"].to_numpy(),
        "start": atac["start"].to_numpy(dtype=np.int64),
        "end": atac["end"].to_numpy(dtype=np.int64),
        "center": ((atac["start"] + atac["end"]) // 2).to_numpy(dtype=np.int64),
        "ctrl_atac_mean": ctrl_mean,
        "ctrl_atac_std": ctrl_std,
        "is_PLS": ccre_flags[:, 0],
        "is_pELS": ccre_flags[:, 1],
        "is_dELS": ccre_flags[:, 2],
        "is_CTCF": ccre_flags[:, 3],
        "is_CA_TF": ccre_flags[:, 4],
    })
    peak_meta.to_csv(PROC / "peak_metadata.tsv.gz", sep="\t", index=False, compression="gzip")

    np.savez_compressed(
        PROC / "atac_log2cpm.npz",
        log2cpm=log2cpm,
        samples=np.array(sample_cols),
        donors=meta["donor"].to_numpy(dtype=str),
        conditions=meta["condition"].to_numpy(dtype=str),
    )

    # Compute donor-paired KO delta-ATAC ONLY for post-hoc mechanistic validation of Attention weights!
    delta_atac = np.zeros((len(atac), len(TFS)), dtype=np.float32)
    for j, tf in enumerate(TFS):
        ko_mask = (meta["condition"] == tf).to_numpy()
        diffs = []
        for d in meta.loc[ko_mask, "donor"].unique():
            d_ko = ko_mask & (meta["donor"] == d).to_numpy()
            d_ctrl = ctrl_mask & (meta["donor"] == d).to_numpy()
            if d_ko.any() and d_ctrl.any():
                diffs.append(log2cpm[:, d_ko].mean(axis=1) - log2cpm[:, d_ctrl].mean(axis=1))
        if diffs:
            delta_atac[:, j] = np.mean(diffs, axis=0).astype(np.float32)

    np.savez_compressed(
        PROC / "peak_ko_delta_atac_VALIDATION_ONLY.npz",
        tfs=np.array(TFS),
        delta_atac=delta_atac,
    )
    print(f"Done! Saved peak_metadata.tsv.gz, atac_log2cpm.npz, and VALIDATION_ONLY delta_atac.", flush=True)


if __name__ == "__main__":
    main()
