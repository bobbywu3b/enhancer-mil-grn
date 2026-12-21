"""Fast multi-process C-parsed streaming of JASPAR 2024 hg38 TFBS tracks onto CD4+ T cell ATAC peaks."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import pathlib
import time

import numpy as np
import pandas as pd
import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
CACHE = PROC / "motifs_cache"
CACHE.mkdir(parents=True, exist_ok=True)

TF_MATRICES: dict[str, str] = {
    "ETS1": "MA0098.4",
    "FOXK1": "MA0852.3",
    "FOXP1": "MA0481.4",
    "GATA3": "MA0037.5",
    "IRF1": "MA0050.4",
    "IRF2": "MA0051.2",
    "IRF4": "MA1419.2",
    "KLF2": "MA1515.2",
    "MYB": "MA0100.4",
    "STAT5A": "MA1624.2",
    "STAT5B": "MA1625.2",
    "YY1": "MA0095.4",
}

BASE_URL = "https://mencius-pub.uio.no/JASPAR/JASPAR_TFBSs/2024/hg38"


def load_peak_index() -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], int]:
    peaks = pd.read_csv(RAW / "GSE171736_ATAC_counts.txt.gz", sep="\t", usecols=["Chr", "start", "end"])
    peaks["peak_idx"] = np.arange(len(peaks), dtype=np.int32)
    chrom_index: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ch, grp in peaks.groupby("Chr"):
        g = grp.sort_values("start")
        chrom_index[str(ch)] = (
            g["start"].to_numpy(dtype=np.int64),
            g["end"].to_numpy(dtype=np.int64),
            g["peak_idx"].to_numpy(dtype=np.int32),
        )
    return chrom_index, len(peaks)


def process_one_tf(args: tuple[str, str]) -> tuple[str, str]:
    tf, mat_id = args
    cache_file = CACHE / f"{tf}_{mat_id}.npz"
    if cache_file.exists():
        return tf, f"[cache] {tf:7s} ({mat_id})"

    chrom_index, n_peaks = load_peak_index()
    url = f"{BASE_URL}/{mat_id}.tsv.gz"
    t0 = time.time()
    max_rel = np.zeros(n_peaks, dtype=np.float32)
    max_nlp = np.zeros(n_peaks, dtype=np.float32)
    n_hits_p4 = np.zeros(n_peaks, dtype=np.int16)
    total_lines = 0

    with requests.get(url, stream=True, timeout=(20, 120), headers={"User-Agent": "enhancer-mil-grn/0.1"}) as resp:
        resp.raise_for_status()
        resp.raw.decode_content = False
        # C-engine chunked gzip parsing (10x faster than Python line loop)
        chunks = pd.read_csv(
            resp.raw,
            sep="\t",
            compression="gzip",
            header=None,
            usecols=[0, 1, 2, 4, 5],
            names=["chrom", "start", "end", "rel", "nlp"],
            dtype={"chrom": str, "start": np.int64, "end": np.int64, "rel": np.float32, "nlp": np.float32},
            chunksize=2_000_000,
        )
        for df in chunks:
            total_lines += len(df)
            for ch, grp in df.groupby("chrom", sort=False):
                if ch not in chrom_index:
                    continue
                starts, ends, p_idxs = chrom_index[ch]
                mids = ((grp["start"].to_numpy(dtype=np.int64) + grp["end"].to_numpy(dtype=np.int64)) >> 1)
                pos = np.searchsorted(starts, mids, side="right") - 1
                valid = pos >= 0
                if not valid.any():
                    continue
                pos_v = pos[valid]
                hit = mids[valid] <= ends[pos_v]
                if not hit.any():
                    continue
                hp = p_idxs[pos_v[hit]]
                hr = grp["rel"].to_numpy(dtype=np.float32)[valid][hit] * 0.001
                hn = grp["nlp"].to_numpy(dtype=np.float32)[valid][hit] * 0.01
                np.maximum.at(max_rel, hp, hr)
                np.maximum.at(max_nlp, hp, hn)
                strong = hn >= 4.0
                if strong.any():
                    np.add.at(n_hits_p4, hp[strong], 1)

    np.savez_compressed(cache_file, max_rel=max_rel, max_nlp=max_nlp, n_hits_p4=n_hits_p4)
    n_p4 = int((n_hits_p4 > 0).sum())
    msg = (
        f"[done]  {tf:7s} ({mat_id}): {total_lines:9,d} sites -> "
        f"{n_p4:6,d} ATAC peaks at p<=1e-4 ({100*n_p4/n_peaks:4.1f}%) in {time.time()-t0:.1f}s"
    )
    return tf, msg


def main() -> None:
    t_start = time.time()
    _, n_peaks = load_peak_index()
    tfs = list(TF_MATRICES.keys())
    print(f"Processing {len(tfs)} JASPAR 2024 hg38 tracks onto {n_peaks:,} ATAC peaks (4 processes, C parser)...", flush=True)

    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(process_one_tf, (tf, mat_id)): tf for tf, mat_id in TF_MATRICES.items()}
        for fut in as_completed(futs):
            _, msg = fut.result()
            print(" ", msg, flush=True)

    # Assemble combined npz from cache
    all_rel = np.zeros((n_peaks, len(tfs)), dtype=np.float32)
    all_nlp = np.zeros((n_peaks, len(tfs)), dtype=np.float32)
    all_cnt = np.zeros((n_peaks, len(tfs)), dtype=np.int16)
    for i, tf in enumerate(tfs):
        mat_id = TF_MATRICES[tf]
        d = np.load(CACHE / f"{tf}_{mat_id}.npz")
        all_rel[:, i] = d["max_rel"]
        all_nlp[:, i] = d["max_nlp"]
        all_cnt[:, i] = d["n_hits_p4"]

    out_path = PROC / "peak_jaspar_motifs.npz"
    np.savez_compressed(
        out_path,
        tfs=np.array(tfs),
        max_rel_score=all_rel,
        max_neglog10p=all_nlp,
        n_hits_p4=all_cnt,
    )
    print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {time.time()-t_start:.1f}s total.", flush=True)


if __name__ == "__main__":
    main()
