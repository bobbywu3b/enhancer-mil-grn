"""Download 100% public datasets for the CD4+ T cell Enhancer Attention-MIL project.

Sources:
1. Freimer et al. (2022), Nature Genetics (GSE171737):
   - GSE171677_RNA_UMI_dedup_counts.txt.gz (CD4+ T cell 24-regulator KO RNA-seq)
   - GSE171736_ATAC_counts.txt.gz          (CD4+ T cell 24-regulator KO ATAC-seq)
2. CollecTRI (via OmniPath REST API): curated signed human TF-target interactions.
3. HGNC complete set (GCS mirror): Ensembl gene ID -> HGNC symbol & protein-coding filter.
4. ENCODE Registry V4 GRCh38 cCREs (SCREEN / Weng Lab): PLS/pELS/dELS/CTCF annotations.
"""
from __future__ import annotations

import pathlib
import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

FILES = {
    "GSE171677_RNA_UMI_dedup_counts.txt.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE171nnn/GSE171677/suppl/"
        "GSE171677_RNA_UMI_dedup_counts.txt.gz"
    ),
    "GSE171736_ATAC_counts.txt.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE171nnn/GSE171736/suppl/"
        "GSE171736_ATAC_counts.txt.gz"
    ),
    "collectri_human.tsv": (
        "https://omnipathdb.org/interactions?"
        "datasets=collectri&organisms=9606&genesymbols=yes"
    ),
    "hgnc_complete_set.txt": (
        "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/"
        "hgnc_complete_set.txt"
    ),
    "GRCh38-cCREs.bed": (
        "https://downloads.wenglab.org/Registry-V4/GRCh38-cCREs.bed"
    ),
}


def download_file(url: str, dest: pathlib.Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
        return
    print(f"[download] {dest.name} <- {url}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(
        url,
        stream=True,
        timeout=(30, 180),
        headers={"User-Agent": "enhancer-mil-grn/0.1"},
    ) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        with open(tmp, "wb") as out:
            for chunk in resp.iter_content(chunk_size=1 << 17):
                if chunk:
                    out.write(chunk)
                    downloaded += len(chunk)
        print(f"  saved {dest.name} ({downloaded / 1e6:.2f} MB / {total / 1e6:.2f} MB)", flush=True)
    tmp.replace(dest)


def main() -> None:
    for fname, url in FILES.items():
        download_file(url, RAW / fname)
    print("All core public datasets downloaded successfully.", flush=True)


if __name__ == "__main__":
    main()
