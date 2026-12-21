"""Confounder audit: separate general target-gene responsiveness from TF-specific cis-regulatory signal."""
from __future__ import annotations

import pathlib

import lightgbm as lgb
import numpy as np
import pandas as pd

from metrics import evaluate_predictions
from train_eval import aggregate_bag_features, make_balanced_tf_folds

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"


def main() -> None:
    meta_df = pd.read_csv(PROC / "dataset_meta.tsv.gz", sep="\t")
    bags = np.load(PROC / "enhancer_bags.npz", allow_pickle=True)
    peak_x = bags["peak_x"]
    peak_mask = bags["peak_mask"]
    pair_x = bags["pair_x"]
    peak_names = [str(x) for x in bags["peak_feature_names"]]
    pair_names = [str(x) for x in bags["pair_feature_names"]]

    y = meta_df["is_causal"].to_numpy(dtype=int)
    folds = make_balanced_tf_folds(meta_df, n_folds=4)

    # 1. Pure gene-responsiveness baseline (gene_dynamic_std alone)
    meta_df["score_gene_resp"] = pair_x[:, pair_names.index("gene_dynamic_std")]

    # 2. Strictly TF-specific cis-regulatory LightGBM (NO gene/TF baseline expr or dynamic_std)
    drop_peak = {"peak_dynamic_std", "ctrl_atac_std"}
    drop_pair = {"gene_ctrl_expr_mean", "gene_ctrl_expr_std", "gene_dynamic_std", "tf_ctrl_expr_mean"}
    keep_pk_idx = [i for i, n in enumerate(peak_names) if n not in drop_peak]
    keep_pr_idx = [i for i, n in enumerate(pair_names) if n not in drop_pair]
    keep_pk_names = [peak_names[i] for i in keep_pk_idx]
    keep_pr_names = [pair_names[i] for i in keep_pr_idx]

    X_cis, cis_names = aggregate_bag_features(
        peak_x[:, :, keep_pk_idx], peak_mask, pair_x[:, keep_pr_idx], keep_pk_names, keep_pr_names
    )

    # 3. Also test pure-DNA/ATAC cis-regulatory (NO tf_gene_corr and NO tf_peak_corr either!)
    drop_pair2 = drop_pair | {"tf_gene_corr"}
    drop_peak2 = drop_peak | {"tf_peak_corr"}
    keep_pk2 = [i for i, n in enumerate(peak_names) if n not in drop_peak2]
    keep_pr2 = [i for i, n in enumerate(pair_names) if n not in drop_pair2]
    X_dna_atac, _ = aggregate_bag_features(
        peak_x[:, :, keep_pk2], peak_mask, pair_x[:, keep_pr2],
        [peak_names[i] for i in keep_pk2], [pair_names[i] for i in keep_pr2]
    )

    for col, X in [("score_lgbm_tf_specific", X_cis), ("score_lgbm_cis_only_no_tfcorr", X_dna_atac)]:
        oof = np.zeros(len(meta_df), dtype=np.float32)
        for f in range(4):
            tr, va = folds != f, folds == f
            clf = lgb.LGBMClassifier(
                n_estimators=250, learning_rate=0.04, num_leaves=31,
                colsample_bytree=0.8, subsample=0.8, min_child_samples=50,
                class_weight="balanced", random_state=42 + f, n_jobs=-1, verbose=-1,
            )
            clf.fit(X[tr], y[tr])
            oof[va] = clf.predict_proba(X[va])[:, 1]
        meta_df[col] = oof

    rows = []
    for label, col in [
        ("Gene Responsiveness Only (gene_dynamic_std)", "score_gene_resp"),
        ("LightGBM Cis-Only (motif + ATAC + cCRE + peak-gene, no TF corr)", "score_lgbm_cis_only_no_tfcorr"),
        ("LightGBM TF-Specific (cis + TF-peak + TF-gene, no gene/TF std)", "score_lgbm_tf_specific"),
    ]:
        m = evaluate_predictions(meta_df, col)
        m["ablation"] = label
        rows.append(m)

    res_df = pd.DataFrame(rows)[["ablation", "macro_tf_auroc", "macro_tf_auprc", "macro_tf_epr@100", "macro_tf_epr@500", "global_auroc"]]
    res_df.to_csv(OUT / "confounder_audit.tsv", sep="\t", index=False)
    print("\n=== CONFOUNDER AUDIT (4-FOLD HELD-OUT TF CV) ===")
    print(res_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
