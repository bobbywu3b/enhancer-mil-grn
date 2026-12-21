"""Generate publication-style figures for the CD4+ T cell Enhancer Attention-MIL benchmark."""
from __future__ import annotations

import json
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_auc_score

from metrics import early_precision_ratio, sign_concordance

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)


def plot_fig1_benchmark(summary_df: pd.DataFrame, oof_df: pd.DataFrame) -> None:
    sub = summary_df[summary_df["subset"] == "all_expressed_genes"].copy()
    # Exclude CollecTRI from EPR barplot if binary ties distort top-k, or keep clearly labeled
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel A: EPR@100, EPR@200, EPR@500 grouped bars
    ax = axes[0]
    plot_methods = [
        "ABC-Motif (unsupervised)",
        "Co-expression |r| (unsupervised)",
        "Multiome Peak-Gene x Motif (proxy)",
        "LightGBM (aggregated peaks)",
        "PyTorch Mean-MIL (ablation)",
        "PyTorch Attention-MIL (ours)",
        "Ensemble (LGBM + Attn-MIL)",
    ]
    sub_p = sub[sub["method"].isin(plot_methods)].set_index("method").loc[plot_methods].reset_index()
    melted = sub_p.melt(
        id_vars="method",
        value_vars=["macro_tf_epr@100", "macro_tf_epr@200", "macro_tf_epr@500"],
        var_name="metric",
        value_name="EPR",
    )
    melted["metric"] = melted["metric"].str.replace("macro_tf_", "", regex=False).str.upper()

    sns.barplot(
        data=melted,
        y="method",
        x="EPR",
        hue="metric",
        palette=["#1f77b4", "#4fa3d1", "#9bcce8"],
        ax=ax,
    )
    ax.axvline(1.0, color="crimson", linestyle="--", linewidth=1.3, label="Random (EPR = 1.0)")
    ax.set_xlabel("Macro-Averaged Held-Out TF Early Precision Ratio (EPR)")
    ax.set_ylabel("")
    ax.set_title("A. Causal Target Recovery on Unseen CD4+ T Cell TFs")
    ax.legend(title="", loc="lower right", frameon=True)

    # Panel B: Per-TF AUROC comparison (Co-expression vs Multiome Proxy vs Attention-MIL vs LightGBM)
    ax2 = axes[1]
    rows = []
    for tf, grp in oof_df.groupby("tf"):
        yt = grp["is_causal"].to_numpy(dtype=int)
        if len(np.unique(yt)) < 2:
            continue
        rows.append({
            "TF": tf,
            "Multiome Proxy": roc_auc_score(yt, grp["score_multiome_proxy"]),
            "LightGBM": roc_auc_score(yt, grp["score_lgbm"]),
            "Attention-MIL": roc_auc_score(yt, grp["score_attn_mil"]),
            "n_causal": int(yt.sum()),
        })
    tf_df = pd.DataFrame(rows).sort_values("Attention-MIL", ascending=True)
    y_pos = np.arange(len(tf_df))
    ax2.hlines(y=y_pos, xmin=tf_df["Multiome Proxy"], xmax=tf_df["Attention-MIL"], color="#cccccc", linewidth=2, zorder=1)
    ax2.scatter(tf_df["Multiome Proxy"], y_pos, color="#7f7f7f", s=55, label="Multiome Proxy", zorder=3)
    ax2.scatter(tf_df["LightGBM"], y_pos, color="#ff7f0e", s=55, marker="s", label="LightGBM", zorder=3)
    ax2.scatter(tf_df["Attention-MIL"], y_pos, color="#1f77b4", s=70, label="Attention-MIL", zorder=4)
    ax2.axvline(0.5, color="crimson", linestyle="--", linewidth=1.1)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{r.TF} ({r.n_causal})" for r in tf_df.itertuples()])
    ax2.set_xlabel("Held-Out TF AUROC")
    ax2.set_title("B. Per-TF Generalization (12 Unseen TFs)")
    ax2.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    fig.savefig(OUT / "fig1_benchmark_epr_sign.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT / 'fig1_benchmark_epr_sign.png'}", flush=True)


def plot_fig2_mechanistic_and_importance(
    mech_res: dict[str, float],
    imp_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    attn_weights: np.ndarray,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))

    # Panel A: Held-out KO |delta_ATAC| mechanistic validation
    ax = axes[0]
    cats = ["Lowest-Attended\nPeak", "Bag Mean\n(All Peaks)", "Closest Peak\nto TSS", "Top-Attended\nPeak (Ours)"]
    vals = [
        mech_res["mean_abs_delta_atac_lowest_attn"],
        mech_res["mean_abs_delta_atac_bag_mean"],
        mech_res["mean_abs_delta_atac_closest_peak"],
        mech_res["mean_abs_delta_atac_top_attn"],
    ]
    colors = ["#b0b0b0", "#7fb3d5", "#f5b041", "#1f77b4"]
    bars = ax.bar(cats, vals, color=colors, edgecolor="#333333", linewidth=0.8)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    p_val = mech_res["wilcoxon_p_top_gt_lowest"]
    p_str = f"p = {p_val:.2e}" if p_val > 0 else "p < 1e-300"
    ax.set_ylabel("Real Unseen KO |ΔATAC| (log2 CPM)")
    ax.set_title(
        f"A. Zero-Leakage Enhancer Validation (n={mech_res['n_causal_bags_ge3peaks']:,} causal bags)\n"
        f"Top vs Lowest Attended: {mech_res['enrichment_top_vs_lowest']:.2f}x ({p_str})"
    )
    ax.set_ylim(0, max(vals) * 1.18)

    # Panel B: Top 15 LightGBM gain importances
    ax2 = axes[1]
    top_imp = imp_df.head(15).iloc[::-1]
    ax2.barh(top_imp["feature"], top_imp["gain_importance"], color="#2b8cbe", edgecolor="#222222", linewidth=0.5)
    ax2.set_xlabel("LightGBM Mean Gain Importance (4-Fold Held-Out TF CV)")
    ax2.set_title("B. What Features Separate Causal from Non-Causal Edges?")

    plt.tight_layout()
    fig.savefig(OUT / "fig2_attention_mechanistic_validation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT / 'fig2_attention_mechanistic_validation.png'}", flush=True)


def plot_fig3_klf2_case_study(oof_df: pd.DataFrame, attn_weights: np.ndarray) -> None:
    """Visualize enhancer attention weights vs real unseen KLF2-KO delta_ATAC for top held-out KLF2 targets."""
    bags = np.load(PROC / "enhancer_bags.npz", allow_pickle=True)
    peak_mask = bags["peak_mask"]
    peak_idx = bags["peak_idx"]
    peak_x = bags["peak_x"]
    val_npz = np.load(PROC / "peak_ko_delta_atac_VALIDATION_ONLY.npz", allow_pickle=True)
    val_tfs = list(val_npz["tfs"])
    delta_atac = val_npz["delta_atac"]
    klf2_col = val_tfs.index("KLF2")

    # Select top 4 true causal KLF2 targets (held-out predictions!) with >= 5 candidate peaks
    klf2_mask = (oof_df["tf"] == "KLF2").to_numpy() & (oof_df["is_causal"] == 1).to_numpy() & (peak_mask.sum(axis=1) >= 5)
    klf2_idx = np.where(klf2_mask)[0]
    if len(klf2_idx) == 0:
        return
    # Sort by predicted Attention-MIL probability descending
    order = klf2_idx[np.argsort(-oof_df.iloc[klf2_idx]["score_attn_mil"].to_numpy())][:4]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.0))
    for ax, idx in zip(axes.flat, order):
        row = oof_df.iloc[idx]
        m = peak_mask[idx]
        p_ids = peak_idx[idx, m]
        aw = attn_weights[idx, m]
        signed_kb = peak_x[idx, m, 1] * 250.0  # signed distance in kb
        da = delta_atac[p_ids, klf2_col]
        has_motif = peak_x[idx, m, 7] > 0.5

        sc = ax.scatter(
            signed_kb,
            aw,
            c=da,
            cmap="coolwarm_r",
            vmin=-0.8,
            vmax=0.8,
            s=np.where(has_motif, 110, 45),
            edgecolors="black",
            linewidths=0.7,
        )
        ax.axvline(0, color="#444444", linestyle=":", linewidth=1.0, label="TSS")
        sign_lbl = "Activated (+)" if row["is_activator"] == 1 else "Repressed (-)"
        pred_sign = "+" if row["sign_attn_mil"] >= 0.5 else "-"
        ax.set_title(
            f"KLF2 → {row['target_gene']} | True: {sign_lbl} (LFC={row['log2fc']:+.2f})\n"
            f"Pred P(causal)={row['score_attn_mil']:.2f}, Pred sign={pred_sign}",
            fontsize=10.5,
        )
        ax.set_xlabel("Signed Distance to TSS (kb)")
        ax.set_ylabel("Learned Attention Weight α_k")
        plt.colorbar(sc, ax=ax, label="Unseen KLF2-KO ΔATAC")

    plt.suptitle("Held-Out KLF2 Target Case Studies: Learned Enhancer Attention vs. Unseen KO ΔATAC", y=1.01, fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUT / "fig3_klf2_enhancer_case_study.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT / 'fig3_klf2_enhancer_case_study.png'}", flush=True)


def main() -> None:
    summary_df = pd.read_csv(OUT / "benchmark_summary.tsv", sep="\t")
    oof_df = pd.read_csv(OUT / "oof_predictions.tsv.gz", sep="\t")
    imp_df = pd.read_csv(OUT / "lgbm_feature_importance.tsv", sep="\t")
    attn_weights = np.load(OUT / "oof_attention_weights.npz")["attn_weights"]
    mech_res = json.loads((OUT / "mechanistic_validation.json").read_text(encoding="utf-8"))

    plot_fig1_benchmark(summary_df, oof_df)
    plot_fig2_mechanistic_and_importance(mech_res, imp_df, oof_df, attn_weights)
    plot_fig3_klf2_case_study(oof_df, attn_weights)
    print("All figures generated successfully.")


if __name__ == "__main__":
    main()
