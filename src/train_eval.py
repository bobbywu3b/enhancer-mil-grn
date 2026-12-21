"""Strict TF-held-out GroupKFold training, benchmarking, and mechanistic attention validation.

Compares:
  1. Heuristic ABC-Motif score (unsupervised motif + accessibility + distance)
  2. Heuristic |TF-Gene Corr| (unsupervised co-expression)
  3. Heuristic Multiome Peak-Gene x Motif (GLUE/SCENIC+-style unsupervised proxy)
  4. CollecTRI curated prior (literature benchmark)
  5. LightGBM on aggregated peak + pair features (edge + sign classifiers)
  6. PyTorch Mean-Pool MIL (unweighted peak pooling ablation)
  7. PyTorch Gated Attention-MIL (multi-task causal edge + activation/repression sign)

Post-hoc mechanistic validation (zero leakage):
  Tests whether Attention-MIL's top-attended peaks exhibit significantly larger real
  chromatin accessibility shifts (|delta_ATAC|) in Freimer 2022 TF-knockout ATAC-seq,
  which is NEVER used as an input feature.
"""
from __future__ import annotations

import json
import pathlib
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from metrics import evaluate_predictions
from models import EnhancerAttentionMIL

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_balanced_tf_folds(meta_df: pd.DataFrame, n_folds: int = 4) -> np.ndarray:
    """Assign each TF to a fold such that causal target counts are balanced across folds."""
    tf_counts = meta_df.groupby("tf")["is_causal"].sum().sort_values(ascending=False)
    fold_totals = np.zeros(n_folds, dtype=int)
    tf_to_fold: dict[str, int] = {}
    for tf, cnt in tf_counts.items():
        f = int(np.argmin(fold_totals))
        tf_to_fold[str(tf)] = f
        fold_totals[f] += int(cnt)
    print("Balanced TF-held-out folds:")
    for f in range(n_folds):
        tfs_f = [t for t, ff in tf_to_fold.items() if ff == f]
        print(f"  Fold {f}: {tfs_f} (total causal targets = {fold_totals[f]:,})", flush=True)
    return meta_df["tf"].map(tf_to_fold).to_numpy(dtype=int)


def aggregate_bag_features(
    peak_x: np.ndarray,
    peak_mask: np.ndarray,
    pair_x: np.ndarray,
    peak_names: list[str],
    pair_names: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Aggregate variable-length peak bags into tabular features (mean, max, min) for LightGBM."""
    m = peak_mask[..., None]  # (N, M, 1)
    cnt = m.sum(axis=1).clip(min=1)  # (N, 1)
    p_sum = np.where(m, peak_x, 0.0).sum(axis=1)
    p_mean = p_sum / cnt
    p_max = np.where(m, peak_x, -1e9).max(axis=1)
    p_max = np.where(cnt > 0, p_max, 0.0)
    p_min = np.where(m, peak_x, 1e9).min(axis=1)
    p_min = np.where(cnt > 0, p_min, 0.0)

    X = np.concatenate([pair_x, p_mean, p_max, p_min], axis=1).astype(np.float32)
    names = (
        list(pair_names)
        + [f"peak_mean_{n}" for n in peak_names]
        + [f"peak_max_{n}" for n in peak_names]
        + [f"peak_min_{n}" for n in peak_names]
    )
    return X, names


def standardize_bags(
    peak_tr: np.ndarray,
    mask_tr: np.ndarray,
    pair_tr: np.ndarray,
    peak_va: np.ndarray,
    mask_va: np.ndarray,
    pair_va: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit mean/std strictly on training fold valid peaks and pairs."""
    valid_peaks = peak_tr[mask_tr]
    p_mu = valid_peaks.mean(axis=0, keepdims=True)
    p_sd = valid_peaks.std(axis=0, keepdims=True)
    p_sd = np.where(p_sd < 1e-6, 1.0, p_sd)

    peak_tr_s = np.where(mask_tr[..., None], (peak_tr - p_mu) / p_sd, 0.0).astype(np.float32)
    peak_va_s = np.where(mask_va[..., None], (peak_va - p_mu) / p_sd, 0.0).astype(np.float32)

    g_mu = pair_tr.mean(axis=0, keepdims=True)
    g_sd = pair_tr.std(axis=0, keepdims=True)
    g_sd = np.where(g_sd < 1e-6, 1.0, g_sd)
    pair_tr_s = ((pair_tr - g_mu) / g_sd).astype(np.float32)
    pair_va_s = ((pair_va - g_mu) / g_sd).astype(np.float32)

    # Clip extreme z-scores for neural stability
    return (
        np.clip(peak_tr_s, -8.0, 8.0),
        np.clip(pair_tr_s, -8.0, 8.0),
        np.clip(peak_va_s, -8.0, 8.0),
        np.clip(pair_va_s, -8.0, 8.0),
    )


def train_mil_fold(
    peak_tr: np.ndarray,
    mask_tr: np.ndarray,
    pair_tr: np.ndarray,
    y_tr: np.ndarray,
    sign_tr: np.ndarray,
    peak_va: np.ndarray,
    mask_va: np.ndarray,
    pair_va: np.ndarray,
    pooling: str = "gated_attention",
    epochs: int = 12,
    batch_size: int = 512,
    lr: float = 2e-3,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train a PyTorch MIL model on one fold and return held-out predictions + attention weights."""
    set_seed(seed)
    pk_tr, pr_tr, pk_va, pr_va = standardize_bags(peak_tr, mask_tr, pair_tr, peak_va, mask_va, pair_va)

    ds_tr = TensorDataset(
        torch.from_numpy(pk_tr),
        torch.from_numpy(mask_tr),
        torch.from_numpy(pr_tr),
        torch.from_numpy(y_tr.astype(np.float32)),
        torch.from_numpy(sign_tr.astype(np.float32)),
    )
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)

    model = EnhancerAttentionMIL(
        peak_dim=pk_tr.shape[-1],
        pair_dim=pr_tr.shape[-1],
        hidden_dim=64,
        attn_dim=32,
        dropout=0.25,
        pooling=pooling,
    )

    pos_rate = float(y_tr.mean())
    pos_weight = torch.tensor([min((1.0 - pos_rate) / max(pos_rate, 1e-4), 10.0)], dtype=torch.float32)
    bce_edge = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    bce_sign = nn.BCEWithLogitsLoss(reduction="none")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        for bx_pk, bx_m, bx_pr, by, bs in dl_tr:
            opt.zero_grad(set_to_none=True)
            edge_logit, sign_logit, _ = model(bx_pk, bx_m, bx_pr)
            loss_edge = bce_edge(edge_logit, by)
            # Multi-task sign loss only on true causal training edges
            causal_f = by
            if causal_f.sum() > 0:
                loss_sign = (bce_sign(sign_logit, bs) * causal_f).sum() / causal_f.sum()
            else:
                loss_sign = torch.tensor(0.0)
            loss = loss_edge + 0.5 * loss_sign
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    preds_edge, preds_sign, attn_all = [], [], []
    with torch.no_grad():
        for start in range(0, len(pk_va), 2048):
            end = min(start + 2048, len(pk_va))
            el, sl, aw = model(
                torch.from_numpy(pk_va[start:end]),
                torch.from_numpy(mask_va[start:end]),
                torch.from_numpy(pr_va[start:end]),
            )
            preds_edge.append(torch.sigmoid(el).numpy())
            preds_sign.append(torch.sigmoid(sl).numpy())
            attn_all.append(aw.numpy())

    return (
        np.concatenate(preds_edge),
        np.concatenate(preds_sign),
        np.concatenate(attn_all, axis=0),
    )


def validate_attention_mechanistically(
    meta_df: pd.DataFrame,
    peak_idx: np.ndarray,
    peak_mask: np.ndarray,
    peak_x: np.ndarray,
    attn_weights: np.ndarray,
) -> dict[str, float]:
    """Check whether top-attended peaks lose more chromatin accessibility upon real TF KO.

    Note: delta_atac from Freimer 2022 ATAC-seq KOs was NEVER seen by the model.
    """
    val_npz = np.load(PROC / "peak_ko_delta_atac_VALIDATION_ONLY.npz", allow_pickle=True)
    val_tfs = list(val_npz["tfs"])
    delta_atac = val_npz["delta_atac"]  # (N_peaks, 12)
    tf_to_col = {t: i for i, t in enumerate(val_tfs)}

    # Evaluate on true causal edges with >= 3 candidate peaks in the bag
    causal_idx = np.where((meta_df["is_causal"].to_numpy() == 1) & (peak_mask.sum(axis=1) >= 3))[0]
    top_abs_d, mean_abs_d, bot_abs_d, closest_abs_d = [], [], [], []
    top_signed_d, bot_signed_d = [], []

    for i in causal_idx:
        tf_col = tf_to_col[str(meta_df.iloc[i]["tf"])]
        m = peak_mask[i]
        p_ids = peak_idx[i, m]
        aw = attn_weights[i, m]
        dists = peak_x[i, m, 0]  # log_abs_dist

        da = delta_atac[p_ids, tf_col]
        abs_da = np.abs(da)

        k_top = int(np.argmax(aw))
        k_bot = int(np.argmin(aw))
        k_close = int(np.argmin(dists))

        top_abs_d.append(float(abs_da[k_top]))
        mean_abs_d.append(float(abs_da.mean()))
        bot_abs_d.append(float(abs_da[k_bot]))
        closest_abs_d.append(float(abs_da[k_close]))
        top_signed_d.append(float(da[k_top]))
        bot_signed_d.append(float(da[k_bot]))

    top_a = np.array(top_abs_d)
    mean_a = np.array(mean_abs_d)
    bot_a = np.array(bot_abs_d)
    close_a = np.array(closest_abs_d)

    w_vs_mean = stats.wilcoxon(top_a, mean_a, alternative="greater")
    w_vs_bot = stats.wilcoxon(top_a, bot_a, alternative="greater")
    w_vs_close = stats.wilcoxon(top_a, close_a, alternative="two-sided")

    res = {
        "n_causal_bags_ge3peaks": int(len(causal_idx)),
        "mean_abs_delta_atac_top_attn": float(top_a.mean()),
        "mean_abs_delta_atac_bag_mean": float(mean_a.mean()),
        "mean_abs_delta_atac_lowest_attn": float(bot_a.mean()),
        "mean_abs_delta_atac_closest_peak": float(close_a.mean()),
        "mean_signed_delta_atac_top_attn": float(np.mean(top_signed_d)),
        "mean_signed_delta_atac_lowest_attn": float(np.mean(bot_signed_d)),
        "enrichment_top_vs_lowest": float(top_a.mean() / max(bot_a.mean(), 1e-8)),
        "wilcoxon_p_top_gt_mean": float(w_vs_mean.pvalue),
        "wilcoxon_p_top_gt_lowest": float(w_vs_bot.pvalue),
        "wilcoxon_p_top_vs_closest": float(w_vs_close.pvalue),
    }
    return res


def main() -> None:
    t0 = time.time()
    set_seed(SEED)
    print("Loading enhancer bags and metadata...", flush=True)
    meta_df = pd.read_csv(PROC / "dataset_meta.tsv.gz", sep="\t")
    bags = np.load(PROC / "enhancer_bags.npz", allow_pickle=True)
    peak_x = bags["peak_x"]
    peak_mask = bags["peak_mask"]
    peak_idx = bags["peak_idx"]
    pair_x = bags["pair_x"]
    peak_names = [str(x) for x in bags["peak_feature_names"]]
    pair_names = [str(x) for x in bags["pair_feature_names"]]

    y_causal = meta_df["is_causal"].to_numpy(dtype=int)
    y_act = meta_df["is_activator"].to_numpy(dtype=float)
    print(f"Loaded {len(meta_df):,} bags (causal positives = {y_causal.sum():,}, base rate = {100*y_causal.mean():.2f}%).", flush=True)

    folds = make_balanced_tf_folds(meta_df, n_folds=4)
    meta_df["fold"] = folds

    # --- Unsupervised Baselines (computed directly from leakage-free features) ---
    # 1. ABC-Motif heuristic
    meta_df["score_abc_motif"] = pair_x[:, pair_names.index("sum_abc_motif_score")]
    # 2. |TF-Gene Corr| (co-expression) & sign from correlation sign
    tf_gene_corr = pair_x[:, pair_names.index("tf_gene_corr")]
    meta_df["score_coexpr"] = np.abs(tf_gene_corr)
    meta_df["sign_coexpr"] = (tf_gene_corr > 0).astype(float)
    # 3. Multiome proxy: max(|peak_gene_corr| * motif_present_p4 * abc_decay) across bag
    pg_i = peak_names.index("peak_gene_corr")
    mp_i = peak_names.index("motif_present_p4")
    abc_i = peak_names.index("abc_decay")
    multiome_peak = np.abs(peak_x[:, :, pg_i]) * peak_x[:, :, mp_i] * peak_x[:, :, abc_i]
    multiome_peak = np.where(peak_mask, multiome_peak, 0.0)
    meta_df["score_multiome_proxy"] = multiome_peak.max(axis=1)
    # 4. CollecTRI literature prior
    meta_df["score_collectri"] = meta_df["in_collectri"].to_numpy(dtype=float)
    meta_df["sign_collectri"] = np.where(meta_df["collectri_sign"] >= 0, meta_df["collectri_sign"], np.nan)

    # --- Tabular LightGBM (strict held-out TF CV) ---
    print("\nTraining LightGBM (4-fold held-out TF CV)...", flush=True)
    X_tab, tab_names = aggregate_bag_features(peak_x, peak_mask, pair_x, peak_names, pair_names)
    lgb_edge_oof = np.zeros(len(meta_df), dtype=np.float32)
    lgb_sign_oof = np.zeros(len(meta_df), dtype=np.float32)
    feat_imps = np.zeros(len(tab_names), dtype=np.float64)

    for f in range(4):
        tr = folds != f
        va = folds == f
        clf_edge = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.04,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            min_child_samples=50,
            class_weight="balanced",
            random_state=SEED + f,
            n_jobs=-1,
            verbose=-1,
        )
        clf_edge.fit(X_tab[tr], y_causal[tr])
        lgb_edge_oof[va] = clf_edge.predict_proba(X_tab[va])[:, 1]
        feat_imps += clf_edge.booster_.feature_importance(importance_type="gain") / 4.0

        # Sign classifier trained only on causal training edges
        tr_c = tr & (y_causal == 1)
        clf_sign = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.04,
            num_leaves=15,
            colsample_bytree=0.8,
            subsample=0.8,
            min_child_samples=30,
            random_state=SEED + 100 + f,
            n_jobs=-1,
            verbose=-1,
        )
        clf_sign.fit(X_tab[tr_c], y_act[tr_c].astype(int))
        lgb_sign_oof[va] = clf_sign.predict_proba(X_tab[va])[:, 1]

    meta_df["score_lgbm"] = lgb_edge_oof
    meta_df["sign_lgbm"] = lgb_sign_oof

    imp_df = pd.DataFrame({"feature": tab_names, "gain_importance": feat_imps}).sort_values(
        "gain_importance", ascending=False
    )
    imp_df.to_csv(OUT / "lgbm_feature_importance.tsv", sep="\t", index=False)

    # --- PyTorch Mean-Pool MIL Ablation ---
    print("\nTraining PyTorch Mean-Pool MIL ablation (4-fold held-out TF CV)...", flush=True)
    mean_edge_oof = np.zeros(len(meta_df), dtype=np.float32)
    mean_sign_oof = np.zeros(len(meta_df), dtype=np.float32)
    for f in range(4):
        tf0 = time.time()
        tr = folds != f
        va = folds == f
        pe, ps, _ = train_mil_fold(
            peak_x[tr], peak_mask[tr], pair_x[tr], y_causal[tr], y_act[tr],
            peak_x[va], peak_mask[va], pair_x[va],
            pooling="mean", epochs=12, seed=SEED + f,
        )
        mean_edge_oof[va] = pe
        mean_sign_oof[va] = ps
        print(f"  Mean-MIL fold {f} done in {time.time()-tf0:.1f}s", flush=True)

    meta_df["score_mean_mil"] = mean_edge_oof
    meta_df["sign_mean_mil"] = mean_sign_oof

    # --- PyTorch Gated Attention-MIL (Flagship) ---
    print("\nTraining PyTorch Gated Attention-MIL (4-fold held-out TF CV)...", flush=True)
    attn_edge_oof = np.zeros(len(meta_df), dtype=np.float32)
    attn_sign_oof = np.zeros(len(meta_df), dtype=np.float32)
    attn_weights_oof = np.zeros((len(meta_df), peak_x.shape[1]), dtype=np.float32)
    for f in range(4):
        tf0 = time.time()
        tr = folds != f
        va = folds == f
        pe, ps, aw = train_mil_fold(
            peak_x[tr], peak_mask[tr], pair_x[tr], y_causal[tr], y_act[tr],
            peak_x[va], peak_mask[va], pair_x[va],
            pooling="gated_attention", epochs=12, seed=SEED + 10 + f,
        )
        attn_edge_oof[va] = pe
        attn_sign_oof[va] = ps
        attn_weights_oof[va] = aw
        print(f"  Attention-MIL fold {f} done in {time.time()-tf0:.1f}s", flush=True)

    meta_df["score_attn_mil"] = attn_edge_oof
    meta_df["sign_attn_mil"] = attn_sign_oof

    # Simple ensemble (LightGBM + Attention-MIL)
    meta_df["score_ensemble"] = 0.5 * meta_df["score_lgbm"] + 0.5 * meta_df["score_attn_mil"]
    meta_df["sign_ensemble"] = 0.5 * meta_df["sign_lgbm"] + 0.5 * meta_df["sign_attn_mil"]

    # --- Evaluate all methods on Full Universe AND Motif-Bound Candidate Subset ---
    methods = [
        ("ABC-Motif (unsupervised)", "score_abc_motif", None),
        ("Co-expression |r| (unsupervised)", "score_coexpr", "sign_coexpr"),
        ("Multiome Peak-Gene x Motif (proxy)", "score_multiome_proxy", "sign_coexpr"),
        ("CollecTRI (literature prior)", "score_collectri", "sign_collectri"),
        ("LightGBM (aggregated peaks)", "score_lgbm", "sign_lgbm"),
        ("PyTorch Mean-MIL (ablation)", "score_mean_mil", "sign_mean_mil"),
        ("PyTorch Attention-MIL (ours)", "score_attn_mil", "sign_attn_mil"),
        ("Ensemble (LGBM + Attn-MIL)", "score_ensemble", "sign_ensemble"),
    ]

    summary_rows = []
    motif_df = meta_df[meta_df["has_motif_peak_p4"] == 1].copy()
    print(f"\nEvaluating on ALL {len(meta_df):,} pairs and on {len(motif_df):,} motif-bound candidate pairs...", flush=True)
    for subset_name, sub in [("all_expressed_genes", meta_df), ("motif_bound_candidates", motif_df)]:
        for label, scol, sgcol in methods:
            m = evaluate_predictions(sub, scol, sgcol)
            m["subset"] = subset_name
            m["method"] = label
            summary_rows.append(m)

    summary_df = pd.DataFrame(summary_rows)
    cols_order = [
        "subset", "method", "macro_tf_auroc", "macro_tf_auprc",
        "macro_tf_epr@100", "macro_tf_epr@200", "macro_tf_epr@500",
        "global_epr@500", "sign_concordance_all_causal", "sign_concordance_top500_tp", "sign_auroc_causal",
    ]
    cols_order = [c for c in cols_order if c in summary_df.columns] + [c for c in summary_df.columns if c not in cols_order]
    summary_df = summary_df[cols_order]
    summary_df.to_csv(OUT / "benchmark_summary.tsv", sep="\t", index=False)

    print("\n=== BENCHMARK SUMMARY (ALL EXPRESSED GENES, HELD-OUT TF CV) ===")
    disp_cols = ["method", "macro_tf_auroc", "macro_tf_epr@100", "macro_tf_epr@500", "sign_concordance_top500_tp", "sign_auroc_causal"]
    print(summary_df[summary_df["subset"] == "all_expressed_genes"][disp_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== MECHANISTIC VALIDATION: HELD-OUT KO |delta_ATAC| OF ATTENDED ENHANCERS ===")
    mech_res = validate_attention_mechanistically(meta_df, peak_idx, peak_mask, peak_x, attn_weights_oof)
    for k, v in mech_res.items():
        print(f"  {k}: {v:.5g}" if isinstance(v, float) else f"  {k}: {v}")

    # Save out-of-fold predictions & attention weights for visualization
    meta_df.to_csv(OUT / "oof_predictions.tsv.gz", sep="\t", index=False, compression="gzip")
    np.savez_compressed(OUT / "oof_attention_weights.npz", attn_weights=attn_weights_oof)
    (OUT / "mechanistic_validation.json").write_text(json.dumps(mech_res, indent=2), encoding="utf-8")
    print(f"\nTotal train+eval runtime: {time.time()-t0:.1f}s. Saved all outputs to {OUT}", flush=True)


if __name__ == "__main__":
    main()
