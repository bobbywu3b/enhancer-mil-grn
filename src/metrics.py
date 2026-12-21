"""Evaluation metrics mirroring GRN benchmarking (Aim 3: EPR, AUROC, AUPRC, Sign Concordance)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def early_precision_ratio(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    """Compute Early Precision Ratio (EPR@k) = Precision@k / BaseRate.

    An EPR of 1.0 equals random ranking; higher values indicate stronger enrichment
    of true causal edges among the top-k predictions.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    base_rate = y_true.mean()
    if n == 0 or base_rate <= 0:
        return float("nan")
    k_eff = min(int(k), n)
    top_idx = np.argsort(-y_score, kind="mergesort")[:k_eff]
    prec_k = y_true[top_idx].mean()
    return float(prec_k / base_rate)


def sign_concordance(
    y_sign_true: np.ndarray,
    y_sign_prob: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """Fraction of causal edges where predicted activation/repression sign matches KO truth.

    Convention:
      y_sign_true == 1 -> TF activates target (target expression drops upon TF KO: log2FC < 0)
      y_sign_true == 0 -> TF represses target (target expression rises upon TF KO: log2FC > 0)
    """
    y_sign_true = np.asarray(y_sign_true)
    y_sign_prob = np.asarray(y_sign_prob)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        y_sign_true = y_sign_true[m]
        y_sign_prob = y_sign_prob[m]
    valid = ~np.isnan(y_sign_true) & ~np.isnan(y_sign_prob)
    if valid.sum() == 0:
        return float("nan")
    pred = (y_sign_prob[valid] >= 0.5).astype(int)
    return float((pred == y_sign_true[valid].astype(int)).mean())


def evaluate_predictions(
    df: pd.DataFrame,
    score_col: str,
    sign_prob_col: str | None = None,
    k_values: tuple[int, ...] = (50, 100, 200, 500),
) -> dict[str, float]:
    """Compute global and per-TF macro-averaged ranking & sign metrics."""
    y_true = df["is_causal"].to_numpy(dtype=int)
    y_score = df[score_col].to_numpy(dtype=float)

    out: dict[str, float] = {}
    out["global_auroc"] = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else float("nan")
    out["global_auprc"] = float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else float("nan")
    for k in k_values:
        out[f"global_epr@{k}"] = early_precision_ratio(y_true, y_score, k)

    # Per-TF macro averages (each held-out TF weighted equally)
    tf_aurocs, tf_auprcs = [], []
    tf_eprs: dict[int, list[float]] = {k: [] for k in k_values}
    for _, grp in df.groupby("tf"):
        yt = grp["is_causal"].to_numpy(dtype=int)
        ys = grp[score_col].to_numpy(dtype=float)
        if len(np.unique(yt)) < 2:
            continue
        tf_aurocs.append(roc_auc_score(yt, ys))
        tf_auprcs.append(average_precision_score(yt, ys))
        for k in k_values:
            tf_eprs[k].append(early_precision_ratio(yt, ys, k))

    out["macro_tf_auroc"] = float(np.nanmean(tf_aurocs)) if tf_aurocs else float("nan")
    out["macro_tf_auprc"] = float(np.nanmean(tf_auprcs)) if tf_auprcs else float("nan")
    for k in k_values:
        out[f"macro_tf_epr@{k}"] = float(np.nanmean(tf_eprs[k])) if tf_eprs[k] else float("nan")

    if sign_prob_col is not None and sign_prob_col in df.columns and "is_activator" in df.columns:
        causal_mask = y_true == 1
        out["sign_concordance_all_causal"] = sign_concordance(
            df["is_activator"].to_numpy(dtype=float),
            df[sign_prob_col].to_numpy(dtype=float),
            mask=causal_mask,
        )
        # Also sign concordance among top-500 predicted causal edges that are true positives
        top500_idx = np.argsort(-y_score, kind="mergesort")[: min(500, len(y_score))]
        top_mask = np.zeros(len(y_score), dtype=bool)
        top_mask[top500_idx] = True
        out["sign_concordance_top500_tp"] = sign_concordance(
            df["is_activator"].to_numpy(dtype=float),
            df[sign_prob_col].to_numpy(dtype=float),
            mask=causal_mask & top_mask,
        )
        # Sign AUROC on causal edges
        yt_sign = df.loc[causal_mask, "is_activator"].to_numpy(dtype=float)
        yp_sign = df.loc[causal_mask, sign_prob_col].to_numpy(dtype=float)
        valid = ~np.isnan(yt_sign) & ~np.isnan(yp_sign)
        if valid.sum() > 0 and len(np.unique(yt_sign[valid])) > 1:
            out["sign_auroc_causal"] = float(roc_auc_score(yt_sign[valid], yp_sign[valid]))
        else:
            out["sign_auroc_causal"] = float("nan")

    return out
