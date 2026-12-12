"""Stage 3 Zero-GPU Post-Processing & Thresholding Ablation Audit on Locked v4.1 Runs.

Evaluates post-processing components directly on saved out-of-fold (OOF) and fixed
15% Test predictions from the 8 locked `BioFusion-SGRU v4.1` Transfer + Source runs
(zero GPU compute, zero retraining, zero data leakage):

1. Ensemble & Calibration Ablation (ranking + probability calibration):
   - Single-Fold Mean (average of the 5 individual folds on Test)
   - 5-Fold Raw Arithmetic Mean (no Platt calibration, no Logit-Mean)
   - 5-Fold Platt + Arithmetic Mean (with Platt calibration, w/o Logit-Mean)
   - 5-Fold Platt + Logit-Mean (Locked v4.1 final system)

2. Thresholding Rule Ablation (evaluated on Locked Platt + Logit-Mean probabilities):
   - Fixed 0.50
   - Median-Fold OOF F1.0
   - Pooled OOF F1.5
   - Median-Fold OOF F1.5 (Locked v4.1 final rule)

Outputs:
  - `outputs/ablation_v4_1/stage3_postprocessing_per_dataset.csv`
  - `outputs/ablation_v4_1/stage3_postprocessing_summary.csv`
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    auc,
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    brier_score_loss,
)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))
sys.path.insert(0, CURRENT_DIR)

LOCKED_TRANSFER_CSV = os.path.join(
    BASE_DIR, "outputs", "E3_biofusion_v4_1_transfer_8datasets_median_f1.5_summary.csv"
)
OUT_DIR = os.path.join(BASE_DIR, "outputs", "ablation_v4_1")


def sigmoid_np(z):
    z = np.clip(np.asarray(z, dtype=np.float64), -500.0, 500.0)
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def logit_np(p, eps=1e-7):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def binary_nll(y_true, probs, eps=1e-7):
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def compute_ece(y_true, probs, n_bins=15):
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def find_optimal_fbeta_threshold(y_true, y_probs, beta=1.5):
    y_true = np.asarray(y_true, dtype=np.int32)
    y_probs = np.asarray(y_probs, dtype=np.float64)
    order = np.argsort(y_probs, kind="mergesort")
    probs = y_probs[order]
    labels = y_true[order]
    total_pos = int(np.sum(labels == 1))
    total_neg = int(np.sum(labels == 0))
    cum_pos = np.cumsum(labels == 1, dtype=np.int64)
    unique_probs, first_indices = np.unique(probs, return_index=True)

    below_pos = np.where(first_indices > 0, cum_pos[np.maximum(first_indices - 1, 0)], 0)
    below_neg = first_indices - below_pos
    tp = (total_pos - below_pos).astype(np.float64)
    fp = (total_neg - below_neg).astype(np.float64)
    fn = below_pos.astype(np.float64)

    b2 = float(beta) * float(beta)
    denom = (1.0 + b2) * tp + b2 * fn + fp
    scores = np.divide((1.0 + b2) * tp, denom, out=np.zeros_like(denom), where=denom > 0.0)
    best_score = float(np.max(scores)) if len(scores) else 0.0
    best_idx = 0 if best_score <= 0.0 else int(np.flatnonzero(scores == best_score)[0])
    upper = float(unique_probs[best_idx])
    lower = float(unique_probs[best_idx - 1]) if best_idx > 0 else 0.0
    th = 0.5 * (lower + upper)
    if best_idx > 0 and th <= lower:
        th = upper
    return float(th)


def score_probs(y_true, probs, threshold):
    y_true = np.asarray(y_true, dtype=np.int32)
    probs = np.asarray(probs, dtype=np.float64)
    pred = (probs >= float(threshold)).astype(np.int32)
    fpr, tpr, _ = roc_curve(y_true, probs)
    prec_c, rec_c, _ = precision_recall_curve(y_true, probs)
    return {
        "AUROC": float(auc(fpr, tpr)),
        "PRAUC": float(auc(rec_c, prec_c)),
        "F1": float(f1_score(y_true, pred, zero_division=0)),
        "Precision": float(precision_score(y_true, pred, zero_division=0)),
        "Recall": float(recall_score(y_true, pred, zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, pred)),
        "Brier": float(brier_score_loss(y_true, np.clip(probs, 0.0, 1.0))),
        "NLL": binary_nll(y_true, probs),
        "ECE": compute_ece(y_true, probs),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    locked_df = pd.read_csv(LOCKED_TRANSFER_CSV)
    locked_df = locked_df[locked_df["Mode"] != "summary"].copy()

    rows = []
    for _, rec in locked_df.iterrows():
        ds = str(rec["Dataset"])
        mode = str(rec["Mode"])
        run_dir = os.path.join(BASE_DIR, "weights", str(rec["Run_Dir"]))
        oof_csv = os.path.join(run_dir, "predictions", "biofusion_v4_oof_val.csv")
        test_folds_csv = os.path.join(run_dir, "predictions", "ensemble_biofusion_v4_test_folds.csv")
        cfg_json = os.path.join(run_dir, "config.json")

        oof = pd.read_csv(oof_csv)
        tf_df = pd.read_csv(test_folds_csv)
        with open(cfg_json, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        y_test = tf_df["y_true"].to_numpy().astype(np.int32)
        raw_mat = np.column_stack([tf_df[f"fold{k}_raw_prob"].to_numpy() for k in range(1, 6)])
        cal_mat = np.column_stack([tf_df[f"fold{k}_prob"].to_numpy() for k in range(1, 6)])
        p_logit = tf_df["ensemble_prob"].to_numpy().astype(np.float64)
        p_arith_cal = tf_df["ensemble_arith_prob"].to_numpy().astype(np.float64)
        p_arith_raw = raw_mat.mean(axis=1)

        oof_y = oof["y_true"].to_numpy().astype(np.int32)
        oof_folds = oof["fold"].to_numpy().astype(np.int32)
        oof_raw = oof["y_prob"].to_numpy().astype(np.float64)
        oof_cal = oof["y_prob_calibrated"].to_numpy().astype(np.float64)

        th_raw_med_f15 = float(
            np.median([find_optimal_fbeta_threshold(oof_y[oof_folds == k], oof_raw[oof_folds == k], 1.5) for k in range(1, 6)])
        )
        th_cal_med_f15 = float(cfg["oof_threshold_median"])
        th_cal_pool_f15 = float(cfg["oof_threshold_pooled"])
        th_cal_med_f10 = float(
            np.median([find_optimal_fbeta_threshold(oof_y[oof_folds == k], oof_cal[oof_folds == k], 1.0) for k in range(1, 6)])
        )

        # 1. Single-Fold Mean (raw individual folds evaluated at each fold's raw F1.5 threshold)
        single_metrics = []
        for k in range(1, 6):
            th_k = find_optimal_fbeta_threshold(oof_y[oof_folds == k], oof_raw[oof_folds == k], 1.5)
            single_metrics.append(score_probs(y_test, raw_mat[:, k - 1], th_k))
        single_mean = {m: float(np.mean([sm[m] for sm in single_metrics])) for m in single_metrics[0]}
        rows.append({"Dataset": ds, "Mode": mode, "Setting": "1_SingleFold_Mean_Raw", "Threshold": np.nan, **single_mean})

        # 2. 5-Fold Raw Arith Mean (w/o Platt, w/o Logit-Mean)
        rows.append({
            "Dataset": ds, "Mode": mode, "Setting": "2_Ens5_Raw_ArithMean_MedF1.5",
            "Threshold": th_raw_med_f15, **score_probs(y_test, p_arith_raw, th_raw_med_f15),
        })

        # 3. 5-Fold Platt + Arith Mean (w/o Logit-Mean)
        rows.append({
            "Dataset": ds, "Mode": mode, "Setting": "3_Ens5_Platt_ArithMean_MedF1.5",
            "Threshold": th_cal_med_f15, **score_probs(y_test, p_arith_cal, th_cal_med_f15),
        })

        # 4. Locked v4.1: 5-Fold Platt + Logit-Mean + Median-Fold OOF F1.5
        rows.append({
            "Dataset": ds, "Mode": mode, "Setting": "4_Locked_Platt_LogitMean_MedF1.5",
            "Threshold": th_cal_med_f15, **score_probs(y_test, p_logit, th_cal_med_f15),
        })

        # 5-7. Thresholding ablations on Locked Platt + Logit-Mean probabilities
        rows.append({
            "Dataset": ds, "Mode": mode, "Setting": "5_Threshold_Fixed_0.50",
            "Threshold": 0.50, **score_probs(y_test, p_logit, 0.50),
        })
        rows.append({
            "Dataset": ds, "Mode": mode, "Setting": "6_Threshold_MedF1.0",
            "Threshold": th_cal_med_f10, **score_probs(y_test, p_logit, th_cal_med_f10),
        })
        rows.append({
            "Dataset": ds, "Mode": mode, "Setting": "7_Threshold_PooledF1.5",
            "Threshold": th_cal_pool_f15, **score_probs(y_test, p_logit, th_cal_pool_f15),
        })

    df_detail = pd.DataFrame(rows)
    detail_csv = os.path.join(OUT_DIR, "stage3_postprocessing_per_dataset.csv")
    df_detail.to_csv(detail_csv, index=False)

    metric_cols = ["AUROC", "PRAUC", "F1", "Precision", "Recall", "MCC", "Brier", "NLL", "ECE"]
    summary_rows = []
    for scope, sub in [("MEAN_7_Targets", df_detail[df_detail["Dataset"] != "CHANGE-seq"]), ("MEAN_8_All", df_detail)]:
        for setting, grp in sub.groupby("Setting", sort=True):
            row = {"Scope": scope, "Setting": setting}
            for c in metric_cols:
                row[c] = round(float(grp[c].mean()), 6)
            summary_rows.append(row)

    df_sum = pd.DataFrame(summary_rows)
    sum_csv = os.path.join(OUT_DIR, "stage3_postprocessing_summary.csv")
    df_sum.to_csv(sum_csv, index=False)

    print("=== STAGE 3 ZERO-GPU POST-PROCESSING & THRESHOLDING ABLATION ===")
    print(df_sum.to_string(index=False))
    print(f"\nSaved detail : {detail_csv}")
    print(f"Saved summary: {sum_csv}")


if __name__ == "__main__":
    main()
