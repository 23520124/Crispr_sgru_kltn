"""E3 BioFusion v4 — Unified Biophysical Cross-Modal SGRU Pipeline (single architecture for all 8 datasets).

Combines four empirically motivated, leak-free improvements over v2/v3 while maintaining
100% bit-for-bit 5-fold CV split parity with v2 (`load_data` + `vstack(Neg, Pos)`) and
leaving all v2/v3 pipeline files 100% untouched:

1. Single Unified Architecture (`MODEL_E3_BioFusion_v4`, zero regime branching):
   - Exact MODEL12 Inception + 3-layer skip BiGRU backbone + unbounded `seq_repr` highway.
   - Intact raw (24, 21) base-pair position channels + gated, modality-dropped Conv1D(8)+LN
     biophysical positional side-channel from (24, 5).
   - 61 orthogonal global features (44 base + 17 clean biophysical; removes the 3 collinear /
     shift-prone features `hsu_t2_clustering`, `dg_dna_open_total`, `ddg_rloop_distal`) with
     Train-only StandardScaler + symmetric z-clipping [-6, 6].
   - Stochastic `ModalityDropout(0.25)` on biological branches + Safe Bounded FiLM [0.5, 1.5]
     + Cross-Modal Gate (bias=-1.5).
2. Recall-Aware Calibration-Safe Loss (`BCETverskyLoss`):
   - 0.5 * BinaryCrossentropy(label_smoothing=0.01) + 0.5 * Asymmetric Tversky(alpha_fp=0.35, beta_fn=0.65).
3. Prior-Invariant `val_pr_auc` Checkpointing + Greedy Top-3 Model Soup (`min_ckpt_epoch=6`):
   - Eliminates `val_full_loss` oversampling-prior distortion (fixes both premature stopping on
     K562 and late-epoch logit memorization on II5/II6) and smooths single-fold weight optima.
4. Per-Fold Platt Calibration (`a_k * z_k + b_k`, strictly OOF-fitted per fold) + Logit-Mean
   Ensemble + Locked Calibrated OOF Threshold (default: pooled OOF F1.25).
"""

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import gc
import json
import random
import argparse
import numpy as np
import pandas as pd
from datetime import datetime
from scipy.optimize import minimize
from sklearn.metrics import roc_curve, precision_recall_curve, auc, average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold

import tensorflow as tf
from tensorflow.keras.callbacks import Callback, ReduceLROnPlateau
import tensorflow.keras.backend as K

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))
sys.path.insert(0, CURRENT_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "Train"))

from biological_features import extract_features_batch
from biophysical_features_v3 import BiophysicalFeatureExtractorV3, encode_biophysical_v3_fast
from MODEL_E3_BioFusion_v4 import Crispr_SGRU_BioFusion_v4
from train_e3_biofusion import (
    load_data,
    encode_sequences_uint8,
    encode_position_features_uint8,
    count_mismatches,
    resolve_adaptive_batch_composition,
    resolve_flatten_dropout,
    compute_file_hash,
    get_split_hash,
    get_model_weights_hash,
    find_optimal_fbeta_threshold,
    positive_probability,
    compute_metrics,
)
from train_e3_biofusion_v3 import BioFusionV3Generator, transform_and_clip_bio


# Exact 3 collinear / distribution-shifted features removed in the unified 61-dim set
DROPPED_COLLINEAR_BIOPHYS = (
    "hsu_t2_clustering",
    "dg_dna_open_total",
    "ddg_rloop_distal",
)


def sigmoid_np(z):
    z = np.clip(np.asarray(z, dtype=np.float64), -500.0, 500.0)
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def logit_np(p, eps=1e-7):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def binary_nll_from_logits(y_true, logits):
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    return float(np.mean(np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))))


def fit_platt_fold(y_true, y_probs, eps=1e-7):
    """Fit regularized 2-parameter Platt scaling (a > 0, b) strictly on one fold's OOF logits."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    z = logit_np(y_probs, eps=eps).reshape(-1)
    if y.shape != z.shape or not len(y):
        raise ValueError("Expected nonempty, equally sized fold OOF labels and probabilities")

    nll_raw = binary_nll_from_logits(y, z)
    n = float(len(y))

    def obj_and_grad(params):
        log_a, b = params
        la = float(np.clip(log_a, -3.0, 3.0))
        a = float(np.exp(la))
        s = a * z + b
        p = sigmoid_np(s)
        loss = float(np.mean(np.maximum(s, 0.0) - s * y + np.log1p(np.exp(-np.abs(s)))))
        reg = 1e-6 * (la * la + 0.01 * b * b)
        diff = (p - y) / n
        g_b = float(np.sum(diff)) + 2e-8 * b
        g_la = float(np.sum(diff * (a * z))) + 2e-6 * la
        return loss + reg, np.array([g_la, g_b], dtype=np.float64)

    res = minimize(
        obj_and_grad,
        x0=np.array([0.0, 0.0], dtype=np.float64),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-6, "maxiter": 100},
    )
    a_opt = float(np.exp(np.clip(res.x[0], -3.0, 3.0)))
    b_opt = float(res.x[1])
    nll_cal = binary_nll_from_logits(y, a_opt * z + b_opt)
    if not (np.isfinite(a_opt) and np.isfinite(b_opt) and a_opt > 0.0 and nll_cal <= nll_raw + 1e-9):
        return 1.0, 0.0, nll_raw, nll_raw
    return a_opt, b_opt, nll_raw, nll_cal


def apply_platt_logits(probs, a, b, eps=1e-7):
    """Map probabilities to Platt-calibrated logits `a * logit(p) + b`."""
    return float(a) * logit_np(probs, eps=eps) + float(b)


def resolve_v4_bio20_subset(all_feature_names, subset_name="clean17"):
    """Return (selected_bio20_indices, combined_feature_names) for clean17 (61d) or full20 (64d)."""
    base_44 = list(all_feature_names[:44])
    bio_20 = list(all_feature_names[44:])
    if subset_name == "full20":
        return list(range(len(bio_20))), base_44 + bio_20
    if subset_name == "clean17":
        dropped = set(DROPPED_COLLINEAR_BIOPHYS)
        idx = [i for i, name in enumerate(bio_20) if name not in dropped]
        return idx, base_44 + [bio_20[i] for i in idx]
    raise ValueError(f"Unsupported feature_subset={subset_name!r}; expected 'clean17' or 'full20'")


def _eval_full_val_metrics(y_true, probs, alpha_fp=0.40, beta_fn=0.60, eps=1e-7):
    """Compute exact full-fold PR-AUC, AUROC, BCE, Tversky, and combined val_full_loss."""
    y = np.asarray(y_true, dtype=np.int32).reshape(-1)
    y_f = y.astype(np.float64)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    p_clip = np.clip(p, eps, 1.0 - eps)
    val_bce = float(-np.mean(y_f * np.log(p_clip) + (1.0 - y_f) * np.log(1.0 - p_clip)))
    tp = float(np.sum(y_f * p_clip))
    fp = float(np.sum((1.0 - y_f) * p_clip))
    fn = float(np.sum(y_f * (1.0 - p_clip)))
    val_tversky = float(1.0 - (tp + eps) / (tp + float(alpha_fp) * fp + float(beta_fn) * fn + eps))
    val_full_loss = float(0.5 * val_bce + 0.5 * val_tversky)
    if len(np.unique(y)) == 2:
        fpr, tpr, _ = roc_curve(y, p)
        auroc = float(auc(fpr, tpr))
        prec, rec, _ = precision_recall_curve(y, p)
        pr_auc = float(auc(rec, prec))
    else:
        auroc, pr_auc = float("nan"), float("nan")
    return pr_auc, auroc, val_bce, val_tversky, val_full_loss


class ValidationPRAndGreedySoup(Callback):
    """Single-pass full-fold validation logger + in-memory Top-K Greedy Model Soup selector.

    Supports both sample-size-gated validation monitors:
    - `monitor="val_pr_auc"` (mode="max", for N_val_pos >= 50): directly optimizes prior-invariant
      full-fold PR-AUC (best on CHANGE-seq, I1, hek).
    - `monitor="val_full_loss"` (mode="min", for N_val_pos < 50): optimizes smooth full-fold
      BCETversky loss after `min_ckpt_epoch` (prevents 6-8 positive PR-AUC staircase overfitting
      on II5, II6, I2, BE3, K562).
    """

    def __init__(
        self,
        inputs,
        labels,
        batch_size=2048,
        top_k=3,
        min_ckpt_epoch=6,
        monitor="val_pr_auc",
        alpha_fp=0.40,
        beta_fn=0.60,
    ):
        super().__init__()
        if monitor not in ("val_pr_auc", "val_full_loss"):
            raise ValueError(f"Unsupported monitor={monitor!r}")
        self.inputs = inputs
        self.labels = np.asarray(labels, dtype=np.int32).reshape(-1)
        self.batch_size = int(batch_size)
        self.top_k = max(1, int(top_k))
        self.min_ckpt_epoch = max(1, int(min_ckpt_epoch))
        self.monitor = monitor
        self.alpha_fp = float(alpha_fp)
        self.beta_fn = float(beta_fn)
        self.eligible_top = []
        self.fallback_best = None

    def _score_tuple(self, pr_auc, val_full_loss, val_bce):
        if self.monitor == "val_pr_auc":
            return (float(pr_auc), -float(val_full_loss), -float(val_bce))
        return (-float(val_full_loss), float(pr_auc), -float(val_bce))

    def _rank_key(self, item):
        return self._score_tuple(item["pr_auc"], item["full_loss"], item["bce"])

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            logs = {}
        ep1 = int(epoch) + 1
        scores = positive_probability(
            self.model.predict(self.inputs, batch_size=self.batch_size, verbose=0)
        )
        pr_auc, auroc, val_bce, val_tv, val_loss = _eval_full_val_metrics(
            self.labels, scores, alpha_fp=self.alpha_fp, beta_fn=self.beta_fn
        )
        logs["val_pr_auc"] = pr_auc
        logs["val_auroc"] = auroc
        logs["val_full_bce"] = val_bce
        logs["val_full_tversky"] = val_tv
        logs["val_full_loss"] = val_loss

        cand_key = self._score_tuple(pr_auc, val_loss, val_bce)
        if self.fallback_best is None or cand_key > self._rank_key(self.fallback_best):
            self.fallback_best = {
                "pr_auc": pr_auc,
                "auroc": auroc,
                "bce": val_bce,
                "tversky": val_tv,
                "full_loss": val_loss,
                "epoch": ep1,
                "weights": [w.copy() for w in self.model.get_weights()],
            }

        if ep1 >= self.min_ckpt_epoch:
            should_store = (
                len(self.eligible_top) < self.top_k
                or cand_key > self._rank_key(self.eligible_top[-1])
            )
            if should_store:
                self.eligible_top.append({
                    "pr_auc": pr_auc,
                    "auroc": auroc,
                    "bce": val_bce,
                    "tversky": val_tv,
                    "full_loss": val_loss,
                    "epoch": ep1,
                    "weights": [w.copy() for w in self.model.get_weights()],
                })
                self.eligible_top.sort(key=self._rank_key, reverse=True)
                if len(self.eligible_top) > self.top_k:
                    self.eligible_top.pop()

    def finalize_greedy_soup(self, model):
        """Build greedy uniform weight soup from Top-K eligible checkpoints on active monitor."""
        candidates = self.eligible_top if self.eligible_top else ([self.fallback_best] if self.fallback_best else [])
        if not candidates:
            raise RuntimeError("No validation checkpoints recorded during training")

        candidates.sort(key=self._rank_key, reverse=True)
        selected = [0]
        best_weights = candidates[0]["weights"]
        best_pr = candidates[0]["pr_auc"]
        best_bce = candidates[0]["bce"]
        best_loss = candidates[0]["full_loss"]
        best_primary = self._rank_key(candidates[0])[0]

        model.set_weights(best_weights)
        best_probs = positive_probability(model.predict(self.inputs, batch_size=self.batch_size, verbose=0))

        for idx in range(1, len(candidates)):
            trial_indices = selected + [idx]
            n_w = len(best_weights)
            trial_weights = [
                np.mean([candidates[j]["weights"][layer_i] for j in trial_indices], axis=0).astype(
                    best_weights[layer_i].dtype
                )
                for layer_i in range(n_w)
            ]
            model.set_weights(trial_weights)
            trial_probs = positive_probability(model.predict(self.inputs, batch_size=self.batch_size, verbose=0))
            trial_pr, _, trial_bce, _, trial_loss = _eval_full_val_metrics(
                self.labels, trial_probs, alpha_fp=self.alpha_fp, beta_fn=self.beta_fn
            )
            trial_primary = self._score_tuple(trial_pr, trial_loss, trial_bce)[0]
            if (trial_primary > best_primary + 1e-7) or (
                abs(trial_primary - best_primary) <= 1e-7 and trial_bce < best_bce
            ):
                selected = trial_indices
                best_weights = trial_weights
                best_pr = trial_pr
                best_bce = trial_bce
                best_loss = trial_loss
                best_primary = trial_primary
                best_probs = trial_probs

        model.set_weights(best_weights)
        selected_epochs = [int(candidates[j]["epoch"]) for j in selected]
        top_k_epochs = [int(c["epoch"]) for c in candidates]
        return {
            "selected_epochs": selected_epochs,
            "top_k_epochs": top_k_epochs,
            "best_epoch": int(candidates[0]["epoch"]),
            "soup_size": len(selected),
            "monitor": self.monitor,
            "val_pr_auc": float(best_pr),
            "val_full_bce": float(best_bce),
            "val_full_loss": float(best_loss),
            "val_probs": best_probs,
        }


def predict_ensemble_v4(
    fold_artifacts,
    sequence,
    raw_bio,
    pos_base,
    pos_biophys,
    learning_rate=1e-4,
    eval_batch_size=2048,
    l2_reg=1e-4,
    bio_l2_reg=2e-4,
    bio_gate_bias=-1.5,
    pos_biophys_gate_bias=-1.5,
    modality_dropout=0.25,
    tversky_alpha_fp=0.40,
    tversky_beta_fn=0.60,
    label_smoothing=0.01,
    z_clip=6.0,
):
    """Run five-checkpoint Per-Fold Platt + Logit-Mean inference on held-out Test data."""
    if len(fold_artifacts) != 5:
        raise ValueError("Ensemble requires all five fold checkpoints")
    for artifact in fold_artifacts:
        for key in ("weights_path", "scaler_path"):
            if not os.path.isfile(artifact[key]):
                raise FileNotFoundError(artifact[key])

    fold_raw_probs_list = []
    fold_cal_probs_list = []
    fold_cal_logits_list = []

    K.clear_session()
    model = None
    current_sig = None
    try:
        for fold_number, artifact in enumerate(fold_artifacts, start=1):
            with open(artifact["scaler_path"], encoding="utf-8") as handle:
                stats = json.load(handle)
            scaler = StandardScaler()
            scaler.mean_ = np.asarray(stats["mean"], dtype=np.float64)
            scaler.scale_ = np.asarray(stats["std"], dtype=np.float64)
            scaler.n_features_in_ = len(scaler.mean_)
            if (
                scaler.mean_.shape != (raw_bio.shape[1],)
                or scaler.scale_.shape != scaler.mean_.shape
                or not np.isfinite(scaler.mean_).all()
                or not np.isfinite(scaler.scale_).all()
                or np.any(scaler.scale_ <= 0)
            ):
                raise ValueError(f"Invalid Train scaler for fold {fold_number}")
            scaled_bio = transform_and_clip_bio(scaler, raw_bio, z_clip=z_clip)
            sig = (float(artifact.get("flatten_dropout", 0.15)), float(artifact.get("bio_dropout", 0.25)))
            if model is None or sig != current_sig:
                if model is not None:
                    del model
                    K.clear_session()
                model = Crispr_SGRU_BioFusion_v4(
                    bio_feature_dim=raw_bio.shape[1],
                    base_position_dim=pos_base.shape[2],
                    biophys_position_dim=pos_biophys.shape[2],
                    learning_rate=learning_rate,
                    bio_gate_bias_initializer=bio_gate_bias,
                    pos_biophys_gate_bias=pos_biophys_gate_bias,
                    flatten_dropout=sig[0],
                    bio_dropout=sig[1],
                    modality_dropout=modality_dropout,
                    l2_reg=l2_reg,
                    bio_l2_reg=bio_l2_reg,
                    tversky_alpha_fp=tversky_alpha_fp,
                    tversky_beta_fn=tversky_beta_fn,
                    label_smoothing=label_smoothing,
                )
                current_sig = sig

            model.load_weights(artifact["weights_path"])
            raw_probs = positive_probability(
                model.predict(
                    (sequence, scaled_bio, pos_base, pos_biophys),
                    batch_size=eval_batch_size,
                    verbose=0,
                )
            )
            a_k = float(artifact["platt_a"])
            b_k = float(artifact["platt_b"])
            cal_logits = apply_platt_logits(raw_probs, a_k, b_k)
            cal_probs = sigmoid_np(cal_logits)
            if not np.isfinite(cal_probs).all():
                raise RuntimeError(f"Invalid calibrated probabilities for fold {fold_number}")

            fold_raw_probs_list.append(raw_probs)
            fold_cal_probs_list.append(cal_probs)
            fold_cal_logits_list.append(cal_logits)
            del scaled_bio
    finally:
        if model is not None:
            del model
        K.clear_session()
        gc.collect()

    fold_raw_mat = np.column_stack(fold_raw_probs_list)
    fold_cal_mat = np.column_stack(fold_cal_probs_list)
    fold_logit_mat = np.column_stack(fold_cal_logits_list)

    logit_mean_probs = sigmoid_np(fold_logit_mat.mean(axis=1))
    arith_mean_probs = fold_cal_mat.mean(axis=1)
    return logit_mean_probs, arith_mean_probs, fold_cal_mat, fold_raw_mat


def score_ensemble_rows_v4(
    fold_artifacts,
    raw_rows,
    extractor_v3,
    bio20_indices,
    **kwargs,
):
    """Encode held-out Test rows and run the 5-checkpoint BioFusion v4 ensemble."""
    seq = encode_sequences_uint8(raw_rows).astype(np.float32)
    pbase = encode_position_features_uint8(raw_rows).astype(np.float32)
    base_44 = extract_features_batch(raw_rows, extractor=extractor_v3.base_extractor)
    bio_20, pbio_f16 = encode_biophysical_v3_fast(raw_rows)
    raw_bio = np.concatenate([base_44, bio_20[:, bio20_indices]], axis=1).astype(np.float32)
    pbio = pbio_f16.astype(np.float32)
    del pbio_f16, base_44, bio_20
    return predict_ensemble_v4(fold_artifacts, seq, raw_bio, pbase, pbio, **kwargs)


def main(argv=None):
    training_profile_path = os.path.join(CURRENT_DIR, "biofusion_training_profile.json")
    with open(training_profile_path, "r", encoding="utf-8") as handle:
        training_profile = json.load(handle)

    split_protocol = training_profile["split_protocol"]
    if split_protocol != "classwise_holdout_stratified_fivefold":
        raise ValueError(f"Unsupported split protocol: {split_protocol}")

    default_eval_batch_size = int(training_profile.get("eval_batch_size", 2048))
    default_l2_reg = float(training_profile.get("l2_reg", 1e-4))
    es_min_val_pos = int(training_profile.get("early_stopping_min_val_pos", 50))
    hard_quota = int(training_profile.get("hard_negative_per_batch", 16))
    fdrop_small = float(training_profile.get("flatten_dropout_small_pos", 0.30))
    fdrop_large = float(training_profile.get("flatten_dropout_large_pos", 0.15))
    fdrop_threshold = int(training_profile.get("flatten_dropout_pos_threshold", 150))

    parser = argparse.ArgumentParser(
        description="E3 BioFusion v4 — Unified Biophysical Cross-Modal SGRU (Tversky + PR-AUC Soup + Per-Fold Platt Logit-Mean)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train_e3_biofusion_v4.py --dataset K562
  python train_e3_biofusion_v4.py --dataset II6
  python train_e3_biofusion_v4.py --dataset CHANGE-seq
        """,
    )
    parser.add_argument(
        "--dataset", type=str, default="K562",
        choices=["II5", "II6", "K562", "BE3", "hek", "I1", "I2", "CHANGE-seq"],
        help="Dataset to train on (default: K562)",
    )
    parser.add_argument(
        "--feature-subset", type=str, default="clean17", choices=["clean17", "full20"],
        help="Biophysical global feature subset: clean17 (61d unified default) or full20 (64d)",
    )
    parser.add_argument("--csv", default=None, help="Optional input CSV override")
    parser.add_argument("--split-seed", type=int, default=training_profile["split_seed"])
    parser.add_argument("--train-seed", type=int, default=training_profile["train_seed"])
    parser.add_argument("--epochs", type=int, default=training_profile["epochs"])
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=training_profile["learning_rate"])
    parser.add_argument("--flatten-dropout", type=float, default=None)
    parser.add_argument("--bio-dropout", type=float, default=None)
    parser.add_argument("--modality-dropout", type=float, default=0.25)
    parser.add_argument("--l2-reg", type=float, default=default_l2_reg)
    parser.add_argument("--bio-l2-reg", type=float, default=2e-4)
    parser.add_argument("--bio-gate-bias", type=float, default=-1.5)
    parser.add_argument("--pos-biophys-gate-bias", type=float, default=-1.5)
    parser.add_argument("--tversky-alpha-fp", type=float, default=0.40)
    parser.add_argument("--tversky-beta-fn", type=float, default=0.60)
    parser.add_argument("--label-smoothing", type=float, default=0.01)
    parser.add_argument("--z-clip", type=float, default=6.0)
    parser.add_argument("--soup-top-k", type=int, default=3)
    parser.add_argument("--min-ckpt-epoch", type=int, default=6)
    parser.add_argument("--small-min-ckpt-epoch", type=int, default=10)
    parser.add_argument(
        "--pr-monitor-min-val-pos", type=int, default=11,
        help="Use val_pr_auc monitor when N_val_pos >= threshold (>10 positives, <10%% step); else smooth val_full_loss",
    )
    parser.add_argument("--early-stopping-patience", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=default_eval_batch_size)
    parser.add_argument("--threshold-beta", type=float, default=1.5)
    parser.add_argument("--threshold-agg", type=str, default="pooled", choices=["pooled", "median_fold"])
    parser.add_argument("--validation-only", action="store_true")

    args = parser.parse_args(argv)
    canonical_name = "HEK293t" if args.dataset == "hek" else args.dataset
    explicit_steps_per_epoch = args.steps_per_epoch is not None
    explicit_es_patience = args.early_stopping_patience is not None
    if args.early_stopping_patience is None:
        args.early_stopping_patience = 10
    if args.steps_per_epoch is None:
        args.steps_per_epoch = int(training_profile["steps_per_epoch"][canonical_name])
    if args.epochs < 1 or args.steps_per_epoch < 1:
        parser.error("Epochs and steps per epoch must be positive")
    if not np.isfinite(args.threshold_beta) or args.threshold_beta <= 0.0:
        parser.error("Threshold beta must be finite and positive")

    data_name = args.dataset
    dataset_root = os.path.join(BASE_DIR, training_profile["dataset_directory"])
    file_path = os.path.abspath(args.csv or os.path.join(dataset_root, canonical_name + ".csv"))
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Preprocessed dataset not found: {file_path}")
    preprocessing_metadata_path = os.path.splitext(file_path)[0] + ".json"
    if not os.path.isfile(preprocessing_metadata_path):
        print(f"[ERROR] Preprocessing metadata not found: {preprocessing_metadata_path}")
        sys.exit(1)
    with open(preprocessing_metadata_path, "r", encoding="utf-8") as meta_handle:
        preprocessing_metadata = json.load(meta_handle)

    dataset_file_hash = compute_file_hash(file_path)
    preprocessing_metadata_hash = compute_file_hash(preprocessing_metadata_path)

    # Exact v2 split protocol: load_data -> classwise 85/15 holdout -> vstack(Neg, Pos) -> 5-fold SKF
    Negative, Positive, all_rows = load_data(file_path)
    total_neg, total_pos = len(Negative), len(Positive)
    if total_neg < 2 or total_pos < 2:
        raise ValueError("Dataset must contain at least two positive and two negative rows")

    Train_Pool_Neg, Test_Neg = train_test_split(Negative, test_size=0.15, random_state=args.split_seed)
    Train_Pool_Pos, Test_Pos = train_test_split(Positive, test_size=0.15, random_state=args.split_seed)
    train_pool_neg_hash = get_split_hash(Train_Pool_Neg)
    test_neg_hash = get_split_hash(Test_Neg)
    train_pool_pos_hash = get_split_hash(Train_Pool_Pos)
    test_pos_hash = get_split_hash(Test_Pos)

    Train_Pool = np.vstack((Train_Pool_Neg, Train_Pool_Pos))
    Xtest_raw = np.vstack((Test_Neg, Test_Pos))
    train_pool_y = Train_Pool[:, 2].astype(int)
    expected_oof_ids = Train_Pool[:, 3].astype(int)
    test_source_ids = Xtest_raw[:, 3].astype(int)
    del Negative, Positive, all_rows, Train_Pool_Neg, Test_Neg, Train_Pool_Pos, Test_Pos

    num_folds = 5
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=args.split_seed)
    fold_splits = list(skf.split(Train_Pool, train_pool_y))

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_label = "v4_1_valonly" if args.validation_only else "v4_1_ensemble"
    if args.feature_subset != "clean17":
        run_label += f"_{args.feature_subset}"
    if explicit_steps_per_epoch:
        run_label += f"_steps{args.steps_per_epoch}"
    run_dir = os.path.join(BASE_DIR, "weights", f"{data_name}_E3_biophys_{run_label}_{run_id}")

    save_dir_model = os.path.join(run_dir, "biofusion_v4")
    history_dir = os.path.join(run_dir, "history")
    features_dir = os.path.join(run_dir, "features")
    predictions_dir = os.path.join(run_dir, "predictions")

    extractor_v3 = BiophysicalFeatureExtractorV3(indel_mode="gap-base", pam_mode="first", include_gc=True)
    bio20_indices, feature_names = resolve_v4_bio20_subset(extractor_v3.get_feature_names(), args.feature_subset)
    feature_dim = len(feature_names)

    fdrop_desc = (
        f"fixed={args.flatten_dropout:g}"
        if args.flatten_dropout is not None
        else f"adaptive({fdrop_small:g} if N_pos<{fdrop_threshold} else {fdrop_large:g})"
    )
    bdrop_desc = (
        f"fixed={args.bio_dropout:g}"
        if args.bio_dropout is not None
        else f"adaptive(0.30 if N_pos<{fdrop_threshold} else 0.15)"
    )
    es_desc = (
        f"fixed={args.early_stopping_patience}"
        if explicit_es_patience
        else f"gated({args.early_stopping_patience} if N_val_pos>={es_min_val_pos} else off)"
    )

    print(f"\n{'='*78}")
    print(f"E3 — UNIFIED BIOPHYSICAL BIOFUSION v4.1 (Single Fixed Architecture)")
    print(f"Dataset: {file_path}")
    print(
        f"Arch   : Raw(24x21) + GatedModDrop Conv1D(8)(24x5) | Bio({feature_dim}g, z_clip={args.z_clip:g}) "
        f"+ ModDrop={args.modality_dropout:g} + SafeFiLM[0.5,1.5] + CrossGate({args.bio_gate_bias:g})"
    )
    print(
        f"Loss   : 0.5*BCE(one_sided_pos_ls={args.label_smoothing:g}, y_neg=0 exact) + "
        f"0.5*Tversky(fp={args.tversky_alpha_fp:g}, fn={args.tversky_beta_fn:g})"
    )
    print(
        f"Select : val_pr_auc(ep>={args.min_ckpt_epoch}) if N_val_pos>={args.pr_monitor_min_val_pos} else "
        f"val_full_loss(ep>={args.small_min_ckpt_epoch}) + Greedy Top-{args.soup_top_k} Soup | "
        f"Calib: Per-Fold Platt + Logit-Mean | Th: {args.threshold_agg}(F{args.threshold_beta:g})"
    )
    print(f"Run ID : {run_id}\nOutput : {run_dir}")
    print(f"{'='*78}\n")
    print(f"Data: {total_pos:,} Pos | {total_neg:,} Neg")
    print(f"Train pool neg hash: {train_pool_neg_hash} | Test neg hash: {test_neg_hash}")
    print(f"Train pool pos hash: {train_pool_pos_hash} | Test pos hash: {test_pos_hash}")

    for d in (run_dir, save_dir_model, history_dir, features_dir, predictions_dir):
        os.makedirs(d, exist_ok=True)

    BATCH_SIZE = int(training_profile["batch_size"])
    EPOCHS = int(args.epochs)
    steps_per_epoch = int(args.steps_per_epoch)

    config = {
        "pipeline_version": "e3_biofusion_v4_1_unified",
        "arch": "unified_v4_1",
        "feature_subset": args.feature_subset,
        "dropped_collinear_features": list(DROPPED_COLLINEAR_BIOPHYS) if args.feature_subset == "clean17" else [],
        "dataset": data_name,
        "input_file": os.path.abspath(file_path),
        "preprocessing_metadata_file": os.path.abspath(preprocessing_metadata_path),
        "preprocessing_metadata_hash": preprocessing_metadata_hash,
        "preprocessing_version": preprocessing_metadata.get("preprocessing_version", "unknown"),
        "dataset_file_hash": dataset_file_hash,
        "train_pool_order": "neg_then_pos_v2_exact",
        "train_pool_neg_hash": train_pool_neg_hash,
        "test_neg_hash": test_neg_hash,
        "train_pool_pos_hash": train_pool_pos_hash,
        "test_pos_hash": test_pos_hash,
        "feature_set": f"biophysical_v4_{args.feature_subset}",
        "feature_dim": feature_dim,
        "base_position_dim": 21,
        "biophys_position_dim": 5,
        "bio_z_clip": float(args.z_clip),
        "feature_names": feature_names,
        "run_id": run_id,
        "total_pos": total_pos,
        "total_neg": total_neg,
        "test_size": 0.15,
        "num_folds": num_folds,
        "batch_size": BATCH_SIZE,
        "pos_batch_mode": "adaptive",
        "fold_batch_composition": {},
        "steps_per_epoch": steps_per_epoch,
        "epochs": EPOCHS,
        "fold_epochs_run": {},
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_val_pos": es_min_val_pos,
        "early_stopping_policy": es_desc,
        "fold_early_stopping_active": {},
        "model": "MODEL12_BioFusion_v4_Unified",
        "fusion_mechanism": (
            "UnboundedSeq + Raw24x21 + GatedModDropConv1D8(24x5) + Bio61->64->64_ModDrop + "
            "SafeFiLM[0.5,1.5] + CrossModalGate"
        ),
        "bio_gate_bias_initializer": float(args.bio_gate_bias),
        "pos_biophys_gate_bias": float(args.pos_biophys_gate_bias),
        "modality_dropout": float(args.modality_dropout),
        "flatten_dropout_policy": fdrop_desc,
        "bio_dropout_policy": bdrop_desc,
        "fold_flatten_dropout": {},
        "fold_bio_dropout": {},
        "l2_reg": float(args.l2_reg),
        "bio_l2_reg": float(args.bio_l2_reg),
        "loss": (
            f"BCETverskyLoss_oneSidedPosLS{args.label_smoothing:g}_"
            f"fp{args.tversky_alpha_fp:g}_fn{args.tversky_beta_fn:g}"
        ),
        "tversky_alpha_fp": float(args.tversky_alpha_fp),
        "tversky_beta_fn": float(args.tversky_beta_fn),
        "one_sided_pos_label_smoothing": float(args.label_smoothing),
        "optimizer": f"Adam_{args.learning_rate}",
        "learning_rate": float(args.learning_rate),
        "eval_batch_size": int(args.eval_batch_size),
        "checkpoint_metric": f"val_pr_auc(N_val_pos>={args.pr_monitor_min_val_pos})_else_val_full_loss",
        "pr_monitor_min_val_pos": int(args.pr_monitor_min_val_pos),
        "soup_top_k": int(args.soup_top_k),
        "min_ckpt_epoch": int(args.min_ckpt_epoch),
        "small_min_ckpt_epoch": int(args.small_min_ckpt_epoch),
        "oof_calibration": "per_fold_platt",
        "ensemble_aggregation": "calibrated_logit_mean",
        "threshold_aggregation": args.threshold_agg,
        "threshold_beta": float(args.threshold_beta),
        "split_seed": int(args.split_seed),
        "train_seed_base": int(args.train_seed),
        "split_protocol": split_protocol,
        "training_profile_file": os.path.abspath(training_profile_path),
        "training_profile_hash": compute_file_hash(training_profile_path),
        "status": "cross_validation",
        "tensorflow_version": getattr(tf, "__version__", "unknown"),
        "code_hash": compute_file_hash(os.path.abspath(__file__))[:16],
        "fold_seeds": {},
        "init_hashes": {},
        "best_selections": {},
    }
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # Pre-encode development pool ONCE
    t0 = datetime.now()
    print(f"Pre-encoding development pool ({len(Train_Pool):,} rows) for unified v4 ({feature_dim}g + 24x21 + 24x5)...")
    Train_Pool_enc = encode_sequences_uint8(Train_Pool)
    Train_Pool_pbin = encode_position_features_uint8(Train_Pool)
    Train_Pool_base44 = extract_features_batch(Train_Pool, extractor=extractor_v3.base_extractor)
    Train_Pool_bio20, Train_Pool_pbio = encode_biophysical_v3_fast(Train_Pool)
    Train_Pool_bio_raw = np.concatenate([Train_Pool_base44, Train_Pool_bio20[:, bio20_indices]], axis=1).astype(np.float32)
    del Train_Pool_base44, Train_Pool_bio20
    gc.collect()
    print(
        f"Pre-encoding complete in {datetime.now() - t0} "
        f"(RAM: seq={Train_Pool_enc.nbytes/1e6:.1f} MB, pbin={Train_Pool_pbin.nbytes/1e6:.1f} MB, "
        f"pbio={Train_Pool_pbio.nbytes/1e6:.1f} MB, bio{feature_dim}={Train_Pool_bio_raw.nbytes/1e6:.1f} MB)"
    )

    results_folds = []
    oof_frames = []
    fold_artifacts = []
    start_time = datetime.now()

    for fold in range(num_folds):
        fold_seed = args.train_seed + fold * 100
        config["fold_seeds"][f"fold_{fold + 1}"] = fold_seed
        print(f"\n{'='*78}\nFOLD #{fold + 1} (seed={fold_seed}, unified BioFusion v4)\n{'='*78}")

        train_idx, val_idx = fold_splits[fold]
        Train_y = train_pool_y[train_idx]
        Val_y = train_pool_y[val_idx]
        val_source_ids = [int(row[3]) for row in Train_Pool[val_idx]]

        train_pos_idx = train_idx[Train_y == 1]
        train_neg_idx = train_idx[Train_y == 0]
        bio_mask = np.array([count_mismatches(r[0], r[1]) <= 3 for r in Train_Pool[train_neg_idx]], dtype=bool)
        neg_hard_idx = train_neg_idx[bio_mask]
        neg_norm_idx = train_neg_idx[~bio_mask]

        n_pos_batch, n_hard_batch, n_norm_batch = resolve_adaptive_batch_composition(
            BATCH_SIZE, len(train_pos_idx), hard_quota=hard_quota,
        )
        fold_fdrop = resolve_flatten_dropout(
            len(train_pos_idx), explicit_dropout=args.flatten_dropout,
            small_pos_dropout=fdrop_small, large_pos_dropout=fdrop_large, pos_threshold=fdrop_threshold,
        )
        fold_bdrop = resolve_flatten_dropout(
            len(train_pos_idx), explicit_dropout=args.bio_dropout,
            small_pos_dropout=0.30, large_pos_dropout=0.15, pos_threshold=fdrop_threshold,
        )
        val_pos_count = int(np.sum(Val_y == 1))
        fold_es_active = args.early_stopping_patience > 0 and (explicit_es_patience or val_pos_count >= es_min_val_pos)

        config["fold_batch_composition"][f"fold_{fold + 1}"] = {
            "n_pos": n_pos_batch, "n_hard": n_hard_batch, "n_norm": n_norm_batch,
        }
        config["fold_flatten_dropout"][f"fold_{fold + 1}"] = fold_fdrop
        config["fold_bio_dropout"][f"fold_{fold + 1}"] = fold_bdrop
        config["fold_early_stopping_active"][f"fold_{fold + 1}"] = bool(fold_es_active)

        print(
            f"Train: {len(train_pos_idx):,} Pos | {len(train_neg_idx):,} Neg (hard={len(neg_hard_idx):,}) | "
            f"Val Pos={val_pos_count:,} | batch={n_pos_batch}/{n_hard_batch}/{n_norm_batch} | "
            f"fdrop={fold_fdrop:g} bdrop={fold_bdrop:g} mdrop={args.modality_dropout:g} | es={'on' if fold_es_active else 'off'}"
        )

        Xval_enc = Train_Pool_enc[val_idx].astype(np.float32)
        Xval_pbase = Train_Pool_pbin[val_idx].astype(np.float32)
        Xval_pbio = Train_Pool_pbio[val_idx].astype(np.float32)
        y_val_gt = Val_y

        # Fit StandardScaler strictly on Train fold + symmetric z-clipping
        Train_Pos_bio_raw = Train_Pool_bio_raw[train_pos_idx]
        Neg_Hard_bio_raw = Train_Pool_bio_raw[neg_hard_idx]
        Neg_Norm_bio_raw = Train_Pool_bio_raw[neg_norm_idx]
        Xval_bio_raw = Train_Pool_bio_raw[val_idx]

        scaler = StandardScaler()
        scaler.fit(np.vstack([
            Train_Pos_bio_raw,
            Neg_Hard_bio_raw if len(Neg_Hard_bio_raw) > 0 else Train_Pos_bio_raw[:0],
            Neg_Norm_bio_raw,
        ]))
        Train_Pos_bio = transform_and_clip_bio(scaler, Train_Pos_bio_raw, z_clip=args.z_clip)
        Neg_Hard_bio = (
            transform_and_clip_bio(scaler, Neg_Hard_bio_raw, z_clip=args.z_clip)
            if len(Neg_Hard_bio_raw) > 0
            else Train_Pos_bio[:0]
        )
        Neg_Norm_bio = transform_and_clip_bio(scaler, Neg_Norm_bio_raw, z_clip=args.z_clip)
        Xval_bio = transform_and_clip_bio(scaler, Xval_bio_raw, z_clip=args.z_clip)

        scaler_path = os.path.join(features_dir, f"fold{fold + 1}_feature_stats.json")
        with open(scaler_path, "w", encoding="utf-8") as f:
            json.dump(
                {"mean": scaler.mean_.tolist(), "std": scaler.scale_.tolist(), "z_clip": float(args.z_clip), "feature_names": feature_names},
                f, indent=2,
            )

        random.seed(fold_seed)
        np.random.seed(fold_seed)
        tf.random.set_seed(fold_seed)

        model_v4 = Crispr_SGRU_BioFusion_v4(
            bio_feature_dim=feature_dim,
            base_position_dim=21,
            biophys_position_dim=5,
            learning_rate=args.learning_rate,
            bio_gate_bias_initializer=args.bio_gate_bias,
            pos_biophys_gate_bias=args.pos_biophys_gate_bias,
            flatten_dropout=fold_fdrop,
            bio_dropout=fold_bdrop,
            modality_dropout=args.modality_dropout,
            l2_reg=args.l2_reg,
            bio_l2_reg=args.bio_l2_reg,
            tversky_alpha_fp=args.tversky_alpha_fp,
            tversky_beta_fn=args.tversky_beta_fn,
            label_smoothing=args.label_smoothing,
        )
        init_hash = get_model_weights_hash(model_v4)
        print(f"Init hash: {init_hash} | Parameters: {model_v4.count_params():,}")
        config["init_hashes"][f"fold_{fold + 1}_v4"] = init_hash

        gen = BioFusionV3Generator(
            pos_enc=Train_Pool_enc[train_pos_idx], pos_bio=Train_Pos_bio,
            pos_pbin=Train_Pool_pbin[train_pos_idx], pos_pbio=Train_Pool_pbio[train_pos_idx],
            hard_enc=Train_Pool_enc[neg_hard_idx], hard_bio=Neg_Hard_bio,
            hard_pbin=Train_Pool_pbin[neg_hard_idx], hard_pbio=Train_Pool_pbio[neg_hard_idx],
            norm_enc=Train_Pool_enc[neg_norm_idx], norm_bio=Neg_Norm_bio,
            norm_pbin=Train_Pool_pbin[neg_norm_idx], norm_pbio=Train_Pool_pbio[neg_norm_idx],
            batch_size=BATCH_SIZE, steps_per_epoch=steps_per_epoch,
            seed=fold_seed, n_pos=n_pos_batch, n_hard=n_hard_batch,
            include_pos_biophys=True,
        )

        val_inputs = (Xval_enc, Xval_bio, Xval_pbase, Xval_pbio)
        use_pr_monitor = val_pos_count >= int(args.pr_monitor_min_val_pos)
        fold_monitor = "val_pr_auc" if use_pr_monitor else "val_full_loss"
        fold_mode = "max" if use_pr_monitor else "min"
        fold_min_ep = int(args.min_ckpt_epoch if use_pr_monitor else args.small_min_ckpt_epoch)
        rlr_patience = 5 if use_pr_monitor else 4

        soup_cb = ValidationPRAndGreedySoup(
            val_inputs, y_val_gt,
            batch_size=args.eval_batch_size,
            top_k=args.soup_top_k,
            min_ckpt_epoch=fold_min_ep,
            monitor=fold_monitor,
            alpha_fp=args.tversky_alpha_fp,
            beta_fn=args.tversky_beta_fn,
        )
        callbacks = [
            soup_cb,
            ReduceLROnPlateau(
                monitor=fold_monitor, mode=fold_mode,
                factor=0.5, patience=rlr_patience, min_lr=1e-6, verbose=1,
            ),
        ]
        if fold_es_active:
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor=fold_monitor, mode=fold_mode,
                    patience=args.early_stopping_patience,
                    restore_best_weights=False, verbose=1,
                )
            )

        print(f"Training... (monitor={fold_monitor}/{fold_mode}, min_ckpt_ep={fold_min_ep})")
        history = model_v4.fit(gen.flow(), epochs=EPOCHS, steps_per_epoch=steps_per_epoch, callbacks=callbacks, verbose=2)

        epochs_run = len(history.epoch)
        config["fold_epochs_run"][f"fold_{fold + 1}"] = epochs_run
        pd.DataFrame(history.history).assign(epoch=np.arange(1, epochs_run + 1)).to_csv(
            os.path.join(history_dir, f"fold{fold + 1}_biofusion_v4_history.csv"), index=False
        )

        soup_info = soup_cb.finalize_greedy_soup(model_v4)
        weight_path = os.path.join(save_dir_model, f"fold{fold + 1}.weights.h5")
        model_v4.save_weights(weight_path)

        val_probs = soup_info["val_probs"]
        best_epoch = soup_info["best_epoch"]
        thresh_val, _ = find_optimal_fbeta_threshold(y_val_gt, val_probs, beta=args.threshold_beta)
        val_metrics = compute_metrics(y_val_gt, val_probs, thresh_val)
        print(
            f"Greedy Soup epochs={soup_info['selected_epochs']} (top-{args.soup_top_k}={soup_info['top_k_epochs']}) | "
            f"Val PR={val_metrics['PRAUC']:.4f} F1={val_metrics['F1']:.4f} P={val_metrics['Precision']:.4f} "
            f"R={val_metrics['Recall']:.4f} MCC={val_metrics['MCC']:.4f} (th={thresh_val:.4f})"
        )

        results_folds.append({
            "Fold": f"Fold_{fold + 1}", "split": "val", "Best_Epoch": best_epoch,
            "Soup_Epochs": ",".join(str(e) for e in soup_info["selected_epochs"]),
            "Threshold": thresh_val, "AUROC": val_metrics["AUROC"], "PRAUC": val_metrics["PRAUC"],
            "F1": val_metrics["F1"], "Precision": val_metrics["Precision"],
            "Recall": val_metrics["Recall"], "MCC": val_metrics["MCC"],
        })

        fold_oof = pd.DataFrame({
            "source_id": val_source_ids,
            "fold": fold + 1,
            "y_true": y_val_gt,
            "y_prob": val_probs,
        })
        fold_oof.to_csv(os.path.join(predictions_dir, f"fold{fold + 1}_biofusion_v4_val.csv"), index=False)
        oof_frames.append(fold_oof)
        fold_artifacts.append({
            "weights_path": weight_path,
            "scaler_path": scaler_path,
            "flatten_dropout": fold_fdrop,
            "bio_dropout": fold_bdrop,
        })

        config["best_selections"][f"fold_{fold + 1}"] = {
            "monitor": soup_info["monitor"],
            "min_ckpt_epoch": fold_min_ep,
            "best_epoch": best_epoch,
            "soup_epochs": soup_info["selected_epochs"],
            "top_k_epochs": soup_info["top_k_epochs"],
            "soup_size": soup_info["soup_size"],
            "epochs_run": epochs_run,
            "val_pr_auc": soup_info["val_pr_auc"],
            "val_full_bce": soup_info["val_full_bce"],
            "val_full_loss": soup_info["val_full_loss"],
            "validation_threshold": float(thresh_val),
        }

        del model_v4, gen, callbacks, soup_cb, history, Xval_enc, Xval_pbase, Xval_pbio, Xval_bio, Xval_bio_raw, val_inputs, val_probs
        del Train_Pos_bio, Neg_Hard_bio, Neg_Norm_bio, Train_Pos_bio_raw, Neg_Hard_bio_raw, Neg_Norm_bio_raw, scaler
        K.clear_session()
        gc.collect()
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

    del Train_Pool_enc, Train_Pool_pbin, Train_Pool_pbio, Train_Pool_bio_raw
    gc.collect()

    # =========================================================================
    # PER-FOLD PLATT CALIBRATION ON OOF + LOCKED OOF THRESHOLD (ZERO TEST ACCESS)
    # =========================================================================
    oof = pd.concat(oof_frames, ignore_index=True).sort_values("source_id").reset_index(drop=True)
    if oof["source_id"].duplicated().any() or not np.array_equal(oof["source_id"].to_numpy(), np.sort(expected_oof_ids)):
        raise RuntimeError("OOF predictions must cover every development row exactly once")
    if np.intersect1d(expected_oof_ids, test_source_ids).size:
        raise RuntimeError("Validation and Test source rows overlap")

    oof_y = oof["y_true"].to_numpy().astype(np.int32)
    oof_raw_probs = oof["y_prob"].to_numpy().astype(np.float64)
    oof_folds = oof["fold"].to_numpy().astype(np.int32)
    oof_cal_probs = np.zeros_like(oof_raw_probs)

    platt_params = {}
    fold_cal_thresholds = []
    for fold_id in range(1, num_folds + 1):
        mask = oof_folds == fold_id
        a_k, b_k, nll_r, nll_c = fit_platt_fold(oof_y[mask], oof_raw_probs[mask])
        p_cal_k = sigmoid_np(apply_platt_logits(oof_raw_probs[mask], a_k, b_k))
        oof_cal_probs[mask] = p_cal_k
        fold_artifacts[fold_id - 1]["platt_a"] = a_k
        fold_artifacts[fold_id - 1]["platt_b"] = b_k
        platt_params[f"fold_{fold_id}"] = {"a": a_k, "b": b_k, "nll_raw": nll_r, "nll_cal": nll_c}
        f_th, _ = find_optimal_fbeta_threshold(oof_y[mask], p_cal_k, beta=args.threshold_beta)
        fold_cal_thresholds.append(float(f_th))

    oof["y_prob_calibrated"] = oof_cal_probs
    oof_threshold_pooled, oof_fbeta_pooled = find_optimal_fbeta_threshold(oof_y, oof_cal_probs, beta=args.threshold_beta)
    oof_threshold_median = float(np.median(fold_cal_thresholds))
    ensemble_threshold = float(oof_threshold_pooled if args.threshold_agg == "pooled" else oof_threshold_median)

    oof_metrics_locked = compute_metrics(oof_y, oof_cal_probs, ensemble_threshold)
    oof_ap = float(average_precision_score(oof_y, oof_cal_probs))

    # Log OOF-only diagnostic thresholds across beta=1.0, 1.25, 1.5
    oof_diag_thresholds = {}
    for b in (1.0, 1.25, 1.5):
        th_p, _ = find_optimal_fbeta_threshold(oof_y, oof_cal_probs, beta=b)
        th_m = float(np.median([
            find_optimal_fbeta_threshold(oof_y[oof_folds == k], oof_cal_probs[oof_folds == k], beta=b)[0]
            for k in range(1, num_folds + 1)
        ]))
        oof_diag_thresholds[f"F{b:g}"] = {"pooled": float(th_p), "median_fold": th_m}

    config.update({
        "platt_params": platt_params,
        "fold_calibrated_thresholds": fold_cal_thresholds,
        "oof_threshold_pooled": float(oof_threshold_pooled),
        "oof_threshold_median": float(oof_threshold_median),
        "oof_fbeta_pooled": float(oof_fbeta_pooled),
        "ensemble_threshold": float(ensemble_threshold),
        "oof_metrics_at_locked": oof_metrics_locked,
        "oof_average_precision": oof_ap,
        "oof_diagnostic_thresholds": oof_diag_thresholds,
        "oof_rows": len(oof),
        "status": "threshold_locked_before_test",
    })

    print(
        f"\nPer-Fold Platt Calibration complete | OOF AP={oof_ap:.4f} | "
        f"OOF Cal Metrics: PR={oof_metrics_locked['PRAUC']:.4f} F1={oof_metrics_locked['F1']:.4f} "
        f"P={oof_metrics_locked['Precision']:.4f} R={oof_metrics_locked['Recall']:.4f} MCC={oof_metrics_locked['MCC']:.4f}"
    )
    print(
        f"Thresholds (F{args.threshold_beta:g}): pooled={oof_threshold_pooled:.6f}, "
        f"median_fold={oof_threshold_median:.6f} -> LOCKED ({args.threshold_agg})={ensemble_threshold:.6f}"
    )

    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    oof.to_csv(os.path.join(predictions_dir, "biofusion_v4_oof_val.csv"), index=False)

    if args.validation_only:
        pd.DataFrame(results_folds).to_csv(os.path.join(run_dir, "E3_biofusion_v4_per_fold.csv"), index=False)
        config["status"] = "validation_complete"
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        print(f"Validation-only complete. Saved: {run_dir}")
        return

    print(f"\nEvaluating five-checkpoint Unified BioFusion v4 ensemble (Per-Fold Platt + Logit-Mean) on Test...")
    test_probs, test_arith_probs, test_fold_cal, test_fold_raw = score_ensemble_rows_v4(
        fold_artifacts, Xtest_raw, extractor_v3, bio20_indices,
        learning_rate=args.learning_rate,
        eval_batch_size=args.eval_batch_size,
        l2_reg=args.l2_reg,
        bio_l2_reg=args.bio_l2_reg,
        bio_gate_bias=args.bio_gate_bias,
        pos_biophys_gate_bias=args.pos_biophys_gate_bias,
        modality_dropout=args.modality_dropout,
        tversky_alpha_fp=args.tversky_alpha_fp,
        tversky_beta_fn=args.tversky_beta_fn,
        label_smoothing=args.label_smoothing,
        z_clip=args.z_clip,
    )
    y_test_gt = Xtest_raw[:, 2].astype(int)
    test_metrics = compute_metrics(y_test_gt, test_probs, ensemble_threshold)
    test_pred = (test_probs >= ensemble_threshold).astype(int)

    pd.DataFrame({
        "source_id": test_source_ids,
        "y_true": y_test_gt,
        "y_prob": test_probs,
        "y_pred": test_pred,
    }).to_csv(os.path.join(predictions_dir, "ensemble_biofusion_v4_test.csv"), index=False)

    fold_df_dict = {"source_id": test_source_ids, "y_true": y_test_gt}
    for i in range(test_fold_cal.shape[1]):
        fold_df_dict[f"fold{i + 1}_prob"] = test_fold_cal[:, i]
    for i in range(test_fold_raw.shape[1]):
        fold_df_dict[f"fold{i + 1}_raw_prob"] = test_fold_raw[:, i]
    fold_df_dict["ensemble_prob"] = test_probs
    fold_df_dict["ensemble_arith_prob"] = test_arith_probs
    pd.DataFrame(fold_df_dict).to_csv(
        os.path.join(predictions_dir, "ensemble_biofusion_v4_test_folds.csv"), index=False
    )

    df_folds = pd.DataFrame(results_folds)
    metrics_cols = ["Best_Epoch", "Threshold", "AUROC", "PRAUC", "F1", "Precision", "Recall", "MCC"]
    summary_rows = []
    for stat in ("Mean", "Std"):
        row = {"Fold": stat, "split": "val"}
        for metric in metrics_cols:
            row[metric] = df_folds[metric].mean() if stat == "Mean" else df_folds[metric].std(ddof=0)
        summary_rows.append(row)
    summary_rows.append({
        "Fold": "Ensemble_5", "split": "test", "Best_Epoch": np.nan,
        "Threshold": ensemble_threshold, **test_metrics,
    })

    df_folds.to_csv(os.path.join(run_dir, "E3_biofusion_v4_per_fold.csv"), index=False)
    pd.DataFrame(summary_rows).to_csv(os.path.join(run_dir, "E3_biofusion_v4_summary.csv"), index=False)
    config["status"] = "complete"
    config["test_metrics"] = test_metrics
    config["ensemble_checkpoints"] = [os.path.relpath(item["weights_path"], run_dir) for item in fold_artifacts]
    config["ensemble_scalers"] = [os.path.relpath(item["scaler_path"], run_dir) for item in fold_artifacts]
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"\nValidation CV mean/std and Test results from Unified BioFusion v4 (Per-Fold Platt + Logit-Mean):")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nSaved: {run_dir}\nTotal time: {datetime.now() - start_time}")


if __name__ == "__main__":
    main()
