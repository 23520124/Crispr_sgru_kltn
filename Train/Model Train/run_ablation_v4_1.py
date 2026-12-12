"""Unified Ablation Runner for BioFusion-SGRU v4.1 (Scratch, Transfer & Full-Transfer).

Supports Stage 1 (2x2 Factorial: SeqOnly v4.1 Scratch & Transfer) and Stage 2
(Leave-One-Out Component Ablations: wo_global, wo_pos_base, wo_pos_biophys,
wo_biophys_all, wo_tversky, wo_moddrop, concat_fusion) on the exact locked v4.1
protocol (Seed 42, 5-Fold Stratified CV, Greedy Top-3 Model Soup, Per-Fold Platt
Calibration + Logit-Mean Ensemble, Median-Fold OOF F1.5 Thresholding).

Does NOT modify any locked v4.1 training or model files.

Usage examples:
  # 1. Instant complexity & latency profile for all variants (~15s on GPU)
  python "Train/Model Train/run_ablation_v4_1.py" --profile-only

  # 2. Fast end-to-end equivalence + smoke test (~1-2 min on GPU)
  python "Train/Model Train/run_ablation_v4_1.py" --smoke-test

  # 3. Stage 1A: SeqOnly v4.1 Scratch (7 cellular targets)
  python "Train/Model Train/run_ablation_v4_1.py" --variant seqonly --mode scratch --datasets targets --resume

  # 4. Stage 1B: SeqOnly v4.1 Full Transfer (CHANGE-seq pretrain -> 7 targets)
  python "Train/Model Train/run_ablation_v4_1.py" --variant seqonly --mode full_transfer --resume

  # 5. Stage 2 LOO (example: w/o x_global in matched full transfer)
  python "Train/Model Train/run_ablation_v4_1.py" --variant wo_global --mode full_transfer --resume
"""

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import gc
import json
import time
import shutil
import random
import argparse
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.metrics import average_precision_score, roc_curve, precision_recall_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold

import tensorflow as tf
from tensorflow.keras.callbacks import Callback, ReduceLROnPlateau
import tensorflow.keras.backend as K

# Enable safe dynamic GPU memory allocation (avoids hogging all 16 GB upfront)
try:
    for _gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(_gpu, True)
except Exception:
    pass

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))
sys.path.insert(0, CURRENT_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "Train"))

from biological_features import extract_features_batch
from biophysical_features_v3 import BiophysicalFeatureExtractorV3, encode_biophysical_v3_fast
from MODEL_E3_BioFusion_v4 import Crispr_SGRU_BioFusion_v4
from MODEL_E3_BioFusion_v4_ablation import (
    ABLATION_VARIANTS,
    get_variant_spec,
    build_biofusion_v4_ablation,
    compile_ablation_model,
)
from train_e3_biofusion_v4 import (
    DATASET_DIRECTORY,
    SPLIT_SEED,
    TRAIN_SEED,
    NUM_FOLDS,
    TEST_SIZE,
    DROPPED_COLLINEAR_BIOPHYS,
    BATCH_SIZE,
    HARD_NEGATIVE_PER_BATCH,
    EVAL_BATCH_SIZE,
    EPOCHS,
    STEPS_PER_EPOCH_BY_DATASET,
    LEARNING_RATE,
    EARLY_STOPPING_PATIENCE,
    EARLY_STOPPING_MIN_VAL_POS,
    PR_MONITOR_MIN_VAL_POS,
    SOUP_TOP_K,
    MIN_CKPT_EPOCH,
    SMALL_MIN_CKPT_EPOCH,
    FLATTEN_DROPOUT_SMALL_POS,
    FLATTEN_DROPOUT_LARGE_POS,
    FLATTEN_DROPOUT_POS_THRESHOLD,
    BIO_DROPOUT_SMALL_POS,
    BIO_DROPOUT_LARGE_POS,
    MODALITY_DROPOUT,
    L2_REG,
    BIO_L2_REG,
    BIO_GATE_BIAS,
    POS_BIOPHYS_GATE_BIAS,
    Z_CLIP,
    TVERSKY_ALPHA_FP,
    TVERSKY_BETA_FN,
    LABEL_SMOOTHING,
    THRESHOLD_AGG,
    THRESHOLD_BETA,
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
    transform_and_clip_bio,
    sigmoid_np,
    fit_platt_fold,
    apply_platt_logits,
    resolve_v4_bio20_subset,
)
from train_e3_biofusion_v4_transfer import (
    WARMUP_EPOCHS,
    WARMUP_LR,
    WARMUP_STEPS,
    FINETUNE_EPOCHS,
    FINETUNE_LR,
    FINETUNE_STEPS_SMALL,
    FINETUNE_STEPS_LARGE,
    FINETUNE_LARGE_POS_THRESHOLD,
    TRANSFER_MIN_CKPT_EPOCH,
    TRANSFER_EARLY_STOPPING_PATIENCE,
    ALL_TARGET_DATASETS,
    set_backbone_trainable,
)

ALL_8_DATASETS = ("K562", "hek", "I1", "I2", "II5", "II6", "BE3", "CHANGE-seq")
CANONICAL_ORDER = ["K562", "HEK293t", "I1", "I2", "II5", "II6", "BE3", "CHANGE-seq"]
ABLATION_WEIGHTS_ROOT = os.path.join(BASE_DIR, "weights", "ablation_v4_1")
ABLATION_OUTPUTS_ROOT = os.path.join(BASE_DIR, "outputs", "ablation_v4_1")

SUMMARY_COLUMNS = [
    "Variant",
    "Dataset",
    "Mode",
    "Run_Dir",
    "Val_AUROC",
    "Val_PRAUC",
    "OOF_AUROC",
    "OOF_PRAUC",
    "Threshold_Median_F1.5",
    "Test_AUROC",
    "Test_PRAUC",
    "Test_F1",
    "Test_Precision",
    "Test_Recall",
    "Test_MCC",
    "TP",
    "FN",
    "FP",
    "TN",
    "Total_Params",
    "Trainable_Params",
    "Feature_Extract_Sec",
    "Feature_Ms_Per_1k",
    "Train_Wall_Sec",
    "Infer_Ms_Per_1k",
    "Peak_GPU_MB",
]


# =============================================================================
# SHARED HELPERS (Feature Extraction, Batching, Loss Monitor, GPU Telemetry)
# =============================================================================
def canonicalize_dataset(dataset_arg):
    data_name = "hek" if dataset_arg.lower() in ("hek", "hek293t") else dataset_arg
    canonical_name = "HEK293t" if data_name == "hek" else data_name
    return data_name, canonical_name


def reset_gpu_memory_stats():
    try:
        tf.config.experimental.reset_memory_stats("GPU:0")
    except Exception:
        pass


def get_peak_gpu_mb():
    try:
        info = tf.config.experimental.get_memory_info("GPU:0")
        return float(info["peak"]) / (1024.0 * 1024.0)
    except Exception:
        return float("nan")


def resolve_global_feature_spec(extractor_v3, global_subset):
    """Resolve active global feature indices and names for clean17 / base44 / none."""
    if global_subset == "none":
        return [], []
    all_names = extractor_v3.get_feature_names()
    if global_subset == "base44":
        return [], list(all_names[:44])
    return resolve_v4_bio20_subset(all_names, global_subset)


def extract_variant_features(rows, spec, extractor_v3, bio20_indices):
    """Extract ONLY the streams active for `spec` and return (arrays_dict, elapsed_sec)."""
    t0 = time.perf_counter()
    arrays = {"seq": encode_sequences_uint8(rows)}

    if spec["use_pos_base"]:
        arrays["pbase"] = encode_position_features_uint8(rows)

    use_global = bool(spec["use_global"])
    use_pbio = bool(spec["use_pos_biophys"])
    gsubset = spec["global_subset"]

    if use_global and gsubset == "base44":
        base_44 = extract_features_batch(rows, extractor=extractor_v3.base_extractor)
        arrays["bio_raw"] = np.asarray(base_44, dtype=np.float32)
        if use_pbio:
            _, pbio = encode_biophysical_v3_fast(rows)
            arrays["pbio"] = pbio
    elif use_global:
        base_44 = extract_features_batch(rows, extractor=extractor_v3.base_extractor)
        bio_20, pbio = encode_biophysical_v3_fast(rows)
        arrays["bio_raw"] = np.concatenate([base_44, bio_20[:, bio20_indices]], axis=1).astype(np.float32)
        if use_pbio:
            arrays["pbio"] = pbio
        del base_44, bio_20
    elif use_pbio:
        _, pbio = encode_biophysical_v3_fast(rows)
        arrays["pbio"] = pbio

    elapsed = time.perf_counter() - t0
    return arrays, float(elapsed)


def pack_model_inputs(spec, seq, bio=None, pbase=None, pbio=None):
    """Pack active tensors into the exact model input signature (single array or tuple)."""
    mapping = {"seq": seq, "bio": bio, "pbase": pbase, "pbio": pbio}
    ordered = [mapping[k] for k in spec["input_keys"]]
    for k, arr in zip(spec["input_keys"], ordered):
        if arr is None:
            raise ValueError(f"Missing required input tensor {k!r} for variant {spec['variant']!r}")
    return ordered[0] if len(ordered) == 1 else tuple(ordered)


class AblationBatchGenerator:
    """Memory-compact adaptive batch generator with exact v4.1 RNG draw order."""

    def __init__(
        self,
        spec,
        pos_data,
        hard_data,
        norm_data,
        batch_size=BATCH_SIZE,
        steps_per_epoch=250,
        seed=TRAIN_SEED,
        n_pos=64,
        n_hard=HARD_NEGATIVE_PER_BATCH,
    ):
        self.spec = spec
        self.input_keys = spec["input_keys"]
        self.pos_data = pos_data
        has_hard = len(hard_data["seq"]) > 0
        self.hard_data = hard_data if has_hard else norm_data
        self.norm_data = norm_data
        self.batch_size = int(batch_size)
        self.steps_per_epoch = int(steps_per_epoch)
        self.n_pos = int(n_pos)
        self.n_hard = int(n_hard)
        self.n_norm = self.batch_size - self.n_pos - self.n_hard
        if self.n_pos < 1 or self.n_hard < 1 or self.n_norm < 1:
            raise ValueError(f"Invalid batch composition: pos={self.n_pos}, hard={self.n_hard}, norm={self.n_norm}")
        self.rng = np.random.RandomState(seed)

    def flow(self):
        y_template = np.array(
            [1] * self.n_pos + [0] * (self.n_hard + self.n_norm),
            dtype=np.float32,
        ).reshape(-1, 1)
        n_pos_pool = len(self.pos_data["seq"])
        n_hard_pool = len(self.hard_data["seq"])
        n_norm_pool = len(self.norm_data["seq"])
        single_input = len(self.input_keys) == 1

        while True:
            for _ in range(self.steps_per_epoch):
                pos_idx = self.rng.choice(n_pos_pool, self.n_pos, replace=True)
                hard_idx = self.rng.choice(n_hard_pool, self.n_hard, replace=True)
                norm_idx = self.rng.choice(n_norm_pool, self.n_norm, replace=True)
                p = self.rng.permutation(self.batch_size)

                batch_arrays = []
                for k in self.input_keys:
                    arr = np.concatenate(
                        [self.pos_data[k][pos_idx], self.hard_data[k][hard_idx], self.norm_data[k][norm_idx]],
                        axis=0,
                    ).astype(np.float32, copy=False)
                    batch_arrays.append(arr[p])

                x_batch = batch_arrays[0] if single_input else tuple(batch_arrays)
                yield x_batch, y_template[p]


def eval_full_val_metrics_ablation(
    y_true,
    probs,
    loss_mode="bce_tversky",
    alpha_fp=TVERSKY_ALPHA_FP,
    beta_fn=TVERSKY_BETA_FN,
    eps=1e-7,
):
    """Exact full-fold PR-AUC, AUROC, BCE, Tversky, and active val_full_loss."""
    y = np.asarray(y_true, dtype=np.int32).reshape(-1)
    y_f = y.astype(np.float64)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    p_clip = np.clip(p, eps, 1.0 - eps)
    val_bce = float(-np.mean(y_f * np.log(p_clip) + (1.0 - y_f) * np.log(1.0 - p_clip)))
    tp = float(np.sum(y_f * p_clip))
    fp = float(np.sum((1.0 - y_f) * p_clip))
    fn = float(np.sum(y_f * (1.0 - p_clip)))
    val_tversky = float(1.0 - (tp + eps) / (tp + float(alpha_fp) * fp + float(beta_fn) * fn + eps))
    if loss_mode == "bce_only":
        val_full_loss = float(val_bce)
    else:
        val_full_loss = float(0.5 * val_bce + 0.5 * val_tversky)

    if len(np.unique(y)) == 2:
        fpr, tpr, _ = roc_curve(y, p)
        auroc = float(auc(fpr, tpr))
        prec, rec, _ = precision_recall_curve(y, p)
        pr_auc = float(auc(rec, prec))
    else:
        auroc, pr_auc = float("nan"), float("nan")
    return pr_auc, auroc, val_bce, val_tversky, val_full_loss


class AblationValidationPRAndGreedySoup(Callback):
    """Single-pass full-fold validation logger + Top-3 Greedy Model Soup selector."""

    def __init__(
        self,
        inputs,
        labels,
        loss_mode="bce_tversky",
        batch_size=EVAL_BATCH_SIZE,
        top_k=SOUP_TOP_K,
        min_ckpt_epoch=MIN_CKPT_EPOCH,
        monitor="val_pr_auc",
        alpha_fp=TVERSKY_ALPHA_FP,
        beta_fn=TVERSKY_BETA_FN,
    ):
        super().__init__()
        if monitor not in ("val_pr_auc", "val_full_loss"):
            raise ValueError(f"Unsupported monitor={monitor!r}")
        self.inputs = inputs
        self.labels = np.asarray(labels, dtype=np.int32).reshape(-1)
        self.loss_mode = loss_mode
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
        pr_auc, auroc, val_bce, val_tv, val_loss = eval_full_val_metrics_ablation(
            self.labels, scores, loss_mode=self.loss_mode, alpha_fp=self.alpha_fp, beta_fn=self.beta_fn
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
            trial_pr, _, trial_bce, _, trial_loss = eval_full_val_metrics_ablation(
                self.labels, trial_probs, loss_mode=self.loss_mode, alpha_fp=self.alpha_fp, beta_fn=self.beta_fn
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
        return {
            "selected_epochs": [int(candidates[j]["epoch"]) for j in selected],
            "top_k_epochs": [int(c["epoch"]) for c in candidates],
            "best_epoch": int(candidates[0]["epoch"]),
            "soup_size": len(selected),
            "monitor": self.monitor,
            "val_pr_auc": float(best_pr),
            "val_full_bce": float(best_bce),
            "val_full_loss": float(best_loss),
            "val_probs": best_probs,
        }


def resolve_pretrained_fold_paths_ablation(pretrained_dir, num_folds=NUM_FOLDS):
    """Locate 5 pretrained fold checkpoints in either `model/` or `biofusion_v4/`."""
    pretrained_dir = os.path.abspath(pretrained_dir)
    if not os.path.isdir(pretrained_dir):
        raise FileNotFoundError(f"Pretrained directory not found: {pretrained_dir}")
    for subdir in ("model", "biofusion_v4"):
        paths = [os.path.join(pretrained_dir, subdir, f"fold{k}.weights.h5") for k in range(1, num_folds + 1)]
        if all(os.path.isfile(p) for p in paths):
            return paths
    raise FileNotFoundError(
        f"Missing 5 fold*.weights.h5 checkpoints under {pretrained_dir}/(model|biofusion_v4)"
    )


def score_ensemble_ablation(
    spec,
    fold_artifacts,
    raw_rows,
    extractor_v3,
    bio20_indices,
    feature_dim,
    learning_rate=LEARNING_RATE,
    eval_batch_size=EVAL_BATCH_SIZE,
):
    """Encode held-out Test rows, measure pure GPU inference latency, and run 5-fold ensemble."""
    test_arrays, test_feat_sec = extract_variant_features(raw_rows, spec, extractor_v3, bio20_indices)
    seq = test_arrays["seq"].astype(np.float32)
    pbase = test_arrays["pbase"].astype(np.float32) if "pbase" in test_arrays else None
    pbio = test_arrays["pbio"].astype(np.float32) if "pbio" in test_arrays else None
    raw_bio = test_arrays.get("bio_raw", None)
    del test_arrays

    fold_raw_probs_list = []
    fold_cal_probs_list = []
    fold_cal_logits_list = []
    total_infer_sec = 0.0

    K.clear_session()
    model = None
    current_sig = None
    try:
        for fold_number, artifact in enumerate(fold_artifacts, start=1):
            scaled_bio = None
            if spec["use_global"]:
                with open(artifact["scaler_path"], encoding="utf-8") as handle:
                    stats = json.load(handle)
                scaler = StandardScaler()
                scaler.mean_ = np.asarray(stats["mean"], dtype=np.float64)
                scaler.scale_ = np.asarray(stats["std"], dtype=np.float64)
                scaler.n_features_in_ = len(scaler.mean_)
                scaled_bio = transform_and_clip_bio(scaler, raw_bio, z_clip=Z_CLIP)

            sig = (float(artifact.get("flatten_dropout", 0.15)), float(artifact.get("bio_dropout", 0.25)))
            if model is None or sig != current_sig:
                if model is not None:
                    del model
                    K.clear_session()
                model = build_biofusion_v4_ablation(
                    variant=spec["variant"],
                    bio_feature_dim=feature_dim,
                    base_position_dim=21,
                    biophys_position_dim=5,
                    learning_rate=learning_rate,
                    bio_gate_bias_initializer=BIO_GATE_BIAS,
                    pos_biophys_gate_bias=POS_BIOPHYS_GATE_BIAS,
                    flatten_dropout=sig[0],
                    bio_dropout=sig[1],
                    modality_dropout=MODALITY_DROPOUT,
                    l2_reg=L2_REG,
                    bio_l2_reg=BIO_L2_REG,
                    tversky_alpha_fp=TVERSKY_ALPHA_FP,
                    tversky_beta_fn=TVERSKY_BETA_FN,
                    label_smoothing=LABEL_SMOOTHING,
                )
                current_sig = sig

            model.load_weights(artifact["weights_path"])
            test_inputs = pack_model_inputs(spec, seq=seq, bio=scaled_bio, pbase=pbase, pbio=pbio)

            # Warm up graph tracing once on fold 1 so inference latency reflects steady-state GPU speed
            if fold_number == 1 and len(seq) > 0:
                warm_n = min(len(seq), min(256, eval_batch_size))
                warm_inputs = pack_model_inputs(
                    spec,
                    seq=seq[:warm_n],
                    bio=scaled_bio[:warm_n] if scaled_bio is not None else None,
                    pbase=pbase[:warm_n] if pbase is not None else None,
                    pbio=pbio[:warm_n] if pbio is not None else None,
                )
                _ = model.predict(warm_inputs, batch_size=warm_n, verbose=0)

            t_inf = time.perf_counter()
            raw_probs = positive_probability(
                model.predict(test_inputs, batch_size=eval_batch_size, verbose=0)
            )
            total_infer_sec += time.perf_counter() - t_inf

            cal_logits = apply_platt_logits(raw_probs, float(artifact["platt_a"]), float(artifact["platt_b"]))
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
    infer_ms_per_1k = (total_infer_sec * 1000.0) / max(len(raw_rows) / 1000.0, 1e-9)
    return (
        sigmoid_np(fold_logit_mat.mean(axis=1)),
        fold_cal_mat.mean(axis=1),
        fold_cal_mat,
        fold_raw_mat,
        float(test_feat_sec),
        float(infer_ms_per_1k),
    )


# =============================================================================
# SINGLE DATASET RUNNER (SCRATCH OR TRANSFER)
# =============================================================================
def run_single_ablation(
    variant,
    mode,
    dataset_arg,
    pretrained_dir=None,
    weights_root=ABLATION_WEIGHTS_ROOT,
    override_epochs=None,
    override_steps=None,
    override_warmup_epochs=None,
    override_warmup_steps=None,
    override_num_folds=NUM_FOLDS,
):
    """Run one (variant, mode, dataset) experiment on the locked v4.1 protocol."""
    spec = get_variant_spec(variant)
    if mode not in ("scratch", "transfer", "source"):
        raise ValueError(f"mode must be 'scratch', 'source', or 'transfer', got {mode!r}")
    is_transfer = mode == "transfer"

    data_name, canonical_name = canonicalize_dataset(dataset_arg)
    if is_transfer and canonical_name.lower() == "change-seq":
        raise ValueError("Cannot transfer-learn CHANGE-seq onto itself.")

    pretrained_fold_paths = None
    if is_transfer:
        if not pretrained_dir:
            raise ValueError("Transfer mode requires --pretrained-dir.")
        pretrained_fold_paths = resolve_pretrained_fold_paths_ablation(pretrained_dir, num_folds=override_num_folds)

    file_path = os.path.abspath(os.path.join(BASE_DIR, DATASET_DIRECTORY, f"{canonical_name}.csv"))
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Preprocessed dataset not found: {file_path}")
    preprocessing_metadata_path = os.path.splitext(file_path)[0] + ".json"
    with open(preprocessing_metadata_path, "r", encoding="utf-8") as meta_handle:
        preprocessing_metadata = json.load(meta_handle)

    dataset_file_hash = compute_file_hash(file_path)
    preprocessing_metadata_hash = compute_file_hash(preprocessing_metadata_path)

    Negative, Positive, _ = load_data(file_path)
    total_neg, total_pos = len(Negative), len(Positive)
    Train_Pool_Neg, Test_Neg = train_test_split(Negative, test_size=TEST_SIZE, random_state=SPLIT_SEED)
    Train_Pool_Pos, Test_Pos = train_test_split(Positive, test_size=TEST_SIZE, random_state=SPLIT_SEED)
    train_pool_neg_hash = get_split_hash(Train_Pool_Neg)
    test_neg_hash = get_split_hash(Test_Neg)
    train_pool_pos_hash = get_split_hash(Train_Pool_Pos)
    test_pos_hash = get_split_hash(Test_Pos)

    Train_Pool = np.vstack((Train_Pool_Neg, Train_Pool_Pos))
    Xtest_raw = np.vstack((Test_Neg, Test_Pos))
    train_pool_y = Train_Pool[:, 2].astype(int)
    expected_oof_ids = Train_Pool[:, 3].astype(int)
    test_source_ids = Xtest_raw[:, 3].astype(int)
    del Negative, Positive, Train_Pool_Neg, Test_Neg, Train_Pool_Pos, Test_Pos

    skf = StratifiedKFold(n_splits=override_num_folds, shuffle=True, random_state=SPLIT_SEED)
    fold_splits = list(skf.split(Train_Pool, train_pool_y))

    if is_transfer:
        steps_per_epoch = (
            int(override_steps)
            if override_steps is not None
            else (FINETUNE_STEPS_LARGE if total_pos >= FINETUNE_LARGE_POS_THRESHOLD else FINETUNE_STEPS_SMALL)
        )
        warmup_epochs = int(override_warmup_epochs) if override_warmup_epochs is not None else WARMUP_EPOCHS
        warmup_steps = (
            int(override_warmup_steps)
            if override_warmup_steps is not None
            else min(WARMUP_STEPS, steps_per_epoch)
        )
        train_epochs = int(override_epochs) if override_epochs is not None else FINETUNE_EPOCHS
    else:
        steps_per_epoch = int(override_steps) if override_steps is not None else STEPS_PER_EPOCH_BY_DATASET[canonical_name]
        warmup_epochs = 0
        warmup_steps = 0
        train_epochs = int(override_epochs) if override_epochs is not None else EPOCHS

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    group_folder = f"{variant}_{'transfer' if is_transfer else mode}"
    run_dir = os.path.join(weights_root, group_folder, f"{data_name}_{variant}_{mode}_{run_id}")
    save_dir_model = os.path.join(run_dir, "model")
    history_dir = os.path.join(run_dir, "history")
    features_dir = os.path.join(run_dir, "features")
    predictions_dir = os.path.join(run_dir, "predictions")
    for d in (run_dir, save_dir_model, history_dir, features_dir, predictions_dir):
        os.makedirs(d, exist_ok=True)

    extractor_v3 = BiophysicalFeatureExtractorV3(indel_mode="gap-base", pam_mode="first", include_gc=True)
    bio20_indices, feature_names = resolve_global_feature_spec(extractor_v3, spec["global_subset"])
    feature_dim = len(feature_names)

    print(f"\n{'='*84}")
    print(f"ABLATION v4.1 | Variant={variant} | Mode={mode} | Dataset={canonical_name}")
    print(f"Spec       : {spec['description']}")
    print(f"Inputs     : {spec['input_keys']} | global_dim={feature_dim} | loss={spec['loss_mode']}")
    print(f"Dataset    : {file_path} ({total_pos:,} Pos | {total_neg:,} Neg)")
    if is_transfer:
        print(f"Pretrained : {os.path.abspath(pretrained_dir)}")
        print(f"Schedule   : Warmup {warmup_epochs}ep x {warmup_steps}st (lr={WARMUP_LR:g}) -> FT {train_epochs}ep x {steps_per_epoch}st (lr={FINETUNE_LR:g})")
    else:
        print(f"Schedule   : Scratch {train_epochs}ep x {steps_per_epoch}st (lr={LEARNING_RATE:g})")
    print(f"Output     : {run_dir}")
    print(f"{'='*84}\n")

    config = {
        "pipeline_version": "e3_biofusion_v4_1_ablation",
        "variant": variant,
        "variant_spec": spec,
        "mode": mode,
        "dataset": data_name,
        "canonical_dataset": canonical_name,
        "input_file": file_path,
        "preprocessing_metadata_hash": preprocessing_metadata_hash,
        "preprocessing_version": preprocessing_metadata.get("preprocessing_version", "unknown"),
        "dataset_file_hash": dataset_file_hash,
        "train_pool_neg_hash": train_pool_neg_hash,
        "test_neg_hash": test_neg_hash,
        "train_pool_pos_hash": train_pool_pos_hash,
        "test_pos_hash": test_pos_hash,
        "feature_dim": feature_dim,
        "feature_names": feature_names,
        "run_id": run_id,
        "total_pos": total_pos,
        "total_neg": total_neg,
        "split_seed": SPLIT_SEED,
        "train_seed": TRAIN_SEED,
        "num_folds": override_num_folds,
        "batch_size": BATCH_SIZE,
        "epochs": train_epochs,
        "steps_per_epoch": steps_per_epoch,
        "pretrained_dir": os.path.abspath(pretrained_dir) if pretrained_dir else None,
        "threshold_agg": THRESHOLD_AGG,
        "threshold_beta": THRESHOLD_BETA,
        "fold_epochs_run": {},
        "best_selections": {},
        "status": "running",
    }

    reset_gpu_memory_stats()
    wall_t0 = time.perf_counter()

    print(f"Pre-encoding {len(Train_Pool):,} development rows for variant '{variant}'...")
    pool_arrays, pool_feat_sec = extract_variant_features(Train_Pool, spec, extractor_v3, bio20_indices)
    print(f"Development feature extraction done in {pool_feat_sec:.2f}s")
    gc.collect()

    results_folds = []
    oof_frames = []
    fold_artifacts = []
    total_params = None
    trainable_params = None
    train_only_t0 = time.perf_counter()

    for fold, (train_idx, val_idx) in enumerate(fold_splits):
        fold_seed = TRAIN_SEED + fold * 100
        print(f"\n{'-'*72}\nFold {fold + 1}/{override_num_folds} | Variant={variant} | Mode={mode} | Seed={fold_seed}\n{'-'*72}")

        Train_y = train_pool_y[train_idx]
        Val_y = train_pool_y[val_idx]
        val_source_ids = [int(row[3]) for row in Train_Pool[val_idx]]

        train_pos_idx = train_idx[Train_y == 1]
        train_neg_idx = train_idx[Train_y == 0]
        bio_mask = np.array([count_mismatches(r[0], r[1]) <= 3 for r in Train_Pool[train_neg_idx]], dtype=bool)
        neg_hard_idx = train_neg_idx[bio_mask]
        neg_norm_idx = train_neg_idx[~bio_mask]

        n_pos_batch, n_hard_batch, n_norm_batch = resolve_adaptive_batch_composition(
            BATCH_SIZE, len(train_pos_idx), hard_quota=HARD_NEGATIVE_PER_BATCH
        )
        fold_fdrop = resolve_flatten_dropout(
            len(train_pos_idx),
            small_pos_dropout=FLATTEN_DROPOUT_SMALL_POS,
            large_pos_dropout=FLATTEN_DROPOUT_LARGE_POS,
            pos_threshold=FLATTEN_DROPOUT_POS_THRESHOLD,
        )
        fold_bdrop = resolve_flatten_dropout(
            len(train_pos_idx),
            small_pos_dropout=BIO_DROPOUT_SMALL_POS,
            large_pos_dropout=BIO_DROPOUT_LARGE_POS,
            pos_threshold=FLATTEN_DROPOUT_POS_THRESHOLD,
        )
        val_pos_count = int(np.sum(Val_y == 1))
        fold_es_active = val_pos_count >= EARLY_STOPPING_MIN_VAL_POS

        # Prepare active per-fold training pools and validation tensors
        pos_data = {"seq": pool_arrays["seq"][train_pos_idx]}
        hard_data = {"seq": pool_arrays["seq"][neg_hard_idx]}
        norm_data = {"seq": pool_arrays["seq"][neg_norm_idx]}
        Xval_enc = pool_arrays["seq"][val_idx].astype(np.float32)

        Xval_pbase = None
        if spec["use_pos_base"]:
            pos_data["pbase"] = pool_arrays["pbase"][train_pos_idx]
            hard_data["pbase"] = pool_arrays["pbase"][neg_hard_idx]
            norm_data["pbase"] = pool_arrays["pbase"][neg_norm_idx]
            Xval_pbase = pool_arrays["pbase"][val_idx].astype(np.float32)

        Xval_pbio = None
        if spec["use_pos_biophys"]:
            pos_data["pbio"] = pool_arrays["pbio"][train_pos_idx]
            hard_data["pbio"] = pool_arrays["pbio"][neg_hard_idx]
            norm_data["pbio"] = pool_arrays["pbio"][neg_norm_idx]
            Xval_pbio = pool_arrays["pbio"][val_idx].astype(np.float32)

        Xval_bio = None
        scaler_path = os.path.join(features_dir, f"fold{fold + 1}_feature_stats.json")
        if spec["use_global"]:
            Train_Pos_bio_raw = pool_arrays["bio_raw"][train_pos_idx]
            Neg_Hard_bio_raw = pool_arrays["bio_raw"][neg_hard_idx]
            Neg_Norm_bio_raw = pool_arrays["bio_raw"][neg_norm_idx]
            Xval_bio_raw = pool_arrays["bio_raw"][val_idx]

            scaler = StandardScaler()
            scaler.fit(np.vstack([
                Train_Pos_bio_raw,
                Neg_Hard_bio_raw if len(Neg_Hard_bio_raw) > 0 else Train_Pos_bio_raw[:0],
                Neg_Norm_bio_raw,
            ]))
            pos_data["bio"] = transform_and_clip_bio(scaler, Train_Pos_bio_raw, z_clip=Z_CLIP)
            hard_data["bio"] = (
                transform_and_clip_bio(scaler, Neg_Hard_bio_raw, z_clip=Z_CLIP)
                if len(Neg_Hard_bio_raw) > 0 else np.empty((0, feature_dim), dtype=np.float32)
            )
            norm_data["bio"] = transform_and_clip_bio(scaler, Neg_Norm_bio_raw, z_clip=Z_CLIP)
            Xval_bio = transform_and_clip_bio(scaler, Xval_bio_raw, z_clip=Z_CLIP)

            with open(scaler_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "use_global": True,
                        "mean": scaler.mean_.tolist(),
                        "std": scaler.scale_.tolist(),
                        "z_clip": Z_CLIP,
                        "feature_names": feature_names,
                    },
                    f,
                    indent=2,
                )
            del Train_Pos_bio_raw, Neg_Hard_bio_raw, Neg_Norm_bio_raw, Xval_bio_raw, scaler
        else:
            with open(scaler_path, "w", encoding="utf-8") as f:
                json.dump({"use_global": False, "feature_names": []}, f, indent=2)

        random.seed(fold_seed)
        np.random.seed(fold_seed)
        tf.random.set_seed(fold_seed)

        init_lr = WARMUP_LR if is_transfer else LEARNING_RATE
        model = build_biofusion_v4_ablation(
            variant=variant,
            bio_feature_dim=feature_dim,
            base_position_dim=21,
            biophys_position_dim=5,
            learning_rate=init_lr,
            bio_gate_bias_initializer=BIO_GATE_BIAS,
            pos_biophys_gate_bias=POS_BIOPHYS_GATE_BIAS,
            flatten_dropout=fold_fdrop,
            bio_dropout=fold_bdrop,
            modality_dropout=MODALITY_DROPOUT,
            l2_reg=L2_REG,
            bio_l2_reg=BIO_L2_REG,
            tversky_alpha_fp=TVERSKY_ALPHA_FP,
            tversky_beta_fn=TVERSKY_BETA_FN,
            label_smoothing=LABEL_SMOOTHING,
        )
        if total_params is None:
            total_params = int(model.count_params())
            trainable_params = int(sum(int(np.prod(v.shape)) for v in model.trainable_weights))
            print(f"Model Parameters: total={total_params:,} | trainable={trainable_params:,}")

        val_inputs = pack_model_inputs(spec, seq=Xval_enc, bio=Xval_bio, pbase=Xval_pbase, pbio=Xval_pbio)
        use_pr_monitor = val_pos_count >= PR_MONITOR_MIN_VAL_POS
        fold_monitor = "val_pr_auc" if use_pr_monitor else "val_full_loss"
        fold_mode = "max" if use_pr_monitor else "min"

        if is_transfer:
            pre_w_path = pretrained_fold_paths[fold]
            model.load_weights(pre_w_path)
            hist_frames = []

            # Stage 1: Frozen-backbone warmup
            frozen = set_backbone_trainable(model, False)
            compile_ablation_model(
                model,
                learning_rate=WARMUP_LR,
                loss_mode=spec["loss_mode"],
                tversky_alpha_fp=TVERSKY_ALPHA_FP,
                tversky_beta_fn=TVERSKY_BETA_FN,
                label_smoothing=LABEL_SMOOTHING,
            )
            gen_warm = AblationBatchGenerator(
                spec=spec,
                pos_data=pos_data,
                hard_data=hard_data,
                norm_data=norm_data,
                batch_size=BATCH_SIZE,
                steps_per_epoch=warmup_steps,
                seed=fold_seed + 17,
                n_pos=n_pos_batch,
                n_hard=n_hard_batch,
            )
            print(f"Stage 1 Warmup ({warmup_epochs} ep, lr={WARMUP_LR:g}, frozen={len(frozen)} layers)...")
            h1 = model.fit(gen_warm.flow(), epochs=warmup_epochs, steps_per_epoch=warmup_steps, verbose=2)
            hist_frames.append(pd.DataFrame(h1.history).assign(stage="warmup", epoch=np.arange(1, len(h1.epoch) + 1)))
            del gen_warm

            # Stage 2: Full unfrozen gentle fine-tuning
            set_backbone_trainable(model, True)
            compile_ablation_model(
                model,
                learning_rate=FINETUNE_LR,
                loss_mode=spec["loss_mode"],
                tversky_alpha_fp=TVERSKY_ALPHA_FP,
                tversky_beta_fn=TVERSKY_BETA_FN,
                label_smoothing=LABEL_SMOOTHING,
            )
            gen_ft = AblationBatchGenerator(
                spec=spec,
                pos_data=pos_data,
                hard_data=hard_data,
                norm_data=norm_data,
                batch_size=BATCH_SIZE,
                steps_per_epoch=steps_per_epoch,
                seed=fold_seed,
                n_pos=n_pos_batch,
                n_hard=n_hard_batch,
            )
            soup_cb = AblationValidationPRAndGreedySoup(
                val_inputs,
                Val_y,
                loss_mode=spec["loss_mode"],
                batch_size=EVAL_BATCH_SIZE,
                top_k=SOUP_TOP_K,
                min_ckpt_epoch=min(TRANSFER_MIN_CKPT_EPOCH, train_epochs),
                monitor=fold_monitor,
                alpha_fp=TVERSKY_ALPHA_FP,
                beta_fn=TVERSKY_BETA_FN,
            )
            callbacks = [
                soup_cb,
                ReduceLROnPlateau(monitor=fold_monitor, mode=fold_mode, factor=0.5, patience=4, min_lr=1e-6, verbose=1),
            ]
            if fold_es_active:
                callbacks.append(
                    tf.keras.callbacks.EarlyStopping(
                        monitor=fold_monitor,
                        mode=fold_mode,
                        patience=TRANSFER_EARLY_STOPPING_PATIENCE,
                        restore_best_weights=False,
                        verbose=1,
                    )
                )
            print(f"Stage 2 Fine-Tune ({train_epochs} ep, lr={FINETUNE_LR:g}, monitor={fold_monitor}/{fold_mode})...")
            h2 = model.fit(gen_ft.flow(), epochs=train_epochs, steps_per_epoch=steps_per_epoch, callbacks=callbacks, verbose=2)
            epochs_run = len(h2.epoch)
            hist_frames.append(pd.DataFrame(h2.history).assign(stage="finetune", epoch=np.arange(1, epochs_run + 1)))
            pd.concat(hist_frames, ignore_index=True).to_csv(
                os.path.join(history_dir, f"fold{fold + 1}_{variant}_{mode}_history.csv"), index=False
            )
            del gen_ft, h1, h2
        else:
            gen = AblationBatchGenerator(
                spec=spec,
                pos_data=pos_data,
                hard_data=hard_data,
                norm_data=norm_data,
                batch_size=BATCH_SIZE,
                steps_per_epoch=steps_per_epoch,
                seed=fold_seed,
                n_pos=n_pos_batch,
                n_hard=n_hard_batch,
            )
            fold_min_ep = min(MIN_CKPT_EPOCH if use_pr_monitor else SMALL_MIN_CKPT_EPOCH, train_epochs)
            rlr_patience = 5 if use_pr_monitor else 4
            soup_cb = AblationValidationPRAndGreedySoup(
                val_inputs,
                Val_y,
                loss_mode=spec["loss_mode"],
                batch_size=EVAL_BATCH_SIZE,
                top_k=SOUP_TOP_K,
                min_ckpt_epoch=fold_min_ep,
                monitor=fold_monitor,
                alpha_fp=TVERSKY_ALPHA_FP,
                beta_fn=TVERSKY_BETA_FN,
            )
            callbacks = [
                soup_cb,
                ReduceLROnPlateau(
                    monitor=fold_monitor, mode=fold_mode, factor=0.5, patience=rlr_patience, min_lr=1e-6, verbose=1
                ),
            ]
            if fold_es_active:
                callbacks.append(
                    tf.keras.callbacks.EarlyStopping(
                        monitor=fold_monitor,
                        mode=fold_mode,
                        patience=EARLY_STOPPING_PATIENCE,
                        restore_best_weights=False,
                        verbose=1,
                    )
                )
            history = model.fit(gen.flow(), epochs=train_epochs, steps_per_epoch=steps_per_epoch, callbacks=callbacks, verbose=2)
            epochs_run = len(history.epoch)
            pd.DataFrame(history.history).assign(epoch=np.arange(1, epochs_run + 1)).to_csv(
                os.path.join(history_dir, f"fold{fold + 1}_{variant}_{mode}_history.csv"), index=False
            )
            del gen, history

        config["fold_epochs_run"][f"fold_{fold + 1}"] = epochs_run
        soup_info = soup_cb.finalize_greedy_soup(model)
        weight_path = os.path.join(save_dir_model, f"fold{fold + 1}.weights.h5")
        model.save_weights(weight_path)

        val_probs = soup_info["val_probs"]
        thresh_val, _ = find_optimal_fbeta_threshold(Val_y, val_probs, beta=THRESHOLD_BETA)
        val_metrics = compute_metrics(Val_y, val_probs, thresh_val)
        print(
            f"Greedy Soup epochs={soup_info['selected_epochs']} | "
            f"Val AU={val_metrics['AUROC']:.4f} PR={val_metrics['PRAUC']:.4f} "
            f"F1={val_metrics['F1']:.4f} P={val_metrics['Precision']:.4f} "
            f"R={val_metrics['Recall']:.4f} MCC={val_metrics['MCC']:.4f}"
        )

        results_folds.append({
            "Fold": f"Fold_{fold + 1}",
            "split": "val",
            "Best_Epoch": soup_info["best_epoch"],
            "Soup_Epochs": ",".join(str(e) for e in soup_info["selected_epochs"]),
            "Threshold": thresh_val,
            "AUROC": val_metrics["AUROC"],
            "PRAUC": val_metrics["PRAUC"],
            "F1": val_metrics["F1"],
            "Precision": val_metrics["Precision"],
            "Recall": val_metrics["Recall"],
            "MCC": val_metrics["MCC"],
        })
        oof_frames.append(pd.DataFrame({
            "source_id": val_source_ids,
            "fold": fold + 1,
            "y_true": Val_y,
            "y_prob": val_probs,
        }))
        fold_artifacts.append({
            "weights_path": weight_path,
            "scaler_path": scaler_path,
            "flatten_dropout": fold_fdrop,
            "bio_dropout": fold_bdrop,
        })
        config["best_selections"][f"fold_{fold + 1}"] = {
            "monitor": soup_info["monitor"],
            "best_epoch": soup_info["best_epoch"],
            "soup_epochs": soup_info["selected_epochs"],
            "val_pr_auc": soup_info["val_pr_auc"],
            "val_full_loss": soup_info["val_full_loss"],
        }

        del model, callbacks, soup_cb, Xval_enc, Xval_pbase, Xval_pbio, Xval_bio, val_inputs, val_probs
        del pos_data, hard_data, norm_data
        K.clear_session()
        gc.collect()
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

    train_wall_sec = time.perf_counter() - train_only_t0
    del pool_arrays
    gc.collect()

    # Per-Fold Platt Calibration + Locked Median-Fold OOF F1.5 Threshold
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
    for fold_id in range(1, override_num_folds + 1):
        mask = oof_folds == fold_id
        a_k, b_k, nll_r, nll_c = fit_platt_fold(oof_y[mask], oof_raw_probs[mask])
        p_cal_k = sigmoid_np(apply_platt_logits(oof_raw_probs[mask], a_k, b_k))
        oof_cal_probs[mask] = p_cal_k
        fold_artifacts[fold_id - 1]["platt_a"] = a_k
        fold_artifacts[fold_id - 1]["platt_b"] = b_k
        platt_params[f"fold_{fold_id}"] = {"a": a_k, "b": b_k, "nll_raw": nll_r, "nll_cal": nll_c}
        f_th, _ = find_optimal_fbeta_threshold(oof_y[mask], p_cal_k, beta=THRESHOLD_BETA)
        fold_cal_thresholds.append(float(f_th))

    oof["y_prob_calibrated"] = oof_cal_probs
    oof_threshold_pooled, _ = find_optimal_fbeta_threshold(oof_y, oof_cal_probs, beta=THRESHOLD_BETA)
    oof_threshold_median = float(np.median(fold_cal_thresholds))
    ensemble_threshold = oof_threshold_median
    oof_metrics_locked = compute_metrics(oof_y, oof_cal_probs, ensemble_threshold)
    oof_ap = float(average_precision_score(oof_y, oof_cal_probs))

    oof.to_csv(os.path.join(predictions_dir, "ablation_oof_val.csv"), index=False)

    # Single-Pass 5-Fold Calibrated Logit-Mean Evaluation on Fixed 15% Test
    test_probs, test_arith_probs, test_fold_cal, test_fold_raw, test_feat_sec, infer_ms_per_1k = (
        score_ensemble_ablation(
            spec=spec,
            fold_artifacts=fold_artifacts,
            raw_rows=Xtest_raw,
            extractor_v3=extractor_v3,
            bio20_indices=bio20_indices,
            feature_dim=feature_dim,
            learning_rate=FINETUNE_LR if is_transfer else LEARNING_RATE,
        )
    )
    y_test_gt = Xtest_raw[:, 2].astype(int)
    test_metrics = compute_metrics(y_test_gt, test_probs, ensemble_threshold)
    peak_gpu_mb = get_peak_gpu_mb()
    total_feat_sec = float(pool_feat_sec + test_feat_sec)
    total_rows = int(total_pos + total_neg)
    feat_ms_per_1k = (total_feat_sec * 1000.0) / max(total_rows / 1000.0, 1e-9)

    pd.DataFrame({
        "source_id": test_source_ids,
        "y_true": y_test_gt,
        "y_prob": test_probs,
        "y_pred": (test_probs >= ensemble_threshold).astype(int),
    }).to_csv(os.path.join(predictions_dir, "ensemble_ablation_test.csv"), index=False)

    fold_df_dict = {"source_id": test_source_ids, "y_true": y_test_gt}
    for i in range(test_fold_cal.shape[1]):
        fold_df_dict[f"fold{i + 1}_prob"] = test_fold_cal[:, i]
        fold_df_dict[f"fold{i + 1}_raw_prob"] = test_fold_raw[:, i]
    fold_df_dict["ensemble_prob"] = test_probs
    fold_df_dict["ensemble_arith_prob"] = test_arith_probs
    pd.DataFrame(fold_df_dict).to_csv(
        os.path.join(predictions_dir, "ensemble_ablation_test_folds.csv"), index=False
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
        "Fold": f"Ensemble_{override_num_folds}",
        "split": "test",
        "Best_Epoch": np.nan,
        "Threshold": ensemble_threshold,
        **test_metrics,
    })

    df_folds.to_csv(os.path.join(run_dir, f"ablation_{variant}_{mode}_per_fold.csv"), index=False)
    pd.DataFrame(summary_rows).to_csv(os.path.join(run_dir, f"ablation_{variant}_{mode}_summary.csv"), index=False)

    total_wall_sec = time.perf_counter() - wall_t0
    config.update({
        "total_params": total_params,
        "trainable_params": trainable_params,
        "feature_extract_pool_sec": pool_feat_sec,
        "feature_extract_test_sec": test_feat_sec,
        "feature_extract_total_sec": total_feat_sec,
        "feature_ms_per_1k": feat_ms_per_1k,
        "train_wall_sec": train_wall_sec,
        "total_wall_sec": total_wall_sec,
        "infer_ms_per_1k": infer_ms_per_1k,
        "peak_gpu_mb": peak_gpu_mb,
        "platt_params": platt_params,
        "fold_calibrated_thresholds": fold_cal_thresholds,
        "oof_threshold_pooled": float(oof_threshold_pooled),
        "oof_threshold_median": float(oof_threshold_median),
        "ensemble_threshold": float(ensemble_threshold),
        "oof_metrics_at_locked": oof_metrics_locked,
        "oof_average_precision": oof_ap,
        "test_metrics": test_metrics,
        "ensemble_checkpoints": [os.path.relpath(item["weights_path"], run_dir) for item in fold_artifacts],
        "ensemble_scalers": [os.path.relpath(item["scaler_path"], run_dir) for item in fold_artifacts],
        "status": "complete",
    })
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    result_row = {
        "Variant": variant,
        "Dataset": canonical_name,
        "Mode": mode,
        "Run_Dir": os.path.relpath(run_dir, BASE_DIR),
        "Val_AUROC": round(float(df_folds["AUROC"].mean()), 6),
        "Val_PRAUC": round(float(df_folds["PRAUC"].mean()), 6),
        "OOF_AUROC": round(float(oof_metrics_locked["AUROC"]), 6),
        "OOF_PRAUC": round(float(oof_metrics_locked["PRAUC"]), 6),
        "Threshold_Median_F1.5": round(float(ensemble_threshold), 6),
        "Test_AUROC": round(float(test_metrics["AUROC"]), 6),
        "Test_PRAUC": round(float(test_metrics["PRAUC"]), 6),
        "Test_F1": round(float(test_metrics["F1"]), 6),
        "Test_Precision": round(float(test_metrics["Precision"]), 6),
        "Test_Recall": round(float(test_metrics["Recall"]), 6),
        "Test_MCC": round(float(test_metrics["MCC"]), 6),
        "TP": int(test_metrics["TP"]),
        "FN": int(test_metrics["FN"]),
        "FP": int(test_metrics["FP"]),
        "TN": int(test_metrics["TN"]),
        "Total_Params": int(total_params),
        "Trainable_Params": int(trainable_params),
        "Feature_Extract_Sec": round(float(total_feat_sec), 3),
        "Feature_Ms_Per_1k": round(float(feat_ms_per_1k), 4),
        "Train_Wall_Sec": round(float(train_wall_sec), 2),
        "Infer_Ms_Per_1k": round(float(infer_ms_per_1k), 4),
        "Peak_GPU_MB": round(float(peak_gpu_mb), 2) if np.isfinite(peak_gpu_mb) else np.nan,
    }

    print(f"\nCompleted {variant} ({mode}) on {canonical_name}:")
    print(
        f"  Test AUROC={test_metrics['AUROC']:.4f} | PR-AUC={test_metrics['PRAUC']:.4f} | "
        f"F1={test_metrics['F1']:.4f} | MCC={test_metrics['MCC']:.4f} | "
        f"Params={total_params:,} | Train={train_wall_sec/60.0:.2f}m | Infer={infer_ms_per_1k:.2f} ms/1k"
    )
    return result_row, run_dir


# =============================================================================
# INCREMENTAL SUMMARY CSV MANAGEMENT & AUTO-RESUME
# =============================================================================
def load_existing_summary(csv_path):
    if not os.path.isfile(csv_path):
        return {}
    df = pd.read_csv(csv_path)
    records = {}
    for _, r in df.iterrows():
        ds = str(r["Dataset"])
        if ds.startswith("MEAN_"):
            continue
        run_dir = str(r["Run_Dir"])
        abs_dir = os.path.join(BASE_DIR, run_dir) if not os.path.isabs(run_dir) else run_dir
        cfg_path = os.path.join(abs_dir, "config.json")
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            if cfg.get("status") == "complete":
                records[ds] = r.to_dict()
    return records


def save_summary_csv(csv_path, variant, mode_label, records_by_dataset):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    ordered_rows = []
    for ds in CANONICAL_ORDER:
        if ds in records_by_dataset:
            ordered_rows.append(records_by_dataset[ds])

    mean_float_cols = [
        "Val_AUROC", "Val_PRAUC", "OOF_AUROC", "OOF_PRAUC", "Threshold_Median_F1.5",
        "Test_AUROC", "Test_PRAUC", "Test_F1", "Test_Precision", "Test_Recall", "Test_MCC",
        "Feature_Ms_Per_1k", "Infer_Ms_Per_1k", "Peak_GPU_MB",
    ]
    sum_cols = ["TP", "FN", "FP", "TN", "Feature_Extract_Sec", "Train_Wall_Sec"]

    def make_mean_row(label, subset_rows):
        df_sub = pd.DataFrame(subset_rows)
        out = {
            "Variant": variant,
            "Dataset": label,
            "Mode": "summary",
            "Run_Dir": f"ablation_{variant}_{mode_label}_{label.lower()}",
            "Total_Params": int(df_sub["Total_Params"].iloc[0]),
            "Trainable_Params": int(df_sub["Trainable_Params"].iloc[0]),
        }
        for c in mean_float_cols:
            vals = pd.to_numeric(df_sub[c], errors="coerce")
            out[c] = round(float(vals.mean()), 6) if vals.notna().any() else np.nan
        for c in sum_cols:
            vals = pd.to_numeric(df_sub[c], errors="coerce")
            out[c] = int(vals.sum()) if c in ("TP", "FN", "FP", "TN") else round(float(vals.sum()), 2)
        return out

    target_rows = [records_by_dataset[ds] for ds in CANONICAL_ORDER[:7] if ds in records_by_dataset]
    if len(target_rows) == 7:
        ordered_rows.append(make_mean_row("MEAN_7_Targets", target_rows))
    if len(ordered_rows) >= 8 and all(ds in records_by_dataset for ds in CANONICAL_ORDER):
        all_rows = [records_by_dataset[ds] for ds in CANONICAL_ORDER]
        ordered_rows.append(make_mean_row("MEAN_8_All", all_rows))

    df_out = pd.DataFrame(ordered_rows)
    for col in SUMMARY_COLUMNS:
        if col not in df_out.columns:
            df_out[col] = np.nan
    df_out = df_out[SUMMARY_COLUMNS]
    df_out.to_csv(csv_path, index=False)
    print(f"[Saved summary CSV] {csv_path} ({len(records_by_dataset)} datasets complete)")


# =============================================================================
# PROFILE-ONLY & SMOKE-TEST MODES
# =============================================================================
def run_profile_only(n_samples=2048, n_repeats=5):
    """Benchmark exact parameter count, size, and GPU forward latency of all variants."""
    os.makedirs(ABLATION_OUTPUTS_ROOT, exist_ok=True)
    rng = np.random.RandomState(42)
    dummy_seq = rng.rand(n_samples, 1, 24, 7).astype(np.float32)
    dummy_bio61 = rng.randn(n_samples, 61).astype(np.float32)
    dummy_bio44 = rng.randn(n_samples, 44).astype(np.float32)
    dummy_pbase = rng.rand(n_samples, 24, 21).astype(np.float32)
    dummy_pbio = rng.randn(n_samples, 24, 5).astype(np.float32)

    rows = []
    seqonly_params = None
    for vname in ABLATION_VARIANTS:
        spec = get_variant_spec(vname)
        gdim = 61 if spec["global_subset"] == "clean17" else (44 if spec["global_subset"] == "base44" else 0)
        K.clear_session()
        model = build_biofusion_v4_ablation(variant=vname, bio_feature_dim=max(gdim, 1))
        total_p = int(model.count_params())
        if vname == "seqonly":
            seqonly_params = total_p

        bio_arr = dummy_bio61 if gdim == 61 else (dummy_bio44 if gdim == 44 else None)
        x_in = pack_model_inputs(
            spec,
            seq=dummy_seq,
            bio=bio_arr,
            pbase=dummy_pbase if spec["use_pos_base"] else None,
            pbio=dummy_pbio if spec["use_pos_biophys"] else None,
        )
        # Warmup
        _ = model.predict(x_in, batch_size=EVAL_BATCH_SIZE, verbose=0)
        t0 = time.perf_counter()
        for _ in range(n_repeats):
            _ = model.predict(x_in, batch_size=EVAL_BATCH_SIZE, verbose=0)
        dt = (time.perf_counter() - t0) / float(n_repeats)
        ms_per_1k_single = (dt * 1000.0) / (n_samples / 1000.0)
        rows.append({
            "Variant": vname,
            "Inputs": "+".join(spec["input_keys"]),
            "Global_Dim": gdim,
            "Loss": spec["loss_mode"],
            "Total_Params": total_p,
            "Weights_MB_FP32": round(total_p * 4.0 / (1024.0 * 1024.0), 3),
            "Single_Fold_Ms_Per_1k": round(ms_per_1k_single, 3),
            "Ensemble5_Ms_Per_1k": round(ms_per_1k_single * 5.0, 3),
            "Description": spec["description"],
        })
        del model
        K.clear_session()

    df = pd.DataFrame(rows)
    if seqonly_params:
        df["Delta_Params_vs_SeqOnly"] = df["Total_Params"] - seqonly_params
        df["Delta_Pct_vs_SeqOnly"] = ((df["Total_Params"] - seqonly_params) / float(seqonly_params) * 100.0).round(2)

    out_csv = os.path.join(ABLATION_OUTPUTS_ROOT, "architecture_complexity_profile.csv")
    df.to_csv(out_csv, index=False)
    print("\n=== ARCHITECTURE COMPLEXITY & LATENCY PROFILE ===")
    print(df.drop(columns=["Description"]).to_string(index=False))
    print(f"\nSaved profile CSV: {out_csv}")


def run_smoke_test():
    """Verify exact full==v4.1 equivalence, all 9 variant builds, and mini scratch+transfer run."""
    print("\n[1/3] Verifying exact equivalence: ablation('full') vs locked Crispr_SGRU_BioFusion_v4...")
    K.clear_session()
    random.seed(42); np.random.seed(42); tf.random.set_seed(42)
    m_locked = Crispr_SGRU_BioFusion_v4(
        bio_feature_dim=61, base_position_dim=21, biophys_position_dim=5,
        learning_rate=LEARNING_RATE, bio_gate_bias_initializer=BIO_GATE_BIAS,
        pos_biophys_gate_bias=POS_BIOPHYS_GATE_BIAS, flatten_dropout=0.15,
        bio_dropout=0.15, modality_dropout=MODALITY_DROPOUT, l2_reg=L2_REG,
        bio_l2_reg=BIO_L2_REG, tversky_alpha_fp=TVERSKY_ALPHA_FP,
        tversky_beta_fn=TVERSKY_BETA_FN, label_smoothing=LABEL_SMOOTHING,
    )
    h_locked = get_model_weights_hash(m_locked)
    p_locked = m_locked.count_params()
    names_locked = [l.name for l in m_locked.layers]
    K.clear_session()

    random.seed(42); np.random.seed(42); tf.random.set_seed(42)
    m_abl = build_biofusion_v4_ablation(
        variant="full", bio_feature_dim=61, base_position_dim=21, biophys_position_dim=5,
        learning_rate=LEARNING_RATE, bio_gate_bias_initializer=BIO_GATE_BIAS,
        pos_biophys_gate_bias=POS_BIOPHYS_GATE_BIAS, flatten_dropout=0.15,
        bio_dropout=0.15, modality_dropout=MODALITY_DROPOUT, l2_reg=L2_REG,
        bio_l2_reg=BIO_L2_REG, tversky_alpha_fp=TVERSKY_ALPHA_FP,
        tversky_beta_fn=TVERSKY_BETA_FN, label_smoothing=LABEL_SMOOTHING,
    )
    h_abl = get_model_weights_hash(m_abl)
    p_abl = m_abl.count_params()
    names_abl = [l.name for l in m_abl.layers]
    K.clear_session()

    assert p_locked == p_abl, f"Param count mismatch: locked={p_locked} vs ablation={p_abl}"
    assert names_locked == names_abl, f"Layer name mismatch:\n  locked={names_locked}\n  abl   ={names_abl}"
    assert h_locked == h_abl, f"Init weight hash mismatch: locked={h_locked} vs ablation={h_abl}"
    print(f"  PASS: params={p_locked:,} | layers={len(names_locked)} | init_hash={h_locked} (BIT-FOR-BIT IDENTICAL)")

    print("\n[2/3] Profiling & verifying forward pass on all 9 variants...")
    run_profile_only(n_samples=512, n_repeats=2)

    print("\n[3/3] Running mini 2-fold, 2-epoch scratch + transfer smoke test on K562 (seqonly)...")
    smoke_root = os.path.join(BASE_DIR, "weights", "_smoke_ablation_tmp")
    try:
        row_s, dir_s = run_single_ablation(
            variant="seqonly", mode="scratch", dataset_arg="K562",
            weights_root=smoke_root, override_epochs=2, override_steps=5, override_num_folds=2,
        )
        row_t, dir_t = run_single_ablation(
            variant="seqonly", mode="transfer", dataset_arg="K562",
            pretrained_dir=dir_s, weights_root=smoke_root,
            override_epochs=2, override_steps=5, override_warmup_epochs=1, override_warmup_steps=3,
            override_num_folds=2,
        )
        assert np.isfinite(row_s["Test_AUROC"]) and np.isfinite(row_t["Test_AUROC"])
        print("  PASS: End-to-end Scratch & Transfer smoke test succeeded!")
    finally:
        if os.path.isdir(smoke_root):
            shutil.rmtree(smoke_root, ignore_errors=True)
    print("\nALL SMOKE TESTS PASSED. Ready for Stage 1 & Stage 2 full runs.")


# =============================================================================
# CLI ENTRY POINT
# =============================================================================
def parse_datasets_arg(datasets_arg, mode):
    if datasets_arg == "targets":
        return list(ALL_TARGET_DATASETS)
    if datasets_arg == "all8":
        return list(ALL_8_DATASETS)
    if datasets_arg == "default":
        return list(ALL_TARGET_DATASETS) if mode in ("transfer", "full_transfer") else list(ALL_TARGET_DATASETS)
    return [d.strip() for d in datasets_arg.split(",") if d.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Unified BioFusion-SGRU v4.1 Ablation Runner (Stage 1 & Stage 2)"
    )
    parser.add_argument(
        "--variant",
        type=str,
        choices=sorted(ABLATION_VARIANTS.keys()),
        help="Ablation variant to run",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["scratch", "transfer", "full_transfer"],
        default="full_transfer",
        help=(
            "'scratch': train from scratch on --datasets; "
            "'transfer': fine-tune from --pretrained-dir; "
            "'full_transfer': pre-train CHANGE-seq source (or resume it) then transfer to all 7 targets"
        ),
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="default",
        help="Comma-separated dataset names (e.g. K562,hek), 'targets' (7 cellular), or 'all8'",
    )
    parser.add_argument(
        "--pretrained-dir",
        type=str,
        default=None,
        help="Pretrained CHANGE-seq directory (required for --mode transfer; optional reuse for --mode full_transfer)",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Optional override path for summary CSV (default: outputs/ablation_v4_1/summary_<variant>_<mode>.csv)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip datasets already marked complete in the summary CSV (and reuse completed CHANGE-seq source)",
    )
    parser.add_argument(
        "--profile-only",
        action="store_true",
        help="Benchmark parameter count and GPU inference latency for all variants without training",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Verify full==v4.1 bit-for-bit init equivalence, all 9 variant builds, and mini K562 run",
    )
    args = parser.parse_args(argv)

    if args.profile_only:
        run_profile_only()
        return
    if args.smoke_test:
        run_smoke_test()
        return
    if not args.variant:
        parser.error("--variant is required unless --profile-only or --smoke-test is passed.")

    csv_path = args.output_csv or os.path.join(
        ABLATION_OUTPUTS_ROOT, f"summary_{args.variant}_{args.mode}.csv"
    )
    records = load_existing_summary(csv_path) if args.resume else {}

    if args.mode == "full_transfer":
        pretrained_dir = args.pretrained_dir
        if pretrained_dir is None:
            if args.resume and "CHANGE-seq" in records:
                prev_rd = records["CHANGE-seq"]["Run_Dir"]
                pretrained_dir = os.path.join(BASE_DIR, prev_rd) if not os.path.isabs(prev_rd) else prev_rd
                print(f"[Resume] Reusing completed CHANGE-seq source: {pretrained_dir}")
            else:
                src_row, src_dir = run_single_ablation(
                    variant=args.variant, mode="source", dataset_arg="CHANGE-seq"
                )
                records["CHANGE-seq"] = src_row
                save_summary_csv(csv_path, args.variant, args.mode, records)
                pretrained_dir = src_dir

        targets = parse_datasets_arg(args.datasets, args.mode)
        for ds in targets:
            _, canon = canonicalize_dataset(ds)
            if canon == "CHANGE-seq":
                continue
            if args.resume and canon in records:
                print(f"[Resume] Skipping completed target {canon} ({records[canon]['Run_Dir']})")
                continue
            row, _ = run_single_ablation(
                variant=args.variant, mode="transfer", dataset_arg=ds, pretrained_dir=pretrained_dir
            )
            records[canon] = row
            save_summary_csv(csv_path, args.variant, args.mode, records)
    elif args.mode == "transfer":
        if not args.pretrained_dir:
            parser.error("--mode transfer requires --pretrained-dir (or use --mode full_transfer).")
        targets = parse_datasets_arg(args.datasets, args.mode)
        for ds in targets:
            _, canon = canonicalize_dataset(ds)
            if args.resume and canon in records:
                print(f"[Resume] Skipping completed target {canon}")
                continue
            row, _ = run_single_ablation(
                variant=args.variant, mode="transfer", dataset_arg=ds, pretrained_dir=args.pretrained_dir
            )
            records[canon] = row
            save_summary_csv(csv_path, args.variant, args.mode, records)
    else:
        targets = parse_datasets_arg(args.datasets, args.mode)
        for ds in targets:
            _, canon = canonicalize_dataset(ds)
            if args.resume and canon in records:
                print(f"[Resume] Skipping completed dataset {canon}")
                continue
            row, _ = run_single_ablation(variant=args.variant, mode="scratch", dataset_arg=ds)
            records[canon] = row
            save_summary_csv(csv_path, args.variant, args.mode, records)


if __name__ == "__main__":
    main()
