"""E3 BioFusion v4.1 — Self-Contained Unified Biophysical SGRU Pipeline (Locked Final Config).

Used for:
  1. Source-domain pre-training on CHANGE-seq (`--dataset CHANGE-seq`)
  2. Controlled w/o Transfer ablation on all 7 cellular targets (`--dataset K562`, `hek`, `I1`, `I2`, `II5`, `II6`, `BE3`)

Self-contained: bundles all sequence/position LUT encoders, data loading, adaptive batch
generator, Greedy Top-3 Model Soup, Per-Fold Platt Calibration, and locked hyperparameters
directly in this file (zero dependency on `train_e3_biofusion.py`, `train_e3_biofusion_v3.py`,
or `biofusion_training_profile.json`).

Usage:
  python train_e3_biofusion_v4.py --dataset CHANGE-seq
  python train_e3_biofusion_v4.py --dataset K562
"""

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import gc
import json
import hashlib
import random
import argparse
import numpy as np
import pandas as pd
from datetime import datetime
from scipy.optimize import minimize
from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    auc,
    average_precision_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold

import tensorflow as tf
from tensorflow.keras.callbacks import Callback, ReduceLROnPlateau
import tensorflow.keras.backend as K

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))
sys.path.insert(0, CURRENT_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "Train"))

import Encoder_sgRNA_off
from biological_features import extract_features_batch, extract_position_features
from biophysical_features_v3 import BiophysicalFeatureExtractorV3, encode_biophysical_v3_fast
from MODEL_E3_BioFusion_v4 import Crispr_SGRU_BioFusion_v4


# =============================================================================
# LOCKED FINAL CONFIGURATION (Fixed Thesis Protocol — Seed 42, Median-Fold F1.5)
# =============================================================================
DATASET_DIRECTORY = "Datasets/preprocessed"
SPLIT_PROTOCOL = "classwise_holdout_stratified_fivefold"
SPLIT_SEED = 42
TRAIN_SEED = 42
NUM_FOLDS = 5
TEST_SIZE = 0.15

FEATURE_SUBSET = "clean17"  # 44 base + 17 clean biophysical = 61 dims
DROPPED_COLLINEAR_BIOPHYS = (
    "hsu_t2_clustering",
    "dg_dna_open_total",
    "ddg_rloop_distal",
)

BATCH_SIZE = 256
HARD_NEGATIVE_PER_BATCH = 16
EVAL_BATCH_SIZE = 2048
EPOCHS = 45
STEPS_PER_EPOCH_BY_DATASET = {
    "K562": 250,
    "HEK293t": 250,
    "II5": 250,
    "II6": 250,
    "I1": 250,
    "I2": 250,
    "BE3": 250,
    "CHANGE-seq": 500,
}

LEARNING_RATE = 1e-4
EARLY_STOPPING_PATIENCE = 10
EARLY_STOPPING_MIN_VAL_POS = 50
PR_MONITOR_MIN_VAL_POS = 11
SOUP_TOP_K = 3
MIN_CKPT_EPOCH = 6
SMALL_MIN_CKPT_EPOCH = 10

FLATTEN_DROPOUT_SMALL_POS = 0.30
FLATTEN_DROPOUT_LARGE_POS = 0.15
FLATTEN_DROPOUT_POS_THRESHOLD = 150
BIO_DROPOUT_SMALL_POS = 0.30
BIO_DROPOUT_LARGE_POS = 0.15
MODALITY_DROPOUT = 0.25

L2_REG = 1e-4
BIO_L2_REG = 2e-4
BIO_GATE_BIAS = -1.5
POS_BIOPHYS_GATE_BIAS = -1.5
Z_CLIP = 6.0

TVERSKY_ALPHA_FP = 0.40
TVERSKY_BETA_FN = 0.60
LABEL_SMOOTHING = 0.01

THRESHOLD_AGG = "median_fold"
THRESHOLD_BETA = 1.5


# =============================================================================
# VECTORIZED ENCODING, DATA LOADING & AUDIT UTILITIES (Inlined from v2/v3)
# =============================================================================
_SEQ_LUT = None
_SEQ_VALID = None
_POS_PROTO_LUT = None
_POS_PAM_LUT = None
_POS_VALID = None


def _get_sequence_lut():
    """Lazily build 128x128x7 uint8 lookup table directly from Encoder_sgRNA_off.Encoder."""
    global _SEQ_LUT, _SEQ_VALID
    if _SEQ_LUT is None:
        lut = np.zeros((128, 128, 7), dtype=np.uint8)
        valid = np.zeros((128, 128), dtype=bool)
        for a in ("A", "T", "G", "C", "_", "-", "N"):
            oa = ord(a)
            for b in ("A", "T", "G", "C", "_", "-"):
                ob = ord(b)
                code = Encoder_sgRNA_off.Encoder(on_seq=a, off_seq=b).on_off_code[-1]
                lut[oa, ob] = code.astype(np.uint8)
                valid[oa, ob] = True
        _SEQ_LUT = lut
        _SEQ_VALID = valid
    return _SEQ_LUT, _SEQ_VALID


def _get_position_luts():
    """Lazily build protospacer/PAM uint8 lookup tables directly from extract_position_features."""
    global _POS_PROTO_LUT, _POS_PAM_LUT, _POS_VALID
    if _POS_PROTO_LUT is None:
        proto_lut = np.zeros((128, 128, 21), dtype=np.uint8)
        pam_lut = np.zeros((128, 128, 21), dtype=np.uint8)
        valid = np.zeros((128, 128), dtype=bool)
        chars = ("A", "T", "G", "C", "_", "-", "N")
        for a in chars:
            oa = ord(a)
            for b in chars:
                ob = ord(b)
                proto_vec = extract_position_features(a + "-" * 23, b + "-" * 23)[0]
                pam_vec = extract_position_features(a, b)[23]
                proto_lut[oa, ob] = proto_vec.astype(np.uint8)
                pam_lut[oa, ob] = pam_vec.astype(np.uint8)
                valid[oa, ob] = True
        _POS_PROTO_LUT = proto_lut
        _POS_PAM_LUT = pam_lut
        _POS_VALID = valid
    return _POS_PROTO_LUT, _POS_PAM_LUT, _POS_VALID


def _iter_seq_pairs(data):
    """Extract (on_seq, off_seq) pairs from a DataFrame, ndarray, or sequence of rows."""
    if isinstance(data, pd.DataFrame):
        if len(data) == 0:
            return []
        return list(zip(data.iloc[:, 0].tolist(), data.iloc[:, 1].tolist()))
    return [(row[0], row[1]) for row in data]


def encode_sequences_uint8(data, chunk_size=50000):
    """Exact bit-for-bit Encoder_sgRNA_off encoding into compact (N, 1, 24, 7) uint8."""
    pairs = _iter_seq_pairs(data)
    n = len(pairs)
    if n == 0:
        return np.empty((0, 1, 24, 7), dtype=np.uint8)
    lut, valid = _get_sequence_lut()
    out = np.empty((n, 1, 24, 7), dtype=np.uint8)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = pairs[start:end]
        m = end - start
        on_padded = []
        off_padded = []
        can_vectorize = True
        for on_raw, off_raw in chunk:
            s0 = str(on_raw)
            s1 = str(off_raw)
            if len(s0) > 24 or len(s1) > 24 or not s0.isascii() or not s1.isascii():
                can_vectorize = False
                break
            on_padded.append("-" * (24 - len(s0)) + s0)
            off_padded.append("-" * (24 - len(s1)) + s1)
        if can_vectorize:
            on_bytes = np.frombuffer("".join(on_padded).encode("ascii"), dtype=np.uint8).reshape(m, 24)
            off_bytes = np.frombuffer("".join(off_padded).encode("ascii"), dtype=np.uint8).reshape(m, 24)
            if valid[on_bytes, off_bytes].all():
                out[start:end, 0] = lut[on_bytes, off_bytes]
                continue
        for idx, (on_raw, off_raw) in enumerate(chunk):
            en = Encoder_sgRNA_off.Encoder(on_seq=on_raw, off_seq=off_raw)
            out[start + idx, 0] = en.on_off_code.astype(np.uint8)
    return out


def encode_position_features_uint8(data, chunk_size=50000):
    """Exact bit-for-bit extract_position_features encoding into compact (N, 24, 21) uint8."""
    pairs = _iter_seq_pairs(data)
    n = len(pairs)
    if n == 0:
        return np.empty((0, 24, 21), dtype=np.uint8)
    proto_lut, pam_lut, valid = _get_position_luts()
    out = np.empty((n, 24, 21), dtype=np.uint8)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = pairs[start:end]
        m = end - start
        on_padded = []
        off_padded = []
        can_vectorize = True
        for on_raw, off_raw in chunk:
            s0 = str(on_raw).strip().upper()
            s1 = str(off_raw).strip().upper()
            if len(s0) > 24 or len(s1) > 24:
                raise ValueError("Position-wise features require sequences of at most 24 nt")
            if not s0.isascii() or not s1.isascii():
                can_vectorize = False
                break
            on_padded.append("-" * (24 - len(s0)) + s0)
            off_padded.append("-" * (24 - len(s1)) + s1)
        if can_vectorize:
            on_bytes = np.frombuffer("".join(on_padded).encode("ascii"), dtype=np.uint8).reshape(m, 24)
            off_bytes = np.frombuffer("".join(off_padded).encode("ascii"), dtype=np.uint8).reshape(m, 24)
            if valid[on_bytes, off_bytes].all():
                out[start:end, :21, :] = proto_lut[on_bytes[:, :21], off_bytes[:, :21]]
                out[start:end, 21:, :] = pam_lut[on_bytes[:, 21:], off_bytes[:, 21:]]
                out[start:end, 17:20, 20] = 1
                continue
        for idx, (on_raw, off_raw) in enumerate(chunk):
            out[start + idx] = extract_position_features(on_raw, off_raw).astype(np.uint8)
    return out


def load_data(file_path):
    """Load binary preprocessed rows without skipping or reordering observations."""
    Negative, Positive = [], []
    all_rows = []
    with open(file_path, "r", encoding="utf-8") as f:
        for row_id, line in enumerate(f):
            ll = line.strip().split(",")
            if len(ll) != 3 or ll[2] not in ("0", "1"):
                raise ValueError(f"Invalid preprocessed row {row_id + 1}: expected three columns and label 0/1")
            label_item = int(ll[2])
            row_with_id = (ll[0], ll[1], ll[2], row_id)
            all_rows.append(row_with_id)
            if label_item == 0:
                Negative.append(row_with_id)
            else:
                Positive.append(row_with_id)
    return Negative, Positive, all_rows


def count_mismatches(seq1, seq2):
    """Hard-negative pool mismatch count across first 20 columns."""
    limit = min(20, len(seq1), len(seq2))
    return sum(a != b for a, b in zip(seq1[:limit], seq2[:limit]))


def resolve_adaptive_batch_composition(batch_size, n_train_pos, hard_quota=HARD_NEGATIVE_PER_BATCH):
    """Resolve adaptive (n_pos, n_hard, n_norm) per training mini-batch."""
    batch_size = int(batch_size)
    hard_quota = int(hard_quota)
    n_pos = min(64, max(16, int(n_train_pos) // 2))
    n_hard = min(hard_quota, max(1, batch_size - n_pos - 1))
    n_norm = batch_size - n_pos - n_hard
    if n_pos < 1 or n_hard < 1 or n_norm < 1:
        raise ValueError(f"Invalid adaptive batch composition: {(n_pos, n_hard, n_norm)}")
    return n_pos, n_hard, n_norm


def resolve_flatten_dropout(
    n_train_pos,
    explicit_dropout=None,
    small_pos_dropout=FLATTEN_DROPOUT_SMALL_POS,
    large_pos_dropout=FLATTEN_DROPOUT_LARGE_POS,
    pos_threshold=FLATTEN_DROPOUT_POS_THRESHOLD,
):
    """Resolve Dropout rate adaptively from fold positive count."""
    if explicit_dropout is not None:
        return float(explicit_dropout)
    return float(
        small_pos_dropout if int(n_train_pos) < int(pos_threshold) else large_pos_dropout
    )


def compute_file_hash(file_path, algorithm="md5"):
    """Hash file for reproducibility."""
    hasher = hashlib.new(algorithm)
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_split_hash(data_array):
    """Hash split IDs."""
    source_ids = [row[3] for row in data_array]
    return hashlib.md5(str(sorted(source_ids)).encode()).hexdigest()[:16]


def get_model_weights_hash(model):
    """Get hash of model weights for init verification."""
    weights = model.get_weights()
    combined = np.concatenate([w.flatten() for w in weights])
    return hashlib.md5(combined.tobytes()).hexdigest()


def find_optimal_fbeta_threshold(y_true, y_probs, beta=THRESHOLD_BETA):
    """Select the F_beta-optimal max-margin midpoint threshold on validation OOF only."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_probs = np.asarray(y_probs, dtype=np.float64)
    beta = float(beta)
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be finite and positive, got {beta!r}")
    if y_true.ndim != 1 or y_probs.shape != y_true.shape or not len(y_true):
        raise ValueError("Expected nonempty, equally sized label and probability vectors")
    if not np.isin(y_true, [0, 1]).all() or not np.isfinite(y_probs).all():
        raise ValueError("Expected binary labels and finite probabilities")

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

    b2 = beta * beta
    denom = (1.0 + b2) * tp + b2 * fn + fp
    scores = np.divide((1.0 + b2) * tp, denom, out=np.zeros_like(denom), where=denom > 0.0)

    best_score = float(np.max(scores)) if len(scores) else 0.0
    if best_score <= 0.0:
        best_idx = 0
    else:
        best_idx = int(np.flatnonzero(scores == best_score)[0])

    upper = float(unique_probs[best_idx])
    lower = float(unique_probs[best_idx - 1]) if best_idx > 0 else 0.0
    threshold = 0.5 * (lower + upper)
    if best_idx > 0 and threshold <= lower:
        threshold = upper
    return float(threshold), best_score


def positive_probability(model_output):
    """Extract the positive-class score from (N, 1) sigmoid output."""
    output = np.asarray(model_output)
    if output.ndim == 2 and output.shape[1] == 1:
        return output[:, 0].astype(np.float64)
    raise ValueError(f"E3 BioFusion expects output shape (N, 1), got {output.shape}")


def compute_metrics(y_true, probabilities, threshold):
    """Score locked predictions; never select a threshold here."""
    predicted = (probabilities >= threshold).astype(int)
    metrics = {}
    if len(np.unique(y_true)) == 2:
        fpr, tpr, _ = roc_curve(y_true, probabilities)
        metrics["AUROC"] = float(auc(fpr, tpr))
        precision, recall, _ = precision_recall_curve(y_true, probabilities)
        metrics["PRAUC"] = float(auc(recall, precision))
    else:
        metrics.update(AUROC=float("nan"), PRAUC=float("nan"))
    metrics.update(
        F1=float(f1_score(y_true, predicted, zero_division=0)),
        Precision=float(precision_score(y_true, predicted, zero_division=0)),
        Recall=float(recall_score(y_true, predicted, zero_division=0)),
        MCC=float(matthews_corrcoef(y_true, predicted)),
    )
    for name, true_label, predicted_label in [("TP", 1, 1), ("FN", 1, 0), ("FP", 0, 1), ("TN", 0, 0)]:
        metrics[name] = int(np.sum((y_true == true_label) & (predicted == predicted_label)))
    return metrics


def transform_and_clip_bio(scaler, raw_bio, z_clip=Z_CLIP):
    """Apply Train-fitted StandardScaler and symmetric z-score clipping."""
    scaled = scaler.transform(raw_bio)
    if z_clip is not None and z_clip > 0.0:
        scaled = np.clip(scaled, -float(z_clip), float(z_clip))
    return scaled.astype(np.float32, copy=False)


class BioFusionV3Generator:
    """Memory-compact adaptive batch generator with exact draw order (pos -> hard -> norm)."""

    def __init__(
        self,
        pos_enc, pos_bio, pos_pbin, pos_pbio,
        hard_enc, hard_bio, hard_pbin, hard_pbio,
        norm_enc, norm_bio, norm_pbin, norm_pbio,
        batch_size=BATCH_SIZE,
        steps_per_epoch=250,
        seed=TRAIN_SEED,
        n_pos=64,
        n_hard=HARD_NEGATIVE_PER_BATCH,
        include_pos_biophys=True,
    ):
        self.pos_enc, self.pos_bio, self.pos_pbin, self.pos_pbio = pos_enc, pos_bio, pos_pbin, pos_pbio
        self.hard_enc = hard_enc if len(hard_enc) > 0 else norm_enc
        self.hard_bio = hard_bio if len(hard_enc) > 0 else norm_bio
        self.hard_pbin = hard_pbin if len(hard_enc) > 0 else norm_pbin
        self.hard_pbio = hard_pbio if (include_pos_biophys and len(hard_enc) > 0) else norm_pbio
        self.norm_enc, self.norm_bio, self.norm_pbin, self.norm_pbio = norm_enc, norm_bio, norm_pbin, norm_pbio
        self.batch_size = int(batch_size)
        self.steps_per_epoch = int(steps_per_epoch)
        self.n_pos = int(n_pos)
        self.n_hard = int(n_hard)
        self.n_norm = self.batch_size - self.n_pos - self.n_hard
        self.include_pos_biophys = bool(include_pos_biophys)
        if self.n_pos < 1 or self.n_hard < 1 or self.n_norm < 1:
            raise ValueError(f"Invalid batch composition: pos={self.n_pos}, hard={self.n_hard}, norm={self.n_norm}")
        self.rng = np.random.RandomState(seed)

    def flow(self):
        y_template = np.array(
            [1] * self.n_pos + [0] * (self.n_hard + self.n_norm),
            dtype=np.float32,
        ).reshape(-1, 1)
        while True:
            for _ in range(self.steps_per_epoch):
                pos_idx = self.rng.choice(len(self.pos_enc), self.n_pos, replace=True)
                hard_idx = self.rng.choice(len(self.hard_enc), self.n_hard, replace=True)
                norm_idx = self.rng.choice(len(self.norm_enc), self.n_norm, replace=True)

                X_seq = np.concatenate(
                    [self.pos_enc[pos_idx], self.hard_enc[hard_idx], self.norm_enc[norm_idx]], axis=0
                ).astype(np.float32, copy=False)
                X_bio = np.concatenate(
                    [self.pos_bio[pos_idx], self.hard_bio[hard_idx], self.norm_bio[norm_idx]], axis=0
                ).astype(np.float32, copy=False)
                X_pbase = np.concatenate(
                    [self.pos_pbin[pos_idx], self.hard_pbin[hard_idx], self.norm_pbin[norm_idx]], axis=0
                ).astype(np.float32, copy=False)

                p = self.rng.permutation(self.batch_size)
                if self.include_pos_biophys:
                    X_pbio = np.concatenate(
                        [self.pos_pbio[pos_idx], self.hard_pbio[hard_idx], self.norm_pbio[norm_idx]], axis=0
                    ).astype(np.float32, copy=False)
                    yield (X_seq[p], X_bio[p], X_pbase[p], X_pbio[p]), y_template[p]
                else:
                    yield (X_seq[p], X_bio[p], X_pbase[p]), y_template[p]


# =============================================================================
# PLATT CALIBRATION, GREEDY MODEL SOUP & ENSEMBLE SCORING
# =============================================================================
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


def resolve_v4_bio20_subset(all_feature_names, subset_name=FEATURE_SUBSET):
    """Return (selected_bio20_indices, combined_feature_names) for clean17 (61d)."""
    base_44 = list(all_feature_names[:44])
    bio_20 = list(all_feature_names[44:])
    if subset_name == "full20":
        return list(range(len(bio_20))), base_44 + bio_20
    if subset_name == "clean17":
        dropped = set(DROPPED_COLLINEAR_BIOPHYS)
        idx = [i for i, name in enumerate(bio_20) if name not in dropped]
        return idx, base_44 + [bio_20[i] for i in idx]
    raise ValueError(f"Unsupported feature_subset={subset_name!r}")


def _eval_full_val_metrics(y_true, probs, alpha_fp=TVERSKY_ALPHA_FP, beta_fn=TVERSKY_BETA_FN, eps=1e-7):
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
    """Single-pass full-fold validation logger + in-memory Top-3 Greedy Model Soup selector."""

    def __init__(
        self,
        inputs,
        labels,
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


def predict_ensemble_v4(
    fold_artifacts,
    sequence,
    raw_bio,
    pos_base,
    pos_biophys,
    learning_rate=LEARNING_RATE,
    eval_batch_size=EVAL_BATCH_SIZE,
    l2_reg=L2_REG,
    bio_l2_reg=BIO_L2_REG,
    bio_gate_bias=BIO_GATE_BIAS,
    pos_biophys_gate_bias=POS_BIOPHYS_GATE_BIAS,
    modality_dropout=MODALITY_DROPOUT,
    tversky_alpha_fp=TVERSKY_ALPHA_FP,
    tversky_beta_fn=TVERSKY_BETA_FN,
    label_smoothing=LABEL_SMOOTHING,
    z_clip=Z_CLIP,
):
    """Run five-checkpoint Per-Fold Platt + Calibrated Logit-Mean inference on Test data."""
    if len(fold_artifacts) != NUM_FOLDS:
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
    return sigmoid_np(fold_logit_mat.mean(axis=1)), fold_cal_mat.mean(axis=1), fold_cal_mat, fold_raw_mat


def score_ensemble_rows_v4(fold_artifacts, raw_rows, extractor_v3, bio20_indices, **kwargs):
    """Encode held-out Test rows and run the 5-checkpoint BioFusion v4.1 ensemble."""
    seq = encode_sequences_uint8(raw_rows).astype(np.float32)
    pbase = encode_position_features_uint8(raw_rows).astype(np.float32)
    base_44 = extract_features_batch(raw_rows, extractor=extractor_v3.base_extractor)
    bio_20, pbio_f16 = encode_biophysical_v3_fast(raw_rows)
    raw_bio = np.concatenate([base_44, bio_20[:, bio20_indices]], axis=1).astype(np.float32)
    pbio = pbio_f16.astype(np.float32)
    del pbio_f16, base_44, bio_20
    return predict_ensemble_v4(fold_artifacts, seq, raw_bio, pbase, pbio, **kwargs)


# =============================================================================
# MAIN ENTRY POINT (Locked Final Hyperparameters — Only --dataset Needed)
# =============================================================================
def run_dataset(dataset_arg):
    data_name = "hek" if dataset_arg.lower() in ("hek", "hek293t") else dataset_arg
    canonical_name = "HEK293t" if data_name == "hek" else data_name
    steps_per_epoch = STEPS_PER_EPOCH_BY_DATASET[canonical_name]

    file_path = os.path.abspath(os.path.join(BASE_DIR, DATASET_DIRECTORY, f"{canonical_name}.csv"))
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Preprocessed dataset not found: {file_path}")
    preprocessing_metadata_path = os.path.splitext(file_path)[0] + ".json"
    if not os.path.isfile(preprocessing_metadata_path):
        raise FileNotFoundError(f"Preprocessing metadata not found: {preprocessing_metadata_path}")
    with open(preprocessing_metadata_path, "r", encoding="utf-8") as meta_handle:
        preprocessing_metadata = json.load(meta_handle)

    dataset_file_hash = compute_file_hash(file_path)
    preprocessing_metadata_hash = compute_file_hash(preprocessing_metadata_path)

    Negative, Positive, _ = load_data(file_path)
    total_neg, total_pos = len(Negative), len(Positive)
    if total_neg < 2 or total_pos < 2:
        raise ValueError("Dataset must contain at least two positive and two negative rows")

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

    skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    fold_splits = list(skf.split(Train_Pool, train_pool_y))

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(BASE_DIR, "weights", f"{data_name}_E3_biophys_v4_1_ensemble_{run_id}")
    save_dir_model = os.path.join(run_dir, "biofusion_v4")
    history_dir = os.path.join(run_dir, "history")
    features_dir = os.path.join(run_dir, "features")
    predictions_dir = os.path.join(run_dir, "predictions")
    for d in (run_dir, save_dir_model, history_dir, features_dir, predictions_dir):
        os.makedirs(d, exist_ok=True)

    extractor_v3 = BiophysicalFeatureExtractorV3(indel_mode="gap-base", pam_mode="first", include_gc=True)
    bio20_indices, feature_names = resolve_v4_bio20_subset(extractor_v3.get_feature_names(), FEATURE_SUBSET)
    feature_dim = len(feature_names)

    print(f"\n{'='*78}")
    print(f"E3 — BIOFUSION-SGRU v4.1 (LOCKED CONFIG | {canonical_name})")
    print(f"Dataset: {file_path} ({total_pos:,} Pos | {total_neg:,} Neg)")
    print(f"Budget : {EPOCHS} ep x {steps_per_epoch} steps (batch={BATCH_SIZE}, lr={LEARNING_RATE:g}, seed={SPLIT_SEED})")
    print(f"Calib  : Per-Fold Platt + Logit-Mean | Locked Th: {THRESHOLD_AGG}(F{THRESHOLD_BETA:g})")
    print(f"Output : {run_dir}")
    print(f"{'='*78}\n")

    config = {
        "pipeline_version": "e3_biofusion_v4_1_unified",
        "arch": "unified_v4_1",
        "feature_subset": FEATURE_SUBSET,
        "dropped_collinear_features": list(DROPPED_COLLINEAR_BIOPHYS),
        "dataset": data_name,
        "input_file": file_path,
        "preprocessing_metadata_file": os.path.abspath(preprocessing_metadata_path),
        "preprocessing_metadata_hash": preprocessing_metadata_hash,
        "preprocessing_version": preprocessing_metadata.get("preprocessing_version", "unknown"),
        "dataset_file_hash": dataset_file_hash,
        "train_pool_neg_hash": train_pool_neg_hash,
        "test_neg_hash": test_neg_hash,
        "train_pool_pos_hash": train_pool_pos_hash,
        "test_pos_hash": test_pos_hash,
        "feature_dim": feature_dim,
        "bio_z_clip": Z_CLIP,
        "feature_names": feature_names,
        "run_id": run_id,
        "total_pos": total_pos,
        "total_neg": total_neg,
        "test_size": TEST_SIZE,
        "num_folds": NUM_FOLDS,
        "batch_size": BATCH_SIZE,
        "steps_per_epoch": steps_per_epoch,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "modality_dropout": MODALITY_DROPOUT,
        "l2_reg": L2_REG,
        "bio_l2_reg": BIO_L2_REG,
        "tversky_alpha_fp": TVERSKY_ALPHA_FP,
        "tversky_beta_fn": TVERSKY_BETA_FN,
        "label_smoothing": LABEL_SMOOTHING,
        "soup_top_k": SOUP_TOP_K,
        "pr_monitor_min_val_pos": PR_MONITOR_MIN_VAL_POS,
        "threshold_aggregation": THRESHOLD_AGG,
        "threshold_beta": THRESHOLD_BETA,
        "split_seed": SPLIT_SEED,
        "train_seed_base": TRAIN_SEED,
        "fold_batch_composition": {},
        "fold_epochs_run": {},
        "fold_flatten_dropout": {},
        "fold_bio_dropout": {},
        "init_hashes": {},
        "best_selections": {},
        "status": "running",
    }

    start_time = datetime.now()
    print(f"Pre-encoding {len(Train_Pool):,} development rows once...")
    Train_Pool_enc = encode_sequences_uint8(Train_Pool)
    Train_Pool_pbin = encode_position_features_uint8(Train_Pool)
    base_44_pool = extract_features_batch(Train_Pool, extractor=extractor_v3.base_extractor)
    bio_20_pool, Train_Pool_pbio = encode_biophysical_v3_fast(Train_Pool)
    Train_Pool_bio_raw = np.concatenate([base_44_pool, bio_20_pool[:, bio20_indices]], axis=1).astype(np.float32)
    del base_44_pool, bio_20_pool
    gc.collect()

    results_folds = []
    oof_frames = []
    fold_artifacts = []

    for fold, (train_idx, val_idx) in enumerate(fold_splits):
        fold_seed = TRAIN_SEED + fold * 100
        print(f"\n{'='*72}\nFold {fold + 1}/{NUM_FOLDS} | Seed={fold_seed}\n{'='*72}")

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

        config["fold_batch_composition"][f"fold_{fold + 1}"] = {
            "n_pos": n_pos_batch, "n_hard": n_hard_batch, "n_norm": n_norm_batch,
        }
        config["fold_flatten_dropout"][f"fold_{fold + 1}"] = fold_fdrop
        config["fold_bio_dropout"][f"fold_{fold + 1}"] = fold_bdrop

        Xval_enc = Train_Pool_enc[val_idx].astype(np.float32)
        Xval_pbase = Train_Pool_pbin[val_idx].astype(np.float32)
        Xval_pbio = Train_Pool_pbio[val_idx].astype(np.float32)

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
        Train_Pos_bio = transform_and_clip_bio(scaler, Train_Pos_bio_raw, z_clip=Z_CLIP)
        Neg_Hard_bio = (
            transform_and_clip_bio(scaler, Neg_Hard_bio_raw, z_clip=Z_CLIP)
            if len(Neg_Hard_bio_raw) > 0 else Train_Pos_bio[:0]
        )
        Neg_Norm_bio = transform_and_clip_bio(scaler, Neg_Norm_bio_raw, z_clip=Z_CLIP)
        Xval_bio = transform_and_clip_bio(scaler, Xval_bio_raw, z_clip=Z_CLIP)

        scaler_path = os.path.join(features_dir, f"fold{fold + 1}_feature_stats.json")
        with open(scaler_path, "w", encoding="utf-8") as f:
            json.dump(
                {"mean": scaler.mean_.tolist(), "std": scaler.scale_.tolist(), "z_clip": Z_CLIP, "feature_names": feature_names},
                f, indent=2,
            )

        random.seed(fold_seed)
        np.random.seed(fold_seed)
        tf.random.set_seed(fold_seed)

        model_v4 = Crispr_SGRU_BioFusion_v4(
            bio_feature_dim=feature_dim,
            base_position_dim=21,
            biophys_position_dim=5,
            learning_rate=LEARNING_RATE,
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
        use_pr_monitor = val_pos_count >= PR_MONITOR_MIN_VAL_POS
        fold_monitor = "val_pr_auc" if use_pr_monitor else "val_full_loss"
        fold_mode = "max" if use_pr_monitor else "min"
        fold_min_ep = MIN_CKPT_EPOCH if use_pr_monitor else SMALL_MIN_CKPT_EPOCH
        rlr_patience = 5 if use_pr_monitor else 4

        soup_cb = ValidationPRAndGreedySoup(
            val_inputs, Val_y,
            batch_size=EVAL_BATCH_SIZE, top_k=SOUP_TOP_K,
            min_ckpt_epoch=fold_min_ep, monitor=fold_monitor,
            alpha_fp=TVERSKY_ALPHA_FP, beta_fn=TVERSKY_BETA_FN,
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
                    patience=EARLY_STOPPING_PATIENCE,
                    restore_best_weights=False, verbose=1,
                )
            )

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
        thresh_val, _ = find_optimal_fbeta_threshold(Val_y, val_probs, beta=THRESHOLD_BETA)
        val_metrics = compute_metrics(Val_y, val_probs, thresh_val)
        print(
            f"Greedy Soup epochs={soup_info['selected_epochs']} | "
            f"Val PR={val_metrics['PRAUC']:.4f} F1={val_metrics['F1']:.4f} "
            f"P={val_metrics['Precision']:.4f} R={val_metrics['Recall']:.4f} MCC={val_metrics['MCC']:.4f}"
        )

        results_folds.append({
            "Fold": f"Fold_{fold + 1}", "split": "val", "Best_Epoch": soup_info["best_epoch"],
            "Soup_Epochs": ",".join(str(e) for e in soup_info["selected_epochs"]),
            "Threshold": thresh_val, "AUROC": val_metrics["AUROC"], "PRAUC": val_metrics["PRAUC"],
            "F1": val_metrics["F1"], "Precision": val_metrics["Precision"],
            "Recall": val_metrics["Recall"], "MCC": val_metrics["MCC"],
        })
        oof_frames.append(pd.DataFrame({
            "source_id": val_source_ids, "fold": fold + 1, "y_true": Val_y, "y_prob": val_probs,
        }))
        fold_artifacts.append({
            "weights_path": weight_path, "scaler_path": scaler_path,
            "flatten_dropout": fold_fdrop, "bio_dropout": fold_bdrop,
        })
        config["best_selections"][f"fold_{fold + 1}"] = {
            "monitor": soup_info["monitor"], "best_epoch": soup_info["best_epoch"],
            "soup_epochs": soup_info["selected_epochs"], "val_pr_auc": soup_info["val_pr_auc"],
            "val_full_loss": soup_info["val_full_loss"],
        }

        del model_v4, gen, callbacks, soup_cb, history, Xval_enc, Xval_pbase, Xval_pbio, Xval_bio, Xval_bio_raw, val_inputs, val_probs
        del Train_Pos_bio, Neg_Hard_bio, Neg_Norm_bio, Train_Pos_bio_raw, Neg_Hard_bio_raw, Neg_Norm_bio_raw, scaler
        K.clear_session()
        gc.collect()
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

    del Train_Pool_enc, Train_Pool_pbin, Train_Pool_pbio, Train_Pool_bio_raw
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
    for fold_id in range(1, NUM_FOLDS + 1):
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

    oof.to_csv(os.path.join(predictions_dir, "biofusion_v4_oof_val.csv"), index=False)
    print(f"\nOOF Platt complete | OOF AP={oof_ap:.4f} | LOCKED ({THRESHOLD_AGG} F{THRESHOLD_BETA:g})={ensemble_threshold:.6f}")

    # Single-Pass 5-Fold Calibrated Logit-Mean Evaluation on Fixed 15% Test
    test_probs, test_arith_probs, test_fold_cal, test_fold_raw = score_ensemble_rows_v4(
        fold_artifacts, Xtest_raw, extractor_v3, bio20_indices
    )
    y_test_gt = Xtest_raw[:, 2].astype(int)
    test_metrics = compute_metrics(y_test_gt, test_probs, ensemble_threshold)

    pd.DataFrame({
        "source_id": test_source_ids, "y_true": y_test_gt, "y_prob": test_probs,
        "y_pred": (test_probs >= ensemble_threshold).astype(int),
    }).to_csv(os.path.join(predictions_dir, "ensemble_biofusion_v4_test.csv"), index=False)

    fold_df_dict = {"source_id": test_source_ids, "y_true": y_test_gt}
    for i in range(test_fold_cal.shape[1]):
        fold_df_dict[f"fold{i + 1}_prob"] = test_fold_cal[:, i]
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

    config.update({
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

    print(f"\nBioFusion-SGRU v4.1 ({canonical_name}) Summary:")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nSaved: {run_dir}\nTotal time: {datetime.now() - start_time}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="BioFusion-SGRU v4.1 (Locked Config — CHANGE-seq Pre-training & w/o Transfer Ablation)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["II5", "II6", "K562", "BE3", "hek", "HEK293t", "I1", "I2", "CHANGE-seq"],
        help="Dataset to train on",
    )
    args = parser.parse_args(argv)
    run_dataset(args.dataset)


if __name__ == "__main__":
    main()
