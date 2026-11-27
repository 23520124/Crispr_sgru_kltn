"""E3 BioFusion v2 — Unified main training pipeline (5-fold CV + 5-checkpoint Test ensemble).

Reads the unified cleaned datasets from Datasets/preprocessed/ and applies:
- Fast exact LUT sequence/position encoding in compact uint8, pre-encoded once
  across all five folds before per-fold Train-only StandardScaler fitting.
- Single-pass full-fold validation (val_full_loss) at eval_batch_size=2048
  for checkpointing, ReduceLROnPlateau (patience=4), and EarlyStopping (patience=9).
- Adaptive per-batch positive quota: n_pos = min(64, max(16, N_train_pos // 2)),
  n_hard = 16, n_norm = 256 - n_pos - 16.
- Adaptive post-Flatten Dropout (0.30 when N_train_pos < 150; 0.15 when >= 150)
  plus L2 weight decay (1e-4) on Dense classifier and biological projection layers.
- OOF 1-parameter temperature scaling (eps_low=1e-30 rank-preserving) locked
  strictly before Test evaluation.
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
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    roc_curve, precision_recall_curve, auc, average_precision_score,
    matthews_corrcoef, precision_score, recall_score, f1_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold

import tensorflow as tf
from tensorflow.keras.callbacks import Callback, ReduceLROnPlateau, ModelCheckpoint
import tensorflow.keras.backend as K

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
possible_roots = [
    CURRENT_DIR,
    os.path.abspath(os.path.join(CURRENT_DIR, "..")),
    os.path.abspath(os.path.join(CURRENT_DIR, "../..")),
    os.path.abspath(os.path.join(CURRENT_DIR, "../../..")),
]

BASE_DIR = None
for root_candidate in possible_roots:
    if os.path.exists(os.path.join(root_candidate, "Datasets")):
        BASE_DIR = root_candidate
        break

if BASE_DIR is None:
    BASE_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))

print(f"-> BASE_DIR: {BASE_DIR}")
sys.path.append(CURRENT_DIR)
sys.path.append(os.path.join(BASE_DIR, "Train"))
sys.path.append(os.path.join(BASE_DIR, "Train", "Model Train"))

try:
    import Encoder_sgRNA_off
except ImportError:
    sys.path.append(os.path.abspath("."))
    import Encoder_sgRNA_off

from biological_features import (
    BiologicalFeatureExtractor,
    extract_features_batch,
    extract_position_features,
)
from MODEL_E3_BioFusion import Crispr_SGRU_BioFusion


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


def encoding(data):
    """Encode sequences for P12 (fast exact LUT path; returns shape (N, 24, 7))."""
    return encode_sequences_uint8(data)[:, 0, :, :]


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


def resolve_adaptive_batch_composition(batch_size, n_train_pos, hard_quota=16):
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
    n_train_pos, explicit_dropout=None,
    small_pos_dropout=0.30, large_pos_dropout=0.15, pos_threshold=150,
):
    """Resolve post-Flatten Dropout rate adaptively from fold positive count."""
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


def find_optimal_fbeta_threshold(y_true, y_probs, beta=1.0):
    """Select the F_beta-optimal probability threshold on validation only.

    For the lowest-threshold max-F_beta operating point u[i], every threshold in
    (u[i-1], u[i]] yields identical predictions and identical F_beta under p >= th.
    Returning the symmetric midpoint 0.5 * (u[i-1] + u[i]) maximizes the
    classification margin while preserving the exact OOF F_beta score.
    """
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


def find_optimal_f1_threshold(y_true, y_probs):
    """Select the F1-optimal probability threshold on validation only (beta=1.0)."""
    return find_optimal_fbeta_threshold(y_true, y_probs, beta=1.0)


def positive_probability(model_output):
    """Extract the positive-class score without flattening class outputs."""
    output = np.asarray(model_output)
    if output.ndim == 2 and output.shape[1] == 1:
        return output[:, 0].astype(np.float64)
    raise ValueError(f"E3 BioFusion expects output shape (N, 1), got {output.shape}")


def compute_full_bce_dice_loss(
    y_true, y_probs, bce_weight=0.5, dice_weight=0.5, alpha=0.7, beta=2.0, eps=1e-7,
):
    """Evaluate BCEDiceLoss once over an entire split (avoids empty-batch Dice)."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.asarray(y_probs, dtype=np.float64).reshape(-1)
    if y.shape != p.shape or not len(y):
        raise ValueError("Expected nonempty, equally sized label and probability vectors")
    p_clip = np.clip(p, eps, 1.0 - eps)
    loss_bce = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))
    tp = float(np.sum(y * p))
    fp = float(np.sum((1.0 - y) * p))
    fn = float(np.sum(y * (1.0 - p)))
    denominator = 2.0 * alpha * tp + beta * fp + beta * fn + eps
    loss_dice = float(1.0 - (2.0 * tp + eps) / denominator)
    total = float(bce_weight * loss_bce + dice_weight * loss_dice)
    return total, loss_bce, loss_dice


def probabilities_to_logits(probs, eps_low=1e-7, eps_high=1e-7):
    """Convert probabilities to numerically safe logits."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps_low, 1.0 - eps_high)
    return np.log(p / (1.0 - p))


def apply_temperature(probs, temperature, eps_low=1e-30, eps_high=1e-7):
    """Scale probability logits by 1 / temperature; identity when temperature is None.

    Uses eps_low=1e-30 and a wide logit range so small float32 probabilities
    preserve their exact rank ordering (no AUROC ties).
    """
    arr = np.asarray(probs, dtype=np.float64)
    if temperature is None:
        return arr
    temp = float(temperature)
    if not np.isfinite(temp) or temp <= 0:
        raise ValueError(f"Temperature must be finite and positive, got {temperature!r}")
    if temp == 1.0:
        return arr
    z = probabilities_to_logits(arr, eps_low=eps_low, eps_high=eps_high) / temp
    z_clip = np.clip(z, -500.0, 500.0)
    return np.where(
        z_clip >= 0.0,
        1.0 / (1.0 + np.exp(-z_clip)),
        np.exp(z_clip) / (1.0 + np.exp(z_clip)),
    )


def fit_oof_temperature(y_true, y_probs, eps=1e-7, bounds=(0.05, 25.0)):
    """Fit 1-parameter temperature scaling strictly on OOF logits via NLL."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    z = probabilities_to_logits(y_probs, eps_low=eps, eps_high=eps).reshape(-1)
    if y.shape != z.shape or not len(y):
        raise ValueError("Expected nonempty, equally sized OOF labels and probabilities")

    def nll(temp):
        scaled = z / temp
        return float(np.mean(np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))))

    nll_raw = nll(1.0)
    result = minimize_scalar(nll, bounds=bounds, method="bounded")
    temp_opt = float(result.x)
    nll_cal = float(result.fun)
    if not np.isfinite(temp_opt) or temp_opt <= 0 or nll_cal > nll_raw:
        return 1.0, nll_raw, nll_raw
    return temp_opt, nll_raw, nll_cal


class ValidationFullBCEDiceLoss(Callback):
    """Log full-fold BCEDiceLoss once over all validation rows at epoch end."""

    def __init__(self, inputs, labels, batch_size=2048):
        super().__init__()
        self.inputs = inputs
        self.labels = np.asarray(labels, dtype=np.float64)
        self.batch_size = int(batch_size)

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            return
        scores = positive_probability(
            self.model.predict(self.inputs, batch_size=self.batch_size, verbose=0)
        )
        total_loss, bce_loss, dice_loss = compute_full_bce_dice_loss(self.labels, scores)
        logs["val_full_loss"] = total_loss
        logs["val_full_bce"] = bce_loss
        logs["val_full_dice"] = dice_loss


class BioFusionGenerator:
    """Generator yielding sequence, global biology, and position-wise mini-batches."""

    def __init__(
        self, pos_enc, pos_bio, pos_position,
        bio_hard_enc, bio_hard_bio, bio_hard_position,
        normal_enc, normal_bio, normal_position,
        batch_size=256, steps_per_epoch=250, seed=42,
        n_pos=64, n_hard=16,
    ):
        batch_size = int(batch_size)
        n_pos = int(n_pos)
        n_hard = int(n_hard)
        n_norm = batch_size - n_pos - n_hard
        if batch_size < 3 or n_pos < 1 or n_hard < 1 or n_norm < 1:
            raise ValueError(
                f"Invalid batch composition for batch_size={batch_size}: "
                f"n_pos={n_pos}, n_hard={n_hard}, n_norm={n_norm}"
            )
        self.pos_enc = pos_enc
        self.pos_bio = pos_bio
        self.pos_position = pos_position
        self.bio_hard_enc = bio_hard_enc if len(bio_hard_enc) > 0 else normal_enc
        self.bio_hard_bio = bio_hard_bio if len(bio_hard_bio) > 0 else normal_bio
        self.bio_hard_position = bio_hard_position if len(bio_hard_position) > 0 else normal_position
        self.normal_enc = normal_enc
        self.normal_bio = normal_bio
        self.normal_position = normal_position
        if len(self.normal_enc) == 0:
            self.normal_enc = self.bio_hard_enc
            self.normal_bio = self.bio_hard_bio
            self.normal_position = self.bio_hard_position
        if len(self.pos_enc) == 0 or len(self.bio_hard_enc) == 0 or len(self.normal_enc) == 0:
            raise ValueError("Training fold must contain positive and negative samples")
        self.batch_size = batch_size
        self.steps_per_epoch = steps_per_epoch
        self.n_pos = n_pos
        self.n_hard = n_hard
        self.n_norm = n_norm
        self.rng = np.random.RandomState(seed)

    def flow(self):
        y_template = np.array(
            [1] * self.n_pos + [0] * (self.n_hard + self.n_norm),
            dtype=np.float32,
        ).reshape(-1, 1)
        while True:
            for _ in range(self.steps_per_epoch):
                pos_idx = self.rng.choice(len(self.pos_enc), self.n_pos, replace=True)
                hard_idx = self.rng.choice(len(self.bio_hard_enc), self.n_hard, replace=True)
                norm_idx = self.rng.choice(len(self.normal_enc), self.n_norm, replace=True)
                X_seq = np.concatenate(
                    [self.pos_enc[pos_idx], self.bio_hard_enc[hard_idx], self.normal_enc[norm_idx]],
                    axis=0,
                ).astype(np.float32, copy=False)
                X_bio = np.concatenate(
                    [self.pos_bio[pos_idx], self.bio_hard_bio[hard_idx], self.normal_bio[norm_idx]],
                    axis=0,
                ).astype(np.float32, copy=False)
                X_position = np.concatenate(
                    [self.pos_position[pos_idx], self.bio_hard_position[hard_idx], self.normal_position[norm_idx]],
                    axis=0,
                ).astype(np.float32, copy=False)
                p = self.rng.permutation(self.batch_size)
                yield (X_seq[p], X_bio[p], X_position[p]), y_template[p]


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


def predict_ensemble(
    fold_artifacts, sequence, raw_bio, position, learning_rate=1e-4,
    temperature=None, return_fold_probs=False, eval_batch_size=2048,
    l2_reg=1e-4,
):
    """Average five best-checkpoint OOF-temperature-calibrated probabilities.

    Reuses a single compiled Keras model across folds whenever flatten_dropout
    matches, avoiding repeated graph construction and tf.function retracing.
    """
    if len(fold_artifacts) != 5:
        raise ValueError("Ensemble requires all five fold checkpoints")
    for artifact in fold_artifacts:
        for key in ("weights_path", "scaler_path"):
            if not os.path.isfile(artifact[key]):
                raise FileNotFoundError(artifact[key])
    probability_sum = np.zeros(len(sequence), dtype=np.float64)
    fold_probs_list = [] if return_fold_probs else None
    K.clear_session()
    model = None
    current_fdrop = None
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
            scaled_bio = scaler.transform(raw_bio)
            fold_fdrop = float(artifact.get("flatten_dropout", 0.0))
            if model is None or fold_fdrop != current_fdrop:
                if model is not None:
                    del model
                    K.clear_session()
                model = Crispr_SGRU_BioFusion(
                    bio_feature_dim=raw_bio.shape[1],
                    position_feature_dim=position.shape[2],
                    learning_rate=learning_rate,
                    flatten_dropout=fold_fdrop,
                    l2_reg=l2_reg,
                )
                current_fdrop = fold_fdrop
            try:
                model.load_weights(artifact["weights_path"])
                output = model.predict(
                    (sequence, scaled_bio, position),
                    batch_size=int(eval_batch_size),
                    verbose=0,
                )
                probabilities = apply_temperature(positive_probability(output), temperature)
                if probabilities.shape != probability_sum.shape or not np.isfinite(probabilities).all():
                    raise RuntimeError(f"Invalid ensemble probabilities for fold {fold_number}")
                probability_sum += probabilities
                if return_fold_probs:
                    fold_probs_list.append(probabilities)
            finally:
                del scaled_bio
    finally:
        if model is not None:
            del model
        K.clear_session()
        gc.collect()
    mean_probs = probability_sum / len(fold_artifacts)
    if return_fold_probs:
        return mean_probs, np.column_stack(fold_probs_list)
    return mean_probs


def score_ensemble_rows(
    fold_artifacts, rows, extractor, learning_rate,
    temperature=None, return_fold_probs=False, eval_batch_size=2048,
    l2_reg=1e-4,
):
    """Encode held-out rows and evaluate the five-checkpoint probability ensemble."""
    sequence = encode_sequences_uint8(rows).astype("float32")
    raw_bio = extract_features_batch(rows, extractor=extractor)
    position = encode_position_features_uint8(rows).astype("float32")
    return predict_ensemble(
        fold_artifacts, sequence, raw_bio, position, learning_rate,
        temperature=temperature, return_fold_probs=return_fold_probs,
        eval_batch_size=eval_batch_size, l2_reg=l2_reg,
    )


def main(argv=None):
    training_profile_path = os.path.join(CURRENT_DIR, "biofusion_training_profile.json")
    with open(training_profile_path, encoding="utf-8") as handle:
        training_profile = json.load(handle)

    split_protocol = training_profile["split_protocol"]
    if split_protocol != "classwise_holdout_stratified_fivefold":
        raise ValueError(f"Unsupported split protocol: {split_protocol}")

    default_eval_batch_size = int(training_profile.get("eval_batch_size", 2048))
    default_l2_reg = float(training_profile.get("l2_reg", 1e-4))
    default_es_patience = int(training_profile.get("early_stopping_patience", 9))
    es_min_val_pos = int(training_profile.get("early_stopping_min_val_pos", 50))
    hard_quota = int(training_profile.get("hard_negative_per_batch", 16))
    fdrop_small = float(training_profile.get("flatten_dropout_small_pos", 0.30))
    fdrop_large = float(training_profile.get("flatten_dropout_large_pos", 0.15))
    fdrop_threshold = int(training_profile.get("flatten_dropout_pos_threshold", 150))
    default_threshold_beta = float(training_profile.get("threshold_beta", 1.5))

    parser = argparse.ArgumentParser(
        description="E3 BioFusion v2 unified main training pipeline (5-fold CV + 5-checkpoint Test ensemble)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train_e3_biofusion.py --dataset II5
  python train_e3_biofusion.py --dataset hek
  python train_e3_biofusion.py --dataset CHANGE-seq

Datasets:
  II5, II6, K562, BE3, hek (HEK293t), I1, I2, CHANGE-seq
        """,
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="II6",
        choices=["II5", "II6", "K562", "BE3", "hek", "I1", "I2", "CHANGE-seq"],
        help="Dataset to train on (default: II6)",
    )
    parser.add_argument(
        "--feature-set",
        type=str,
        default="enhanced",
        choices=["enhanced"],
        help="Unified biological feature set (default: enhanced)",
    )
    parser.add_argument("--csv", default=None, help="Optional input CSV override")
    parser.add_argument("--split-seed", type=int, default=training_profile["split_seed"])
    parser.add_argument("--train-seed", type=int, default=training_profile["train_seed"])
    parser.add_argument("--epochs", type=int, default=training_profile["epochs"])
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=training_profile["learning_rate"])
    parser.add_argument(
        "--flatten-dropout",
        type=float,
        default=None,
        help=(
            f"Optional post-Flatten Dropout override; default is adaptive "
            f"({fdrop_small:g} when N_train_pos < {fdrop_threshold}, {fdrop_large:g} otherwise)"
        ),
    )
    parser.add_argument(
        "--l2-reg",
        type=float,
        default=default_l2_reg,
        help=f"L2 kernel regularization for Dense classifier/bio projection layers (default: {default_l2_reg:g})",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=None,
        help=(
            f"Stop fold training after N epochs without val_full_loss improvement; 0 disables "
            f"(default: {default_es_patience} when N_val_pos >= {es_min_val_pos}, disabled otherwise)"
        ),
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=default_eval_batch_size,
        help=f"Batch size for validation and Test predict() passes (default: {default_eval_batch_size})",
    )
    parser.add_argument(
        "--threshold-beta",
        type=float,
        default=default_threshold_beta,
        help=f"F_beta Recall weight used for OOF validation threshold selection (default: {default_threshold_beta:g})",
    )
    parser.add_argument("--indel-features", choices=("legacy", "gap-base"), default="gap-base")
    parser.add_argument("--pam-features", choices=("first", "first-12", "full"), default="first")
    parser.add_argument("--without-gc", action="store_true", help="Zero the three global GC inputs")
    parser.add_argument("--validation-only", action="store_true", help="Save validation results without Test inference")

    args = parser.parse_args(argv)
    canonical_name = "HEK293t" if args.dataset == "hek" else args.dataset
    explicit_steps_per_epoch = args.steps_per_epoch is not None
    explicit_es_patience = args.early_stopping_patience is not None
    if args.early_stopping_patience is None:
        args.early_stopping_patience = default_es_patience
    if args.steps_per_epoch is None:
        args.steps_per_epoch = int(training_profile["steps_per_epoch"][canonical_name])
    if args.epochs < 1 or args.steps_per_epoch < 1:
        parser.error("Epochs and steps per epoch must be positive")
    if args.eval_batch_size < 1:
        parser.error("Eval batch size must be positive")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive")
    if args.flatten_dropout is not None and (
        not np.isfinite(args.flatten_dropout) or not 0.0 <= args.flatten_dropout < 1.0
    ):
        parser.error("Flatten dropout must be in [0.0, 1.0)")
    if not np.isfinite(args.l2_reg) or args.l2_reg < 0.0:
        parser.error("L2 regularization must be finite and non-negative")
    if args.early_stopping_patience < 0:
        parser.error("Early stopping patience must be non-negative")
    if not np.isfinite(args.threshold_beta) or args.threshold_beta <= 0.0:
        parser.error("Threshold beta must be finite and positive")
    if not 0 <= args.split_seed <= 2**32 - 1 or not 0 <= args.train_seed <= 2**32 - 401:
        parser.error("Seeds must fit NumPy's 32-bit range, including all fold offsets")

    data_name = args.dataset
    feature_set = "enhanced"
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

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment = f"_indel-{args.indel_features}_pam-{args.pam_features}_gc-{'off' if args.without_gc else 'on'}"
    run_label = f"v2_ablation{experiment}" if args.validation_only else "v2_ensemble"
    if args.flatten_dropout is not None:
        run_label += f"_fdrop-{args.flatten_dropout:g}"
    if args.l2_reg != default_l2_reg:
        run_label += f"_l2-{args.l2_reg:g}"
    if explicit_es_patience:
        run_label += f"_es{args.early_stopping_patience}"
    if explicit_steps_per_epoch:
        run_label += f"_steps{args.steps_per_epoch}"
    run_dir = os.path.join(BASE_DIR, "weights", f"{data_name}_E3_{feature_set}_{run_label}_{run_id}")

    save_dir_biofusion = os.path.join(run_dir, "biofusion")
    history_dir = os.path.join(run_dir, "history")
    features_dir = os.path.join(run_dir, "features")
    predictions_dir = os.path.join(run_dir, "predictions")

    fdrop_desc = (
        f"fixed={args.flatten_dropout:g}"
        if args.flatten_dropout is not None
        else f"adaptive({fdrop_small:g} if N_pos<{fdrop_threshold} else {fdrop_large:g})"
    )
    es_desc = (
        f"fixed={args.early_stopping_patience}"
        if explicit_es_patience
        else f"gated({args.early_stopping_patience} if N_val_pos>={es_min_val_pos} else off)"
    )
    print(f"\n{'='*70}")
    print("E3 — BIOFUSION v2 MAIN PIPELINE")
    print(f"Dataset: {file_path}")
    print(
        f"Config : ckpt=val_full_loss | cal=temperature | th=median_fold(F{args.threshold_beta:g}) | "
        f"pos_batch=adaptive | fdrop={fdrop_desc} | l2={args.l2_reg:g} | "
        f"es={es_desc} | eval_bs={args.eval_batch_size}"
    )
    print(f"Run ID : {run_id}")
    print(f"Output : {run_dir}")
    print(f"{'='*70}\n")

    extractor = BiologicalFeatureExtractor(
        feature_set=feature_set,
        indel_mode=args.indel_features,
        pam_mode=args.pam_features,
        include_gc=not args.without_gc,
    )
    feature_names = extractor.get_feature_names()
    feature_dim = extractor.get_feature_dim()
    print(f"Feature dimension: {feature_dim}")
    print(f"Feature names: {feature_names[:5]} ... ({len(feature_names)} total)\n")

    Negative, Positive, _ = load_data(file_path)
    total_pos = len(Positive)
    total_neg = len(Negative)
    dataset_file_hash = compute_file_hash(file_path)
    preprocessing_metadata_hash = compute_file_hash(preprocessing_metadata_path)
    print(f"Data: {total_pos:,} Pos | {total_neg:,} Neg")
    print(f"Dataset file hash: {dataset_file_hash}")

    num_folds = 5
    Train_Pool_Neg, Test_Neg = train_test_split(
        np.asarray(Negative, dtype=object), test_size=0.15, random_state=args.split_seed,
    )
    Train_Pool_Pos, Test_Pos = train_test_split(
        np.asarray(Positive, dtype=object), test_size=0.15, random_state=args.split_seed,
    )
    Train_Pool = np.vstack((Train_Pool_Neg, Train_Pool_Pos))
    train_pool_y = np.array([0] * len(Train_Pool_Neg) + [1] * len(Train_Pool_Pos), dtype=np.int8)
    if min(len(Train_Pool_Neg), len(Train_Pool_Pos)) < num_folds:
        raise ValueError("Development pool needs at least five observations per class")
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=args.split_seed)
    fold_splits = list(skf.split(Train_Pool, train_pool_y))
    expected_oof_ids = Train_Pool[:, 3].astype(np.int64)
    del Negative, Positive

    Test_raw = np.vstack((Test_Neg, Test_Pos))
    train_pool_neg_hash = get_split_hash(Train_Pool_Neg)
    test_neg_hash = get_split_hash(Test_Neg)
    train_pool_pos_hash = get_split_hash(Train_Pool_Pos)
    test_pos_hash = get_split_hash(Test_Pos)
    print(f"Train pool neg hash: {train_pool_neg_hash} | Test neg hash: {test_neg_hash}")
    print(f"Train pool pos hash: {train_pool_pos_hash} | Test pos hash: {test_pos_hash}")

    # Keep Test raw until CV and OOF calibration/threshold locking finish.
    Xtest_raw = Test_raw.copy()
    np.random.RandomState(args.split_seed).shuffle(Xtest_raw)
    test_source_ids = [int(row[3]) for row in Xtest_raw]

    BATCH_SIZE = int(training_profile["batch_size"])
    EPOCHS = int(args.epochs)
    steps_per_epoch = int(args.steps_per_epoch)
    del Train_Pool_Neg, Train_Pool_Pos, Test_Neg, Test_Pos

    os.makedirs(run_dir, exist_ok=False)
    for directory in (save_dir_biofusion, history_dir, features_dir, predictions_dir):
        os.makedirs(directory)

    code_files = [
        __file__,
        training_profile_path,
        Encoder_sgRNA_off.__file__,
        os.path.join(CURRENT_DIR, "biological_features.py"),
        os.path.join(BASE_DIR, "Train", "MODEL_E3_BioFusion.py"),
    ]
    code_hash_combined = hashlib.md5()
    for code_file in code_files:
        if os.path.exists(code_file):
            with open(code_file, "rb") as f:
                code_hash_combined.update(f.read())
    code_hash = code_hash_combined.hexdigest()[:16]

    tf_version = tf.__version__
    try:
        keras_version = tf.keras.__version__
    except AttributeError:
        keras_version = tf_version

    dedup_meta = preprocessing_metadata.get("deduplication", {})
    config = {
        "pipeline_version": training_profile.get("pipeline_version", "e3_biofusion_v2_adaptive"),
        "dataset": data_name,
        "input_file": os.path.abspath(file_path),
        "preprocessing_metadata_file": os.path.abspath(preprocessing_metadata_path),
        "preprocessing_metadata_hash": preprocessing_metadata_hash,
        "preprocessing_version": preprocessing_metadata.get("preprocessing_version", "unknown"),
        "preprocessing_conflict_mode": dedup_meta.get("conflict_mode", "unknown"),
        "preprocessing_drop_neg_ontarget": bool(dedup_meta.get("drop_neg_ontarget_applied", False)),
        "sequence_column_order": "preprocessed_column_0_sgrna_column_1_offtarget",
        "dataset_file_hash": dataset_file_hash,
        "train_pool_neg_hash": train_pool_neg_hash,
        "test_neg_hash": test_neg_hash,
        "train_pool_pos_hash": train_pool_pos_hash,
        "test_pos_hash": test_pos_hash,
        "feature_set": "enhanced",
        "feature_dim": feature_dim,
        "indel_features": args.indel_features,
        "pam_features": args.pam_features,
        "global_gc_enabled": not args.without_gc,
        "validation_only": args.validation_only,
        "feature_names": feature_names,
        "position_feature_dim": 21,
        "run_id": run_id,
        "total_pos": total_pos,
        "total_neg": total_neg,
        "test_size": 0.15,
        "actual_test_fraction": len(Test_raw) / (total_pos + total_neg),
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
        "model": f"P12_BioFusion_{feature_set}_v2",
        "flatten_dropout_policy": fdrop_desc,
        "fold_flatten_dropout": {},
        "l2_reg": args.l2_reg,
        "loss": "WeightedBCEDiceLoss_alpha0.7_beta2.0",
        "optimizer": f"Adam_{args.learning_rate}",
        "learning_rate": args.learning_rate,
        "bio_scaling_policy": "StandardScaler fit on train fold; no biological feature clipping",
        "eval_batch_size": args.eval_batch_size,
        "preencode_train_pool_once": True,
        "checkpoint_metric": "val_full_loss",
        "checkpoint_rule": "val_full_loss_min",
        "learning_rate_monitor": "val_full_loss_min",
        "oof_calibration": "temperature",
        "hard_neg_rule": "legacy",
        "fold_hard_neg_counts": {},
        "threshold_aggregation": "median_fold",
        "threshold_beta": float(args.threshold_beta),
        "threshold_rule": (
            f"median of five per-fold max-F{args.threshold_beta:g} max-margin midpoint thresholds "
            "on OOF-temperature-calibrated Validation probabilities"
        ),
        "ensemble_rule": "equal-weight arithmetic mean of five best-checkpoint OOF-temperature-calibrated positive probabilities, each using its own train-fitted scaler",
        "split_seed": args.split_seed,
        "train_seed_base": args.train_seed,
        "split_protocol": split_protocol,
        "training_profile_file": os.path.abspath(training_profile_path),
        "training_profile_hash": compute_file_hash(training_profile_path),
        "status": "cross_validation",
        "tensorflow_version": tf_version,
        "keras_version": keras_version,
        "code_hash": code_hash,
        "fold_seeds": {},
        "init_hashes": {},
        "best_selections": {},
    }
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    results_biofusion = []
    oof_frames = []
    fold_artifacts = []
    start_time = datetime.now()

    # Pre-encode the development pool ONCE in compact uint8 / float32 before CV.
    preencode_start = datetime.now()
    print(f"Pre-encoding development pool ({len(Train_Pool):,} rows) once across all folds...")
    Train_Pool_enc = encode_sequences_uint8(Train_Pool)
    Train_Pool_position = encode_position_features_uint8(Train_Pool)
    Train_Pool_bio_raw = extract_features_batch(Train_Pool, extractor=extractor)
    print(
        f"Pre-encoding complete in {datetime.now() - preencode_start} "
        f"(RAM: seq={Train_Pool_enc.nbytes / 1e6:.1f} MB, "
        f"pos={Train_Pool_position.nbytes / 1e6:.1f} MB, "
        f"bio={Train_Pool_bio_raw.nbytes / 1e6:.1f} MB)"
    )

    # =========================================================================
    # 5-FOLD TRAINING
    # =========================================================================
    for fold in range(num_folds):
        fold_seed = args.train_seed + fold * 100
        config["fold_seeds"][f"fold_{fold + 1}"] = fold_seed

        print(f"\n{'='*70}")
        print(f"FOLD #{fold + 1} (seed={fold_seed})")
        print(f"{'='*70}")

        train_idx, val_idx = fold_splits[fold]
        Train_y = train_pool_y[train_idx]
        Val_y = train_pool_y[val_idx]
        val_source_ids = [int(row[3]) for row in Train_Pool[val_idx]]

        train_pos_idx = train_idx[Train_y == 1]
        train_neg_idx = train_idx[Train_y == 0]
        bio_mask = np.array(
            [count_mismatches(r[0], r[1]) <= 3 for r in Train_Pool[train_neg_idx]],
            dtype=bool,
        )
        neg_bio_idx = train_neg_idx[bio_mask]
        neg_normal_idx = train_neg_idx[~bio_mask]

        n_pos_batch, n_hard_batch, n_norm_batch = resolve_adaptive_batch_composition(
            BATCH_SIZE, len(train_pos_idx), hard_quota=hard_quota,
        )
        fold_flatten_dropout = resolve_flatten_dropout(
            len(train_pos_idx),
            explicit_dropout=args.flatten_dropout,
            small_pos_dropout=fdrop_small,
            large_pos_dropout=fdrop_large,
            pos_threshold=fdrop_threshold,
        )
        val_pos_count = int(np.sum(Val_y == 1))
        fold_es_active = (
            args.early_stopping_patience > 0
            and (explicit_es_patience or val_pos_count >= es_min_val_pos)
        )
        config["fold_batch_composition"][f"fold_{fold + 1}"] = {
            "n_pos": n_pos_batch,
            "n_hard": n_hard_batch,
            "n_norm": n_norm_batch,
        }
        config["fold_hard_neg_counts"][f"fold_{fold + 1}"] = {
            "n_hard": int(len(neg_bio_idx)),
            "n_normal": int(len(neg_normal_idx)),
        }
        config["fold_flatten_dropout"][f"fold_{fold + 1}"] = fold_flatten_dropout
        config["fold_early_stopping_active"][f"fold_{fold + 1}"] = bool(fold_es_active)

        print(
            f"Train: {len(train_pos_idx):,} Pos | {len(train_neg_idx):,} Neg "
            f"(hard={len(neg_bio_idx):,}, normal={len(neg_normal_idx):,}) | "
            f"Val Pos={val_pos_count:,} | batch={n_pos_batch}/{n_hard_batch}/{n_norm_batch} | "
            f"fdrop={fold_flatten_dropout:g} | es={'on' if fold_es_active else 'off'} | "
            f"{steps_per_epoch} steps/epoch"
        )

        # Slice pre-encoded uint8 tensors for Train; cast Val slice once to float32
        Train_Pos_enc = Train_Pool_enc[train_pos_idx]
        Neg_Bio_enc = Train_Pool_enc[neg_bio_idx]
        Neg_Normal_enc = Train_Pool_enc[neg_normal_idx]
        Train_Pos_position = Train_Pool_position[train_pos_idx]
        Neg_Bio_position = Train_Pool_position[neg_bio_idx]
        Neg_Normal_position = Train_Pool_position[neg_normal_idx]

        Xval_enc = Train_Pool_enc[val_idx].astype(np.float32)
        Xval_position = Train_Pool_position[val_idx].astype(np.float32)
        y_val_gt = Val_y

        # Fit StandardScaler strictly on Train fold
        Train_Pos_bio = Train_Pool_bio_raw[train_pos_idx]
        Neg_Bio_bio = Train_Pool_bio_raw[neg_bio_idx]
        Neg_Normal_bio = Train_Pool_bio_raw[neg_normal_idx]
        Xval_bio_raw = Train_Pool_bio_raw[val_idx]

        scaler = StandardScaler()
        Train_all_bio = np.vstack([
            Train_Pos_bio,
            Neg_Bio_bio if len(Neg_Bio_bio) > 0 else Train_Pos_bio[:0],
            Neg_Normal_bio,
        ])
        scaler.fit(Train_all_bio)

        Train_Pos_bio = scaler.transform(Train_Pos_bio)
        if len(Neg_Bio_bio) > 0:
            Neg_Bio_bio = scaler.transform(Neg_Bio_bio)
        if len(Neg_Normal_bio) > 0:
            Neg_Normal_bio = scaler.transform(Neg_Normal_bio)
        Xval_bio = scaler.transform(Xval_bio_raw)

        feature_stats = {
            "mean": scaler.mean_.tolist(),
            "std": scaler.scale_.tolist(),
            "feature_names": feature_names,
        }
        with open(os.path.join(features_dir, f"fold{fold + 1}_feature_stats.json"), "w", encoding="utf-8") as f:
            json.dump(feature_stats, f, indent=2)

        print("\n--- BIOFUSION ---")
        random.seed(fold_seed)
        np.random.seed(fold_seed)
        tf.random.set_seed(fold_seed)

        model_biofusion = Crispr_SGRU_BioFusion(
            bio_feature_dim=feature_dim,
            position_feature_dim=21,
            learning_rate=args.learning_rate,
            flatten_dropout=fold_flatten_dropout,
            l2_reg=args.l2_reg,
        )
        init_hash_biofusion = get_model_weights_hash(model_biofusion)
        print(f"Init hash: {init_hash_biofusion}")
        print(f"Parameters: {model_biofusion.count_params():,}")
        config["init_hashes"][f"fold_{fold + 1}_biofusion"] = init_hash_biofusion

        gen_biofusion = BioFusionGenerator(
            pos_enc=Train_Pos_enc,
            pos_bio=Train_Pos_bio,
            pos_position=Train_Pos_position,
            bio_hard_enc=Neg_Bio_enc,
            bio_hard_bio=Neg_Bio_bio,
            bio_hard_position=Neg_Bio_position,
            normal_enc=Neg_Normal_enc,
            normal_bio=Neg_Normal_bio,
            normal_position=Neg_Normal_position,
            batch_size=BATCH_SIZE,
            steps_per_epoch=steps_per_epoch,
            seed=fold_seed,
            n_pos=n_pos_batch,
            n_hard=n_hard_batch,
        )

        weight_path_biofusion = os.path.join(save_dir_biofusion, f"fold{fold + 1}.weights.h5")
        val_inputs = (Xval_enc, Xval_bio, Xval_position)
        callbacks_biofusion = [
            ValidationFullBCEDiceLoss(val_inputs, y_val_gt, args.eval_batch_size),
            ReduceLROnPlateau(
                monitor="val_full_loss", mode="min", factor=0.5, patience=4, min_lr=1e-6, verbose=1
            ),
            ModelCheckpoint(
                weight_path_biofusion, monitor="val_full_loss", mode="min",
                save_best_only=True, save_weights_only=True, verbose=0,
            ),
        ]
        if fold_es_active:
            callbacks_biofusion.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_full_loss", mode="min",
                    patience=args.early_stopping_patience,
                    restore_best_weights=False, verbose=1,
                )
            )

        print("Training...")
        history_biofusion = model_biofusion.fit(
            gen_biofusion.flow(),
            epochs=EPOCHS,
            steps_per_epoch=steps_per_epoch,
            callbacks=callbacks_biofusion,
            verbose=2,
        )

        if not os.path.exists(weight_path_biofusion):
            print(f"[ERROR] Checkpoint not found: {weight_path_biofusion}")
            sys.exit(1)

        epochs_run = len(history_biofusion.epoch)
        config["fold_epochs_run"][f"fold_{fold + 1}"] = epochs_run
        pd.DataFrame(history_biofusion.history).assign(
            epoch=np.arange(1, epochs_run + 1)
        ).to_csv(os.path.join(history_dir, f"fold{fold + 1}_biofusion_history.csv"), index=False)

        best_epoch_biofusion = int(np.argmin(history_biofusion.history["val_full_loss"])) + 1
        print(f"Best epoch (val_full_loss): {best_epoch_biofusion} / {epochs_run}")

        model_biofusion.load_weights(weight_path_biofusion)
        val_output_biofusion = model_biofusion.predict(
            val_inputs, batch_size=args.eval_batch_size, verbose=0,
        )
        val_probs_biofusion = positive_probability(val_output_biofusion)
        thresh_biofusion, _ = find_optimal_fbeta_threshold(
            y_val_gt, val_probs_biofusion, beta=args.threshold_beta
        )
        val_metrics_biofusion = compute_metrics(y_val_gt, val_probs_biofusion, thresh_biofusion)
        print(f"BioFusion (Validation): {val_metrics_biofusion} (threshold={thresh_biofusion:.6f})")

        results_biofusion.append({
            "Fold": f"Fold_{fold + 1}",
            "split": "val",
            "Best_Epoch": best_epoch_biofusion,
            "Threshold": thresh_biofusion,
            "AUROC": val_metrics_biofusion["AUROC"],
            "PRAUC": val_metrics_biofusion["PRAUC"],
            "F1": val_metrics_biofusion["F1"],
            "Precision": val_metrics_biofusion["Precision"],
            "Recall": val_metrics_biofusion["Recall"],
            "MCC": val_metrics_biofusion["MCC"],
        })

        fold_oof = pd.DataFrame({
            "source_id": val_source_ids,
            "fold": fold + 1,
            "y_true": y_val_gt,
            "y_prob": val_probs_biofusion,
        })
        fold_oof.to_csv(os.path.join(predictions_dir, f"fold{fold + 1}_biofusion_val.csv"), index=False)
        oof_frames.append(fold_oof)
        fold_artifacts.append({
            "weights_path": weight_path_biofusion,
            "scaler_path": os.path.join(features_dir, f"fold{fold + 1}_feature_stats.json"),
            "flatten_dropout": fold_flatten_dropout,
        })

        config["best_selections"][f"fold_{fold + 1}"] = {
            "epoch": best_epoch_biofusion,
            "epochs_run": epochs_run,
            "val_full_loss": float(history_biofusion.history["val_full_loss"][best_epoch_biofusion - 1]),
            "val_full_bce": float(history_biofusion.history["val_full_bce"][best_epoch_biofusion - 1]),
            "val_full_dice": float(history_biofusion.history["val_full_dice"][best_epoch_biofusion - 1]),
            "validation_threshold": float(thresh_biofusion),
        }

        del model_biofusion, gen_biofusion, callbacks_biofusion, history_biofusion
        del Train_Pos_enc, Neg_Bio_enc, Neg_Normal_enc, Xval_enc, val_inputs
        del Train_Pos_bio, Neg_Bio_bio, Neg_Normal_bio, Xval_bio, Xval_bio_raw, Train_all_bio
        del Train_Pos_position, Neg_Bio_position, Neg_Normal_position, Xval_position
        del val_output_biofusion, val_probs_biofusion, scaler
        K.clear_session()
        gc.collect()

        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

    # Free pre-encoded development tensors before Test inference
    del Train_Pool_enc, Train_Pool_position, Train_Pool_bio_raw
    gc.collect()

    # Pool OOF validation predictions, fit 1-parameter temperature, and lock threshold
    oof = pd.concat(oof_frames, ignore_index=True).sort_values("source_id").reset_index(drop=True)
    if oof["source_id"].duplicated().any() or not np.array_equal(
        oof["source_id"].to_numpy(), np.sort(expected_oof_ids)
    ):
        raise RuntimeError("OOF predictions must cover every development row exactly once")
    if np.intersect1d(expected_oof_ids, test_source_ids).size:
        raise RuntimeError("Validation and Test source rows overlap")

    oof_y = oof["y_true"].to_numpy()
    oof_raw_probs = oof["y_prob"].to_numpy()
    oof_threshold_raw, _ = find_optimal_fbeta_threshold(oof_y, oof_raw_probs, beta=args.threshold_beta)

    oof_temperature, oof_nll_raw, oof_nll_cal = fit_oof_temperature(oof_y, oof_raw_probs)
    oof_cal_probs = apply_temperature(oof_raw_probs, oof_temperature)
    oof["y_prob_calibrated"] = oof_cal_probs
    oof_threshold_pooled, oof_fbeta_pooled = find_optimal_fbeta_threshold(
        oof_y, oof_cal_probs, beta=args.threshold_beta
    )

    fold_cal_thresholds = []
    for fold_id in range(1, num_folds + 1):
        fold_mask = oof["fold"].to_numpy() == fold_id
        fold_th_cal, _ = find_optimal_fbeta_threshold(
            oof_y[fold_mask], oof_cal_probs[fold_mask], beta=args.threshold_beta
        )
        fold_cal_thresholds.append(float(fold_th_cal))
    ensemble_threshold = float(np.median(fold_cal_thresholds))
    oof_f1 = float(compute_metrics(oof_y, oof_cal_probs, ensemble_threshold)["F1"])

    config["oof_temperature"] = float(oof_temperature)
    config["oof_nll_raw"] = float(oof_nll_raw)
    config["oof_nll_calibrated"] = float(oof_nll_cal)
    config["oof_threshold_raw"] = float(oof_threshold_raw)
    config["oof_threshold_pooled"] = float(oof_threshold_pooled)
    config["oof_fbeta_pooled"] = float(oof_fbeta_pooled)
    config["fold_calibrated_thresholds"] = fold_cal_thresholds
    config["ensemble_threshold"] = float(ensemble_threshold)
    config["oof_threshold_f1"] = float(oof_f1)
    config["oof_average_precision"] = float(average_precision_score(oof_y, oof_cal_probs))
    config["oof_rows"] = len(oof)
    config["status"] = "threshold_locked_before_test"

    print(
        f"OOF temperature scaling: T={oof_temperature:.4f} "
        f"(NLL {oof_nll_raw:.6f} -> {oof_nll_cal:.6f})"
    )
    print(
        f"Per-fold calibrated F{args.threshold_beta:g} thresholds: {[round(t, 4) for t in fold_cal_thresholds]} "
        f"-> Locked median={ensemble_threshold:.6f} "
        f"(pooled OOF={oof_threshold_pooled:.6f}, OOF F1={oof_f1:.4f})"
    )

    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    oof.to_csv(os.path.join(predictions_dir, "biofusion_oof_val.csv"), index=False)

    if args.validation_only:
        pd.DataFrame(results_biofusion).to_csv(os.path.join(run_dir, "E3_biofusion_per_fold.csv"), index=False)
        config["oof_metrics"] = compute_metrics(oof_y, oof_cal_probs, ensemble_threshold)
        config["status"] = "validation_complete"
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        print(f"Validation OOF: {config['oof_metrics']}")
        print(f"Saved: {run_dir}")
        return

    # First and only Test inference after all CV decisions are locked
    print(f"\nCV complete. Locked Median-Fold Calibrated OOF F{args.threshold_beta:g} threshold: {ensemble_threshold:.6f}")
    print("Evaluating the five-checkpoint probability ensemble on Test...")
    test_probs, test_fold_probs = score_ensemble_rows(
        fold_artifacts, Xtest_raw, extractor, args.learning_rate,
        temperature=oof_temperature, return_fold_probs=True,
        eval_batch_size=args.eval_batch_size, l2_reg=args.l2_reg,
    )
    y_test_gt = Xtest_raw[:, 2].astype(int)
    test_metrics = compute_metrics(y_test_gt, test_probs, ensemble_threshold)
    test_pred = (test_probs >= ensemble_threshold).astype(int)

    pd.DataFrame({
        "source_id": test_source_ids,
        "y_true": y_test_gt,
        "y_prob": test_probs,
        "y_pred": test_pred,
    }).to_csv(os.path.join(predictions_dir, "ensemble_biofusion_test.csv"), index=False)

    pd.DataFrame({
        "source_id": test_source_ids,
        "y_true": y_test_gt,
        **{f"fold{i + 1}_prob": test_fold_probs[:, i] for i in range(test_fold_probs.shape[1])},
        "ensemble_prob": test_probs,
    }).to_csv(os.path.join(predictions_dir, "ensemble_biofusion_test_folds.csv"), index=False)

    df_biofusion = pd.DataFrame(results_biofusion)
    metrics_cols = ["Best_Epoch", "Threshold", "AUROC", "PRAUC", "F1", "Precision", "Recall", "MCC"]
    summary_rows = []
    for stat in ("Mean", "Std"):
        row = {"Fold": stat, "split": "val"}
        for metric in metrics_cols:
            row[metric] = (
                df_biofusion[metric].mean() if stat == "Mean"
                else df_biofusion[metric].std(ddof=0)
            )
        summary_rows.append(row)
    summary_rows.append({
        "Fold": "Ensemble_5",
        "split": "test",
        "Best_Epoch": np.nan,
        "Threshold": ensemble_threshold,
        **test_metrics,
    })

    df_biofusion.to_csv(os.path.join(run_dir, "E3_biofusion_per_fold.csv"), index=False)
    pd.DataFrame(summary_rows).to_csv(os.path.join(run_dir, "E3_biofusion_summary.csv"), index=False)
    config["status"] = "complete"
    config["test_metrics"] = test_metrics
    config["ensemble_checkpoints"] = [os.path.relpath(item["weights_path"], run_dir) for item in fold_artifacts]
    config["ensemble_scalers"] = [os.path.relpath(item["scaler_path"], run_dir) for item in fold_artifacts]
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print("\nValidation CV mean/std and Test results from one ensemble prediction:")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nSaved: {run_dir}")
    print(f"Total time: {datetime.now() - start_time}")


if __name__ == "__main__":
    main()
