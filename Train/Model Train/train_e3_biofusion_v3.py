"""E3 BioFusion v3 — Unified Regime-Adaptive Biophysical Cross-Modal SGRU pipeline.

Selects capacity automatically and leak-free from Training-pool class balance
statistics ONLY (`train_pool_pos_rate` and `expected_fold_train_pos`), matching
the exact v2 split protocol (`load_data` + `vstack(Neg, Pos)` -> 100% identical
5-fold CV splits), adaptive batching, single-pass `val_full_loss` checkpointing,
gated EarlyStopping, OOF temperature calibration, and median-fold F_beta locking.
Leaves all v2 files 100% untouched.

Automatic Regimes (`--arch adaptive --feature-subset auto`, default):
1. Standard Regime (`train_pos_rate >= 0.04%` OR `N_fold_pos >= 50`):
   -> `full_v3` + `full20` (64g z-clipped + 24x26 pos Conv1D+LN + 64->64 bio +
      Safe Bounded FiLM [0.5, 1.5] + Cross-Modal Gate on UNBOUNDED seq_repr).
   Preserves record-breaking gains on CHANGE-seq, I1, K562, HEK293t, BE3, II5
   while restoring full negative-tail AUROC dynamic range (~1e-18..1e-8).
2. Extreme-Imbalance Sparse Regime (`train_pos_rate < 0.04%` AND `N_fold_pos < 50`):
   -> `stepA` + `compact6` (44 base + 6 orthogonal smooth biophysical scalars = 50d,
      z-clipped [-6, 6] + raw 24x21 mid-level + compact residual gate).
   Prevents in-vivo decoy overfitting under >1:2,500 imbalance (I2, II6).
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
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold

import tensorflow as tf
from tensorflow.keras.callbacks import ReduceLROnPlateau, ModelCheckpoint
import tensorflow.keras.backend as K

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))
sys.path.insert(0, CURRENT_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "Train"))

from biological_features import extract_features_batch
from biophysical_features_v3 import BiophysicalFeatureExtractorV3, encode_biophysical_v3_fast
from MODEL_E3_BioFusion_v3 import Crispr_SGRU_BioFusion_v3, VALID_V3_ARCHS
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
    fit_oof_temperature,
    apply_temperature,
    ValidationFullBCEDiceLoss,
    compute_metrics,
)

REGIME_POS_RATE_THRESHOLD = 0.0004  # 0.04% (1 : 2,500 extreme imbalance threshold)
REGIME_MAX_FOLD_POS = 50            # < 50 training positives per fold

COMPACT6_BIOPHYS_NAMES = (
    "offtarget_pam_log_cfd",
    "hsu_mit_x_pam_log",
    "wobble_ratio",
    "clash_purine_purine_count",
    "ddg_rloop_seed",
    "rloop_max_barrier",
)


def resolve_adaptive_regime(
    requested_arch,
    requested_subset,
    train_pos_rate,
    expected_fold_train_pos,
    pos_rate_threshold=REGIME_POS_RATE_THRESHOLD,
    max_fold_pos=REGIME_MAX_FOLD_POS,
):
    """Select (resolved_arch, resolved_subset, regime_name) strictly from Train stats."""
    if requested_arch == "adaptive":
        is_extreme_sparse = (
            float(train_pos_rate) < float(pos_rate_threshold)
            and int(expected_fold_train_pos) < int(max_fold_pos)
        )
        if is_extreme_sparse:
            resolved_arch = "stepA"
            resolved_subset = "compact6" if requested_subset == "auto" else requested_subset
            regime_name = "extreme_sparse_compact"
        else:
            resolved_arch = "full_v3"
            resolved_subset = "full20" if requested_subset == "auto" else requested_subset
            regime_name = "standard_full_biophys"
    else:
        resolved_arch = requested_arch
        if requested_subset == "auto":
            resolved_subset = "compact6" if resolved_arch == "stepA" else "full20"
        else:
            resolved_subset = requested_subset
        regime_name = f"manual_{resolved_arch}_{resolved_subset}"
    return resolved_arch, resolved_subset, regime_name


def resolve_bio20_subset(all_feature_names, subset_name="full20"):
    """Return (selected_bio20_indices, combined_feature_names) for full20 or compact6."""
    base_44_names = list(all_feature_names[:44])
    bio_20_names = list(all_feature_names[44:])
    if subset_name == "full20":
        return list(range(len(bio_20_names))), base_44_names + bio_20_names
    if subset_name == "compact6":
        idx = [bio_20_names.index(name) for name in COMPACT6_BIOPHYS_NAMES]
        return idx, base_44_names + [bio_20_names[i] for i in idx]
    raise ValueError(f"Unsupported feature_subset={subset_name!r}")


def transform_and_clip_bio(scaler, raw_bio, z_clip=6.0):
    """Apply Train-fitted StandardScaler and optional symmetric z-score clipping."""
    scaled = scaler.transform(raw_bio)
    if z_clip is not None and z_clip > 0.0:
        scaled = np.clip(scaled, -float(z_clip), float(z_clip))
    return scaled.astype(np.float32, copy=False)


class BioFusionV3Generator:
    """Memory-compact batch generator with exact v2 RNG draw order (pos -> hard -> norm)."""

    def __init__(
        self,
        pos_enc, pos_bio, pos_pbin, pos_pbio,
        hard_enc, hard_bio, hard_pbin, hard_pbio,
        norm_enc, norm_bio, norm_pbin, norm_pbio,
        batch_size=256, steps_per_epoch=250, seed=42, n_pos=64, n_hard=16,
        include_pos_biophys=False,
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


def predict_ensemble_v3(
    fold_artifacts, sequence, raw_bio, pos_base, pos_biophys=None,
    arch="full_v3", learning_rate=1e-4, temperature=None, return_fold_probs=False,
    eval_batch_size=2048, l2_reg=1e-4, bio_l2_reg=5e-4, bio_gate_bias=None,
    pos_biophys_gate_bias=-3.0, z_clip=6.0,
):
    """Average five best-checkpoint OOF-temperature-calibrated probabilities."""
    if len(fold_artifacts) != 5:
        raise ValueError("Ensemble requires all five fold checkpoints")
    for artifact in fold_artifacts:
        for key in ("weights_path", "scaler_path"):
            if not os.path.isfile(artifact[key]):
                raise FileNotFoundError(artifact[key])
    uses_pos_biophys = arch in ("full_v3", "stepC")
    probability_sum = np.zeros(len(sequence), dtype=np.float64)
    fold_probs_list = [] if return_fold_probs else None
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
            sig = (float(artifact.get("flatten_dropout", 0.0)), float(artifact.get("bio_dropout", 0.25)))
            if model is None or sig != current_sig:
                if model is not None:
                    del model
                    K.clear_session()
                model = Crispr_SGRU_BioFusion_v3(
                    arch=arch,
                    bio_feature_dim=raw_bio.shape[1],
                    base_position_dim=pos_base.shape[2],
                    biophys_position_dim=pos_biophys.shape[2] if pos_biophys is not None else 5,
                    learning_rate=learning_rate,
                    bio_gate_bias_initializer=bio_gate_bias,
                    pos_biophys_gate_bias=pos_biophys_gate_bias,
                    flatten_dropout=sig[0],
                    bio_dropout=sig[1],
                    l2_reg=l2_reg,
                    bio_l2_reg=bio_l2_reg,
                )
                current_sig = sig
            model.load_weights(artifact["weights_path"])
            model_inputs = (
                (sequence, scaled_bio, pos_base, pos_biophys)
                if uses_pos_biophys
                else (sequence, scaled_bio, pos_base)
            )
            raw_probs = positive_probability(
                model.predict(model_inputs, batch_size=eval_batch_size, verbose=0)
            )
            cal_probs = apply_temperature(raw_probs, temperature)
            probability_sum += cal_probs
            if return_fold_probs:
                fold_probs_list.append(cal_probs)
    finally:
        if model is not None:
            del model
        K.clear_session()
        gc.collect()
    mean_probs = probability_sum / len(fold_artifacts)
    if return_fold_probs:
        return mean_probs, np.column_stack(fold_probs_list)
    return mean_probs


def score_ensemble_rows_v3(
    fold_artifacts, raw_rows, extractor_v3, learning_rate, arch="full_v3",
    temperature=None, return_fold_probs=False, eval_batch_size=2048,
    l2_reg=1e-4, bio_l2_reg=5e-4, bio_gate_bias=None,
    pos_biophys_gate_bias=-3.0, z_clip=6.0, bio20_indices=None,
):
    """Encode raw Test rows and run the five-checkpoint v3 ensemble."""
    uses_pos_biophys = arch in ("full_v3", "stepC")
    seq = encode_sequences_uint8(raw_rows).astype(np.float32)
    pbase = encode_position_features_uint8(raw_rows).astype(np.float32)
    base_44 = extract_features_batch(raw_rows, extractor=extractor_v3.base_extractor)
    bio_20, pbio_f16 = encode_biophysical_v3_fast(raw_rows)
    if bio20_indices is not None:
        bio_20 = bio_20[:, bio20_indices]
    raw_bio = np.concatenate([base_44, bio_20], axis=1).astype(np.float32)
    pbio = pbio_f16.astype(np.float32) if uses_pos_biophys else None
    del pbio_f16, base_44, bio_20
    return predict_ensemble_v3(
        fold_artifacts, seq, raw_bio, pbase, pos_biophys=pbio,
        arch=arch,
        learning_rate=learning_rate,
        temperature=temperature,
        return_fold_probs=return_fold_probs,
        eval_batch_size=eval_batch_size,
        l2_reg=l2_reg,
        bio_l2_reg=bio_l2_reg,
        bio_gate_bias=bio_gate_bias,
        pos_biophys_gate_bias=pos_biophys_gate_bias,
        z_clip=z_clip,
    )


def main(argv=None):
    training_profile_path = os.path.join(CURRENT_DIR, "biofusion_training_profile.json")
    with open(training_profile_path, "r", encoding="utf-8") as handle:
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
        description="E3 BioFusion v3 — Unified Regime-Adaptive Biophysical Cross-Modal SGRU",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples (default --arch adaptive --feature-subset auto):
  python train_e3_biofusion_v3.py --dataset BE3
  python train_e3_biofusion_v3.py --dataset K562
  python train_e3_biofusion_v3.py --dataset II6
  python train_e3_biofusion_v3.py --dataset I2
        """,
    )
    parser.add_argument(
        "--dataset", type=str, default="II6",
        choices=["II5", "II6", "K562", "BE3", "hek", "I1", "I2", "CHANGE-seq"],
        help="Dataset to train on (default: II6)",
    )
    parser.add_argument(
        "--arch", type=str, default="adaptive", choices=["adaptive"] + list(VALID_V3_ARCHS),
        help=(
            "Model regime/architecture: "
            "adaptive=auto-select from Train pos_rate (<0.04%% & <50/fold -> stepA/compact6; else full_v3/full20); "
            "or force full_v3 / stepA / stepB / stepC (default: adaptive)"
        ),
    )
    parser.add_argument(
        "--feature-subset", type=str, default="auto", choices=["auto", "full20", "compact6"],
        help="Biophysical global feature subset: auto (regime-determined), full20 (64d), or compact6 (50d)",
    )
    parser.add_argument("--csv", default=None, help="Optional input CSV override")
    parser.add_argument("--split-seed", type=int, default=training_profile["split_seed"])
    parser.add_argument("--train-seed", type=int, default=training_profile["train_seed"])
    parser.add_argument("--epochs", type=int, default=training_profile["epochs"])
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=training_profile["learning_rate"])
    parser.add_argument("--flatten-dropout", type=float, default=None)
    parser.add_argument("--bio-dropout", type=float, default=None, help="Optional bio dropout override")
    parser.add_argument("--bio-gate-bias", type=float, default=None, help="Initial bio gate bias (default: 0.0 for stepA, -2.0 otherwise)")
    parser.add_argument("--pos-biophys-gate-bias", type=float, default=-3.0, help="Initial mid-level 24x5 gate bias for stepC (default: -3.0)")
    parser.add_argument("--z-clip", type=float, default=6.0, help="Symmetric z-score clip after Train StandardScaler (default: 6.0; 0 disables)")
    parser.add_argument("--l2-reg", type=float, default=default_l2_reg)
    parser.add_argument("--bio-l2-reg", type=float, default=5e-4, help="L2 regularization for stepB/stepC bio layers (default: 5e-4)")
    parser.add_argument("--early-stopping-patience", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=default_eval_batch_size)
    parser.add_argument(
        "--threshold-beta", type=float, default=default_threshold_beta,
        help=f"F_beta Recall weight for OOF median-fold threshold locking (default: {default_threshold_beta:g})",
    )
    parser.add_argument("--validation-only", action="store_true")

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
    if not np.isfinite(args.threshold_beta) or args.threshold_beta <= 0.0:
        parser.error("Threshold beta must be finite and positive")
    if not np.isfinite(args.z_clip) or args.z_clip < 0.0:
        parser.error("z-clip must be finite and non-negative")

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

    # EXACT v2 data loading, 85/15 split, vstack(Neg, Pos), and 5-fold CV assignment!
    Negative, Positive, _ = load_data(file_path)
    total_pos = len(Positive)
    total_neg = len(Negative)
    dataset_file_hash = compute_file_hash(file_path)
    preprocessing_metadata_hash = compute_file_hash(preprocessing_metadata_path)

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

    # Leak-free regime resolution STRICTLY from Train_Pool statistics!
    train_pool_pos_rate = float(len(Train_Pool_Pos) / len(Train_Pool))
    expected_fold_train_pos = int(round(len(Train_Pool_Pos) * (num_folds - 1) / num_folds))
    resolved_arch, resolved_subset, resolved_regime = resolve_adaptive_regime(
        args.arch, args.feature_subset, train_pool_pos_rate, expected_fold_train_pos,
    )
    bio_gate_bias = (
        float(args.bio_gate_bias)
        if args.bio_gate_bias is not None
        else (0.0 if resolved_arch == "stepA" else -2.0)
    )
    use_pos_biophys = resolved_arch in ("full_v3", "stepC")

    Test_raw = np.vstack((Test_Neg, Test_Pos))
    train_pool_neg_hash = get_split_hash(Train_Pool_Neg)
    test_neg_hash = get_split_hash(Test_Neg)
    train_pool_pos_hash = get_split_hash(Train_Pool_Pos)
    test_pos_hash = get_split_hash(Test_Pos)

    Xtest_raw = Test_raw.copy()
    np.random.RandomState(args.split_seed).shuffle(Xtest_raw)
    test_source_ids = np.array([int(row[3]) for row in Xtest_raw], dtype=np.int64)
    del Train_Pool_Neg, Train_Pool_Pos, Test_Neg, Test_Pos

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.arch == "adaptive":
        base_tag = "adaptive"
    else:
        subset_tag = "" if resolved_subset == "full20" else f"_{resolved_subset}"
        base_tag = f"{resolved_arch}{subset_tag}"
    run_label = f"{base_tag}_valonly" if args.validation_only else f"{base_tag}_ensemble"
    if explicit_steps_per_epoch:
        run_label += f"_steps{args.steps_per_epoch}"
    run_dir = os.path.join(BASE_DIR, "weights", f"{data_name}_E3_biophys_{run_label}_{run_id}")

    save_dir_model = os.path.join(run_dir, "biofusion_v3")
    history_dir = os.path.join(run_dir, "history")
    features_dir = os.path.join(run_dir, "features")
    predictions_dir = os.path.join(run_dir, "predictions")

    fdrop_desc = (
        f"fixed={args.flatten_dropout:g}"
        if args.flatten_dropout is not None
        else f"adaptive({fdrop_small:g} if N_pos<{fdrop_threshold} else {fdrop_large:g})"
    )
    bdrop_small = 0.25 if resolved_arch == "full_v3" else 0.30
    bdrop_desc = (
        "none (exact v2 residual)"
        if resolved_arch == "stepA"
        else (
            f"fixed={args.bio_dropout:g}"
            if args.bio_dropout is not None
            else f"adaptive({bdrop_small:g} if N_pos<{fdrop_threshold} else 0.15)"
        )
    )
    es_desc = (
        f"fixed={args.early_stopping_patience}"
        if explicit_es_patience
        else f"gated({args.early_stopping_patience} if N_val_pos>={es_min_val_pos} else off)"
    )

    extractor_v3 = BiophysicalFeatureExtractorV3(indel_mode="gap-base", pam_mode="first", include_gc=True)
    bio20_indices, feature_names = resolve_bio20_subset(extractor_v3.get_feature_names(), resolved_subset)
    feature_dim = len(feature_names)

    print(f"\n{'='*76}")
    print(f"E3 — REGIME-ADAPTIVE BIOPHYSICAL BIOFUSION v3 ({resolved_regime})")
    print(f"Dataset: {file_path}")
    print(
        f"Regime : train_pos_rate={train_pool_pos_rate*100:.4f}% | fold_pos~{expected_fold_train_pos} "
        f"(rule: <0.04% & <50/fold -> compact) => arch={resolved_arch}, subset={resolved_subset} ({feature_dim}g)"
    )
    print(
        f"Config : pos={'24x26_conv16_ln' if resolved_arch == 'full_v3' else ('raw24x21+gated24x5' if use_pos_biophys else 'raw24x21')} | "
        f"z_clip={args.z_clip:g} | bio_gate={bio_gate_bias:g} | split=exact_v2_neg_then_pos | "
        f"th=median_fold(F{args.threshold_beta:g}) | fdrop={fdrop_desc} | bdrop={bdrop_desc}"
    )
    print(f"Run ID : {run_id}")
    print(f"Output : {run_dir}")
    print(f"{'='*76}\n")
    print(f"Data: {total_pos:,} Pos | {total_neg:,} Neg")
    print(f"Train pool neg hash: {train_pool_neg_hash} | Test neg hash: {test_neg_hash}")
    print(f"Train pool pos hash: {train_pool_pos_hash} | Test pos hash: {test_pos_hash}")

    for d in (run_dir, save_dir_model, history_dir, features_dir, predictions_dir):
        os.makedirs(d, exist_ok=True)

    BATCH_SIZE = int(training_profile["batch_size"])
    EPOCHS = int(args.epochs)
    steps_per_epoch = int(args.steps_per_epoch)

    fusion_desc_map = {
        "full_v3": "UnboundedSeq + 24x26_Conv16_LN + Bio64->64->64 + SafeFiLM[0.5,1.5] + CrossModalGate",
        "stepA": "CompactSparse: UnboundedSeq + raw24x21 + Bio50->64_LN + ResidualGate",
        "stepB": "raw24x21 + Compact32_BioDropout + CrossModalGate([LN(seq), bio])*bio_delta",
        "stepC": "raw24x21 + GatedPos5 + Compact32_BioDropout + CrossModalGate + TightFiLM[0.75,1.25]",
    }

    config = {
        "pipeline_version": "e3_biofusion_v3_regime_adaptive",
        "requested_arch": args.arch,
        "requested_feature_subset": args.feature_subset,
        "resolved_regime": resolved_regime,
        "arch": resolved_arch,
        "feature_subset": resolved_subset,
        "train_pool_pos_rate": train_pool_pos_rate,
        "expected_fold_train_pos": expected_fold_train_pos,
        "regime_pos_rate_threshold": REGIME_POS_RATE_THRESHOLD,
        "regime_max_fold_pos": REGIME_MAX_FOLD_POS,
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
        "feature_set": f"biophysical_v3_{resolved_subset}",
        "feature_dim": feature_dim,
        "base_position_dim": 21,
        "biophys_position_dim": 5 if use_pos_biophys else 0,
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
        "model": f"MODEL12_BioFusion_v3_{resolved_arch}",
        "fusion_mechanism": fusion_desc_map[resolved_arch],
        "bio_gate_bias_initializer": bio_gate_bias,
        "pos_biophys_gate_bias": float(args.pos_biophys_gate_bias) if resolved_arch == "stepC" else None,
        "flatten_dropout_policy": fdrop_desc,
        "bio_dropout_policy": bdrop_desc,
        "fold_flatten_dropout": {},
        "fold_bio_dropout": {},
        "l2_reg": args.l2_reg,
        "bio_l2_reg": args.l2_reg if resolved_arch in ("stepA", "full_v3") else args.bio_l2_reg,
        "loss": "WeightedBCEDiceLoss_alpha0.7_beta2.0",
        "optimizer": f"Adam_{args.learning_rate}",
        "learning_rate": args.learning_rate,
        "eval_batch_size": args.eval_batch_size,
        "checkpoint_metric": "val_full_loss",
        "oof_calibration": "temperature",
        "threshold_aggregation": "median_fold",
        "threshold_beta": float(args.threshold_beta),
        "threshold_rule": (
            f"median of five per-fold max-F{args.threshold_beta:g} max-margin midpoint thresholds "
            "on OOF-temperature-calibrated Validation probabilities"
        ),
        "split_seed": args.split_seed,
        "train_seed_base": args.train_seed,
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

    # Pre-encode development pool ONCE in compact uint8 / float16 / float32
    t0 = datetime.now()
    print(f"Pre-encoding development pool ({len(Train_Pool):,} rows) for {resolved_arch}/{resolved_subset}...")
    Train_Pool_enc = encode_sequences_uint8(Train_Pool)
    Train_Pool_pbin = encode_position_features_uint8(Train_Pool)
    Train_Pool_base44 = extract_features_batch(Train_Pool, extractor=extractor_v3.base_extractor)
    Train_Pool_bio20, Train_Pool_pbio_raw = encode_biophysical_v3_fast(Train_Pool)
    Train_Pool_bio20_sel = Train_Pool_bio20[:, bio20_indices]
    Train_Pool_bio_raw = np.concatenate([Train_Pool_base44, Train_Pool_bio20_sel], axis=1).astype(np.float32)
    Train_Pool_pbio = Train_Pool_pbio_raw if use_pos_biophys else None
    del Train_Pool_base44, Train_Pool_bio20, Train_Pool_bio20_sel, Train_Pool_pbio_raw
    gc.collect()
    pbio_mb = (Train_Pool_pbio.nbytes / 1e6) if Train_Pool_pbio is not None else 0.0
    print(
        f"Pre-encoding complete in {datetime.now() - t0} "
        f"(RAM: seq={Train_Pool_enc.nbytes/1e6:.1f} MB, pbin={Train_Pool_pbin.nbytes/1e6:.1f} MB, "
        f"pbio={pbio_mb:.1f} MB, bio{feature_dim}={Train_Pool_bio_raw.nbytes/1e6:.1f} MB)"
    )

    results_folds = []
    oof_frames = []
    fold_artifacts = []
    start_time = datetime.now()

    for fold in range(num_folds):
        fold_seed = args.train_seed + fold * 100
        config["fold_seeds"][f"fold_{fold + 1}"] = fold_seed
        print(f"\n{'='*76}\nFOLD #{fold + 1} (seed={fold_seed}, regime={resolved_regime}, arch={resolved_arch})\n{'='*76}")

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
        fold_bdrop = (
            0.0 if resolved_arch == "stepA"
            else resolve_flatten_dropout(
                len(train_pos_idx), explicit_dropout=args.bio_dropout,
                small_pos_dropout=bdrop_small, large_pos_dropout=0.15, pos_threshold=fdrop_threshold,
            )
        )
        val_pos_count = int(np.sum(Val_y == 1))
        fold_es_active = args.early_stopping_patience > 0 and (explicit_es_patience or val_pos_count >= es_min_val_pos)

        config["fold_batch_composition"][f"fold_{fold + 1}"] = {"n_pos": n_pos_batch, "n_hard": n_hard_batch, "n_norm": n_norm_batch}
        config["fold_flatten_dropout"][f"fold_{fold + 1}"] = fold_fdrop
        config["fold_bio_dropout"][f"fold_{fold + 1}"] = fold_bdrop
        config["fold_early_stopping_active"][f"fold_{fold + 1}"] = bool(fold_es_active)

        print(
            f"Train: {len(train_pos_idx):,} Pos | {len(train_neg_idx):,} Neg (hard={len(neg_hard_idx):,}) | "
            f"Val Pos={val_pos_count:,} | batch={n_pos_batch}/{n_hard_batch}/{n_norm_batch} | "
            f"fdrop={fold_fdrop:g} bdrop={fold_bdrop:g} z_clip={args.z_clip:g} | es={'on' if fold_es_active else 'off'}"
        )

        # Slice validation arrays
        Xval_enc = Train_Pool_enc[val_idx].astype(np.float32)
        Xval_pbase = Train_Pool_pbin[val_idx].astype(np.float32)
        Xval_pbio = Train_Pool_pbio[val_idx].astype(np.float32) if use_pos_biophys else None
        y_val_gt = Val_y

        # Fit StandardScaler strictly on Train fold + symmetric z-clipping (zero leakage)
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

        print(f"\n--- BIOPHYSICAL BIOFUSION v3 ({resolved_arch} / {resolved_subset}) ---")
        random.seed(fold_seed)
        np.random.seed(fold_seed)
        tf.random.set_seed(fold_seed)

        model_v3 = Crispr_SGRU_BioFusion_v3(
            arch=resolved_arch,
            bio_feature_dim=feature_dim,
            base_position_dim=21,
            biophys_position_dim=5,
            learning_rate=args.learning_rate,
            bio_gate_bias_initializer=bio_gate_bias,
            pos_biophys_gate_bias=args.pos_biophys_gate_bias,
            flatten_dropout=fold_fdrop,
            bio_dropout=fold_bdrop,
            l2_reg=args.l2_reg,
            bio_l2_reg=args.bio_l2_reg,
        )
        init_hash = get_model_weights_hash(model_v3)
        print(f"Init hash: {init_hash} | Parameters: {model_v3.count_params():,}")
        config["init_hashes"][f"fold_{fold + 1}_v3"] = init_hash

        gen = BioFusionV3Generator(
            pos_enc=Train_Pool_enc[train_pos_idx], pos_bio=Train_Pos_bio,
            pos_pbin=Train_Pool_pbin[train_pos_idx],
            pos_pbio=Train_Pool_pbio[train_pos_idx] if use_pos_biophys else None,
            hard_enc=Train_Pool_enc[neg_hard_idx], hard_bio=Neg_Hard_bio,
            hard_pbin=Train_Pool_pbin[neg_hard_idx],
            hard_pbio=Train_Pool_pbio[neg_hard_idx] if use_pos_biophys else None,
            norm_enc=Train_Pool_enc[neg_norm_idx], norm_bio=Neg_Norm_bio,
            norm_pbin=Train_Pool_pbin[neg_norm_idx],
            norm_pbio=Train_Pool_pbio[neg_norm_idx] if use_pos_biophys else None,
            batch_size=BATCH_SIZE, steps_per_epoch=steps_per_epoch,
            seed=fold_seed, n_pos=n_pos_batch, n_hard=n_hard_batch,
            include_pos_biophys=use_pos_biophys,
        )

        weight_path = os.path.join(save_dir_model, f"fold{fold + 1}.weights.h5")
        val_inputs = (Xval_enc, Xval_bio, Xval_pbase, Xval_pbio) if use_pos_biophys else (Xval_enc, Xval_bio, Xval_pbase)
        callbacks = [
            ValidationFullBCEDiceLoss(val_inputs, y_val_gt, args.eval_batch_size),
            ReduceLROnPlateau(monitor="val_full_loss", mode="min", factor=0.5, patience=4, min_lr=1e-6, verbose=1),
            ModelCheckpoint(weight_path, monitor="val_full_loss", mode="min", save_best_only=True, save_weights_only=True, verbose=0),
        ]
        if fold_es_active:
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_full_loss", mode="min", patience=args.early_stopping_patience,
                    restore_best_weights=False, verbose=1,
                )
            )

        print("Training...")
        history = model_v3.fit(gen.flow(), epochs=EPOCHS, steps_per_epoch=steps_per_epoch, callbacks=callbacks, verbose=2)
        if not os.path.exists(weight_path):
            print(f"[ERROR] Checkpoint not found: {weight_path}")
            sys.exit(1)

        epochs_run = len(history.epoch)
        config["fold_epochs_run"][f"fold_{fold + 1}"] = epochs_run
        pd.DataFrame(history.history).assign(epoch=np.arange(1, epochs_run + 1)).to_csv(
            os.path.join(history_dir, f"fold{fold + 1}_biofusion_v3_history.csv"), index=False
        )

        best_epoch = int(np.argmin(history.history["val_full_loss"])) + 1
        print(f"Best epoch (val_full_loss): {best_epoch} / {epochs_run}")

        model_v3.load_weights(weight_path)
        val_probs = positive_probability(model_v3.predict(val_inputs, batch_size=args.eval_batch_size, verbose=0))
        thresh_val, _ = find_optimal_fbeta_threshold(y_val_gt, val_probs, beta=args.threshold_beta)
        val_metrics = compute_metrics(y_val_gt, val_probs, thresh_val)
        print(f"BioFusion v3 ({resolved_arch} Validation): {val_metrics} (threshold={thresh_val:.6f})")

        results_folds.append({
            "Fold": f"Fold_{fold + 1}", "split": "val", "Best_Epoch": best_epoch,
            "Threshold": thresh_val, "AUROC": val_metrics["AUROC"], "PRAUC": val_metrics["PRAUC"],
            "F1": val_metrics["F1"], "Precision": val_metrics["Precision"],
            "Recall": val_metrics["Recall"], "MCC": val_metrics["MCC"],
        })

        fold_oof = pd.DataFrame({"source_id": val_source_ids, "fold": fold + 1, "y_true": y_val_gt, "y_prob": val_probs})
        fold_oof.to_csv(os.path.join(predictions_dir, f"fold{fold + 1}_biofusion_v3_val.csv"), index=False)
        oof_frames.append(fold_oof)
        fold_artifacts.append({
            "weights_path": weight_path, "scaler_path": scaler_path,
            "flatten_dropout": fold_fdrop, "bio_dropout": fold_bdrop,
        })

        config["best_selections"][f"fold_{fold + 1}"] = {
            "epoch": best_epoch, "epochs_run": epochs_run,
            "val_full_loss": float(history.history["val_full_loss"][best_epoch - 1]),
            "val_full_bce": float(history.history["val_full_bce"][best_epoch - 1]),
            "val_full_dice": float(history.history["val_full_dice"][best_epoch - 1]),
            "validation_threshold": float(thresh_val),
        }

        del model_v3, gen, callbacks, history, Xval_enc, Xval_pbase, Xval_pbio, Xval_bio, Xval_bio_raw, val_inputs, val_probs
        del Train_Pos_bio, Neg_Hard_bio, Neg_Norm_bio, Train_Pos_bio_raw, Neg_Hard_bio_raw, Neg_Norm_bio_raw, scaler
        K.clear_session()
        gc.collect()
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

    del Train_Pool_enc, Train_Pool_pbin, Train_Pool_pbio, Train_Pool_bio_raw
    gc.collect()

    # Pool OOF predictions -> fit 1-param temperature -> lock median-fold F_beta threshold
    oof = pd.concat(oof_frames, ignore_index=True).sort_values("source_id").reset_index(drop=True)
    if oof["source_id"].duplicated().any() or not np.array_equal(oof["source_id"].to_numpy(), np.sort(expected_oof_ids)):
        raise RuntimeError("OOF predictions must cover every development row exactly once")
    if np.intersect1d(expected_oof_ids, test_source_ids).size:
        raise RuntimeError("Validation and Test source rows overlap")

    oof_y = oof["y_true"].to_numpy()
    oof_raw_probs = oof["y_prob"].to_numpy()
    oof_threshold_raw, _ = find_optimal_fbeta_threshold(oof_y, oof_raw_probs, beta=args.threshold_beta)

    oof_temperature, oof_nll_raw, oof_nll_cal = fit_oof_temperature(oof_y, oof_raw_probs)
    oof_cal_probs = apply_temperature(oof_raw_probs, oof_temperature)
    oof["y_prob_calibrated"] = oof_cal_probs
    oof_threshold_pooled, oof_fbeta_pooled = find_optimal_fbeta_threshold(oof_y, oof_cal_probs, beta=args.threshold_beta)

    fold_cal_thresholds = []
    for fold_id in range(1, num_folds + 1):
        fold_mask = oof["fold"].to_numpy() == fold_id
        fold_th_cal, _ = find_optimal_fbeta_threshold(oof_y[fold_mask], oof_cal_probs[fold_mask], beta=args.threshold_beta)
        fold_cal_thresholds.append(float(fold_th_cal))
    ensemble_threshold = float(np.median(fold_cal_thresholds))
    oof_f1 = float(compute_metrics(oof_y, oof_cal_probs, ensemble_threshold)["F1"])
    oof_ap = float(average_precision_score(oof_y, oof_cal_probs))

    config.update({
        "oof_temperature": float(oof_temperature),
        "oof_nll_raw": float(oof_nll_raw),
        "oof_nll_calibrated": float(oof_nll_cal),
        "oof_threshold_raw": float(oof_threshold_raw),
        "oof_threshold_pooled": float(oof_threshold_pooled),
        "oof_fbeta_pooled": float(oof_fbeta_pooled),
        "fold_calibrated_thresholds": fold_cal_thresholds,
        "ensemble_threshold": float(ensemble_threshold),
        "oof_threshold_f1": float(oof_f1),
        "oof_average_precision": oof_ap,
        "oof_rows": len(oof),
        "status": "threshold_locked_before_test",
    })

    print(f"OOF temperature scaling: T={oof_temperature:.4f} (NLL {oof_nll_raw:.6f} -> {oof_nll_cal:.6f}) | OOF AP={oof_ap:.4f}")
    print(f"Per-fold calibrated F{args.threshold_beta:g} thresholds: {[round(t, 4) for t in fold_cal_thresholds]} -> Locked median={ensemble_threshold:.6f}")

    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    oof.to_csv(os.path.join(predictions_dir, "biofusion_v3_oof_val.csv"), index=False)

    if args.validation_only:
        pd.DataFrame(results_folds).to_csv(os.path.join(run_dir, "E3_biofusion_v3_per_fold.csv"), index=False)
        config["oof_metrics"] = compute_metrics(oof_y, oof_cal_probs, ensemble_threshold)
        config["status"] = "validation_complete"
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        print(f"Validation OOF: {config['oof_metrics']}\nSaved: {run_dir}")
        return

    print(f"\nCV complete. Locked Median-Fold Calibrated OOF F{args.threshold_beta:g} threshold: {ensemble_threshold:.6f}")
    print(f"Evaluating five-checkpoint Regime-Adaptive BioFusion v3 ({resolved_arch}/{resolved_subset}) ensemble on Test...")
    test_probs, test_fold_probs = score_ensemble_rows_v3(
        fold_artifacts, Xtest_raw, extractor_v3, args.learning_rate,
        arch=resolved_arch,
        temperature=oof_temperature, return_fold_probs=True,
        eval_batch_size=args.eval_batch_size, l2_reg=args.l2_reg,
        bio_l2_reg=args.bio_l2_reg, bio_gate_bias=bio_gate_bias,
        pos_biophys_gate_bias=args.pos_biophys_gate_bias, z_clip=args.z_clip,
        bio20_indices=bio20_indices,
    )
    y_test_gt = Xtest_raw[:, 2].astype(int)
    test_metrics = compute_metrics(y_test_gt, test_probs, ensemble_threshold)
    test_pred = (test_probs >= ensemble_threshold).astype(int)

    pd.DataFrame({"source_id": test_source_ids, "y_true": y_test_gt, "y_prob": test_probs, "y_pred": test_pred}).to_csv(
        os.path.join(predictions_dir, "ensemble_biofusion_v3_test.csv"), index=False
    )
    pd.DataFrame({
        "source_id": test_source_ids, "y_true": y_test_gt,
        **{f"fold{i + 1}_prob": test_fold_probs[:, i] for i in range(test_fold_probs.shape[1])},
        "ensemble_prob": test_probs,
    }).to_csv(os.path.join(predictions_dir, "ensemble_biofusion_v3_test_folds.csv"), index=False)

    df_folds = pd.DataFrame(results_folds)
    metrics_cols = ["Best_Epoch", "Threshold", "AUROC", "PRAUC", "F1", "Precision", "Recall", "MCC"]
    summary_rows = []
    for stat in ("Mean", "Std"):
        row = {"Fold": stat, "split": "val"}
        for metric in metrics_cols:
            row[metric] = df_folds[metric].mean() if stat == "Mean" else df_folds[metric].std(ddof=0)
        summary_rows.append(row)
    summary_rows.append({"Fold": "Ensemble_5", "split": "test", "Best_Epoch": np.nan, "Threshold": ensemble_threshold, **test_metrics})

    df_folds.to_csv(os.path.join(run_dir, "E3_biofusion_v3_per_fold.csv"), index=False)
    pd.DataFrame(summary_rows).to_csv(os.path.join(run_dir, "E3_biofusion_v3_summary.csv"), index=False)
    config["status"] = "complete"
    config["test_metrics"] = test_metrics
    config["ensemble_checkpoints"] = [os.path.relpath(item["weights_path"], run_dir) for item in fold_artifacts]
    config["ensemble_scalers"] = [os.path.relpath(item["scaler_path"], run_dir) for item in fold_artifacts]
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"\nValidation CV mean/std and Test results from one Regime-Adaptive BioFusion v3 ({resolved_arch}/{resolved_subset}) ensemble:")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nSaved: {run_dir}\nTotal time: {datetime.now() - start_time}")


if __name__ == "__main__":
    main()
