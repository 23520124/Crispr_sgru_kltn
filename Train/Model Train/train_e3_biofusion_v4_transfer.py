"""E3 BioFusion v4.1 Transfer Learning — Pre-trained on CHANGE-seq -> Gentle 2-Stage Fine-Tuning.

Standalone transfer-learning extension of `train_e3_biofusion_v4.py` (leaves all v2, v3,
and v4.1 from-scratch files 100% untouched):

1. Zero-Leakage Source Domain (`CHANGE-seq`, 110 guides, 2.87M pairs, 67,476 positives):
   - Verified 0 shared sgRNAs, 0 shared positive pairs, and 0 label conflicts against all
     7 target datasets (K562, HEK293t, I1, I2, II5, II6, BE3).
   - Loads fold-matched pre-trained v4.1 weights (`fold{k}.weights.h5` -> target fold `k`),
     preserving ensemble diversity across the 5 target folds.
   - Fits a fresh Train-only StandardScaler (+ z-clip [-6, 6]) strictly on each target fold.
2. Catastrophic-Forgetting-Safe Two-Stage Fine-Tuning:
   - Logs Epoch-0 zero-shot validation metrics immediately after loading pre-trained weights.
   - Stage 1 (Warmup, default 4 epochs, lr=1e-4): freezes sequence backbone (`Conv2D` + 3
     `BiGRU` layers) and adapts `pos_biophys`, global bio encoder, FiLM/CrossGate, and head
     to the target scaler, indel channels, and in-cellulo prior without corrupting backbone weights.
   - Stage 2 (Full Fine-Tuning, default 30 epochs, lr=3e-5): unfreezes all layers with a gentle
     learning rate + ReduceLROnPlateau + sample-size-gated validation monitor + Greedy Top-3
     Model Soup (`min_ckpt_epoch=2` so early optimal adaptation is never missed).
3. Identical v4.1 Split & Post-Processing Parity:
   - Exact bit-for-bit `seed=42` 85/15 holdout & 5-fold StratifiedKFold split parity.
   - Same `BCETverskyLoss` (one-sided pos LS=0.01, alpha_fp=0.40, beta_fn=0.60), Per-Fold Platt
     Scaling (a_k > 0, b_k), Pooled OOF F1.5 Max-Margin Midpoint threshold locking, and 5-Fold
     Calibrated Logit-Mean single-pass Test evaluation.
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
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import tensorflow.keras.backend as K

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))
sys.path.insert(0, CURRENT_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "Train"))

from biological_features import extract_features_batch
from biophysical_features_v3 import BiophysicalFeatureExtractorV3, encode_biophysical_v3_fast
from MODEL_E3_BioFusion_v4 import Crispr_SGRU_BioFusion_v4, BCETverskyLoss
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
from train_e3_biofusion_v4 import (
    DROPPED_COLLINEAR_BIOPHYS,
    sigmoid_np,
    fit_platt_fold,
    apply_platt_logits,
    resolve_v4_bio20_subset,
    _eval_full_val_metrics,
    ValidationPRAndGreedySoup,
    score_ensemble_rows_v4,
)

DEFAULT_PRETRAINED_DIR = os.path.join(
    BASE_DIR, "weights", "CHANGE-seq_E3_biophys_v4_1_ensemble_20261125_030203"
)

# Layers frozen during Stage-1 adapter/fusion warmup (core sequence Inception + 3-layer BiGRU)
BACKBONE_LAYER_PREFIXES = ("conv2d", "bidirectional")


def resolve_pretrained_fold_paths(pretrained_dir, num_folds=5):
    """Locate and verify all 5 pre-trained fold weight files inside pretrained_dir."""
    pretrained_dir = os.path.abspath(pretrained_dir)
    if not os.path.isdir(pretrained_dir):
        raise FileNotFoundError(f"Pretrained directory not found: {pretrained_dir}")
    paths = []
    for k in range(1, num_folds + 1):
        cand = os.path.join(pretrained_dir, "biofusion_v4", f"fold{k}.weights.h5")
        if not os.path.isfile(cand):
            raise FileNotFoundError(f"Missing pretrained fold weights: {cand}")
        paths.append(cand)
    return paths


def set_backbone_trainable(model, trainable):
    """Toggle trainability of sequence backbone (4 Conv2D + 3 BiGRU) layers."""
    toggled = []
    backbone_types = (tf.keras.layers.Conv2D, tf.keras.layers.Bidirectional)
    for layer in model.layers:
        is_backbone = isinstance(layer, backbone_types) or (
            isinstance(getattr(layer, "name", None), str)
            and layer.name.startswith(BACKBONE_LAYER_PREFIXES)
        )
        if is_backbone:
            layer.trainable = bool(trainable)
            toggled.append(layer.name or type(layer).__name__)
    return toggled


def recompile_v4(model, learning_rate, alpha_fp=0.40, beta_fn=0.60, label_smoothing=0.01):
    """Recompile BioFusion v4 model with fresh optimizer state after changing trainability."""
    loss_fn = BCETverskyLoss(
        bce_weight=0.5,
        tversky_weight=0.5,
        alpha_fp=alpha_fp,
        beta_fn=beta_fn,
        label_smoothing=label_smoothing,
    )
    model.compile(
        loss=loss_fn,
        optimizer=Adam(learning_rate=float(learning_rate)),
        metrics=[
            tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
            tf.keras.metrics.AUC(curve="ROC", name="auroc"),
        ],
    )


def main(argv=None):
    training_profile_path = os.path.join(CURRENT_DIR, "biofusion_training_profile.json")
    with open(training_profile_path, "r", encoding="utf-8") as handle:
        training_profile = json.load(handle)

    if training_profile["split_protocol"] != "classwise_holdout_stratified_fivefold":
        raise ValueError(f"Unsupported split protocol: {training_profile['split_protocol']}")

    default_eval_batch_size = int(training_profile.get("eval_batch_size", 2048))
    default_l2_reg = float(training_profile.get("l2_reg", 1e-4))
    es_min_val_pos = int(training_profile.get("early_stopping_min_val_pos", 50))
    hard_quota = int(training_profile.get("hard_negative_per_batch", 16))
    fdrop_small = float(training_profile.get("flatten_dropout_small_pos", 0.30))
    fdrop_large = float(training_profile.get("flatten_dropout_large_pos", 0.15))
    fdrop_threshold = int(training_profile.get("flatten_dropout_pos_threshold", 150))

    parser = argparse.ArgumentParser(
        description="E3 BioFusion v4.1 Transfer Learning (CHANGE-seq Pre-trained -> 2-Stage Fine-Tune)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train_e3_biofusion_v4_transfer.py --dataset I2
  python train_e3_biofusion_v4_transfer.py --dataset II5
  python train_e3_biofusion_v4_transfer.py --dataset II6
  python train_e3_biofusion_v4_transfer.py --dataset BE3
        """,
    )
    parser.add_argument(
        "--dataset", type=str, default="I2",
        choices=["II5", "II6", "K562", "BE3", "hek", "I1", "I2"],
        help="Target dataset to fine-tune on (CHANGE-seq excluded as source domain)",
    )
    parser.add_argument(
        "--pretrained-dir", type=str, default=DEFAULT_PRETRAINED_DIR,
        help="Path to pre-trained CHANGE-seq v4.1 run directory",
    )
    parser.add_argument(
        "--feature-subset", type=str, default="clean17", choices=["clean17", "full20"],
        help="Must match pre-trained model feature subset (default: clean17 = 61d)",
    )
    parser.add_argument("--csv", default=None, help="Optional target CSV override")
    parser.add_argument("--split-seed", type=int, default=training_profile["split_seed"])
    parser.add_argument("--train-seed", type=int, default=training_profile["train_seed"])
    parser.add_argument("--warmup-epochs", type=int, default=4, help="Stage 1 frozen-backbone warmup epochs")
    parser.add_argument("--warmup-lr", type=float, default=1e-4, help="Stage 1 warmup learning rate")
    parser.add_argument("--warmup-steps", type=int, default=100, help="Steps per epoch during Stage 1 warmup")
    parser.add_argument("--epochs", type=int, default=30, help="Stage 2 full unfrozen fine-tuning epochs")
    parser.add_argument("--learning-rate", type=float, default=3e-5, help="Stage 2 full fine-tuning learning rate")
    parser.add_argument("--steps-per-epoch", type=int, default=None, help="Stage 2 steps/epoch (default: 125 small, 250 large)")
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
    parser.add_argument("--min-ckpt-epoch", type=int, default=2, help="Min Stage-2 epoch for val_pr_auc soup")
    parser.add_argument("--small-min-ckpt-epoch", type=int, default=2, help="Min Stage-2 epoch for val_full_loss soup")
    parser.add_argument("--pr-monitor-min-val-pos", type=int, default=11)
    parser.add_argument("--early-stopping-patience", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=default_eval_batch_size)
    parser.add_argument("--threshold-beta", type=float, default=1.5)
    parser.add_argument("--threshold-agg", type=str, default="median_fold", choices=["pooled", "median_fold"])
    parser.add_argument("--validation-only", action="store_true")

    args = parser.parse_args(argv)
    canonical_name = "HEK293t" if args.dataset == "hek" else args.dataset
    if canonical_name.lower() == "change-seq":
        parser.error("Cannot transfer-learn CHANGE-seq onto itself; choose one of the 7 target datasets.")

    explicit_es_patience = args.early_stopping_patience is not None
    if args.early_stopping_patience is None:
        args.early_stopping_patience = 8
    if args.epochs < 1 or args.warmup_epochs < 0:
        parser.error("Stage-2 epochs must be >= 1 and warmup-epochs >= 0")

    pretrained_fold_paths = resolve_pretrained_fold_paths(args.pretrained_dir, num_folds=5)
    pretrained_cfg_path = os.path.join(os.path.abspath(args.pretrained_dir), "config.json")
    pretrained_source_name = "CHANGE-seq"
    if os.path.isfile(pretrained_cfg_path):
        with open(pretrained_cfg_path, "r", encoding="utf-8") as f:
            pre_cfg = json.load(f)
        pretrained_source_name = str(pre_cfg.get("dataset", "CHANGE-seq"))
        if pre_cfg.get("feature_subset", "clean17") != args.feature_subset:
            raise ValueError(
                f"Feature subset mismatch: pretrained={pre_cfg.get('feature_subset')} vs args={args.feature_subset}"
            )
        if pretrained_source_name.lower() == canonical_name.lower():
            raise ValueError(f"Source and target datasets must differ (both {canonical_name})")

    data_name = args.dataset
    dataset_root = os.path.join(BASE_DIR, training_profile["dataset_directory"])
    file_path = os.path.abspath(args.csv or os.path.join(dataset_root, canonical_name + ".csv"))
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Preprocessed dataset not found: {file_path}")
    preprocessing_metadata_path = os.path.splitext(file_path)[0] + ".json"
    if not os.path.isfile(preprocessing_metadata_path):
        raise FileNotFoundError(f"Preprocessing metadata not found: {preprocessing_metadata_path}")
    with open(preprocessing_metadata_path, "r", encoding="utf-8") as meta_handle:
        preprocessing_metadata = json.load(meta_handle)

    dataset_file_hash = compute_file_hash(file_path)
    preprocessing_metadata_hash = compute_file_hash(preprocessing_metadata_path)

    # Exact v2/v4.1 split protocol: load_data -> classwise 85/15 -> vstack(Neg, Pos) -> 5-fold SKF
    Negative, Positive, all_rows = load_data(file_path)
    total_neg, total_pos = len(Negative), len(Positive)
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

    # Adaptive fine-tune step budget (prevents catastrophic forgetting on tiny datasets)
    if args.steps_per_epoch is not None:
        steps_per_epoch = int(args.steps_per_epoch)
    else:
        steps_per_epoch = 250 if total_pos >= 500 else 125
    warmup_steps = min(int(args.warmup_steps), steps_per_epoch)
    BATCH_SIZE = int(training_profile["batch_size"])

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    src_tag = pretrained_source_name.replace("-", "")
    run_label = f"v4_1_transfer_{src_tag}" + ("_valonly" if args.validation_only else "_ensemble")
    run_dir = os.path.join(BASE_DIR, "weights", f"{data_name}_E3_biophys_{run_label}_{run_id}")
    save_dir_model = os.path.join(run_dir, "biofusion_v4")
    history_dir = os.path.join(run_dir, "history")
    features_dir = os.path.join(run_dir, "features")
    predictions_dir = os.path.join(run_dir, "predictions")
    for d in (run_dir, save_dir_model, history_dir, features_dir, predictions_dir):
        os.makedirs(d, exist_ok=True)

    extractor_v3 = BiophysicalFeatureExtractorV3(indel_mode="gap-base", pam_mode="first", include_gc=True)
    bio20_indices, feature_names = resolve_v4_bio20_subset(extractor_v3.get_feature_names(), args.feature_subset)
    feature_dim = len(feature_names)

    print(f"\n{'='*80}")
    print(f"E3 — UNIFIED BIOFUSION v4.1 TRANSFER LEARNING ({pretrained_source_name} -> {canonical_name})")
    print(f"Pretrained : {os.path.abspath(args.pretrained_dir)}")
    print(f"Target CSV : {file_path} ({total_pos:,} Pos | {total_neg:,} Neg)")
    print(f"Stage 1    : {args.warmup_epochs} ep frozen-backbone warmup (lr={args.warmup_lr:g}, steps={warmup_steps})")
    print(f"Stage 2    : {args.epochs} ep full unfrozen fine-tune (lr={args.learning_rate:g}, steps={steps_per_epoch})")
    print(f"Monitor    : val_pr_auc(ep>={args.min_ckpt_epoch}) if N_val_pos>={args.pr_monitor_min_val_pos} else "
          f"val_full_loss(ep>={args.small_min_ckpt_epoch}) + Greedy Top-{args.soup_top_k} Soup")
    print(f"Calib/Th   : Per-Fold Platt + Logit-Mean | {args.threshold_agg}(F{args.threshold_beta:g})")
    print(f"Output     : {run_dir}")
    print(f"{'='*80}\n")

    config = {
        "pipeline_version": "e3_biofusion_v4_1_transfer",
        "arch": "unified_v4_1",
        "transfer_source_dataset": pretrained_source_name,
        "transfer_pretrained_dir": os.path.abspath(args.pretrained_dir),
        "transfer_pretrained_checkpoints": pretrained_fold_paths,
        "transfer_warmup_epochs": int(args.warmup_epochs),
        "transfer_warmup_lr": float(args.warmup_lr),
        "transfer_warmup_steps": int(warmup_steps),
        "transfer_finetune_epochs": int(args.epochs),
        "transfer_finetune_lr": float(args.learning_rate),
        "transfer_finetune_steps": int(steps_per_epoch),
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
        "feature_dim": feature_dim,
        "bio_z_clip": float(args.z_clip),
        "feature_names": feature_names,
        "run_id": run_id,
        "total_pos": total_pos,
        "total_neg": total_neg,
        "split_seed": int(args.split_seed),
        "train_seed": int(args.train_seed),
        "batch_size": BATCH_SIZE,
        "modality_dropout": float(args.modality_dropout),
        "l2_reg": float(args.l2_reg),
        "bio_l2_reg": float(args.bio_l2_reg),
        "tversky_alpha_fp": float(args.tversky_alpha_fp),
        "tversky_beta_fn": float(args.tversky_beta_fn),
        "label_smoothing": float(args.label_smoothing),
        "soup_top_k": int(args.soup_top_k),
        "pr_monitor_min_val_pos": int(args.pr_monitor_min_val_pos),
        "threshold_beta": float(args.threshold_beta),
        "threshold_agg": args.threshold_agg,
        "zero_shot_val_metrics": {},
        "warmup_end_val_metrics": {},
        "fold_batch_composition": {},
        "fold_flatten_dropout": {},
        "fold_bio_dropout": {},
        "fold_epochs_run": {},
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
        fold_seed = int(args.train_seed) + fold * 100
        pre_w_path = pretrained_fold_paths[fold]
        print(f"\n{'='*72}")
        print(f"Fold {fold + 1}/{num_folds} | Seed={fold_seed} | Pretrained={os.path.basename(pre_w_path)}")
        print(f"{'='*72}")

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

        Xval_enc = Train_Pool_enc[val_idx].astype(np.float32)
        Xval_pbase = Train_Pool_pbin[val_idx].astype(np.float32)
        Xval_pbio = Train_Pool_pbio[val_idx].astype(np.float32)
        y_val_gt = Val_y

        # Fit fresh StandardScaler strictly on Target Train fold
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
            if len(Neg_Hard_bio_raw) > 0 else np.empty((0, feature_dim), dtype=np.float32)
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
            learning_rate=args.warmup_lr,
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
        model_v4.load_weights(pre_w_path)
        pre_hash = get_model_weights_hash(model_v4)

        val_inputs = (Xval_enc, Xval_bio, Xval_pbase, Xval_pbio)

        # Diagnostic Epoch-0 Zero-Shot Validation check
        zs_probs = positive_probability(model_v4.predict(val_inputs, batch_size=args.eval_batch_size, verbose=0))
        zs_pr, zs_au, zs_bce, zs_tv, zs_loss = _eval_full_val_metrics(
            y_val_gt, zs_probs, alpha_fp=args.tversky_alpha_fp, beta_fn=args.tversky_beta_fn
        )
        config["zero_shot_val_metrics"][f"fold_{fold + 1}"] = {
            "pr_auc": zs_pr, "auroc": zs_au, "val_full_loss": zs_loss, "pretrained_hash": pre_hash,
        }
        print(f"Epoch-0 Zero-Shot ({pretrained_source_name} -> {canonical_name}): "
              f"Val AUROC={zs_au:.4f} | Val PR={zs_pr:.4f} | Val FullLoss={zs_loss:.4f}")

        # Stage 1: Frozen-backbone warmup (adapts bio/fusion/head to target scaler & indel channels)
        hist_frames = []
        if args.warmup_epochs > 0:
            frozen = set_backbone_trainable(model_v4, False)
            recompile_v4(
                model_v4, learning_rate=args.warmup_lr,
                alpha_fp=args.tversky_alpha_fp, beta_fn=args.tversky_beta_fn,
                label_smoothing=args.label_smoothing,
            )
            gen_warm = BioFusionV3Generator(
                pos_enc=Train_Pool_enc[train_pos_idx], pos_bio=Train_Pos_bio,
                pos_pbin=Train_Pool_pbin[train_pos_idx], pos_pbio=Train_Pool_pbio[train_pos_idx],
                hard_enc=Train_Pool_enc[neg_hard_idx], hard_bio=Neg_Hard_bio,
                hard_pbin=Train_Pool_pbin[neg_hard_idx], hard_pbio=Train_Pool_pbio[neg_hard_idx],
                norm_enc=Train_Pool_enc[neg_norm_idx], norm_bio=Neg_Norm_bio,
                norm_pbin=Train_Pool_pbin[neg_norm_idx], norm_pbio=Train_Pool_pbio[neg_norm_idx],
                batch_size=BATCH_SIZE, steps_per_epoch=warmup_steps,
                seed=fold_seed + 17, n_pos=n_pos_batch, n_hard=n_hard_batch,
                include_pos_biophys=True,
            )
            print(f"Stage 1 Warmup ({args.warmup_epochs} ep, lr={args.warmup_lr:g}, frozen={len(frozen)} backbone layers)...")
            h1 = model_v4.fit(gen_warm.flow(), epochs=args.warmup_epochs, steps_per_epoch=warmup_steps, verbose=2)
            hist_frames.append(
                pd.DataFrame(h1.history).assign(stage="warmup", epoch=np.arange(1, len(h1.epoch) + 1))
            )
            del gen_warm

            w_probs = positive_probability(model_v4.predict(val_inputs, batch_size=args.eval_batch_size, verbose=0))
            w_pr, w_au, w_bce, w_tv, w_loss = _eval_full_val_metrics(
                y_val_gt, w_probs, alpha_fp=args.tversky_alpha_fp, beta_fn=args.tversky_beta_fn
            )
            config["warmup_end_val_metrics"][f"fold_{fold + 1}"] = {
                "pr_auc": w_pr, "auroc": w_au, "val_full_loss": w_loss,
            }
            print(f"Post-Warmup Val: AUROC={w_au:.4f} | PR={w_pr:.4f} | FullLoss={w_loss:.4f}")

        # Stage 2: Full end-to-end gentle fine-tuning
        set_backbone_trainable(model_v4, True)
        recompile_v4(
            model_v4, learning_rate=args.learning_rate,
            alpha_fp=args.tversky_alpha_fp, beta_fn=args.tversky_beta_fn,
            label_smoothing=args.label_smoothing,
        )

        gen_ft = BioFusionV3Generator(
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

        use_pr_monitor = val_pos_count >= int(args.pr_monitor_min_val_pos)
        fold_monitor = "val_pr_auc" if use_pr_monitor else "val_full_loss"
        fold_mode = "max" if use_pr_monitor else "min"
        fold_min_ep = int(args.min_ckpt_epoch if use_pr_monitor else args.small_min_ckpt_epoch)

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
                factor=0.5, patience=4, min_lr=1e-6, verbose=1,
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

        print(f"Stage 2 Full Fine-Tuning ({args.epochs} ep, lr={args.learning_rate:g}, "
              f"monitor={fold_monitor}/{fold_mode}, min_ckpt_ep={fold_min_ep})...")
        h2 = model_v4.fit(gen_ft.flow(), epochs=args.epochs, steps_per_epoch=steps_per_epoch, callbacks=callbacks, verbose=2)
        epochs_run = len(h2.epoch)
        config["fold_epochs_run"][f"fold_{fold + 1}"] = epochs_run
        hist_frames.append(
            pd.DataFrame(h2.history).assign(stage="finetune", epoch=np.arange(1, epochs_run + 1))
        )
        pd.concat(hist_frames, ignore_index=True).to_csv(
            os.path.join(history_dir, f"fold{fold + 1}_biofusion_v4_transfer_history.csv"), index=False
        )

        soup_info = soup_cb.finalize_greedy_soup(model_v4)
        weight_path = os.path.join(save_dir_model, f"fold{fold + 1}.weights.h5")
        model_v4.save_weights(weight_path)

        val_probs = soup_info["val_probs"]
        best_epoch = soup_info["best_epoch"]
        thresh_val, _ = find_optimal_fbeta_threshold(y_val_gt, val_probs, beta=args.threshold_beta)
        val_metrics = compute_metrics(y_val_gt, val_probs, thresh_val)
        print(
            f"Greedy Soup Stage-2 epochs={soup_info['selected_epochs']} (top-{args.soup_top_k}={soup_info['top_k_epochs']}) | "
            f"Val AU={val_metrics['AUROC']:.4f} PR={val_metrics['PRAUC']:.4f} F1={val_metrics['F1']:.4f} "
            f"P={val_metrics['Precision']:.4f} R={val_metrics['Recall']:.4f} MCC={val_metrics['MCC']:.4f}"
        )

        results_folds.append({
            "Fold": f"Fold_{fold + 1}", "split": "val", "Best_Epoch": best_epoch,
            "Soup_Epochs": ",".join(str(e) for e in soup_info["selected_epochs"]),
            "Threshold": thresh_val, "AUROC": val_metrics["AUROC"], "PRAUC": val_metrics["PRAUC"],
            "F1": val_metrics["F1"], "Precision": val_metrics["Precision"],
            "Recall": val_metrics["Recall"], "MCC": val_metrics["MCC"],
        })

        fold_oof = pd.DataFrame({
            "source_id": val_source_ids, "fold": fold + 1, "y_true": y_val_gt, "y_prob": val_probs,
        })
        fold_oof.to_csv(os.path.join(predictions_dir, f"fold{fold + 1}_biofusion_v4_val.csv"), index=False)
        oof_frames.append(fold_oof)
        fold_artifacts.append({
            "weights_path": weight_path, "scaler_path": scaler_path,
            "flatten_dropout": fold_fdrop, "bio_dropout": fold_bdrop,
        })
        config["best_selections"][f"fold_{fold + 1}"] = {
            "monitor": soup_info["monitor"], "best_epoch": best_epoch,
            "soup_epochs": soup_info["selected_epochs"], "top_k_epochs": soup_info["top_k_epochs"],
            "val_pr_auc": soup_info["val_pr_auc"], "val_full_loss": soup_info["val_full_loss"],
        }

        del model_v4, gen_ft, callbacks, soup_cb, h2, Xval_enc, Xval_pbase, Xval_pbio, Xval_bio, Xval_bio_raw, val_inputs, val_probs
        del Train_Pos_bio, Neg_Hard_bio, Neg_Norm_bio, Train_Pos_bio_raw, Neg_Hard_bio_raw, Neg_Norm_bio_raw, scaler
        K.clear_session()
        gc.collect()
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

    del Train_Pool_enc, Train_Pool_pbin, Train_Pool_pbio, Train_Pool_bio_raw
    gc.collect()

    # Per-Fold Platt Calibration + Pooled OOF F1.5 Locking (Zero Test Access)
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

    config.update({
        "platt_params": platt_params,
        "fold_calibrated_thresholds": fold_cal_thresholds,
        "oof_threshold_pooled": float(oof_threshold_pooled),
        "oof_threshold_median": float(oof_threshold_median),
        "ensemble_threshold": float(ensemble_threshold),
        "oof_metrics_at_locked": oof_metrics_locked,
        "oof_average_precision": oof_ap,
        "status": "threshold_locked_before_test",
    })
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    oof.to_csv(os.path.join(predictions_dir, "biofusion_v4_oof_val.csv"), index=False)

    print(f"\nOOF Platt Calibration complete | OOF AP={oof_ap:.4f} | "
          f"PR={oof_metrics_locked['PRAUC']:.4f} F1={oof_metrics_locked['F1']:.4f} "
          f"P={oof_metrics_locked['Precision']:.4f} R={oof_metrics_locked['Recall']:.4f} | "
          f"LOCKED ({args.threshold_agg}, F{args.threshold_beta:g})={ensemble_threshold:.6f}")

    if args.validation_only:
        pd.DataFrame(results_folds).to_csv(os.path.join(run_dir, "E3_biofusion_v4_transfer_per_fold.csv"), index=False)
        config["status"] = "validation_complete"
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        return

    print(f"\nEvaluating 5-fold Transfer BioFusion v4.1 ensemble on Test ({canonical_name})...")
    test_probs, test_arith_probs, test_fold_cal, test_fold_raw = score_ensemble_rows_v4(
        fold_artifacts, Xtest_raw, extractor_v3, bio20_indices,
        learning_rate=args.learning_rate, eval_batch_size=args.eval_batch_size,
        l2_reg=args.l2_reg, bio_l2_reg=args.bio_l2_reg,
        bio_gate_bias=args.bio_gate_bias, pos_biophys_gate_bias=args.pos_biophys_gate_bias,
        modality_dropout=args.modality_dropout, tversky_alpha_fp=args.tversky_alpha_fp,
        tversky_beta_fn=args.tversky_beta_fn, label_smoothing=args.label_smoothing,
        z_clip=args.z_clip,
    )
    y_test_gt = Xtest_raw[:, 2].astype(int)
    test_metrics = compute_metrics(y_test_gt, test_probs, ensemble_threshold)
    test_pred = (test_probs >= ensemble_threshold).astype(int)

    pd.DataFrame({
        "source_id": test_source_ids, "y_true": y_test_gt, "y_prob": test_probs, "y_pred": test_pred,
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

    df_folds.to_csv(os.path.join(run_dir, "E3_biofusion_v4_transfer_per_fold.csv"), index=False)
    pd.DataFrame(summary_rows).to_csv(os.path.join(run_dir, "E3_biofusion_v4_transfer_summary.csv"), index=False)
    config["status"] = "complete"
    config["test_metrics"] = test_metrics
    config["ensemble_checkpoints"] = [os.path.relpath(item["weights_path"], run_dir) for item in fold_artifacts]
    config["ensemble_scalers"] = [os.path.relpath(item["scaler_path"], run_dir) for item in fold_artifacts]
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"\nTransfer Learning ({pretrained_source_name} -> {canonical_name}) Summary:")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nSaved: {run_dir}\nTotal time: {datetime.now() - start_time}")


if __name__ == "__main__":
    main()
