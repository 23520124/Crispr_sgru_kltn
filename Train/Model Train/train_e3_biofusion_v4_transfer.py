"""E3 BioFusion v4.1 Main Pipeline — Two-Stage Transfer Learning (Locked Final Config).

Pre-trained on CHANGE-seq (in-vitro, 0 shared sgRNAs with all 7 cellular targets) ->
  - Stage 1 Warmup (4 ep, lr=1e-4, 100 steps): freezes 4 Conv2D + 3 BiGRU sequence backbone layers,
    adapting biophysical encoders, FiLM/CrossGate, and head to target scaler and prior.
  - Stage 2 Full Fine-Tuning (30 ep, lr=3e-5, 125 steps small / 250 large): gentle unfrozen
    fine-tuning + Greedy Top-3 Model Soup + Per-Fold Platt + Median-Fold OOF F1.5 locking.

Self-contained: imports shared utilities directly from `train_e3_biofusion_v4.py`
(zero dependency on `train_e3_biofusion.py`, `train_e3_biofusion_v3.py`, or
`biofusion_training_profile.json`).

Usage:
  python train_e3_biofusion_v4_transfer.py --dataset K562
  python train_e3_biofusion_v4_transfer.py --dataset all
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
from train_e3_biofusion_v4 import (
    DATASET_DIRECTORY,
    SPLIT_SEED,
    TRAIN_SEED,
    NUM_FOLDS,
    TEST_SIZE,
    FEATURE_SUBSET,
    DROPPED_COLLINEAR_BIOPHYS,
    BATCH_SIZE,
    HARD_NEGATIVE_PER_BATCH,
    EVAL_BATCH_SIZE,
    EARLY_STOPPING_MIN_VAL_POS,
    PR_MONITOR_MIN_VAL_POS,
    SOUP_TOP_K,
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
    BioFusionV3Generator,
    sigmoid_np,
    fit_platt_fold,
    apply_platt_logits,
    resolve_v4_bio20_subset,
    _eval_full_val_metrics,
    ValidationPRAndGreedySoup,
    score_ensemble_rows_v4,
)


# =============================================================================
# LOCKED TRANSFER LEARNING HYPERPARAMETERS (Main Proposed Model)
# =============================================================================
DEFAULT_PRETRAINED_DIR = os.path.join(
    BASE_DIR, "weights", "CHANGE-seq_E3_biophys_v4_1_ensemble_20261125_030203"
)
BACKBONE_LAYER_PREFIXES = ("conv2d", "bidirectional")

WARMUP_EPOCHS = 4
WARMUP_LR = 1e-4
WARMUP_STEPS = 100

FINETUNE_EPOCHS = 30
FINETUNE_LR = 3e-5
FINETUNE_STEPS_SMALL = 125
FINETUNE_STEPS_LARGE = 250
FINETUNE_LARGE_POS_THRESHOLD = 500

TRANSFER_MIN_CKPT_EPOCH = 2
TRANSFER_EARLY_STOPPING_PATIENCE = 8

ALL_TARGET_DATASETS = ("K562", "hek", "I1", "I2", "II5", "II6", "BE3")


def resolve_pretrained_fold_paths(pretrained_dir, num_folds=NUM_FOLDS):
    """Locate and verify all 5 pre-trained CHANGE-seq fold weight files."""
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


def recompile_v4(
    model,
    learning_rate,
    alpha_fp=TVERSKY_ALPHA_FP,
    beta_fn=TVERSKY_BETA_FN,
    label_smoothing=LABEL_SMOOTHING,
):
    """Recompile BioFusion v4.1 with fresh Adam optimizer state after toggling trainability."""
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


def run_transfer_target(dataset_arg, pretrained_dir=DEFAULT_PRETRAINED_DIR):
    data_name = "hek" if dataset_arg.lower() in ("hek", "hek293t") else dataset_arg
    canonical_name = "HEK293t" if data_name == "hek" else data_name
    if canonical_name.lower() == "change-seq":
        raise ValueError("Cannot transfer-learn CHANGE-seq onto itself; choose one of the 7 target datasets.")

    pretrained_fold_paths = resolve_pretrained_fold_paths(pretrained_dir, num_folds=NUM_FOLDS)
    pretrained_source_name = "CHANGE-seq"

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

    steps_per_epoch = FINETUNE_STEPS_LARGE if total_pos >= FINETUNE_LARGE_POS_THRESHOLD else FINETUNE_STEPS_SMALL
    warmup_steps = min(WARMUP_STEPS, steps_per_epoch)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(
        BASE_DIR, "weights", f"{data_name}_E3_biophys_v4_1_transfer_CHANGEseq_ensemble_{run_id}"
    )
    save_dir_model = os.path.join(run_dir, "biofusion_v4")
    history_dir = os.path.join(run_dir, "history")
    features_dir = os.path.join(run_dir, "features")
    predictions_dir = os.path.join(run_dir, "predictions")
    for d in (run_dir, save_dir_model, history_dir, features_dir, predictions_dir):
        os.makedirs(d, exist_ok=True)

    extractor_v3 = BiophysicalFeatureExtractorV3(indel_mode="gap-base", pam_mode="first", include_gc=True)
    bio20_indices, feature_names = resolve_v4_bio20_subset(extractor_v3.get_feature_names(), FEATURE_SUBSET)
    feature_dim = len(feature_names)

    print(f"\n{'='*80}")
    print(f"E3 — BIOFUSION-SGRU v4.1 MAIN TRANSFER ({pretrained_source_name} -> {canonical_name})")
    print(f"Pretrained : {os.path.abspath(pretrained_dir)}")
    print(f"Target CSV : {file_path} ({total_pos:,} Pos | {total_neg:,} Neg)")
    print(f"Stage 1    : {WARMUP_EPOCHS} ep frozen-backbone warmup (lr={WARMUP_LR:g}, steps={warmup_steps})")
    print(f"Stage 2    : {FINETUNE_EPOCHS} ep full unfrozen fine-tune (lr={FINETUNE_LR:g}, steps={steps_per_epoch})")
    print(f"Calib/Th   : Per-Fold Platt + Logit-Mean | Locked {THRESHOLD_AGG}(F{THRESHOLD_BETA:g})")
    print(f"Output     : {run_dir}")
    print(f"{'='*80}\n")

    config = {
        "pipeline_version": "e3_biofusion_v4_1_transfer",
        "arch": "unified_v4_1",
        "transfer_source_dataset": pretrained_source_name,
        "transfer_pretrained_dir": os.path.abspath(pretrained_dir),
        "transfer_pretrained_checkpoints": pretrained_fold_paths,
        "transfer_warmup_epochs": WARMUP_EPOCHS,
        "transfer_warmup_lr": WARMUP_LR,
        "transfer_warmup_steps": warmup_steps,
        "transfer_finetune_epochs": FINETUNE_EPOCHS,
        "transfer_finetune_lr": FINETUNE_LR,
        "transfer_finetune_steps": steps_per_epoch,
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
        "split_seed": SPLIT_SEED,
        "train_seed": TRAIN_SEED,
        "batch_size": BATCH_SIZE,
        "modality_dropout": MODALITY_DROPOUT,
        "l2_reg": L2_REG,
        "bio_l2_reg": BIO_L2_REG,
        "tversky_alpha_fp": TVERSKY_ALPHA_FP,
        "tversky_beta_fn": TVERSKY_BETA_FN,
        "label_smoothing": LABEL_SMOOTHING,
        "soup_top_k": SOUP_TOP_K,
        "pr_monitor_min_val_pos": PR_MONITOR_MIN_VAL_POS,
        "threshold_beta": THRESHOLD_BETA,
        "threshold_agg": THRESHOLD_AGG,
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
        fold_seed = TRAIN_SEED + fold * 100
        pre_w_path = pretrained_fold_paths[fold]
        print(f"\n{'='*72}\nFold {fold + 1}/{NUM_FOLDS} | Seed={fold_seed} | Pretrained={os.path.basename(pre_w_path)}\n{'='*72}")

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
            if len(Neg_Hard_bio_raw) > 0 else np.empty((0, feature_dim), dtype=np.float32)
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
            learning_rate=WARMUP_LR,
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
        model_v4.load_weights(pre_w_path)
        pre_hash = get_model_weights_hash(model_v4)
        val_inputs = (Xval_enc, Xval_bio, Xval_pbase, Xval_pbio)

        # Epoch-0 Zero-Shot diagnostic
        zs_probs = positive_probability(model_v4.predict(val_inputs, batch_size=EVAL_BATCH_SIZE, verbose=0))
        zs_pr, zs_au, _, _, zs_loss = _eval_full_val_metrics(Val_y, zs_probs)
        config["zero_shot_val_metrics"][f"fold_{fold + 1}"] = {
            "pr_auc": zs_pr, "auroc": zs_au, "val_full_loss": zs_loss, "pretrained_hash": pre_hash,
        }
        print(f"Epoch-0 Zero-Shot: Val AUROC={zs_au:.4f} | Val PR={zs_pr:.4f} | FullLoss={zs_loss:.4f}")

        # Stage 1: Frozen-backbone warmup
        hist_frames = []
        frozen = set_backbone_trainable(model_v4, False)
        recompile_v4(model_v4, learning_rate=WARMUP_LR)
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
        print(f"Stage 1 Warmup ({WARMUP_EPOCHS} ep, lr={WARMUP_LR:g}, frozen={len(frozen)} backbone layers)...")
        h1 = model_v4.fit(gen_warm.flow(), epochs=WARMUP_EPOCHS, steps_per_epoch=warmup_steps, verbose=2)
        hist_frames.append(pd.DataFrame(h1.history).assign(stage="warmup", epoch=np.arange(1, len(h1.epoch) + 1)))
        del gen_warm

        w_probs = positive_probability(model_v4.predict(val_inputs, batch_size=EVAL_BATCH_SIZE, verbose=0))
        w_pr, w_au, _, _, w_loss = _eval_full_val_metrics(Val_y, w_probs)
        config["warmup_end_val_metrics"][f"fold_{fold + 1}"] = {
            "pr_auc": w_pr, "auroc": w_au, "val_full_loss": w_loss,
        }
        print(f"Post-Warmup Val: AUROC={w_au:.4f} | PR={w_pr:.4f} | FullLoss={w_loss:.4f}")

        # Stage 2: Full unfrozen gentle fine-tuning
        set_backbone_trainable(model_v4, True)
        recompile_v4(model_v4, learning_rate=FINETUNE_LR)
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

        use_pr_monitor = val_pos_count >= PR_MONITOR_MIN_VAL_POS
        fold_monitor = "val_pr_auc" if use_pr_monitor else "val_full_loss"
        fold_mode = "max" if use_pr_monitor else "min"

        soup_cb = ValidationPRAndGreedySoup(
            val_inputs, Val_y,
            batch_size=EVAL_BATCH_SIZE, top_k=SOUP_TOP_K,
            min_ckpt_epoch=TRANSFER_MIN_CKPT_EPOCH, monitor=fold_monitor,
            alpha_fp=TVERSKY_ALPHA_FP, beta_fn=TVERSKY_BETA_FN,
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
                    patience=TRANSFER_EARLY_STOPPING_PATIENCE,
                    restore_best_weights=False, verbose=1,
                )
            )

        print(f"Stage 2 Full Fine-Tuning ({FINETUNE_EPOCHS} ep, lr={FINETUNE_LR:g}, monitor={fold_monitor}/{fold_mode})...")
        h2 = model_v4.fit(gen_ft.flow(), epochs=FINETUNE_EPOCHS, steps_per_epoch=steps_per_epoch, callbacks=callbacks, verbose=2)
        epochs_run = len(h2.epoch)
        config["fold_epochs_run"][f"fold_{fold + 1}"] = epochs_run
        hist_frames.append(pd.DataFrame(h2.history).assign(stage="finetune", epoch=np.arange(1, epochs_run + 1)))
        pd.concat(hist_frames, ignore_index=True).to_csv(
            os.path.join(history_dir, f"fold{fold + 1}_biofusion_v4_transfer_history.csv"), index=False
        )

        soup_info = soup_cb.finalize_greedy_soup(model_v4)
        weight_path = os.path.join(save_dir_model, f"fold{fold + 1}.weights.h5")
        model_v4.save_weights(weight_path)

        val_probs = soup_info["val_probs"]
        thresh_val, _ = find_optimal_fbeta_threshold(Val_y, val_probs, beta=THRESHOLD_BETA)
        val_metrics = compute_metrics(Val_y, val_probs, thresh_val)
        print(
            f"Greedy Soup Stage-2 epochs={soup_info['selected_epochs']} | "
            f"Val AU={val_metrics['AUROC']:.4f} PR={val_metrics['PRAUC']:.4f} F1={val_metrics['F1']:.4f} "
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

        del model_v4, gen_ft, callbacks, soup_cb, h2, Xval_enc, Xval_pbase, Xval_pbio, Xval_bio, Xval_bio_raw, val_inputs, val_probs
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
        fold_artifacts, Xtest_raw, extractor_v3, bio20_indices, learning_rate=FINETUNE_LR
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

    df_folds.to_csv(os.path.join(run_dir, "E3_biofusion_v4_transfer_per_fold.csv"), index=False)
    pd.DataFrame(summary_rows).to_csv(os.path.join(run_dir, "E3_biofusion_v4_transfer_summary.csv"), index=False)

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

    print(f"\nTransfer Learning ({pretrained_source_name} -> {canonical_name}) Summary:")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nSaved: {run_dir}\nTotal time: {datetime.now() - start_time}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="BioFusion-SGRU v4.1 Main Pipeline — Two-Stage Transfer Learning (Locked Config)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["II5", "II6", "K562", "BE3", "hek", "HEK293t", "I1", "I2", "all"],
        help="Target dataset to fine-tune on, or 'all' to run all 7 cellular targets sequentially",
    )
    parser.add_argument(
        "--pretrained-dir",
        type=str,
        default=DEFAULT_PRETRAINED_DIR,
        help="Optional path to pre-trained CHANGE-seq v4.1 run directory",
    )
    args = parser.parse_args(argv)

    targets = ALL_TARGET_DATASETS if args.dataset == "all" else (args.dataset,)
    for ds in targets:
        run_transfer_target(ds, pretrained_dir=args.pretrained_dir)


if __name__ == "__main__":
    main()
