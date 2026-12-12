"""Direct 1-to-1 Table S3 LOSO Runner using Full 5-Fold Ensemble BioFusion-SGRU v4.1 (Transfer).

Matches the exact 4 held-out sgRNAs from Crispr-SGRU (2024) Supplementary Table S3 &
Figures 4-5 (K562, HEK293t, BE3, II5) and evaluates our TRUE full 5-fold ensemble model:
  - 5-Fold Stratified CV on the remaining training sgRNAs
  - Locked 2-stage Transfer Learning from CHANGE-seq (`fold1..fold5.weights.h5`)
  - Greedy Top-3 Model Soup + Per-Fold Platt Calibration + Calibrated Logit-Mean Ensemble
  - Locked Median-Fold OOF F1.5 threshold (fitted strictly on Train Pool OOF, 0% test peeking)

Split modes:
  - `--split-mode exact23`    : Exact 23-nt string match (`on_seq == sgRNA_23nt`), matching
                                original `Loso.py` line 160 for direct apples-to-apples comparison
                                with Crispr-SGRU (2024) Figures 4 & 5.
  - `--split-mode leakfree20` : Strict 20-nt protospacer exclusion (`on_seq[:20] != sgRNA[:20]`),
                                blocking PAM-N leakage on II5 while scoring both the full 20-nt
                                group and the exact 23-nt subset.

Usage:
  # 1. Exact 23-nt apples-to-apples comparison with Crispr-SGRU (2024) Table S3 (~35 min)
  python "Train/Model Train/run_loso_table_s3_v4_1.py" --variant full --split-mode exact23 --resume

  # 2. Clean leak-free 20-nt 5-Fold Ensemble comparison (~35 min)
  python "Train/Model Train/run_loso_table_s3_v4_1.py" --variant full --split-mode leakfree20 --resume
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
from sklearn.metrics import average_precision_score, roc_curve, precision_recall_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

import tensorflow as tf
from tensorflow.keras.callbacks import ReduceLROnPlateau
import tensorflow.keras.backend as K

try:
    for _gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(_gpu, True)
except Exception:
    pass

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))
sys.path.insert(0, CURRENT_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "Train"))

from biophysical_features_v3 import BiophysicalFeatureExtractorV3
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
    THRESHOLD_BETA,
    load_data,
    count_mismatches,
    resolve_adaptive_batch_composition,
    resolve_flatten_dropout,
    find_optimal_fbeta_threshold,
    positive_probability,
    compute_metrics,
    transform_and_clip_bio,
    sigmoid_np,
    fit_platt_fold,
    apply_platt_logits,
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
    set_backbone_trainable,
)
from run_ablation_v4_1 import (
    canonicalize_dataset,
    reset_gpu_memory_stats,
    get_peak_gpu_mb,
    resolve_global_feature_spec,
    extract_variant_features,
    pack_model_inputs,
    AblationBatchGenerator,
    AblationValidationPRAndGreedySoup,
    resolve_pretrained_fold_paths_ablation,
    score_ensemble_ablation,
)
from run_loso_v4_1 import resolve_default_pretrained_dir

TABLE_S3_SPECS = [
    {
        "dataset": "K562",
        "sg23": "GGTCCTGCCGCTGCTTGTCATGG",
        "expected_pos": 13,
        "expected_neg": 729,
        "paper_auroc": 0.995,
        "paper_prauc": 0.941,
    },
    {
        "dataset": "HEK293t",
        "sg23": "GCCTCTTTCCCACCCACCTTGGG",
        "expected_pos": 33,
        "expected_neg": 2714,
        "paper_auroc": 0.945,
        "paper_prauc": 0.515,
    },
    {
        "dataset": "BE3",
        "sg23": "GGCCCAGACTGAGCACGTGATGG",
        "expected_pos": 4,
        "expected_neg": 8327,
        "paper_auroc": 0.995,
        "paper_prauc": 0.821,
    },
    {
        "dataset": "II5",
        "sg23": "GTGCGGCAAGAGCTTCAGCCAGG",
        "expected_pos": 4,
        "expected_neg": 6862,
        "paper_auroc": 0.995,
        "paper_prauc": 0.801,
    },
]

S3_WEIGHTS_ROOT = os.path.join(BASE_DIR, "weights", "loso_table_s3_v4_1")
S3_OUTPUTS_ROOT = os.path.join(BASE_DIR, "outputs", "loso_table_s3_v4_1")


def run_table_s3_dataset(
    spec_item,
    variant="full",
    split_mode="exact23",
    pretrained_dir=None,
    weights_root=S3_WEIGHTS_ROOT,
    override_epochs=None,
    override_steps=None,
    override_warmup_epochs=None,
    override_warmup_steps=None,
    override_num_folds=NUM_FOLDS,
):
    ds = spec_item["dataset"]
    sg23 = spec_item["sg23"]
    p20 = sg23[:20]

    vspec = get_variant_spec(variant)
    if pretrained_dir is None:
        pretrained_dir = resolve_default_pretrained_dir(variant)
    pretrained_fold_paths = resolve_pretrained_fold_paths_ablation(pretrained_dir, num_folds=override_num_folds)

    file_path = os.path.abspath(os.path.join(BASE_DIR, DATASET_DIRECTORY, f"{ds}.csv"))
    _, _, all_rows = load_data(file_path)
    all_arr = np.array(all_rows, dtype=object)
    on_upper = np.array([str(r[0]).strip().upper() for r in all_rows], dtype=object)

    exact23_mask = on_upper == sg23
    if split_mode == "exact23":
        test_mask = exact23_mask
    elif split_mode == "leakfree20":
        test_mask = np.array([s.replace("-", "").replace("_", "")[:20] == p20 for s in on_upper], dtype=bool)
    else:
        raise ValueError(f"Unsupported split_mode={split_mode!r}")

    Train_Pool = all_arr[~test_mask]
    Xtest_raw = all_arr[test_mask]
    train_pool_y = Train_Pool[:, 2].astype(int)
    expected_oof_ids = Train_Pool[:, 3].astype(int)
    test_source_ids = Xtest_raw[:, 3].astype(int)
    y_test_gt = Xtest_raw[:, 2].astype(int)

    # Verify exact row counts for exact23 mode
    test_exact23_submask = np.array([str(r[0]).strip().upper() == sg23 for r in Xtest_raw], dtype=bool)
    exact23_pos = int(y_test_gt[test_exact23_submask].sum())
    exact23_neg = int(len(y_test_gt[test_exact23_submask]) - exact23_pos)
    assert exact23_pos == spec_item["expected_pos"] and exact23_neg == spec_item["expected_neg"], (
        f"{ds} exact23 mismatch: got {exact23_pos}/{exact23_neg}, expected {spec_item['expected_pos']}/{spec_item['expected_neg']}"
    )

    run_dir = os.path.join(weights_root, f"{variant}_{split_mode}", ds)
    save_dir_model = os.path.join(run_dir, "model")
    features_dir = os.path.join(run_dir, "features")
    predictions_dir = os.path.join(run_dir, "predictions")
    for d in (run_dir, save_dir_model, features_dir, predictions_dir):
        os.makedirs(d, exist_ok=True)

    skf = StratifiedKFold(n_splits=override_num_folds, shuffle=True, random_state=SPLIT_SEED)
    fold_splits = list(skf.split(Train_Pool, train_pool_y))

    total_pos_pool = int(train_pool_y.sum())
    steps_per_epoch = (
        int(override_steps)
        if override_steps is not None
        else (FINETUNE_STEPS_LARGE if (total_pos_pool + int(y_test_gt.sum())) >= FINETUNE_LARGE_POS_THRESHOLD else FINETUNE_STEPS_SMALL)
    )
    warmup_epochs = int(override_warmup_epochs) if override_warmup_epochs is not None else WARMUP_EPOCHS
    warmup_steps = int(override_warmup_steps) if override_warmup_steps is not None else min(WARMUP_STEPS, steps_per_epoch)
    train_epochs = int(override_epochs) if override_epochs is not None else FINETUNE_EPOCHS

    extractor_v3 = BiophysicalFeatureExtractorV3(indel_mode="gap-base", pam_mode="first", include_gc=True)
    bio20_indices, feature_names = resolve_global_feature_spec(extractor_v3, vspec["global_subset"])
    feature_dim = len(feature_names)

    print(f"\n{'='*86}")
    print(f"TABLE S3 5-FOLD ENSEMBLE LOSO | Variant={variant} | Split={split_mode} | Dataset={ds}")
    print(f"Held-out sgRNA : {sg23} | Test={len(Xtest_raw):,} (Pos={int(y_test_gt.sum())}, Neg={len(y_test_gt)-int(y_test_gt.sum())})")
    print(f"Train Pool     : {len(Train_Pool):,} (Pos={total_pos_pool:,}) | 5-Fold Stratified CV + Calibrated Logit-Mean")
    print(f"Pretrained     : {os.path.abspath(pretrained_dir)}")
    print(f"Schedule       : Warmup {warmup_epochs}ep x {warmup_steps}st -> FT {train_epochs}ep x {steps_per_epoch}st")
    print(f"{'='*86}\n")

    reset_gpu_memory_stats()
    pool_arrays, pool_feat_sec = extract_variant_features(Train_Pool, vspec, extractor_v3, bio20_indices)
    gc.collect()

    oof_frames = []
    fold_artifacts = []
    t_train0 = time.perf_counter()

    for fold, (train_idx, val_idx) in enumerate(fold_splits):
        fold_seed = TRAIN_SEED + fold * 100
        pre_w_path = pretrained_fold_paths[fold]
        print(f"\n--- {ds} Fold {fold + 1}/{override_num_folds} | Seed={fold_seed} | Pretrained={os.path.basename(pre_w_path)} ---")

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

        pos_data = {"seq": pool_arrays["seq"][train_pos_idx]}
        hard_data = {"seq": pool_arrays["seq"][neg_hard_idx]}
        norm_data = {"seq": pool_arrays["seq"][neg_norm_idx]}
        Xval_enc = pool_arrays["seq"][val_idx].astype(np.float32)

        Xval_pbase = None
        if vspec["use_pos_base"]:
            pos_data["pbase"] = pool_arrays["pbase"][train_pos_idx]
            hard_data["pbase"] = pool_arrays["pbase"][neg_hard_idx]
            norm_data["pbase"] = pool_arrays["pbase"][neg_norm_idx]
            Xval_pbase = pool_arrays["pbase"][val_idx].astype(np.float32)

        Xval_pbio = None
        if vspec["use_pos_biophys"]:
            pos_data["pbio"] = pool_arrays["pbio"][train_pos_idx]
            hard_data["pbio"] = pool_arrays["pbio"][neg_hard_idx]
            norm_data["pbio"] = pool_arrays["pbio"][neg_norm_idx]
            Xval_pbio = pool_arrays["pbio"][val_idx].astype(np.float32)

        Xval_bio = None
        scaler_path = os.path.join(features_dir, f"fold{fold + 1}_feature_stats.json")
        if vspec["use_global"]:
            tr_pos_raw = pool_arrays["bio_raw"][train_pos_idx]
            tr_hard_raw = pool_arrays["bio_raw"][neg_hard_idx]
            tr_norm_raw = pool_arrays["bio_raw"][neg_norm_idx]
            val_raw = pool_arrays["bio_raw"][val_idx]

            scaler = StandardScaler()
            scaler.fit(np.vstack([
                tr_pos_raw,
                tr_hard_raw if len(tr_hard_raw) > 0 else tr_pos_raw[:0],
                tr_norm_raw,
            ]))
            pos_data["bio"] = transform_and_clip_bio(scaler, tr_pos_raw, z_clip=Z_CLIP)
            hard_data["bio"] = (
                transform_and_clip_bio(scaler, tr_hard_raw, z_clip=Z_CLIP)
                if len(tr_hard_raw) > 0
                else np.empty((0, feature_dim), dtype=np.float32)
            )
            norm_data["bio"] = transform_and_clip_bio(scaler, tr_norm_raw, z_clip=Z_CLIP)
            Xval_bio = transform_and_clip_bio(scaler, val_raw, z_clip=Z_CLIP)
            with open(scaler_path, "w", encoding="utf-8") as f:
                json.dump(
                    {"use_global": True, "mean": scaler.mean_.tolist(), "std": scaler.scale_.tolist(), "z_clip": Z_CLIP, "feature_names": feature_names},
                    f, indent=2,
                )
            del tr_pos_raw, tr_hard_raw, tr_norm_raw, val_raw, scaler
        else:
            with open(scaler_path, "w", encoding="utf-8") as f:
                json.dump({"use_global": False, "feature_names": []}, f, indent=2)

        random.seed(fold_seed)
        np.random.seed(fold_seed)
        tf.random.set_seed(fold_seed)

        model = build_biofusion_v4_ablation(
            variant=variant,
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
        model.load_weights(pre_w_path)
        val_inputs = pack_model_inputs(vspec, seq=Xval_enc, bio=Xval_bio, pbase=Xval_pbase, pbio=Xval_pbio)

        # Stage 1: Frozen-backbone warmup
        set_backbone_trainable(model, False)
        compile_ablation_model(
            model, learning_rate=WARMUP_LR, loss_mode=vspec["loss_mode"],
            tversky_alpha_fp=TVERSKY_ALPHA_FP, tversky_beta_fn=TVERSKY_BETA_FN, label_smoothing=LABEL_SMOOTHING,
        )
        gen_warm = AblationBatchGenerator(
            spec=vspec, pos_data=pos_data, hard_data=hard_data, norm_data=norm_data,
            batch_size=BATCH_SIZE, steps_per_epoch=warmup_steps,
            seed=fold_seed + 17, n_pos=n_pos_batch, n_hard=n_hard_batch,
        )
        model.fit(gen_warm.flow(), epochs=warmup_epochs, steps_per_epoch=warmup_steps, verbose=2)
        del gen_warm

        # Stage 2: Full unfrozen gentle fine-tuning
        set_backbone_trainable(model, True)
        compile_ablation_model(
            model, learning_rate=FINETUNE_LR, loss_mode=vspec["loss_mode"],
            tversky_alpha_fp=TVERSKY_ALPHA_FP, tversky_beta_fn=TVERSKY_BETA_FN, label_smoothing=LABEL_SMOOTHING,
        )
        gen_ft = AblationBatchGenerator(
            spec=vspec, pos_data=pos_data, hard_data=hard_data, norm_data=norm_data,
            batch_size=BATCH_SIZE, steps_per_epoch=steps_per_epoch,
            seed=fold_seed, n_pos=n_pos_batch, n_hard=n_hard_batch,
        )
        use_pr_monitor = val_pos_count >= PR_MONITOR_MIN_VAL_POS
        fold_monitor = "val_pr_auc" if use_pr_monitor else "val_full_loss"
        fold_mode = "max" if use_pr_monitor else "min"

        soup_cb = AblationValidationPRAndGreedySoup(
            val_inputs, Val_y, loss_mode=vspec["loss_mode"], batch_size=EVAL_BATCH_SIZE,
            top_k=SOUP_TOP_K, min_ckpt_epoch=min(TRANSFER_MIN_CKPT_EPOCH, train_epochs),
            monitor=fold_monitor, alpha_fp=TVERSKY_ALPHA_FP, beta_fn=TVERSKY_BETA_FN,
        )
        callbacks = [
            soup_cb,
            ReduceLROnPlateau(monitor=fold_monitor, mode=fold_mode, factor=0.5, patience=4, min_lr=1e-6, verbose=1),
        ]
        if fold_es_active:
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor=fold_monitor, mode=fold_mode,
                    patience=TRANSFER_EARLY_STOPPING_PATIENCE, restore_best_weights=False, verbose=1,
                )
            )
        model.fit(gen_ft.flow(), epochs=train_epochs, steps_per_epoch=steps_per_epoch, callbacks=callbacks, verbose=2)

        soup_info = soup_cb.finalize_greedy_soup(model)
        weight_path = os.path.join(save_dir_model, f"fold{fold + 1}.weights.h5")
        model.save_weights(weight_path)

        oof_frames.append(pd.DataFrame({
            "source_id": val_source_ids, "fold": fold + 1, "y_true": Val_y, "y_prob": soup_info["val_probs"],
        }))
        fold_artifacts.append({
            "weights_path": weight_path, "scaler_path": scaler_path,
            "flatten_dropout": fold_fdrop, "bio_dropout": fold_bdrop,
        })
        print(f"  Fold {fold + 1} Greedy Soup epochs={soup_info['selected_epochs']} | Val PR={soup_info['val_pr_auc']:.4f}")

        del model, gen_ft, callbacks, soup_cb, Xval_enc, Xval_pbase, Xval_pbio, Xval_bio, val_inputs
        del pos_data, hard_data, norm_data
        K.clear_session()
        gc.collect()

    train_wall_sec = time.perf_counter() - t_train0
    del pool_arrays
    gc.collect()

    # Per-Fold Platt + Locked Median-Fold OOF F1.5 Threshold (strictly on Train Pool OOF)
    oof = pd.concat(oof_frames, ignore_index=True).sort_values("source_id").reset_index(drop=True)
    assert not oof["source_id"].duplicated().any() and np.array_equal(oof["source_id"].to_numpy(), np.sort(expected_oof_ids))
    assert np.intersect1d(expected_oof_ids, test_source_ids).size == 0

    oof_y = oof["y_true"].to_numpy().astype(np.int32)
    oof_raw = oof["y_prob"].to_numpy().astype(np.float64)
    oof_folds = oof["fold"].to_numpy().astype(np.int32)
    oof_cal = np.zeros_like(oof_raw)

    fold_cal_thresholds = []
    for fold_id in range(1, override_num_folds + 1):
        mask = oof_folds == fold_id
        a_k, b_k, _, _ = fit_platt_fold(oof_y[mask], oof_raw[mask])
        p_cal_k = sigmoid_np(apply_platt_logits(oof_raw[mask], a_k, b_k))
        oof_cal[mask] = p_cal_k
        fold_artifacts[fold_id - 1]["platt_a"] = a_k
        fold_artifacts[fold_id - 1]["platt_b"] = b_k
        f_th, _ = find_optimal_fbeta_threshold(oof_y[mask], p_cal_k, beta=THRESHOLD_BETA)
        fold_cal_thresholds.append(float(f_th))

    ensemble_threshold = float(np.median(fold_cal_thresholds))
    oof["y_prob_calibrated"] = oof_cal
    oof.to_csv(os.path.join(predictions_dir, "train_pool_oof.csv"), index=False)

    # 5-Fold Calibrated Logit-Mean Ensemble on held-out Table S3 sgRNA
    test_probs, test_arith_probs, test_fold_cal, test_fold_raw, test_feat_sec, infer_ms_1k = (
        score_ensemble_ablation(
            spec=vspec, fold_artifacts=fold_artifacts, raw_rows=Xtest_raw,
            extractor_v3=extractor_v3, bio20_indices=bio20_indices,
            feature_dim=feature_dim, learning_rate=FINETUNE_LR,
        )
    )
    ens_metrics = compute_metrics(y_test_gt, test_probs, ensemble_threshold)

    # Also compute exact23 slice metrics (identical to ens_metrics in exact23 mode; informative in leakfree20 on II5)
    ex23_metrics = compute_metrics(
        y_test_gt[test_exact23_submask], test_probs[test_exact23_submask], ensemble_threshold
    )

    # Per-individual-fold test metrics (like Figure 4 boxplots in Crispr-SGRU 2024)
    per_fold_test = [
        compute_metrics(y_test_gt, test_fold_cal[:, k], fold_cal_thresholds[k])
        for k in range(override_num_folds)
    ]

    pred_out = {
        "source_id": test_source_ids,
        "on_seq": Xtest_raw[:, 0],
        "off_seq": Xtest_raw[:, 1],
        "y_true": y_test_gt,
        "ensemble_prob": test_probs,
        "ensemble_arith_prob": test_arith_probs,
        "y_pred": (test_probs >= ensemble_threshold).astype(int),
    }
    for k in range(override_num_folds):
        pred_out[f"fold{k + 1}_cal_prob"] = test_fold_cal[:, k]
        pred_out[f"fold{k + 1}_raw_prob"] = test_fold_raw[:, k]
    pd.DataFrame(pred_out).to_csv(os.path.join(predictions_dir, "table_s3_test_predictions.csv"), index=False)

    row = {
        "Variant": variant,
        "Split_Mode": split_mode,
        "Dataset": ds,
        "HeldOut_sgRNA_23nt": sg23,
        "Test_Rows": int(len(y_test_gt)),
        "Test_Pos": int(y_test_gt.sum()),
        "Paper_Fig5_AUROC": spec_item["paper_auroc"],
        "Paper_Fig5_PRAUC": spec_item["paper_prauc"],
        "Ens5_AUROC": round(float(ens_metrics["AUROC"]), 6),
        "Ens5_PRAUC": round(float(ens_metrics["PRAUC"]), 6),
        "Ens5_F1": round(float(ens_metrics["F1"]), 6),
        "Ens5_Precision": round(float(ens_metrics["Precision"]), 6),
        "Ens5_Recall": round(float(ens_metrics["Recall"]), 6),
        "Ens5_MCC": round(float(ens_metrics["MCC"]), 6),
        "TP": int(ens_metrics["TP"]),
        "FN": int(ens_metrics["FN"]),
        "FP": int(ens_metrics["FP"]),
        "TN": int(ens_metrics["TN"]),
        "Exact23_AUROC": round(float(ex23_metrics["AUROC"]), 6),
        "Exact23_PRAUC": round(float(ex23_metrics["PRAUC"]), 6),
        "FoldMean_AUROC": round(float(np.mean([m["AUROC"] for m in per_fold_test])), 6),
        "FoldMean_PRAUC": round(float(np.mean([m["PRAUC"] for m in per_fold_test])), 6),
        "FoldMean_F1": round(float(np.mean([m["F1"] for m in per_fold_test])), 6),
        "FoldMean_MCC": round(float(np.mean([m["MCC"] for m in per_fold_test])), 6),
        "Locked_Threshold": round(float(ensemble_threshold), 6),
        "Train_Wall_Sec": round(float(train_wall_sec), 2),
        "Infer_Ms_Per_1k": round(float(infer_ms_1k), 4),
        "Peak_GPU_MB": round(float(get_peak_gpu_mb()), 2),
    }

    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump({"status": "complete", "result": row, "fold_thresholds": fold_cal_thresholds}, fh, indent=2)

    print(
        f"\n=== DONE {ds} ({variant} / {split_mode}) ===\n"
        f"  Paper Fig 5 : AUROC={spec_item['paper_auroc']:.3f} | PR-AUC={spec_item['paper_prauc']:.3f}\n"
        f"  5-Fold Ens  : AUROC={ens_metrics['AUROC']:.4f} | PR-AUC={ens_metrics['PRAUC']:.4f} | "
        f"F1={ens_metrics['F1']:.4f} | P={ens_metrics['Precision']:.4f} | R={ens_metrics['Recall']:.4f} | "
        f"MCC={ens_metrics['MCC']:.4f} (TP={ens_metrics['TP']}/{int(y_test_gt.sum())}, FP={ens_metrics['FP']}) | "
        f"Time={train_wall_sec/60.0:.1f}m"
    )
    return row


def save_s3_summary(csv_path, variant, split_mode, records_by_ds):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    order = [item["dataset"] for item in TABLE_S3_SPECS]
    rows = [records_by_ds[ds] for ds in order if ds in records_by_ds]
    if len(rows) == 4:
        df4 = pd.DataFrame(rows)
        mean_row = {
            "Variant": variant,
            "Split_Mode": split_mode,
            "Dataset": "MEAN_4_TableS3",
            "HeldOut_sgRNA_23nt": "summary",
            "Test_Rows": int(df4["Test_Rows"].sum()),
            "Test_Pos": int(df4["Test_Pos"].sum()),
            "TP": int(df4["TP"].sum()),
            "FN": int(df4["FN"].sum()),
            "FP": int(df4["FP"].sum()),
            "TN": int(df4["TN"].sum()),
            "Train_Wall_Sec": round(float(df4["Train_Wall_Sec"].sum()), 2),
        }
        for col in [
            "Paper_Fig5_AUROC", "Paper_Fig5_PRAUC",
            "Ens5_AUROC", "Ens5_PRAUC", "Ens5_F1", "Ens5_Precision", "Ens5_Recall", "Ens5_MCC",
            "Exact23_AUROC", "Exact23_PRAUC",
            "FoldMean_AUROC", "FoldMean_PRAUC", "FoldMean_F1", "FoldMean_MCC",
            "Locked_Threshold", "Infer_Ms_Per_1k", "Peak_GPU_MB",
        ]:
            mean_row[col] = round(float(pd.to_numeric(df4[col], errors="coerce").mean()), 6)
        rows.append(mean_row)
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"[Saved Table S3 summary] {csv_path} ({len(records_by_ds)}/4 datasets complete)")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="5-Fold Ensemble LOSO on Exact 4 Crispr-SGRU (2024) Table S3 sgRNAs"
    )
    parser.add_argument("--variant", type=str, choices=sorted(ABLATION_VARIANTS.keys()), default="full")
    parser.add_argument("--split-mode", type=str, choices=["exact23", "leakfree20"], default="exact23")
    parser.add_argument("--datasets", type=str, default="all4", help="'all4' or comma-separated subset of K562,HEK293t,BE3,II5")
    parser.add_argument("--pretrained-dir", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)

    if args.smoke_test:
        smoke_w = os.path.join(BASE_DIR, "weights", "_smoke_s3_tmp")
        try:
            row = run_table_s3_dataset(
                TABLE_S3_SPECS[0], variant="full", split_mode="exact23",
                weights_root=smoke_w, override_epochs=2, override_steps=5,
                override_warmup_epochs=1, override_warmup_steps=3, override_num_folds=2,
            )
            assert np.isfinite(row["Ens5_AUROC"]) and np.isfinite(row["Ens5_PRAUC"])
            print("TABLE S3 SMOKE TEST PASSED.")
        finally:
            if os.path.isdir(smoke_w):
                shutil.rmtree(smoke_w, ignore_errors=True)
        return

    if args.datasets == "all4":
        selected = TABLE_S3_SPECS
    else:
        wanted = {canonicalize_dataset(d.strip())[1] for d in args.datasets.split(",") if d.strip()}
        selected = [item for item in TABLE_S3_SPECS if item["dataset"] in wanted]

    csv_path = os.path.join(S3_OUTPUTS_ROOT, f"summary_table_s3_{args.variant}_{args.split_mode}.csv")
    records = {}
    if args.resume and os.path.isfile(csv_path):
        prev = pd.read_csv(csv_path)
        for _, r in prev.iterrows():
            ds_k = str(r["Dataset"])
            if not ds_k.startswith("MEAN_"):
                records[ds_k] = r.to_dict()

    for item in selected:
        ds = item["dataset"]
        if args.resume and ds in records:
            print(f"[Resume] Skipping completed {ds}")
            continue
        row = run_table_s3_dataset(
            item, variant=args.variant, split_mode=args.split_mode, pretrained_dir=args.pretrained_dir
        )
        records[ds] = row
        save_s3_summary(csv_path, args.variant, args.split_mode, records)


if __name__ == "__main__":
    main()
