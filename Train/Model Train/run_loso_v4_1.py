"""Unified Leak-Free 8-Dataset Leave-One-sgRNA-Out (LOSO) Runner for BioFusion-SGRU v4.1.

Evaluates true unseen-sgRNA generalization across all 8 benchmark datasets:
  - 7 cellular targets (K562, HEK293t, I1, I2, II5, II6, BE3):
      Full Leave-One-sgRNA-Out (70 folds total across all positive 20-nt protospacers),
      fine-tuned via locked 2-stage Transfer Learning from CHANGE-seq (verified 0 shared
      20-nt protospacers with all 7 cellular targets).
  - CHANGE-seq (110 unique 20-nt protospacers, 2.87M rows):
      Balanced 5-Fold Leave-Group-of-sgRNAs-Out (LGSO: 22 unseen sgRNAs per fold),
      trained strictly from scratch per fold (0% sgRNA overlap).

Leakage Prevention Guarantees:
  1. Groups strictly by ungapped 20-nt protospacer (`on_seq` stripped of `-`/`_` gaps
     and 3-nt PAM), eliminating both indel bulge leakage (I1, I2) and PAM-N leakage
     (II5, II6, CHANGE-seq) present in naive raw-string LOSO scripts.
  2. StandardScaler, Greedy Top-3 Model Soup, Platt calibration (a, b), and locked F1.5
     decision threshold are fitted strictly on the remaining training sgRNAs' Train/Val
     split (never touching held-out test sgRNA rows).
  3. Supports fold-level `--resume` and automatic 1-to-1 extraction of the 4 sgRNAs from
     Crispr-SGRU (2024) Supplementary Table S3 (K562, HEK293t, BE3, II5).

Usage:
  # 0. Verify 0% leakage plans across all 8 datasets + mini GPU smoke test (~30-60s)
  python "Train/Model Train/run_loso_v4_1.py" --smoke-test

  # 1. BioFusion-SGRU v4.1 LOSO on all 8 datasets (~2.7 hours on RTX 4060 16GB)
  python "Train/Model Train/run_loso_v4_1.py" --variant full --datasets all8 --resume

  # 2. SeqOnly v4.1 LOSO on all 8 datasets (~2.2 hours on RTX 4060 16GB)
  python "Train/Model Train/run_loso_v4_1.py" --variant seqonly --datasets all8 --resume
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
from sklearn.metrics import roc_curve, precision_recall_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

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
    DEFAULT_PRETRAINED_DIR,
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
from run_ablation_v4_1 import (
    ALL_8_DATASETS,
    CANONICAL_ORDER,
    canonicalize_dataset,
    reset_gpu_memory_stats,
    get_peak_gpu_mb,
    resolve_global_feature_spec,
    extract_variant_features,
    pack_model_inputs,
    AblationBatchGenerator,
    AblationValidationPRAndGreedySoup,
    resolve_pretrained_fold_paths_ablation,
)

LOSO_WEIGHTS_ROOT = os.path.join(BASE_DIR, "weights", "loso_v4_1")
LOSO_OUTPUTS_ROOT = os.path.join(BASE_DIR, "outputs", "loso_v4_1")
VAL_FRACTION_INTERNAL = 0.20
CHANGSEQ_LGSO_FOLDS = 5

# Exact 4 held-out sgRNAs from Crispr-SGRU (2024) Supplementary Table S3 & Figure 5 (verified from PDF p.6)
TABLE_S3_SGRNAS = {
    "K562": {"orig_23nt": "GGTCCTGCCGCTGCTTGTCATGG", "p20": "GGTCCTGCCGCTGCTTGTCA", "paper_auroc": 0.995, "paper_prauc": 0.941},
    "HEK293t": {"orig_23nt": "GCCTCTTTCCCACCCACCTTGGG", "p20": "GCCTCTTTCCCACCCACCTT", "paper_auroc": 0.945, "paper_prauc": 0.515},
    "BE3": {"orig_23nt": "GGCCCAGACTGAGCACGTGATGG", "p20": "GGCCCAGACTGAGCACGTGA", "paper_auroc": 0.995, "paper_prauc": 0.821},
    "II5": {"orig_23nt": "GTGCGGCAAGAGCTTCAGCCAGG", "p20": "GTGCGGCAAGAGCTTCAGCC", "paper_auroc": 0.995, "paper_prauc": 0.801},
}

SUMMARY_COLUMNS = [
    "Variant",
    "Dataset",
    "Protocol",
    "Mode",
    "Total_20nt_sgRNAs",
    "Evaluated_Folds",
    "Eval_Rows",
    "Eval_Pos",
    "Pooled_AUROC",
    "Pooled_PRAUC",
    "Pooled_F1",
    "Pooled_Precision",
    "Pooled_Recall",
    "Pooled_MCC",
    "TP",
    "FN",
    "FP",
    "TN",
    "Mean_Fold_AUROC",
    "Std_Fold_AUROC",
    "Mean_Fold_PRAUC",
    "Std_Fold_PRAUC",
    "Mean_Fold_F1",
    "Mean_Fold_MCC",
    "Total_Params",
    "Train_Wall_Sec",
    "Infer_Ms_Per_1k",
    "Peak_GPU_MB",
]


# =============================================================================
# PROTOSPACER EXTRACTION & LEAK-FREE FOLD PLANNING
# =============================================================================
def extract_protospacer_20nt(on_seq):
    """Strip indel gap chars ('-', '_') and 3-nt PAM to obtain canonical 20-nt sgRNA key."""
    ungapped = str(on_seq).strip().upper().replace("-", "").replace("_", "")
    return ungapped[:20]


def build_loso_fold_plan(canonical_name, all_rows):
    """Build deterministic, zero-leakage LOSO (or 5-fold LGSO for CHANGE-seq) fold plan.

    Returns a list of dicts:
      `{"fold_id": 1..K, "fold_tag": str, "test_protospacers": [str,...],
        "train_val_idx": np.ndarray, "test_idx": np.ndarray,
        "test_pos": int, "test_neg": int}`
    """
    protospacers = np.array([extract_protospacer_20nt(r[0]) for r in all_rows], dtype=object)
    labels = np.array([int(r[2]) for r in all_rows], dtype=np.int32)
    n_rows = len(all_rows)

    # Aggregate stats per unique 20-nt protospacer
    sg_stats = {}
    for idx in range(n_rows):
        sg = protospacers[idx]
        if sg not in sg_stats:
            sg_stats[sg] = [0, 0]  # [pos, total]
        sg_stats[sg][1] += 1
        if labels[idx] == 1:
            sg_stats[sg][0] += 1

    all_sgs = sorted(sg_stats.keys(), key=lambda s: (-sg_stats[s][0], -sg_stats[s][1], s))
    total_unique_sgs = len(all_sgs)

    folds = []
    if canonical_name == "CHANGE-seq":
        # Balanced 5-Fold Leave-Group-of-sgRNAs-Out (22 unseen sgRNAs per fold, 0% overlap)
        k_folds = CHANGSEQ_LGSO_FOLDS
        max_per_fold = int(np.ceil(total_unique_sgs / float(k_folds)))
        fold_sgs = [[] for _ in range(k_folds)]
        fold_pos = [0] * k_folds
        fold_tot = [0] * k_folds

        for sg in all_sgs:
            pos_c, tot_c = sg_stats[sg]
            eligible = [f for f in range(k_folds) if len(fold_sgs[f]) < max_per_fold]
            best_f = min(eligible, key=lambda f: (fold_pos[f], fold_tot[f], len(fold_sgs[f]), f))
            fold_sgs[best_f].append(sg)
            fold_pos[best_f] += pos_c
            fold_tot[best_f] += tot_c

        for f_i, test_sg_list in enumerate(fold_sgs, start=1):
            test_set = set(test_sg_list)
            mask = np.array([sg in test_set for sg in protospacers], dtype=bool)
            test_idx = np.flatnonzero(mask)
            train_val_idx = np.flatnonzero(~mask)
            assert set(protospacers[train_val_idx]).isdisjoint(set(protospacers[test_idx])), "LGSO leakage detected!"
            t_pos = int(labels[test_idx].sum())
            folds.append({
                "fold_id": f_i,
                "fold_tag": f"lgso_group{f_i}",
                "test_protospacers": sorted(test_sg_list),
                "train_val_idx": train_val_idx,
                "test_idx": test_idx,
                "test_pos": t_pos,
                "test_neg": int(len(test_idx) - t_pos),
            })
        protocol = f"{k_folds}fold_LGSO"
    else:
        # Full Leave-One-sgRNA-Out over every 20-nt protospacer containing >= 1 positive
        pos_sgs = [sg for sg in all_sgs if sg_stats[sg][0] > 0]
        for f_i, sg in enumerate(pos_sgs, start=1):
            mask = protospacers == sg
            test_idx = np.flatnonzero(mask)
            train_val_idx = np.flatnonzero(~mask)
            assert set(protospacers[train_val_idx]).isdisjoint(set(protospacers[test_idx])), "LOSO leakage detected!"
            t_pos = int(labels[test_idx].sum())
            folds.append({
                "fold_id": f_i,
                "fold_tag": sg,
                "test_protospacers": [sg],
                "train_val_idx": train_val_idx,
                "test_idx": test_idx,
                "test_pos": t_pos,
                "test_neg": int(len(test_idx) - t_pos),
            })
        protocol = "full_LOSO_20nt"

    return folds, protocol, total_unique_sgs, protospacers, labels


def resolve_default_pretrained_dir(variant):
    """Resolve locked CHANGE-seq pretrained checkpoint directory for a variant."""
    if variant == "full":
        return DEFAULT_PRETRAINED_DIR
    # Look up completed CHANGE-seq source in ablation summary CSV
    cand_csv = os.path.join(BASE_DIR, "outputs", "ablation_v4_1", f"summary_{variant}_full_transfer.csv")
    if os.path.isfile(cand_csv):
        df = pd.read_csv(cand_csv)
        src = df[df["Dataset"] == "CHANGE-seq"]
        if len(src) > 0:
            rd = str(src.iloc[0]["Run_Dir"])
            abs_rd = os.path.join(BASE_DIR, rd) if not os.path.isabs(rd) else rd
            if os.path.isdir(abs_rd):
                return abs_rd
    raise FileNotFoundError(
        f"No default CHANGE-seq pretrained directory found for variant={variant!r}. Pass --pretrained-dir explicitly."
    )


def predict_in_chunks(model, spec, pool_arrays, idx, scaler=None, batch_size=EVAL_BATCH_SIZE, chunk_size=200000):
    """Memory-safe chunked GPU prediction returning (raw_probs, pure_infer_sec)."""
    n = len(idx)
    probs = np.empty(n, dtype=np.float64)
    total_infer_sec = 0.0
    warmed = False

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sub_idx = idx[start:end]
        seq = pool_arrays["seq"][sub_idx].astype(np.float32)
        pbase = pool_arrays["pbase"][sub_idx].astype(np.float32) if spec["use_pos_base"] else None
        pbio = pool_arrays["pbio"][sub_idx].astype(np.float32) if spec["use_pos_biophys"] else None
        bio = (
            transform_and_clip_bio(scaler, pool_arrays["bio_raw"][sub_idx], z_clip=Z_CLIP)
            if spec["use_global"]
            else None
        )
        inputs = pack_model_inputs(spec, seq=seq, bio=bio, pbase=pbase, pbio=pbio)

        if not warmed and len(seq) > 0:
            wn = min(len(seq), min(256, batch_size))
            w_in = pack_model_inputs(
                spec,
                seq=seq[:wn],
                bio=bio[:wn] if bio is not None else None,
                pbase=pbase[:wn] if pbase is not None else None,
                pbio=pbio[:wn] if pbio is not None else None,
            )
            _ = model.predict(w_in, batch_size=wn, verbose=0)
            warmed = True

        t0 = time.perf_counter()
        probs[start:end] = positive_probability(model.predict(inputs, batch_size=batch_size, verbose=0))
        total_infer_sec += time.perf_counter() - t0
        del seq, pbase, pbio, bio, inputs

    return probs, float(total_infer_sec)


# =============================================================================
# SINGLE DATASET LOSO RUNNER
# =============================================================================
def run_loso_dataset(
    variant,
    dataset_arg,
    use_transfer=True,
    pretrained_dir=None,
    resume=True,
    weights_root=LOSO_WEIGHTS_ROOT,
    outputs_root=LOSO_OUTPUTS_ROOT,
    override_epochs=None,
    override_steps=None,
    override_warmup_epochs=None,
    override_warmup_steps=None,
    max_folds=None,
    run_suffix="",
):
    spec = get_variant_spec(variant)
    data_name, canonical_name = canonicalize_dataset(dataset_arg)

    # Strictly forbid loading CHANGE-seq pretrained weights onto CHANGE-seq itself
    base_tag = "transfer" if use_transfer else "scratch"
    run_tag = f"{base_tag}_{run_suffix.strip('_')}" if run_suffix and run_suffix.strip("_") else base_tag
    is_transfer = bool(use_transfer) and (canonical_name != "CHANGE-seq")
    mode_label = "transfer" if is_transfer else ("scratch_lgso" if canonical_name == "CHANGE-seq" else "scratch")

    pretrained_fold_paths = None
    if is_transfer:
        if pretrained_dir is None:
            pretrained_dir = resolve_default_pretrained_dir(variant)
        pretrained_fold_paths = resolve_pretrained_fold_paths_ablation(pretrained_dir, num_folds=5)

    file_path = os.path.abspath(os.path.join(BASE_DIR, DATASET_DIRECTORY, f"{canonical_name}.csv"))
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Preprocessed dataset not found: {file_path}")

    _, _, all_rows = load_data(file_path)
    folds, protocol, total_unique_sgs, protospacers, labels = build_loso_fold_plan(canonical_name, all_rows)
    if max_folds is not None:
        folds = folds[: int(max_folds)]

    ds_dir = os.path.join(weights_root, f"{variant}_{run_tag}", canonical_name)
    folds_dir = os.path.join(ds_dir, "folds")
    out_var_dir = os.path.join(outputs_root, f"{variant}_{run_tag}")
    os.makedirs(folds_dir, exist_ok=True)
    os.makedirs(out_var_dir, exist_ok=True)

    # Check which folds still need execution (avoid unnecessary feature extraction if 100% done)
    pending_folds = []
    for f in folds:
        fid = f["fold_id"]
        m_path = os.path.join(folds_dir, f"fold_{fid:02d}_metrics.json")
        p_path = os.path.join(folds_dir, f"fold_{fid:02d}_pred.csv")
        if resume and os.path.isfile(m_path) and os.path.isfile(p_path):
            with open(m_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            if meta.get("status") == "complete":
                continue
        pending_folds.append(f)

    print(f"\n{'='*86}")
    print(f"LOSO v4.1 | Variant={variant} | Mode={mode_label} | Dataset={canonical_name} | Protocol={protocol}")
    print(f"Rows       : {len(all_rows):,} | Pos={int(labels.sum()):,} | Unique 20-nt sgRNAs={total_unique_sgs} | Folds={len(folds)} (pending={len(pending_folds)})")
    if is_transfer:
        print(f"Pretrained : {os.path.abspath(pretrained_dir)}")
    print(f"Output Dir : {ds_dir}")
    print(f"{'='*86}\n")

    # Pre-encode the entire dataset once ONLY if there are pending folds
    pool_arrays = None
    feature_dim = 0
    feature_names = []
    all_rows_arr = np.array(all_rows, dtype=object)

    if pending_folds:
        extractor_v3 = BiophysicalFeatureExtractorV3(indel_mode="gap-base", pam_mode="first", include_gc=True)
        bio20_indices, feature_names = resolve_global_feature_spec(extractor_v3, spec["global_subset"])
        feature_dim = len(feature_names)
        print(f"Pre-encoding all {len(all_rows):,} rows once for {canonical_name} ({variant})...")
        pool_arrays, feat_sec = extract_variant_features(all_rows, spec, extractor_v3, bio20_indices)
        print(f"Feature extraction complete in {feat_sec:.2f}s")
        gc.collect()

    reset_gpu_memory_stats()
    total_pos_ds = int(labels.sum())

    for f in pending_folds:
        fid = f["fold_id"]
        ftag = f["fold_tag"]
        train_val_idx = f["train_val_idx"]
        test_idx = f["test_idx"]
        fold_seed = TRAIN_SEED + (fid - 1) * 100

        # Hard leakage assertion
        assert set(protospacers[train_val_idx]).isdisjoint(set(protospacers[test_idx])), f"Fold {fid} sgRNA leakage!"

        tv_y = labels[train_val_idx]
        tv_pos_idx = train_val_idx[tv_y == 1]
        tv_neg_idx = train_val_idx[tv_y == 0]

        tr_pos, val_pos = train_test_split(tv_pos_idx, test_size=VAL_FRACTION_INTERNAL, random_state=SPLIT_SEED)
        tr_neg, val_neg = train_test_split(tv_neg_idx, test_size=VAL_FRACTION_INTERNAL, random_state=SPLIT_SEED)
        train_idx = np.concatenate([tr_pos, tr_neg])
        val_idx = np.concatenate([val_pos, val_neg])

        Train_y = labels[train_idx]
        Val_y = labels[val_idx]
        Test_y = labels[test_idx]

        train_pos_idx = tr_pos
        train_neg_idx = tr_neg
        bio_mask = np.array(
            [count_mismatches(all_rows_arr[i, 0], all_rows_arr[i, 1]) <= 3 for i in train_neg_idx], dtype=bool
        )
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

        if is_transfer:
            steps_per_epoch = (
                int(override_steps)
                if override_steps is not None
                else (FINETUNE_STEPS_LARGE if total_pos_ds >= FINETUNE_LARGE_POS_THRESHOLD else FINETUNE_STEPS_SMALL)
            )
            warmup_epochs = int(override_warmup_epochs) if override_warmup_epochs is not None else WARMUP_EPOCHS
            warmup_steps = (
                int(override_warmup_steps) if override_warmup_steps is not None else min(WARMUP_STEPS, steps_per_epoch)
            )
            train_epochs = int(override_epochs) if override_epochs is not None else FINETUNE_EPOCHS
        else:
            steps_per_epoch = int(override_steps) if override_steps is not None else STEPS_PER_EPOCH_BY_DATASET[canonical_name]
            warmup_epochs = 0
            warmup_steps = 0
            train_epochs = int(override_epochs) if override_epochs is not None else EPOCHS

        print(
            f"\n--- Fold {fid}/{len(folds)} ({ftag}) | TrainPos={len(train_pos_idx)} ValPos={val_pos_count} "
            f"| Test={len(test_idx):,} (Pos={f['test_pos']}, Neg={f['test_neg']}) ---"
        )

        # Build fold tensors strictly from Train/Val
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

        scaler = None
        Xval_bio = None
        if spec["use_global"]:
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
            del tr_pos_raw, tr_hard_raw, tr_norm_raw, val_raw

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
        total_params = int(model.count_params())

        val_inputs = pack_model_inputs(spec, seq=Xval_enc, bio=Xval_bio, pbase=Xval_pbase, pbio=Xval_pbio)
        use_pr_monitor = val_pos_count >= PR_MONITOR_MIN_VAL_POS
        fold_monitor = "val_pr_auc" if use_pr_monitor else "val_full_loss"
        fold_mode = "max" if use_pr_monitor else "min"

        fold_t0 = time.perf_counter()
        pre_ckpt_used = None

        if is_transfer:
            pre_ckpt_used = pretrained_fold_paths[(fid - 1) % len(pretrained_fold_paths)]
            model.load_weights(pre_ckpt_used)

            set_backbone_trainable(model, False)
            compile_ablation_model(
                model,
                learning_rate=WARMUP_LR,
                loss_mode=spec["loss_mode"],
                tversky_alpha_fp=TVERSKY_ALPHA_FP,
                tversky_beta_fn=TVERSKY_BETA_FN,
                label_smoothing=LABEL_SMOOTHING,
            )
            gen_warm = AblationBatchGenerator(
                spec=spec, pos_data=pos_data, hard_data=hard_data, norm_data=norm_data,
                batch_size=BATCH_SIZE, steps_per_epoch=warmup_steps,
                seed=fold_seed + 17, n_pos=n_pos_batch, n_hard=n_hard_batch,
            )
            model.fit(gen_warm.flow(), epochs=warmup_epochs, steps_per_epoch=warmup_steps, verbose=0)
            del gen_warm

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
                spec=spec, pos_data=pos_data, hard_data=hard_data, norm_data=norm_data,
                batch_size=BATCH_SIZE, steps_per_epoch=steps_per_epoch,
                seed=fold_seed, n_pos=n_pos_batch, n_hard=n_hard_batch,
            )
            soup_cb = AblationValidationPRAndGreedySoup(
                val_inputs, Val_y, loss_mode=spec["loss_mode"], batch_size=EVAL_BATCH_SIZE,
                top_k=SOUP_TOP_K, min_ckpt_epoch=min(TRANSFER_MIN_CKPT_EPOCH, train_epochs),
                monitor=fold_monitor, alpha_fp=TVERSKY_ALPHA_FP, beta_fn=TVERSKY_BETA_FN,
            )
            callbacks = [
                soup_cb,
                ReduceLROnPlateau(monitor=fold_monitor, mode=fold_mode, factor=0.5, patience=4, min_lr=1e-6, verbose=0),
            ]
            if fold_es_active:
                callbacks.append(
                    tf.keras.callbacks.EarlyStopping(
                        monitor=fold_monitor, mode=fold_mode,
                        patience=TRANSFER_EARLY_STOPPING_PATIENCE, restore_best_weights=False, verbose=0,
                    )
                )
            h2 = model.fit(gen_ft.flow(), epochs=train_epochs, steps_per_epoch=steps_per_epoch, callbacks=callbacks, verbose=0)
            epochs_run = len(h2.epoch)
            del gen_ft, h2
        else:
            gen = AblationBatchGenerator(
                spec=spec, pos_data=pos_data, hard_data=hard_data, norm_data=norm_data,
                batch_size=BATCH_SIZE, steps_per_epoch=steps_per_epoch,
                seed=fold_seed, n_pos=n_pos_batch, n_hard=n_hard_batch,
            )
            fold_min_ep = min(MIN_CKPT_EPOCH if use_pr_monitor else SMALL_MIN_CKPT_EPOCH, train_epochs)
            rlr_patience = 5 if use_pr_monitor else 4
            soup_cb = AblationValidationPRAndGreedySoup(
                val_inputs, Val_y, loss_mode=spec["loss_mode"], batch_size=EVAL_BATCH_SIZE,
                top_k=SOUP_TOP_K, min_ckpt_epoch=fold_min_ep, monitor=fold_monitor,
                alpha_fp=TVERSKY_ALPHA_FP, beta_fn=TVERSKY_BETA_FN,
            )
            callbacks = [
                soup_cb,
                ReduceLROnPlateau(monitor=fold_monitor, mode=fold_mode, factor=0.5, patience=rlr_patience, min_lr=1e-6, verbose=0),
            ]
            if fold_es_active:
                callbacks.append(
                    tf.keras.callbacks.EarlyStopping(
                        monitor=fold_monitor, mode=fold_mode,
                        patience=EARLY_STOPPING_PATIENCE, restore_best_weights=False, verbose=0,
                    )
                )
            hist = model.fit(gen.flow(), epochs=train_epochs, steps_per_epoch=steps_per_epoch, callbacks=callbacks, verbose=0)
            epochs_run = len(hist.epoch)
            del gen, hist

        soup_info = soup_cb.finalize_greedy_soup(model)
        fold_train_sec = time.perf_counter() - fold_t0

        # Fit Platt calibration & F1.5 threshold STRICTLY on internal Val (0% leakage)
        val_raw_probs = soup_info["val_probs"]
        platt_a, platt_b, nll_raw, nll_cal = fit_platt_fold(Val_y, val_raw_probs)
        val_cal_probs = sigmoid_np(apply_platt_logits(val_raw_probs, platt_a, platt_b))
        locked_th, _ = find_optimal_fbeta_threshold(Val_y, val_cal_probs, beta=THRESHOLD_BETA)

        # Save fold weights
        w_path = os.path.join(folds_dir, f"fold_{fid:02d}_{ftag[:12]}.weights.h5")
        model.save_weights(w_path)

        # Evaluate on strictly unseen held-out sgRNA(s)
        test_raw_probs, fold_infer_sec = predict_in_chunks(model, spec, pool_arrays, test_idx, scaler=scaler)
        test_cal_probs = sigmoid_np(apply_platt_logits(test_raw_probs, platt_a, platt_b))
        test_metrics = compute_metrics(Test_y, test_cal_probs, locked_th)
        fold_infer_ms_1k = (fold_infer_sec * 1000.0) / max(len(test_idx) / 1000.0, 1e-9)

        print(
            f"  Done ({fold_train_sec/60.0:.2f}m, ep={epochs_run}, soup={soup_info['selected_epochs']}) | "
            f"LOSO AUROC={test_metrics['AUROC']:.4f} PR-AUC={test_metrics['PRAUC']:.4f} "
            f"F1={test_metrics['F1']:.4f} P={test_metrics['Precision']:.4f} R={test_metrics['Recall']:.4f} "
            f"MCC={test_metrics['MCC']:.4f} (TP={test_metrics['TP']}/{f['test_pos']}, FP={test_metrics['FP']})"
        )

        # Save per-fold predictions & metrics immediately for fault-tolerant --resume
        pred_df = pd.DataFrame({
            "source_id": [int(all_rows_arr[i, 3]) for i in test_idx],
            "fold_id": fid,
            "protospacer_20nt": protospacers[test_idx],
            "y_true": Test_y,
            "y_prob_raw": test_raw_probs,
            "y_prob_cal": test_cal_probs,
            "y_pred": (test_cal_probs >= locked_th).astype(int),
            "threshold": locked_th,
        })
        pred_df.to_csv(os.path.join(folds_dir, f"fold_{fid:02d}_pred.csv"), index=False)

        fold_meta = {
            "status": "complete",
            "variant": variant,
            "mode": mode_label,
            "dataset": canonical_name,
            "protocol": protocol,
            "fold_id": fid,
            "fold_tag": ftag,
            "n_test_sgrnas": len(f["test_protospacers"]),
            "test_protospacers": f["test_protospacers"],
            "test_rows": int(len(test_idx)),
            "test_pos": int(f["test_pos"]),
            "test_neg": int(f["test_neg"]),
            "pretrained_ckpt": pre_ckpt_used,
            "total_params": total_params,
            "epochs_run": epochs_run,
            "soup_epochs": soup_info["selected_epochs"],
            "monitor": soup_info["monitor"],
            "platt_a": platt_a,
            "platt_b": platt_b,
            "locked_threshold": float(locked_th),
            "train_wall_sec": round(float(fold_train_sec), 2),
            "infer_ms_per_1k": round(float(fold_infer_ms_1k), 4),
            "peak_gpu_mb": round(float(get_peak_gpu_mb()), 2),
            **test_metrics,
        }
        with open(os.path.join(folds_dir, f"fold_{fid:02d}_metrics.json"), "w", encoding="utf-8") as fh:
            json.dump(fold_meta, fh, indent=2)

        del model, callbacks, soup_cb, Xval_enc, Xval_pbase, Xval_pbio, Xval_bio, val_inputs
        del pos_data, hard_data, norm_data, scaler
        K.clear_session()
        gc.collect()

    if pool_arrays is not None:
        del pool_arrays
        gc.collect()

    # Aggregate ALL completed folds of this dataset into Per-sgRNA CSV + Pooled LOSO predictions
    fold_metas = []
    pred_frames = []
    for f in folds:
        fid = f["fold_id"]
        with open(os.path.join(folds_dir, f"fold_{fid:02d}_metrics.json"), "r", encoding="utf-8") as fh:
            fold_metas.append(json.load(fh))
        pred_frames.append(pd.read_csv(os.path.join(folds_dir, f"fold_{fid:02d}_pred.csv")))

    df_folds = pd.DataFrame(fold_metas)
    df_folds.drop(columns=["test_protospacers"], errors="ignore").to_csv(
        os.path.join(out_var_dir, f"loso_{canonical_name}_per_sgrna.csv"), index=False
    )

    df_pooled = pd.concat(pred_frames, ignore_index=True).sort_values("source_id").reset_index(drop=True)
    if df_pooled["source_id"].duplicated().any():
        raise RuntimeError(f"Duplicate source_ids detected in pooled LOSO predictions for {canonical_name}")
    df_pooled.to_csv(os.path.join(ds_dir, "loso_pooled_predictions.csv"), index=False)

    # Pooled LOSO metrics (ranking from calibrated unseen-sgRNA probs; classification from fold-locked y_pred)
    y_all = df_pooled["y_true"].to_numpy().astype(np.int32)
    p_all = df_pooled["y_prob_cal"].to_numpy().astype(np.float64)
    yhat_all = df_pooled["y_pred"].to_numpy().astype(np.int32)
    fpr, tpr, _ = roc_curve(y_all, p_all)
    prec_c, rec_c, _ = precision_recall_curve(y_all, p_all)
    tp = int(np.sum((y_all == 1) & (yhat_all == 1)))
    fn = int(np.sum((y_all == 1) & (yhat_all == 0)))
    fp = int(np.sum((y_all == 0) & (yhat_all == 1)))
    tn = int(np.sum((y_all == 0) & (yhat_all == 0)))
    p_prec = tp / max(tp + fp, 1)
    p_rec = tp / max(tp + fn, 1)
    p_f1 = 2.0 * p_prec * p_rec / max(p_prec + p_rec, 1e-12)
    denom_mcc = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    p_mcc = ((tp * tn) - (fp * fn)) / denom_mcc if denom_mcc > 0.0 else 0.0

    summary_row = {
        "Variant": variant,
        "Dataset": canonical_name,
        "Protocol": protocol,
        "Mode": mode_label,
        "Total_20nt_sgRNAs": int(total_unique_sgs),
        "Evaluated_Folds": int(len(folds)),
        "Eval_Rows": int(len(y_all)),
        "Eval_Pos": int(y_all.sum()),
        "Pooled_AUROC": round(float(auc(fpr, tpr)), 6),
        "Pooled_PRAUC": round(float(auc(rec_c, prec_c)), 6),
        "Pooled_F1": round(float(p_f1), 6),
        "Pooled_Precision": round(float(p_prec), 6),
        "Pooled_Recall": round(float(p_rec), 6),
        "Pooled_MCC": round(float(p_mcc), 6),
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "Mean_Fold_AUROC": round(float(df_folds["AUROC"].mean()), 6),
        "Std_Fold_AUROC": round(float(df_folds["AUROC"].std(ddof=0)), 6),
        "Mean_Fold_PRAUC": round(float(df_folds["PRAUC"].mean()), 6),
        "Std_Fold_PRAUC": round(float(df_folds["PRAUC"].std(ddof=0)), 6),
        "Mean_Fold_F1": round(float(df_folds["F1"].mean()), 6),
        "Mean_Fold_MCC": round(float(df_folds["MCC"].mean()), 6),
        "Total_Params": int(df_folds["total_params"].iloc[0]),
        "Train_Wall_Sec": round(float(df_folds["train_wall_sec"].sum()), 2),
        "Infer_Ms_Per_1k": round(float(df_folds["infer_ms_per_1k"].mean()), 4),
        "Peak_GPU_MB": round(float(pd.to_numeric(df_folds["peak_gpu_mb"], errors="coerce").max()), 2),
    }

    print(
        f"\n=== COMPLETED LOSO: {canonical_name} ({variant}/{mode_label}, {len(folds)} folds) ===\n"
        f"  Pooled   : AUROC={summary_row['Pooled_AUROC']:.4f} | PR-AUC={summary_row['Pooled_PRAUC']:.4f} | "
        f"F1={summary_row['Pooled_F1']:.4f} | P={summary_row['Pooled_Precision']:.4f} | "
        f"R={summary_row['Pooled_Recall']:.4f} | MCC={summary_row['Pooled_MCC']:.4f}\n"
        f"  Per-Fold : AUROC={summary_row['Mean_Fold_AUROC']:.4f}±{summary_row['Std_Fold_AUROC']:.4f} | "
        f"PR-AUC={summary_row['Mean_Fold_PRAUC']:.4f}±{summary_row['Std_Fold_PRAUC']:.4f} | "
        f"Time={summary_row['Train_Wall_Sec']/60.0:.1f}m"
    )
    return summary_row, df_folds


# =============================================================================
# MASTER SUMMARY & TABLE S3 MATCHED EXTRACTION
# =============================================================================
def save_loso_master_summary(csv_path, variant, records_by_dataset):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    ordered = [records_by_dataset[ds] for ds in CANONICAL_ORDER if ds in records_by_dataset]

    mean_cols = [
        "Pooled_AUROC", "Pooled_PRAUC", "Pooled_F1", "Pooled_Precision", "Pooled_Recall", "Pooled_MCC",
        "Mean_Fold_AUROC", "Std_Fold_AUROC", "Mean_Fold_PRAUC", "Std_Fold_PRAUC", "Mean_Fold_F1", "Mean_Fold_MCC",
        "Infer_Ms_Per_1k", "Peak_GPU_MB",
    ]
    sum_cols = ["Total_20nt_sgRNAs", "Evaluated_Folds", "Eval_Rows", "Eval_Pos", "TP", "FN", "FP", "TN", "Train_Wall_Sec"]

    def make_mean(label, rows):
        df = pd.DataFrame(rows)
        out = {
            "Variant": variant,
            "Dataset": label,
            "Protocol": "summary",
            "Mode": "summary",
            "Total_Params": int(df["Total_Params"].iloc[0]),
        }
        for c in mean_cols:
            vals = pd.to_numeric(df[c], errors="coerce")
            out[c] = round(float(vals.mean()), 6) if vals.notna().any() else np.nan
        for c in sum_cols:
            vals = pd.to_numeric(df[c], errors="coerce")
            out[c] = round(float(vals.sum()), 2) if c == "Train_Wall_Sec" else int(vals.sum())
        return out

    tgt_rows = [records_by_dataset[ds] for ds in CANONICAL_ORDER[:7] if ds in records_by_dataset]
    if len(tgt_rows) == 7:
        ordered.append(make_mean("MEAN_7_Targets", tgt_rows))
    if all(ds in records_by_dataset for ds in CANONICAL_ORDER):
        ordered.append(make_mean("MEAN_8_All", [records_by_dataset[ds] for ds in CANONICAL_ORDER]))

    df_out = pd.DataFrame(ordered)[SUMMARY_COLUMNS]
    df_out.to_csv(csv_path, index=False)
    print(f"[Saved LOSO summary] {csv_path} ({len(records_by_dataset)} datasets complete)")


def export_table_s3_matches(variant, mode_label, outputs_root=LOSO_OUTPUTS_ROOT):
    out_var_dir = os.path.join(outputs_root, f"{variant}_{mode_label}")
    matched_rows = []
    for ds, info in TABLE_S3_SGRNAS.items():
        per_csv = os.path.join(out_var_dir, f"loso_{ds}_per_sgrna.csv")
        if not os.path.isfile(per_csv):
            continue
        df = pd.read_csv(per_csv)
        hit = df[df["fold_tag"] == info["p20"]]
        if len(hit) > 0:
            r = hit.iloc[0]
            matched_rows.append({
                "Dataset": ds,
                "Orig_TableS3_23nt": info["orig_23nt"],
                "Matched_20nt_Protospacer": info["p20"],
                "Test_Rows": int(r["test_rows"]),
                "Test_Pos": int(r["test_pos"]),
                "CrisprSGRU_Paper_AUROC": info["paper_auroc"],
                "CrisprSGRU_Paper_PRAUC": info["paper_prauc"],
                f"{variant}_AUROC": round(float(r["AUROC"]), 6),
                f"{variant}_PRAUC": round(float(r["PRAUC"]), 6),
                f"{variant}_F1": round(float(r["F1"]), 6),
                f"{variant}_Precision": round(float(r["Precision"]), 6),
                f"{variant}_Recall": round(float(r["Recall"]), 6),
                f"{variant}_MCC": round(float(r["MCC"]), 6),
            })
    if matched_rows:
        out_p = os.path.join(outputs_root, f"table_s3_matched_{variant}_{mode_label}.csv")
        pd.DataFrame(matched_rows).to_csv(out_p, index=False)
        print(f"[Saved Table S3 1-to-1 comparison] {out_p} ({len(matched_rows)}/4 matched)")


# =============================================================================
# SMOKE TEST & FOLD-PLAN AUDIT
# =============================================================================
def run_smoke_test():
    print("[1/2] Auditing zero-leakage 20-nt LOSO/LGSO fold plans across all 8 datasets...")
    for ds in CANONICAL_ORDER:
        fp = os.path.join(BASE_DIR, DATASET_DIRECTORY, f"{ds}.csv")
        _, _, rows = load_data(fp)
        folds, proto, n_sg, p20, labels = build_loso_fold_plan(ds, rows)
        seen_test = set()
        for f in folds:
            assert set(p20[f["train_val_idx"]]).isdisjoint(set(p20[f["test_idx"]]))
            seen_test.update(f["test_idx"].tolist())
        pos_covered = int(labels[list(seen_test)].sum())
        assert pos_covered == int(labels.sum()), f"{ds}: missed positives {pos_covered} vs {int(labels.sum())}"
        print(
            f"  PASS {ds:10s} | protocol={proto:14s} | unique_20nt={n_sg:3d} | "
            f"folds={len(folds):2d} | pos_covered={pos_covered}/{int(labels.sum())} (100%, 0% leakage)"
        )

    print("\n[2/2] Running mini 2-fold, 2-epoch GPU LOSO smoke test on BE3 (full & seqonly)...")
    smoke_w = os.path.join(BASE_DIR, "weights", "_smoke_loso_tmp")
    smoke_o = os.path.join(BASE_DIR, "outputs", "_smoke_loso_tmp")
    try:
        for var in ("full", "seqonly"):
            row, _ = run_loso_dataset(
                variant=var, dataset_arg="BE3", use_transfer=True, resume=False,
                weights_root=smoke_w, outputs_root=smoke_o,
                override_epochs=2, override_steps=5, override_warmup_epochs=1, override_warmup_steps=3,
                max_folds=2,
            )
            assert np.isfinite(row["Pooled_AUROC"]) and np.isfinite(row["Pooled_PRAUC"])
            print(f"  PASS GPU smoke ({var}): Pooled AUROC={row['Pooled_AUROC']:.4f} PR-AUC={row['Pooled_PRAUC']:.4f}")
    finally:
        for d in (smoke_w, smoke_o):
            if os.path.isdir(d):
                shutil.rmtree(d, ignore_errors=True)
    print("\nALL LOSO SMOKE TESTS PASSED. Ready for full 8-dataset LOSO runs.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Unified Leak-Free 8-Dataset LOSO/LGSO Runner for BioFusion-SGRU v4.1"
    )
    parser.add_argument(
        "--variant",
        type=str,
        choices=sorted(ABLATION_VARIANTS.keys()),
        default="full",
        help="Model variant to run LOSO on (e.g., 'full' or 'seqonly')",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="all8",
        help="Comma-separated datasets, 'targets' (7 cellular), or 'all8' (7 targets + CHANGE-seq 5-fold LGSO)",
    )
    parser.add_argument(
        "--no-transfer",
        action="store_true",
        help="Train target LOSO folds from scratch instead of fine-tuning from CHANGE-seq",
    )
    parser.add_argument(
        "--pretrained-dir",
        type=str,
        default=None,
        help="Optional override CHANGE-seq pretrained checkpoint directory for target datasets",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume at individual fold granularity (skips already completed folds)",
    )
    parser.add_argument(
        "--run-suffix",
        type=str,
        default="",
        help="Optional suffix (e.g. 'run2') to save into separate folders/CSV without overwriting Run 1",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Audit zero-leakage fold plans on all 8 datasets and run mini GPU smoke test on BE3",
    )
    args = parser.parse_args(argv)

    if args.smoke_test:
        run_smoke_test()
        return

    if args.datasets == "targets":
        ds_list = list(ALL_TARGET_DATASETS)
    elif args.datasets == "all8":
        ds_list = list(ALL_8_DATASETS)
    else:
        ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]

    use_transfer = not args.no_transfer
    base_tag = "transfer" if use_transfer else "scratch"
    suffix_clean = args.run_suffix.strip("_") if args.run_suffix else ""
    mode_tag = f"{base_tag}_{suffix_clean}" if suffix_clean else base_tag
    summary_csv = os.path.join(LOSO_OUTPUTS_ROOT, f"summary_loso_{args.variant}_{mode_tag}.csv")

    records = {}
    if os.path.isfile(summary_csv):
        prev_df = pd.read_csv(summary_csv)
        for _, r in prev_df.iterrows():
            ds_k = str(r["Dataset"])
            if not ds_k.startswith("MEAN_"):
                records[ds_k] = r.to_dict()

    for ds in ds_list:
        _, canon = canonicalize_dataset(ds)
        row, _ = run_loso_dataset(
            variant=args.variant,
            dataset_arg=ds,
            use_transfer=use_transfer,
            pretrained_dir=args.pretrained_dir,
            resume=args.resume,
            run_suffix=suffix_clean,
        )
        records[canon] = row
        save_loso_master_summary(summary_csv, args.variant, records)
        export_table_s3_matches(args.variant, mode_tag)


if __name__ == "__main__":
    main()
