"""Unified 8-Dataset Leak-Free 20-nt 5-Fold Ensemble LOSO Runner for BioFusion-SGRU v4.1.

Protocol (strictly 20-nt ungapped protospacer grouping, 0% PAM-N / indel leakage):
  - 4 Table S3 datasets (K562, HEK293t, BE3, II5):
      Holds out the exact 20-nt protospacer of the 4 sgRNAs from Crispr-SGRU (2024)
      Supplementary Table S3 (blocking all 4 PAM variants AGG/CGG/GGG/TGG on II5 while
      also logging the exact 23-nt AGG subset metrics for direct leakage comparison).
  - 4 remaining datasets (I1, I2, II6, CHANGE-seq):
      Reproducibly randomly selects 1 eligible 20-nt protospacer (`--loso-seed 42`,
      `--min-test-pos 4` matching Table S3's minimum positive count of 4), excluding ALL
      PAM-N variants and indel bulge-shifted alignment strings of that sgRNA from Train.
  - Model evaluation on every dataset:
      Full 5-Fold Calibrated Logit-Mean Ensemble (`BioFusion-SGRU v4.1`):
        * 7 cellular targets: locked 2-stage Transfer Learning from CHANGE-seq
          (verified 0 shared 20-nt protospacers with all 7 targets).
        * CHANGE-seq: trained strictly from scratch (45 ep x 500 steps) on the
          remaining 109 sgRNAs (0% sgRNA overlap).
      Includes Greedy Top-3 Model Soup, Per-Fold Platt Calibration, and Locked
      Median-Fold OOF F1.5 threshold (0% test peeking), plus fold-level `--resume`.

Usage:
  # 0. Inspect exact 8-dataset 0%-leakage plan (CPU-only, ~10s)
  python "Train/Model Train/run_loso_8ds_strict20_v4_1.py" --print-plan

  # 1. Run BioFusion-SGRU v4.1 across all 8 datasets (reusing bit-identical K562/HEK293t/BE3)
  python "Train/Model Train/run_loso_8ds_strict20_v4_1.py" --variant full --datasets all8 --reuse-identical-s3 --resume

  # 2. Or run fresh on all 8 datasets without reuse
  python "Train/Model Train/run_loso_8ds_strict20_v4_1.py" --variant full --datasets all8 --resume

  # 3. Optional comparison with SeqOnly on the exact same 8 held-out 20-nt sgRNAs
  python "Train/Model Train/run_loso_8ds_strict20_v4_1.py" --variant seqonly --datasets all8 --resume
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
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))
sys.path.insert(0, CURRENT_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "Train"))

DATASET_DIRECTORY = "Datasets/preprocessed"
ALL_8_ORDER = ["K562", "HEK293t", "BE3", "II5", "I1", "I2", "II6", "CHANGE-seq"]

# Exact 4 Table S3 sgRNAs from Crispr-SGRU (2024) Supplementary Table S3 & Fig. 4-5
TABLE_S3_FIXED = {
    "K562": {
        "sg23": "GGTCCTGCCGCTGCTTGTCATGG",
        "g20": "GGTCCTGCCGCTGCTTGTCA",
        "paper_auroc": 0.995,
        "paper_prauc": 0.941,
    },
    "HEK293t": {
        "sg23": "GCCTCTTTCCCACCCACCTTGGG",
        "g20": "GCCTCTTTCCCACCCACCTT",
        "paper_auroc": 0.945,
        "paper_prauc": 0.515,
    },
    "BE3": {
        "sg23": "GGCCCAGACTGAGCACGTGATGG",
        "g20": "GGCCCAGACTGAGCACGTGA",
        "paper_auroc": 0.995,
        "paper_prauc": 0.821,
    },
    "II5": {
        "sg23": "GTGCGGCAAGAGCTTCAGCCAGG",
        "g20": "GTGCGGCAAGAGCTTCAGCC",
        "paper_auroc": 0.995,
        "paper_prauc": 0.801,
    },
}

STRICT20_WEIGHTS_ROOT = os.path.join(BASE_DIR, "weights", "loso_8ds_strict20_v4_1")
STRICT20_OUTPUTS_ROOT = os.path.join(BASE_DIR, "outputs", "loso_8ds_strict20_v4_1")
S3_EXACT23_WEIGHTS_ROOT = os.path.join(BASE_DIR, "weights", "loso_table_s3_v4_1")

DATASET_ALIASES = {
    "k562": "K562",
    "hek": "HEK293t",
    "hek293t": "HEK293t",
    "be3": "BE3",
    "ii5": "II5",
    "i1": "I1",
    "i2": "I2",
    "ii6": "II6",
    "changeseq": "CHANGE-seq",
    "change-seq": "CHANGE-seq",
    "change_seq": "CHANGE-seq",
}


def canon_ds(name):
    key = name.strip().lower()
    if key in DATASET_ALIASES:
        return DATASET_ALIASES[key]
    raise ValueError(f"Unknown dataset: {name!r}")


def normalize_protospacer_20nt(seq):
    """Extract canonical ungapped 20-nt protospacer (strips '-' / '_' gaps and 3-nt PAM)."""
    s = str(seq).strip().upper().replace("-", "").replace("_", "")
    if len(s) < 20:
        raise ValueError(f"Sequence shorter than 20 nt after gap removal: {seq!r}")
    return s[:20]


def load_csv_rows_fast(file_path):
    """Load preprocessed CSV rows with 0-based source_id matching train_e3_biofusion_v4.load_data."""
    df = pd.read_csv(file_path, header=None, names=["on", "off", "y"])
    rows = [
        [str(on).strip(), str(off).strip(), int(y), int(idx)]
        for idx, (on, off, y) in enumerate(zip(df["on"], df["off"], df["y"]))
    ]
    return rows


def resolve_heldout_plan(datasets, loso_seed=42, min_test_pos=1):
    """Build deterministic leak-free 20-nt held-out sgRNA plan for all requested datasets."""
    plan = []
    # Single advancing RNG for independent draws across datasets when loso_seed != 42;
    # keep legacy per-dataset Random(42) behavior only for seed=42 backward compatibility.
    shared_rng = random.Random(loso_seed)

    for ds in datasets:
        file_path = os.path.abspath(os.path.join(BASE_DIR, DATASET_DIRECTORY, f"{ds}.csv"))
        df = pd.read_csv(file_path, header=None, names=["on", "off", "y"])
        df["on_u"] = df["on"].astype(str).str.strip().str.upper()
        df["g20"] = df["on_u"].map(normalize_protospacer_20nt)

        grp = df.groupby("g20")["y"].agg(["count", "sum"]).reset_index().sort_values("g20")
        total_20nt = len(grp)
        pos_20nt = int((grp["sum"] > 0).sum())

        if ds in TABLE_S3_FIXED:
            meta = TABLE_S3_FIXED[ds]
            g20 = meta["g20"]
            sg23_ref = meta["sg23"]
            selection_rule = "TableS3_fixed_20nt"
            paper_au = meta["paper_auroc"]
            paper_pr = meta["paper_prauc"]
        else:
            # Match Loso.py lines 186-195: len(Xtest) > 30, pos >= min_test_pos, neg >= 1
            elig = grp[
                (grp["count"] > 30) & (grp["sum"] >= min_test_pos) & ((grp["count"] - grp["sum"]) >= 1)
            ].reset_index(drop=True)
            if len(elig) == 0:
                elig = grp[(grp["sum"] > 0) & ((grp["count"] - grp["sum"]) >= 1)].reset_index(drop=True)
            rng = random.Random(42) if loso_seed == 42 else shared_rng
            idx = rng.randrange(len(elig))
            g20 = str(elig.iloc[idx]["g20"])
            sg23_ref = ""
            selection_rule = f"random_seed{loso_seed}_minPos{min_test_pos}"
            paper_au = np.nan
            paper_pr = np.nan

        test_mask = (df["g20"] == g20).to_numpy()
        train_g20_set = set(df.loc[~test_mask, "g20"].unique())
        test_g20_set = set(df.loc[test_mask, "g20"].unique())
        assert len(train_g20_set & test_g20_set) == 0, f"Leakage detected on {ds}!"

        n_test = int(test_mask.sum())
        n_test_pos = int(df.loc[test_mask, "y"].sum())
        n_test_neg = n_test - n_test_pos
        n_train = int((~test_mask).sum())
        n_train_pos = int(df.loc[~test_mask, "y"].sum())
        n_raw_variants = int(df.loc[test_mask, "on_u"].nunique())

        if sg23_ref:
            exact23_mask = (df["on_u"] == sg23_ref).to_numpy()
            identical_to_exact23 = bool(np.array_equal(test_mask, exact23_mask))
            exact23_rows = int(exact23_mask.sum())
            exact23_pos = int(df.loc[exact23_mask, "y"].sum())
        else:
            identical_to_exact23 = False
            exact23_rows = 0
            exact23_pos = 0

        plan.append({
            "dataset": ds,
            "file_path": file_path,
            "mode": "scratch" if ds == "CHANGE-seq" else "transfer",
            "selection_rule": selection_rule,
            "g20": g20,
            "sg23_ref": sg23_ref,
            "total_20nt": total_20nt,
            "pos_20nt": pos_20nt,
            "raw_variants_in_group": n_raw_variants,
            "train_rows": n_train,
            "train_pos": n_train_pos,
            "test_rows": n_test,
            "test_pos": n_test_pos,
            "test_neg": n_test_neg,
            "identical_to_exact23": identical_to_exact23,
            "exact23_rows": exact23_rows,
            "exact23_pos": exact23_pos,
            "paper_auroc": paper_au,
            "paper_prauc": paper_pr,
        })
    return plan


def verify_cross_dataset_zero_overlap():
    """Assert 0 shared 20-nt protospacers between CHANGE-seq and all 7 cellular targets."""
    cs_path = os.path.abspath(os.path.join(BASE_DIR, DATASET_DIRECTORY, "CHANGE-seq.csv"))
    cs_df = pd.read_csv(cs_path, header=None, usecols=[0], names=["on"])
    cs_set = set(cs_df["on"].map(normalize_protospacer_20nt).unique())
    for ds in ALL_8_ORDER:
        if ds == "CHANGE-seq":
            continue
        p = os.path.abspath(os.path.join(BASE_DIR, DATASET_DIRECTORY, f"{ds}.csv"))
        d = pd.read_csv(p, header=None, usecols=[0], names=["on"])
        s = set(d["on"].map(normalize_protospacer_20nt).unique())
        overlap = cs_set & s
        assert len(overlap) == 0, f"CHANGE-seq overlaps with {ds}: {overlap}"
    return len(cs_set)


def try_reuse_identical_s3(item, variant):
    """Reuse completed bit-identical 5-fold runs for the 4 fixed Table S3 datasets (K562/HEK293t/BE3/II5)."""
    ds = item["dataset"]
    if ds not in TABLE_S3_FIXED:
        return None

    # 1. Check already-completed strict20 run first (covers II5 and any previously completed fixed S3 dataset)
    strict20_dir = os.path.join(STRICT20_WEIGHTS_ROOT, variant, ds)
    strict20_cfg = os.path.join(strict20_dir, "config.json")
    if os.path.isfile(strict20_cfg):
        with open(strict20_cfg, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        if cfg.get("status") == "complete":
            prev = dict(cfg["result"])
            if (
                str(prev.get("HeldOut_20nt")) == item["g20"]
                and int(prev.get("Test_Rows", -1)) == item["test_rows"]
                and int(prev.get("Test_Pos", -1)) == item["test_pos"]
            ):
                prev["Source_Run"] = f"reused_strict20_identical:{strict20_dir}"
                print(
                    f"[Reuse Verified Bit-Identical Strict20] {ds} ({variant}): "
                    f"({item['test_pos']}/{item['test_rows']}) | AUROC={prev['Ens5_AUROC']:.4f} | PR-AUC={prev['Ens5_PRAUC']:.4f}"
                )
                return prev

    # 2. Fall back to completed exact23 run ONLY when exact23 == leakfree20 bit-for-bit (K562, HEK293t, BE3)
    if not item["identical_to_exact23"]:
        return None
    src_dir = os.path.join(S3_EXACT23_WEIGHTS_ROOT, f"{variant}_exact23", ds)
    cfg_path = os.path.join(src_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return None
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if cfg.get("status") != "complete":
        return None
    prev = cfg["result"]
    if int(prev["Test_Rows"]) != item["test_rows"] or int(prev["Test_Pos"]) != item["test_pos"]:
        return None
    if str(prev["HeldOut_sgRNA_23nt"])[:20] != item["g20"]:
        return None

    row = {
        "Variant": variant,
        "Mode": item["mode"],
        "Dataset": ds,
        "Selection_Rule": item["selection_rule"],
        "HeldOut_20nt": item["g20"],
        "Ref_23nt": item["sg23_ref"],
        "Raw_Variants_Grouped": item["raw_variants_in_group"],
        "Train_Rows": item["train_rows"],
        "Train_Pos": item["train_pos"],
        "Test_Rows": int(prev["Test_Rows"]),
        "Test_Pos": int(prev["Test_Pos"]),
        "Test_Neg": int(prev["Test_Rows"]) - int(prev["Test_Pos"]),
        "Paper_Fig5_AUROC": item["paper_auroc"],
        "Paper_Fig5_PRAUC": item["paper_prauc"],
        "Ens5_AUROC": float(prev["Ens5_AUROC"]),
        "Ens5_PRAUC": float(prev["Ens5_PRAUC"]),
        "Ens5_F1": float(prev["Ens5_F1"]),
        "Ens5_Precision": float(prev["Ens5_Precision"]),
        "Ens5_Recall": float(prev["Ens5_Recall"]),
        "Ens5_MCC": float(prev["Ens5_MCC"]),
        "TP": int(prev["TP"]),
        "FN": int(prev["FN"]),
        "FP": int(prev["FP"]),
        "TN": int(prev["TN"]),
        "Exact23_AUROC": float(prev["Exact23_AUROC"]),
        "Exact23_PRAUC": float(prev["Exact23_PRAUC"]),
        "FoldMean_AUROC": float(prev["FoldMean_AUROC"]),
        "FoldMean_PRAUC": float(prev["FoldMean_PRAUC"]),
        "FoldMean_F1": float(prev["FoldMean_F1"]),
        "FoldMean_MCC": float(prev["FoldMean_MCC"]),
        "Locked_Threshold": float(prev["Locked_Threshold"]),
        "Train_Wall_Sec": float(prev["Train_Wall_Sec"]),
        "Infer_Ms_Per_1k": float(prev["Infer_Ms_Per_1k"]),
        "Peak_GPU_MB": float(prev["Peak_GPU_MB"]),
        "Source_Run": f"reused_exact23_identical:{src_dir}",
    }
    print(
        f"[Reuse Verified Bit-Identical Split] {ds} ({variant}): exact23 == leakfree20 "
        f"({item['test_pos']}/{item['test_rows']}) | AUROC={row['Ens5_AUROC']:.4f} | PR-AUC={row['Ens5_PRAUC']:.4f}"
    )
    return row


def run_strict20_dataset(
    item,
    variant="full",
    pretrained_dir=None,
    weights_root=STRICT20_WEIGHTS_ROOT,
    run_subdir=None,
    resume_folds=True,
    override_epochs=None,
    override_steps=None,
    override_warmup_epochs=None,
    override_warmup_steps=None,
    override_num_folds=5,
):
    """Run full 5-Fold Calibrated Logit-Mean Ensemble on 1 strictly leak-free 20-nt held-out sgRNA."""
    import tensorflow as tf
    from tensorflow.keras.callbacks import ReduceLROnPlateau
    import tensorflow.keras.backend as K

    try:
        for _gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(_gpu, True)
    except Exception:
        pass

    from biophysical_features_v3 import BiophysicalFeatureExtractorV3
    from MODEL_E3_BioFusion_v4_ablation import (
        get_variant_spec,
        build_biofusion_v4_ablation,
        compile_ablation_model,
    )
    from train_e3_biofusion_v4 import (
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
        count_mismatches,
        resolve_adaptive_batch_composition,
        resolve_flatten_dropout,
        find_optimal_fbeta_threshold,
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

    ds = item["dataset"]
    mode = item["mode"]  # "transfer" for 7 cellular targets, "scratch" for CHANGE-seq
    g20 = item["g20"]
    sg23_ref = item["sg23_ref"]
    vspec = get_variant_spec(variant)

    pretrained_fold_paths = None
    if mode == "transfer":
        if pretrained_dir is None:
            pretrained_dir = resolve_default_pretrained_dir(variant)
        pretrained_fold_paths = resolve_pretrained_fold_paths_ablation(pretrained_dir, num_folds=override_num_folds)

    all_rows = load_csv_rows_fast(item["file_path"])
    all_arr = np.array(all_rows, dtype=object)
    g20_all = np.array([normalize_protospacer_20nt(r[0]) for r in all_rows], dtype=object)
    test_mask = g20_all == g20

    # Hard anti-leakage assertion
    assert len(set(g20_all[~test_mask]) & set(g20_all[test_mask])) == 0, f"20-nt leakage on {ds}!"

    Train_Pool = all_arr[~test_mask]
    Xtest_raw = all_arr[test_mask]
    train_pool_y = Train_Pool[:, 2].astype(int)
    expected_oof_ids = Train_Pool[:, 3].astype(int)
    test_source_ids = Xtest_raw[:, 3].astype(int)
    y_test_gt = Xtest_raw[:, 2].astype(int)
    assert np.intersect1d(expected_oof_ids, test_source_ids).size == 0

    subdir_name = run_subdir if run_subdir else variant
    run_dir = os.path.join(weights_root, subdir_name, ds)
    save_dir_model = os.path.join(run_dir, "model")
    features_dir = os.path.join(run_dir, "features")
    predictions_dir = os.path.join(run_dir, "predictions")
    for d in (run_dir, save_dir_model, features_dir, predictions_dir):
        os.makedirs(d, exist_ok=True)

    skf = StratifiedKFold(n_splits=override_num_folds, shuffle=True, random_state=SPLIT_SEED)
    fold_splits = list(skf.split(Train_Pool, train_pool_y))

    total_pos_all = int(train_pool_y.sum()) + int(y_test_gt.sum())
    if mode == "transfer":
        steps_per_epoch = (
            int(override_steps)
            if override_steps is not None
            else (FINETUNE_STEPS_LARGE if total_pos_all >= FINETUNE_LARGE_POS_THRESHOLD else FINETUNE_STEPS_SMALL)
        )
        warmup_epochs = int(override_warmup_epochs) if override_warmup_epochs is not None else WARMUP_EPOCHS
        warmup_steps = int(override_warmup_steps) if override_warmup_steps is not None else min(WARMUP_STEPS, steps_per_epoch)
        train_epochs = int(override_epochs) if override_epochs is not None else FINETUNE_EPOCHS
        eval_lr = FINETUNE_LR
    else:
        steps_per_epoch = (
            int(override_steps)
            if override_steps is not None
            else int(STEPS_PER_EPOCH_BY_DATASET.get(ds, 250))
        )
        warmup_epochs = 0
        warmup_steps = 0
        train_epochs = int(override_epochs) if override_epochs is not None else int(EPOCHS)
        eval_lr = LEARNING_RATE

    extractor_v3 = BiophysicalFeatureExtractorV3(indel_mode="gap-base", pam_mode="first", include_gc=True)
    bio20_indices, feature_names = resolve_global_feature_spec(extractor_v3, vspec["global_subset"])
    feature_dim = len(feature_names)

    print(f"\n{'='*90}")
    print(f"STRICT 20-NT 5-FOLD ENSEMBLE LOSO | Variant={variant} | Mode={mode} | Dataset={ds}")
    print(f"Held-out 20-nt : {g20} ({item['selection_rule']}, raw_variants={item['raw_variants_in_group']})")
    print(f"Test Set       : {len(Xtest_raw):,} rows (Pos={int(y_test_gt.sum()):,}, Neg={len(y_test_gt)-int(y_test_gt.sum()):,})")
    print(f"Train Pool     : {len(Train_Pool):,} rows (Pos={int(train_pool_y.sum()):,}) | 0 shared 20-nt sgRNAs")
    if mode == "transfer":
        print(f"Pretrained     : {os.path.abspath(pretrained_dir)}")
        print(f"Schedule       : Warmup {warmup_epochs}ep x {warmup_steps}st (lr={WARMUP_LR}) -> FT {train_epochs}ep x {steps_per_epoch}st (lr={FINETUNE_LR})")
    else:
        print(f"Schedule       : Scratch {train_epochs}ep x {steps_per_epoch}st (lr={LEARNING_RATE})")
    print(f"{'='*90}\n")

    reset_gpu_memory_stats()

    # Check if all folds already cached before extracting 2.8M rows on resume
    all_folds_cached = resume_folds and all(
        os.path.isfile(os.path.join(save_dir_model, f"fold{k + 1}.weights.h5"))
        and os.path.isfile(os.path.join(features_dir, f"fold{k + 1}_feature_stats.json"))
        and os.path.isfile(os.path.join(predictions_dir, f"fold{k + 1}_oof.csv"))
        and os.path.isfile(os.path.join(predictions_dir, f"fold{k + 1}_meta.json"))
        for k in range(override_num_folds)
    )

    pool_arrays = None
    if not all_folds_cached:
        pool_arrays, _ = extract_variant_features(Train_Pool, vspec, extractor_v3, bio20_indices)
        gc.collect()

    oof_frames = []
    fold_artifacts = []
    total_train_sec = 0.0

    for fold, (train_idx, val_idx) in enumerate(fold_splits):
        fold_num = fold + 1
        weight_path = os.path.join(save_dir_model, f"fold{fold_num}.weights.h5")
        scaler_path = os.path.join(features_dir, f"fold{fold_num}_feature_stats.json")
        fold_oof_path = os.path.join(predictions_dir, f"fold{fold_num}_oof.csv")
        fold_meta_path = os.path.join(predictions_dir, f"fold{fold_num}_meta.json")

        if (
            resume_folds
            and os.path.isfile(weight_path)
            and os.path.isfile(scaler_path)
            and os.path.isfile(fold_oof_path)
            and os.path.isfile(fold_meta_path)
        ):
            with open(fold_meta_path, "r", encoding="utf-8") as fh:
                fmeta = json.load(fh)
            oof_frames.append(pd.read_csv(fold_oof_path))
            fold_artifacts.append({
                "weights_path": weight_path,
                "scaler_path": scaler_path,
                "flatten_dropout": float(fmeta["flatten_dropout"]),
                "bio_dropout": float(fmeta["bio_dropout"]),
            })
            total_train_sec += float(fmeta.get("fold_train_sec", 0.0))
            print(f"[Resume Fold] Skipping completed {ds} Fold {fold_num}/{override_num_folds} (Val PR={fmeta['val_pr_auc']:.4f})")
            continue

        fold_seed = TRAIN_SEED + fold * 100
        t_f0 = time.perf_counter()
        print(f"\n--- {ds} Fold {fold_num}/{override_num_folds} | Mode={mode} | Seed={fold_seed} ---")

        Train_y = train_pool_y[train_idx]
        Val_y = train_pool_y[val_idx]
        val_source_ids = [int(row[3]) for row in Train_Pool[val_idx]]

        train_pos_idx = train_idx[Train_y == 1]
        train_neg_idx = train_idx[Train_y == 0]
        bio_mask = np.array([count_mismatches(r[0], r[1]) <= 3 for r in Train_Pool[train_neg_idx]], dtype=bool)
        neg_hard_idx = train_neg_idx[bio_mask]
        neg_norm_idx = train_neg_idx[~bio_mask]

        n_pos_batch, n_hard_batch, _ = resolve_adaptive_batch_composition(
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
                    {
                        "use_global": True,
                        "mean": scaler.mean_.tolist(),
                        "std": scaler.scale_.tolist(),
                        "z_clip": Z_CLIP,
                        "feature_names": feature_names,
                    },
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
            learning_rate=WARMUP_LR if mode == "transfer" else LEARNING_RATE,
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
        val_inputs = pack_model_inputs(vspec, seq=Xval_enc, bio=Xval_bio, pbase=Xval_pbase, pbio=Xval_pbio)

        use_pr_monitor = val_pos_count >= PR_MONITOR_MIN_VAL_POS
        fold_monitor = "val_pr_auc" if use_pr_monitor else "val_full_loss"
        fold_mode = "max" if use_pr_monitor else "min"

        if mode == "transfer":
            pre_w_path = pretrained_fold_paths[fold]
            model.load_weights(pre_w_path)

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
            min_ckpt_ep = min(TRANSFER_MIN_CKPT_EPOCH, train_epochs)
            lr_patience = 4
            es_patience = TRANSFER_EARLY_STOPPING_PATIENCE
        else:
            # Strict scratch training (CHANGE-seq)
            compile_ablation_model(
                model, learning_rate=LEARNING_RATE, loss_mode=vspec["loss_mode"],
                tversky_alpha_fp=TVERSKY_ALPHA_FP, tversky_beta_fn=TVERSKY_BETA_FN, label_smoothing=LABEL_SMOOTHING,
            )
            min_ckpt_ep = min(MIN_CKPT_EPOCH if use_pr_monitor else SMALL_MIN_CKPT_EPOCH, train_epochs)
            lr_patience = 5 if use_pr_monitor else 4
            es_patience = EARLY_STOPPING_PATIENCE

        gen_main = AblationBatchGenerator(
            spec=vspec, pos_data=pos_data, hard_data=hard_data, norm_data=norm_data,
            batch_size=BATCH_SIZE, steps_per_epoch=steps_per_epoch,
            seed=fold_seed, n_pos=n_pos_batch, n_hard=n_hard_batch,
        )
        soup_cb = AblationValidationPRAndGreedySoup(
            val_inputs, Val_y, loss_mode=vspec["loss_mode"], batch_size=EVAL_BATCH_SIZE,
            top_k=SOUP_TOP_K, min_ckpt_epoch=min_ckpt_ep,
            monitor=fold_monitor, alpha_fp=TVERSKY_ALPHA_FP, beta_fn=TVERSKY_BETA_FN,
        )
        callbacks = [
            soup_cb,
            ReduceLROnPlateau(monitor=fold_monitor, mode=fold_mode, factor=0.5, patience=lr_patience, min_lr=1e-6, verbose=1),
        ]
        if fold_es_active:
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor=fold_monitor, mode=fold_mode,
                    patience=es_patience, restore_best_weights=False, verbose=1,
                )
            )
        model.fit(gen_main.flow(), epochs=train_epochs, steps_per_epoch=steps_per_epoch, callbacks=callbacks, verbose=2)

        soup_info = soup_cb.finalize_greedy_soup(model)
        model.save_weights(weight_path)
        fold_sec = time.perf_counter() - t_f0
        total_train_sec += fold_sec

        fold_df = pd.DataFrame({
            "source_id": val_source_ids,
            "fold": fold_num,
            "y_true": Val_y,
            "y_prob": soup_info["val_probs"],
        })
        fold_df.to_csv(fold_oof_path, index=False)
        with open(fold_meta_path, "w", encoding="utf-8") as fh:
            json.dump({
                "fold": fold_num,
                "flatten_dropout": float(fold_fdrop),
                "bio_dropout": float(fold_bdrop),
                "soup_epochs": soup_info["selected_epochs"],
                "val_pr_auc": float(soup_info["val_pr_auc"]),
                "fold_train_sec": round(float(fold_sec), 2),
            }, fh, indent=2)

        oof_frames.append(fold_df)
        fold_artifacts.append({
            "weights_path": weight_path,
            "scaler_path": scaler_path,
            "flatten_dropout": fold_fdrop,
            "bio_dropout": fold_bdrop,
        })
        print(f"  Fold {fold_num} Greedy Soup epochs={soup_info['selected_epochs']} | Val PR={soup_info['val_pr_auc']:.4f} | {fold_sec/60.0:.1f}m")

        del model, gen_main, callbacks, soup_cb, Xval_enc, Xval_pbase, Xval_pbio, Xval_bio, val_inputs
        del pos_data, hard_data, norm_data
        K.clear_session()
        gc.collect()

    if pool_arrays is not None:
        del pool_arrays
        gc.collect()

    # Per-Fold Platt + Locked Median-Fold OOF F1.5 Threshold (strictly on Train Pool OOF)
    oof = pd.concat(oof_frames, ignore_index=True).sort_values("source_id").reset_index(drop=True)
    assert not oof["source_id"].duplicated().any()
    assert np.array_equal(oof["source_id"].to_numpy(), np.sort(expected_oof_ids))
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

    # Single blind inference pass with 5-Fold Calibrated Logit-Mean Ensemble
    test_probs, test_arith_probs, test_fold_cal, test_fold_raw, _, infer_ms_1k = (
        score_ensemble_ablation(
            spec=vspec, fold_artifacts=fold_artifacts, raw_rows=Xtest_raw,
            extractor_v3=extractor_v3, bio20_indices=bio20_indices,
            feature_dim=feature_dim, learning_rate=eval_lr,
        )
    )
    ens_metrics = compute_metrics(y_test_gt, test_probs, ensemble_threshold)

    # Also log exact 23-nt slice for Table S3 datasets (critical on II5 for 5-fold exact23 vs leakfree20 proof)
    if sg23_ref:
        ex23_mask = np.array([str(r[0]).strip().upper() == sg23_ref for r in Xtest_raw], dtype=bool)
        ex23_m = compute_metrics(y_test_gt[ex23_mask], test_probs[ex23_mask], ensemble_threshold)
        ex23_au = round(float(ex23_m["AUROC"]), 6)
        ex23_pr = round(float(ex23_m["PRAUC"]), 6)
    else:
        ex23_au = np.nan
        ex23_pr = np.nan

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
    pd.DataFrame(pred_out).to_csv(os.path.join(predictions_dir, "strict20_test_predictions.csv"), index=False)

    row = {
        "Variant": variant,
        "Mode": mode,
        "Dataset": ds,
        "Selection_Rule": item["selection_rule"],
        "HeldOut_20nt": g20,
        "Ref_23nt": sg23_ref,
        "Raw_Variants_Grouped": item["raw_variants_in_group"],
        "Train_Rows": item["train_rows"],
        "Train_Pos": item["train_pos"],
        "Test_Rows": int(len(y_test_gt)),
        "Test_Pos": int(y_test_gt.sum()),
        "Test_Neg": int(len(y_test_gt) - int(y_test_gt.sum())),
        "Paper_Fig5_AUROC": item["paper_auroc"],
        "Paper_Fig5_PRAUC": item["paper_prauc"],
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
        "Exact23_AUROC": ex23_au,
        "Exact23_PRAUC": ex23_pr,
        "FoldMean_AUROC": round(float(np.mean([m["AUROC"] for m in per_fold_test])), 6),
        "FoldMean_PRAUC": round(float(np.mean([m["PRAUC"] for m in per_fold_test])), 6),
        "FoldMean_F1": round(float(np.mean([m["F1"] for m in per_fold_test])), 6),
        "FoldMean_MCC": round(float(np.mean([m["MCC"] for m in per_fold_test])), 6),
        "Locked_Threshold": round(float(ensemble_threshold), 6),
        "Train_Wall_Sec": round(float(total_train_sec), 2),
        "Infer_Ms_Per_1k": round(float(infer_ms_1k), 4),
        "Peak_GPU_MB": round(float(get_peak_gpu_mb()), 2),
        "Source_Run": run_dir,
    }

    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump({"status": "complete", "result": row, "fold_thresholds": fold_cal_thresholds}, fh, indent=2)

    ex_note = f" | Exact23_AGG=(AU={ex23_au:.4f}, PR={ex23_pr:.4f})" if sg23_ref and not item["identical_to_exact23"] else ""
    print(
        f"\n=== DONE {ds} ({variant} / strict20 / {mode}) ===\n"
        f"  Held-out 20-nt: {g20} (Pos={row['Test_Pos']:,}/{row['Test_Rows']:,}){ex_note}\n"
        f"  5-Fold Ens    : AUROC={row['Ens5_AUROC']:.4f} | PR-AUC={row['Ens5_PRAUC']:.4f} | "
        f"F1={row['Ens5_F1']:.4f} | P={row['Ens5_Precision']:.4f} | R={row['Ens5_Recall']:.4f} | "
        f"MCC={row['Ens5_MCC']:.4f} (TP={row['TP']}, FN={row['FN']}, FP={row['FP']}) | "
        f"Time={total_train_sec/60.0:.1f}m"
    )
    return row


def save_summary(csv_path, variant, records_by_ds):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    rows = [records_by_ds[ds] for ds in ALL_8_ORDER if ds in records_by_ds]

    def build_mean(sub_rows, label):
        df_sub = pd.DataFrame(sub_rows)
        m = {
            "Variant": variant,
            "Mode": "summary",
            "Dataset": label,
            "Selection_Rule": "summary",
            "HeldOut_20nt": "summary",
            "Ref_23nt": "",
            "Raw_Variants_Grouped": int(df_sub["Raw_Variants_Grouped"].sum()),
            "Train_Rows": int(df_sub["Train_Rows"].sum()),
            "Train_Pos": int(df_sub["Train_Pos"].sum()),
            "Test_Rows": int(df_sub["Test_Rows"].sum()),
            "Test_Pos": int(df_sub["Test_Pos"].sum()),
            "Test_Neg": int(df_sub["Test_Neg"].sum()),
            "TP": int(df_sub["TP"].sum()),
            "FN": int(df_sub["FN"].sum()),
            "FP": int(df_sub["FP"].sum()),
            "TN": int(df_sub["TN"].sum()),
            "Train_Wall_Sec": round(float(df_sub["Train_Wall_Sec"].sum()), 2),
            "Source_Run": "summary",
        }
        for col in [
            "Paper_Fig5_AUROC", "Paper_Fig5_PRAUC",
            "Ens5_AUROC", "Ens5_PRAUC", "Ens5_F1", "Ens5_Precision", "Ens5_Recall", "Ens5_MCC",
            "Exact23_AUROC", "Exact23_PRAUC",
            "FoldMean_AUROC", "FoldMean_PRAUC", "FoldMean_F1", "FoldMean_MCC",
            "Locked_Threshold", "Infer_Ms_Per_1k", "Peak_GPU_MB",
        ]:
            vals = pd.to_numeric(df_sub[col], errors="coerce").dropna()
            m[col] = round(float(vals.mean()), 6) if len(vals) > 0 else np.nan
        return m

    out_rows = list(rows)
    s3_done = [records_by_ds[ds] for ds in ["K562", "HEK293t", "BE3", "II5"] if ds in records_by_ds]
    if len(s3_done) == 4:
        out_rows.append(build_mean(s3_done, "MEAN_4_TableS3_Strict20"))
    targets_done = [records_by_ds[ds] for ds in ALL_8_ORDER if ds != "CHANGE-seq" and ds in records_by_ds]
    if len(targets_done) == 7:
        out_rows.append(build_mean(targets_done, "MEAN_7_Targets_Strict20"))
    if len(rows) == 8:
        out_rows.append(build_mean(rows, "MEAN_8_All_Strict20"))

    pd.DataFrame(out_rows).to_csv(csv_path, index=False)
    print(f"[Saved strict20 8-dataset LOSO summary] {csv_path} ({len(rows)}/8 datasets complete)")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Strict Leak-Free 20-nt 5-Fold Ensemble LOSO across all 8 CRISPR datasets"
    )
    parser.add_argument("--variant", type=str, default="full", help="Ablation variant (default: full; also supports seqonly)")
    parser.add_argument("--datasets", type=str, default="all8", help="'all8' or comma-separated subset")
    parser.add_argument("--loso-seed", type=int, default=42, help="Seed for random sgRNA draw on I1, I2, II6, CHANGE-seq (use -1 for live OS-random seed)")
    parser.add_argument("--min-test-pos", type=int, default=1, help="Minimum positive count for random sgRNA eligibility (default: 1, matching Loso.py lines 186-195)")
    parser.add_argument("--pretrained-dir", type=str, default=None)
    parser.add_argument("--reuse-identical-s3", action="store_true", help="Reuse completed bit-identical 5-fold runs for the 4 fixed Table S3 datasets (K562/HEK293t/BE3/II5)")
    parser.add_argument("--resume", action="store_true", help="Skip already-completed datasets and inner folds")
    parser.add_argument("--print-plan", action="store_true", help="Verify zero leakage and print the exact 8-dataset held-out plan without GPU training")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast 2-fold 2-epoch GPU smoke test on II5 + I2")
    args = parser.parse_args(argv)

    if args.loso_seed < 0:
        actual_seed = random.SystemRandom().randint(100000, 999999)
        print(
            f"\n[Live Random LOSO Seed Generated] actual_loso_seed = {actual_seed}\n"
            f"  (To resume if interrupted or run SeqOnly on the EXACT SAME 8 sgRNAs, pass: --loso-seed {actual_seed})\n"
        )
    else:
        actual_seed = int(args.loso_seed)

    if args.datasets == "all8":
        selected_ds = list(ALL_8_ORDER)
    else:
        selected_ds = [canon_ds(d) for d in args.datasets.split(",") if d.strip()]

    n_cs = verify_cross_dataset_zero_overlap()
    plan = resolve_heldout_plan(selected_ds, loso_seed=actual_seed, min_test_pos=args.min_test_pos)

    if args.print_plan:
        print(f"\n=== STRICT 20-NT LEAK-FREE 8-DATASET LOSO PLAN (actual_seed={actual_seed}, min_pos={args.min_test_pos}) ===")
        print(f"Verified 0 shared 20-nt protospacers between CHANGE-seq ({n_cs} sgRNAs) and all 7 cellular targets.\n")
        for it in plan:
            re_tag = " [FIXED S3 - REUSABLE]" if it["dataset"] in TABLE_S3_FIXED else ""
            print(
                f"  {it['dataset']:10s} | {it['mode']:8s} | {it['g20']} | "
                f"raw_vars={it['raw_variants_in_group']:2d} | "
                f"Test={it['test_pos']:4d}/{it['test_rows']:6d} | "
                f"Train={it['train_pos']:5d}/{it['train_rows']:7d} | "
                f"{it['selection_rule']}{re_tag}"
            )
        print("\nALL 8/8 LEAKAGE CHECKS PASSED (0% 20-nt protospacer overlap).")
        return

    if args.smoke_test:
        smoke_w = os.path.join(BASE_DIR, "weights", "_smoke_strict20_tmp")
        try:
            smoke_plan = resolve_heldout_plan(["II5", "I2"], loso_seed=actual_seed, min_test_pos=args.min_test_pos)
            for it in smoke_plan:
                r = run_strict20_dataset(
                    it, variant=args.variant, weights_root=smoke_w, resume_folds=False,
                    override_epochs=2, override_steps=5, override_warmup_epochs=1, override_warmup_steps=3,
                    override_num_folds=2,
                )
                assert np.isfinite(r["Ens5_AUROC"]) and np.isfinite(r["Ens5_PRAUC"])
            print("STRICT20 SMOKE TEST PASSED.")
        finally:
            if os.path.isdir(smoke_w):
                shutil.rmtree(smoke_w, ignore_errors=True)
        return

    seed_suffix = "" if actual_seed == 42 else f"_seed{actual_seed}"
    run_subdir = f"{args.variant}{seed_suffix}"
    csv_path = os.path.join(STRICT20_OUTPUTS_ROOT, f"summary_loso_8ds_strict20_{args.variant}{seed_suffix}.csv")

    if args.loso_seed < 0:
        os.makedirs(STRICT20_OUTPUTS_ROOT, exist_ok=True)
        seed_log_path = os.path.join(STRICT20_OUTPUTS_ROOT, f"last_random_seed_{args.variant}.json")
        with open(seed_log_path, "w", encoding="utf-8") as fh:
            json.dump({
                "variant": args.variant,
                "actual_loso_seed": actual_seed,
                "min_test_pos": args.min_test_pos,
                "summary_csv": csv_path,
                "heldout_sgrnas": {it["dataset"]: {"g20": it["g20"], "test_pos": it["test_pos"], "test_rows": it["test_rows"]} for it in plan},
            }, fh, indent=2)
        print(f"[Logged live random seed & 8 sgRNAs] {seed_log_path}")

    records = {}
    if args.resume and os.path.isfile(csv_path):
        prev = pd.read_csv(csv_path)
        for _, r in prev.iterrows():
            ds_k = str(r["Dataset"])
            if not ds_k.startswith("MEAN_"):
                records[ds_k] = r.to_dict()

    for it in plan:
        ds = it["dataset"]
        if args.resume and ds in records:
            print(f"[Resume] Skipping completed {ds}")
            continue
        if args.reuse_identical_s3:
            reused = try_reuse_identical_s3(it, args.variant)
            if reused is not None:
                records[ds] = reused
                save_summary(csv_path, args.variant, records)
                continue
        row = run_strict20_dataset(
            it, variant=args.variant, pretrained_dir=args.pretrained_dir,
            run_subdir=run_subdir, resume_folds=args.resume
        )
        records[ds] = row
        save_summary(csv_path, args.variant, records)


if __name__ == "__main__":
    main()
