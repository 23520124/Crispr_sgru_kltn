"""Unified Ablation Model Builder for BioFusion-SGRU v4.1 (100% TF 2.5+ native).

Provides clean orthogonal switches over the locked `Crispr_SGRU_BioFusion_v4`
architecture without modifying `MODEL_E3_BioFusion_v4.py`.

When `variant="full"`, the constructed Keras graph, layer order, layer names,
initializers, regularizers, and loss match `Crispr_SGRU_BioFusion_v4` identically.
"""

import tensorflow as tf
from tensorflow.keras import layers, Input, Model
from tensorflow.keras.optimizers import Adam

from MODEL_E3_BioFusion_v4 import ModalityDropout, BCETverskyLoss


# =============================================================================
# CANONICAL ABLATION VARIANT REGISTRY
# =============================================================================
ABLATION_VARIANTS = {
    "full": {
        "description": "Full BioFusion-SGRU v4.1 (exact locked architecture & loss)",
        "use_pos_base": True,
        "use_pos_biophys": True,
        "use_global": True,
        "global_subset": "clean17",  # 44 base + 17 clean biophysical = 61 dims
        "loss_mode": "bce_tversky",
        "use_modality_dropout": True,
        "fusion_mode": "film_gate",
    },
    "seqonly": {
        "description": "Sequence-only backbone (exact MODEL12 Inception+3xBiGRU) on v4.1 pipeline",
        "use_pos_base": False,
        "use_pos_biophys": False,
        "use_global": False,
        "global_subset": "none",
        "loss_mode": "bce_tversky",
        "use_modality_dropout": False,
        "fusion_mode": "none",
    },
    "wo_global": {
        "description": "w/o global vector x_global (61d), FiLM, and Cross-Modal Gate",
        "use_pos_base": True,
        "use_pos_biophys": True,
        "use_global": False,
        "global_subset": "none",
        "loss_mode": "bce_tversky",
        "use_modality_dropout": True,
        "fusion_mode": "none",
    },
    "wo_pos_base": {
        "description": "w/o position-wise base-pair tensor X_pos (24x21)",
        "use_pos_base": False,
        "use_pos_biophys": True,
        "use_global": True,
        "global_subset": "clean17",
        "loss_mode": "bce_tversky",
        "use_modality_dropout": True,
        "fusion_mode": "film_gate",
    },
    "wo_pos_biophys": {
        "description": "w/o position-wise biophysical tensor X_biophys (24x5)",
        "use_pos_base": True,
        "use_pos_biophys": False,
        "use_global": True,
        "global_subset": "clean17",
        "loss_mode": "bce_tversky",
        "use_modality_dropout": True,
        "fusion_mode": "film_gate",
    },
    "wo_biophys_all": {
        "description": "w/o all biophysical features (drops X_biophys 24x5 and 17 global biophysical dims)",
        "use_pos_base": True,
        "use_pos_biophys": False,
        "use_global": True,
        "global_subset": "base44",  # 44 sequence-derived global features only
        "loss_mode": "bce_tversky",
        "use_modality_dropout": True,
        "fusion_mode": "film_gate",
    },
    "wo_tversky": {
        "description": "w/o BCETverskyLoss (replaces with pure unweighted BinaryCrossentropy)",
        "use_pos_base": True,
        "use_pos_biophys": True,
        "use_global": True,
        "global_subset": "clean17",
        "loss_mode": "bce_only",
        "use_modality_dropout": True,
        "fusion_mode": "film_gate",
    },
    "wo_moddrop": {
        "description": "w/o ModalityDropout (rate=0.0 on global and positional biophysical streams)",
        "use_pos_base": True,
        "use_pos_biophys": True,
        "use_global": True,
        "global_subset": "clean17",
        "loss_mode": "bce_tversky",
        "use_modality_dropout": False,
        "fusion_mode": "film_gate",
    },
    "concat_fusion": {
        "description": "Replaces Safe Bounded FiLM + Cross-Modal Gate with plain Concatenate + Dense(64)",
        "use_pos_base": True,
        "use_pos_biophys": True,
        "use_global": True,
        "global_subset": "clean17",
        "loss_mode": "bce_tversky",
        "use_modality_dropout": True,
        "fusion_mode": "concat",
    },
}


def get_variant_spec(variant):
    """Return a copy of the canonical specification dictionary for a variant."""
    if variant not in ABLATION_VARIANTS:
        raise ValueError(
            f"Unknown ablation variant {variant!r}. Supported: {sorted(ABLATION_VARIANTS.keys())}"
        )
    spec = dict(ABLATION_VARIANTS[variant])
    spec["variant"] = variant
    input_keys = ["seq"]
    if spec["use_global"]:
        input_keys.append("bio")
    if spec["use_pos_base"]:
        input_keys.append("pbase")
    if spec["use_pos_biophys"]:
        input_keys.append("pbio")
    spec["input_keys"] = tuple(input_keys)
    return spec


def build_ablation_loss(
    loss_mode="bce_tversky",
    bce_weight=0.5,
    tversky_weight=0.5,
    tversky_alpha_fp=0.40,
    tversky_beta_fn=0.60,
    label_smoothing=0.01,
):
    """Build the training loss function matching the active ablation loss mode."""
    if loss_mode == "bce_tversky":
        return BCETverskyLoss(
            bce_weight=bce_weight,
            tversky_weight=tversky_weight,
            alpha_fp=tversky_alpha_fp,
            beta_fn=tversky_beta_fn,
            label_smoothing=label_smoothing,
        )
    if loss_mode == "bce_only":
        return tf.keras.losses.BinaryCrossentropy(
            from_logits=False,
            label_smoothing=0.0,
            name="bce_only_loss",
        )
    raise ValueError(f"Unsupported loss_mode={loss_mode!r}")


def compile_ablation_model(
    model,
    learning_rate=0.0001,
    loss_mode="bce_tversky",
    bce_weight=0.5,
    tversky_weight=0.5,
    tversky_alpha_fp=0.40,
    tversky_beta_fn=0.60,
    label_smoothing=0.01,
):
    """Compile or recompile an ablation model with fresh Adam optimizer state."""
    loss_fn = build_ablation_loss(
        loss_mode=loss_mode,
        bce_weight=bce_weight,
        tversky_weight=tversky_weight,
        tversky_alpha_fp=tversky_alpha_fp,
        tversky_beta_fn=tversky_beta_fn,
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
    return model


def build_biofusion_v4_ablation(
    variant="full",
    bio_feature_dim=61,
    base_position_dim=21,
    biophys_position_dim=5,
    learning_rate=0.0001,
    bio_gate_bias_initializer=-1.5,
    pos_biophys_gate_bias=-1.5,
    dropout_rate=0.35,
    flatten_dropout=0.15,
    bio_dropout=0.25,
    modality_dropout=0.25,
    l2_reg=0.0001,
    bio_l2_reg=0.0002,
    bce_weight=0.5,
    tversky_weight=0.5,
    tversky_alpha_fp=0.40,
    tversky_beta_fn=0.60,
    label_smoothing=0.01,
):
    """Build and compile any BioFusion-SGRU v4.1 ablation variant.

    Guarantees identical graph topology and layer order to `Crispr_SGRU_BioFusion_v4`
    when `variant == "full"`.
    """
    spec = get_variant_spec(variant)
    use_pos_base = bool(spec["use_pos_base"])
    use_pos_biophys = bool(spec["use_pos_biophys"])
    use_global = bool(spec["use_global"])
    loss_mode = spec["loss_mode"]
    fusion_mode = spec["fusion_mode"]
    eff_mod_drop = float(modality_dropout or 0.0) if spec["use_modality_dropout"] else 0.0

    flatten_dropout = float(flatten_dropout or 0.0)
    bio_dropout = float(bio_dropout or 0.0)
    l2_reg = float(l2_reg or 0.0)
    bio_l2_reg = float(bio_l2_reg if bio_l2_reg is not None else l2_reg)

    kernel_reg = tf.keras.regularizers.l2(l2_reg) if l2_reg > 0.0 else None
    bio_kernel_reg = tf.keras.regularizers.l2(bio_l2_reg) if bio_l2_reg > 0.0 else None

    # =========================================================================
    # INPUTS (exact v4.1 ordering: seq, [bio], [pbase], [pbio])
    # =========================================================================
    sequence_input = Input(shape=(1, 24, 7), name="sequence_input")
    model_inputs = [sequence_input]

    bio_input = None
    if use_global:
        bio_input = Input(shape=(int(bio_feature_dim),), name="bio_input")
        model_inputs.append(bio_input)

    pos_base_input = None
    if use_pos_base:
        pos_base_input = Input(shape=(24, int(base_position_dim)), name="position_pair_bio_input")
        model_inputs.append(pos_base_input)

    pos_biophys_input = None
    if use_pos_biophys:
        pos_biophys_input = Input(shape=(24, int(biophys_position_dim)), name="pos_biophys_input")
        model_inputs.append(pos_biophys_input)

    # =========================================================================
    # SEQUENCE BACKBONE (Exact MODEL12 Inception + 3-layer skip BiGRU)
    # =========================================================================
    conv_1 = layers.Conv2D(10, (1, 1), padding="same", activation="relu")(sequence_input)
    conv_2 = layers.Conv2D(10, (1, 2), padding="same", activation="relu")(sequence_input)
    conv_3 = layers.Conv2D(10, (1, 3), padding="same", activation="relu")(sequence_input)
    conv_4 = layers.Conv2D(10, (1, 5), padding="same", activation="relu")(sequence_input)
    conv_output = layers.Concatenate(axis=-1)([conv_1, conv_2, conv_3, conv_4])
    conv_output = layers.Reshape((24, 40))(conv_output)

    # BiGRU-1
    x0 = layers.Bidirectional(layers.GRU(30, return_sequences=True))(conv_output)
    inputs_2 = layers.Reshape((24, 7))(sequence_input)

    # Mid-level fusion before BiGRU-2
    mid_tensors = [inputs_2]
    if use_pos_base:
        mid_tensors.append(pos_base_input)

    if use_pos_biophys:
        pos_bio_proj = layers.Conv1D(
            8,
            kernel_size=1,
            activation="relu",
            kernel_regularizer=bio_kernel_reg,
            name="pos_biophys_proj",
        )(pos_biophys_input)
        pos_bio_proj = layers.LayerNormalization(name="pos_biophys_norm")(pos_bio_proj)
        pos_bio_gate = layers.Conv1D(
            8,
            kernel_size=1,
            activation="sigmoid",
            kernel_initializer="zeros",
            bias_initializer=tf.keras.initializers.Constant(float(pos_biophys_gate_bias)),
            kernel_regularizer=bio_kernel_reg,
            name="pos_biophys_gate",
        )(pos_bio_proj)
        pos_bio_gated = layers.Multiply(name="pos_biophys_gated")([pos_bio_proj, pos_bio_gate])
        if eff_mod_drop > 0.0:
            pos_bio_gated = ModalityDropout(eff_mod_drop, name="pos_biophys_mod_drop")(pos_bio_gated)
        mid_tensors.append(pos_bio_gated)

    mid_tensors.append(x0)
    x = layers.Concatenate(axis=2, name="mid_level_bio_concat")(mid_tensors)

    # BiGRU-2 & BiGRU-3 with exact MODEL12 skip connections
    x1 = layers.Bidirectional(layers.GRU(20, return_sequences=True))(x)
    x = layers.Concatenate(axis=2)([x0, x1])

    x2 = layers.Bidirectional(layers.GRU(10, return_sequences=True))(x)
    x = layers.Concatenate(axis=-1)([x0, x1, x2])

    # UNBOUNDED sequence representation highway
    x = layers.Flatten(name="sequence_flatten")(x)
    if flatten_dropout > 0.0:
        x = layers.Dropout(flatten_dropout, name="flatten_dropout")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=kernel_reg, name="seq_dense_128")(x)
    seq_repr = layers.Dense(
        64, activation="relu", kernel_regularizer=kernel_reg, name="seq_repr"
    )(x)

    # =========================================================================
    # GLOBAL BIOPHYSICAL BRANCH (Optional)
    # =========================================================================
    if use_global:
        seq_gate_view = layers.LayerNormalization(name="seq_gate_norm")(seq_repr)

        bio_h = layers.Dense(
            64, activation="relu", kernel_regularizer=bio_kernel_reg, name="bio_dense_1"
        )(bio_input)
        bio_h = layers.LayerNormalization(name="bio_norm_1")(bio_h)
        if bio_dropout > 0.0:
            bio_h = layers.Dropout(bio_dropout, name="bio_dropout_1")(bio_h)
        bio_h = layers.Dense(
            64, activation="relu", kernel_regularizer=bio_kernel_reg, name="bio_dense_2"
        )(bio_h)
        bio_repr = layers.LayerNormalization(name="bio_norm_2")(bio_h)
        if eff_mod_drop > 0.0:
            bio_repr = ModalityDropout(eff_mod_drop, name="bio_modality_dropout")(bio_repr)

        if fusion_mode == "film_gate":
            # Identity-initialized Safe Bounded FiLM in [0.5, 1.5] * seq_repr
            film_gamma = layers.Dense(
                64,
                activation="tanh",
                kernel_initializer="zeros",
                bias_initializer="zeros",
                kernel_regularizer=bio_kernel_reg,
                name="film_gamma",
            )(bio_repr)
            film_delta = layers.Multiply(name="film_scale_delta")([seq_repr, film_gamma])
            seq_full_mod = layers.Add(name="film_full_mod")([seq_repr, film_delta])
            seq_mod = layers.Average(name="film_bounded_seq")([seq_repr, seq_full_mod])

            # Cross-modal residual gate conditioned on [LN(seq_repr), bio_repr]
            joint_gate_in = layers.Concatenate(name="cross_gate_joint")([seq_gate_view, bio_repr])
            bio_gate = layers.Dense(
                64,
                activation="sigmoid",
                bias_initializer=tf.keras.initializers.Constant(float(bio_gate_bias_initializer)),
                kernel_regularizer=bio_kernel_reg,
                name="cross_bio_gate",
            )(joint_gate_in)
            bio_delta = layers.Dense(
                64, activation="tanh", kernel_regularizer=bio_kernel_reg, name="bio_delta"
            )(bio_repr)
            gated_delta = layers.Multiply(name="cross_gated_delta")([bio_gate, bio_delta])
            fusion_repr = layers.Add(name="cross_residual_fusion")([seq_mod, gated_delta])
        elif fusion_mode == "concat":
            joint = layers.Concatenate(name="plain_fusion_concat")([seq_repr, bio_repr])
            fusion_repr = layers.Dense(
                64, activation="relu", kernel_regularizer=kernel_reg, name="plain_fusion_dense"
            )(joint)
        else:
            raise ValueError(f"Unsupported fusion_mode={fusion_mode!r}")
    else:
        fusion_repr = seq_repr

    fusion_repr = layers.Dropout(dropout_rate, name="fusion_dropout")(fusion_repr)
    probs = layers.Dense(1, activation="sigmoid", name="prob_output")(fusion_repr)

    inputs_arg = model_inputs[0] if len(model_inputs) == 1 else model_inputs
    model_name = (
        "MODEL12_BioFusion_v4_Unified"
        if variant == "full"
        else f"MODEL12_BioFusion_v4_Ablation_{variant}"
    )
    model = Model(inputs=inputs_arg, outputs=probs, name=model_name)

    compile_ablation_model(
        model,
        learning_rate=learning_rate,
        loss_mode=loss_mode,
        bce_weight=bce_weight,
        tversky_weight=tversky_weight,
        tversky_alpha_fp=tversky_alpha_fp,
        tversky_beta_fn=tversky_beta_fn,
        label_smoothing=label_smoothing,
    )
    return model
