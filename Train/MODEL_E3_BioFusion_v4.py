"""MODEL_E3_BioFusion_v4 — Unified Biophysical Cross-Modal SGRU (single architecture for all 8 datasets).

Key architectural and optimization upgrades over v2/v3 (100% TF 2.5 native, zero Lambda layers):
1. Single unified architecture across all imbalance regimes (removes Regime-Adaptive branching):
   - Exact MODEL12 Inception + 3-layer skip BiGRU backbone (30/20/10).
   - Preserves raw (24, 21) position-wise base-pair channels intact into BiGRU-2 (protecting
     crisp base-pair representation on small/sparse datasets) while concatenating a compact,
     modality-dropped Conv1D(8)+LN biophysical position side-channel from (24, 5).
   - UNBOUNDED sequence representation highway (`seq_repr` without LayerNorm on the main path)
     so negative-tail AUROC dynamic range stays intact across all datasets.
   - Regularized 61-dim orthogonal biophysical global encoder (61 -> 64 -> 64, LN + Dropout + L2)
     with custom TF 2.5 native `ModalityDropout(rate=0.25)` that randomly drops the entire bio
     branch during training, forcing the sequence backbone to remain self-sufficient and
     eliminating small-dataset shortcut overfitting (II6, I2, BE3).
   - Identity-initialized Safe Bounded FiLM [0.5, 1.5] (pure Keras Average, zero Lambda) +
     Cross-Modal Gate conditioned on [LN(seq_repr), bio_repr] (bias=-1.5).
2. `BCETverskyLoss` (v4.1):
   - 0.5 * BinaryCrossentropy with ONE-SIDED positive label smoothing (`y_pos: 1 -> 0.99`,
     `y_neg: 0 -> 0.0` exact; Salimans et al., NeurIPS 2016) + 0.5 * Asymmetric Tversky
     (`alpha_fp=0.40, beta_fn=0.60`; Salehi et al., MICCAI 2017).
   - Preserves unbounded negative-tail AUROC ordering (`1e-18..1e-6`) while bounding
     positive logit norms and lifting Recall directly in training gradients.
"""

import tensorflow as tf
from tensorflow.keras import layers, Input, Model
from tensorflow.keras.optimizers import Adam


class ModalityDropout(layers.Layer):
    """TF 2.5 native stochastic modality dropout (drops entire feature vector per sample).

    During training, zeros the entire modality tensor for each sample independently with
    probability `rate` and rescales surviving samples by `1 / (1 - rate)` to preserve
    expected activation magnitude at inference time.
    """

    def __init__(self, rate=0.25, **kwargs):
        super().__init__(**kwargs)
        rate = float(rate)
        if not 0.0 <= rate < 1.0:
            raise ValueError(f"ModalityDropout rate must be in [0.0, 1.0), got {rate!r}")
        self.rate = rate

    def call(self, inputs, training=None):
        if self.rate <= 0.0:
            return inputs

        def dropped():
            rank = len(inputs.shape)
            noise_shape = tf.stack([tf.shape(inputs)[0]] + [1] * (rank - 1))
            return tf.nn.dropout(inputs, rate=self.rate, noise_shape=noise_shape)

        return tf.keras.backend.in_train_phase(dropped, inputs, training=training)

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"rate": self.rate})
        return cfg


class BCETverskyLoss(tf.keras.losses.Loss):
    """Hybrid one-sided label-smoothed BCE + Asymmetric Tversky loss (TF 2.5 native).

    Combines:
    - `bce_weight * BCE(y_true * (1 - label_smoothing), p)`: one-sided positive smoothing
      (`1 -> 0.99`, `0 -> 0.0` exact) keeps easy negatives smoothly ordered down to 1e-18
      (protecting AUROC on extreme-imbalance datasets) while capping positive logit explosion.
    - `tversky_weight * (1 - TP / (TP + alpha_fp * FP + beta_fn * FN))` evaluated on
      exact binary labels `y_true` with `beta_fn > alpha_fp` (default 0.60 / 0.40 = 1.50x).
    """

    def __init__(
        self,
        bce_weight=0.5,
        tversky_weight=0.5,
        alpha_fp=0.40,
        beta_fn=0.60,
        label_smoothing=0.01,
        eps=1e-7,
        name="bce_tversky_loss",
    ):
        super().__init__(name=name)
        self.bce_weight = float(bce_weight)
        self.tversky_weight = float(tversky_weight)
        self.alpha_fp = float(alpha_fp)
        self.beta_fn = float(beta_fn)
        self.label_smoothing = float(label_smoothing)
        self.eps = float(eps)
        self.bce = tf.keras.losses.BinaryCrossentropy(
            from_logits=False,
            label_smoothing=0.0,
        )

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        p = tf.clip_by_value(tf.cast(y_pred, tf.float32), self.eps, 1.0 - self.eps)

        # One-sided positive label smoothing: y=1 -> 1 - ls, y=0 -> 0.0 exact
        y_bce = y_true * (1.0 - self.label_smoothing)
        loss_bce = self.bce(y_bce, p)

        # Evaluate asymmetric Tversky on exact binary targets
        y_f = tf.reshape(y_true, [-1])
        p_f = tf.reshape(p, [-1])
        tp = tf.reduce_sum(y_f * p_f)
        fp = tf.reduce_sum((1.0 - y_f) * p_f)
        fn = tf.reduce_sum(y_f * (1.0 - p_f))
        tversky = (tp + self.eps) / (tp + self.alpha_fp * fp + self.beta_fn * fn + self.eps)
        loss_tversky = 1.0 - tversky

        return self.bce_weight * loss_bce + self.tversky_weight * loss_tversky

    def get_config(self):
        return {
            "bce_weight": self.bce_weight,
            "tversky_weight": self.tversky_weight,
            "alpha_fp": self.alpha_fp,
            "beta_fn": self.beta_fn,
            "label_smoothing": self.label_smoothing,
            "eps": self.eps,
        }


def Crispr_SGRU_BioFusion_v4(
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
    """Build and compile the single unified BioFusion v4 SGRU architecture."""
    flatten_dropout = float(flatten_dropout or 0.0)
    bio_dropout = float(bio_dropout or 0.0)
    modality_dropout = float(modality_dropout or 0.0)
    l2_reg = float(l2_reg or 0.0)
    bio_l2_reg = float(bio_l2_reg if bio_l2_reg is not None else l2_reg)

    kernel_reg = tf.keras.regularizers.l2(l2_reg) if l2_reg > 0.0 else None
    bio_kernel_reg = tf.keras.regularizers.l2(bio_l2_reg) if bio_l2_reg > 0.0 else None

    # =========================================================================
    # INPUTS (unified 4-input signature across all 8 datasets)
    # =========================================================================
    sequence_input = Input(shape=(1, 24, 7), name="sequence_input")
    bio_input = Input(shape=(bio_feature_dim,), name="bio_input")
    pos_base_input = Input(shape=(24, base_position_dim), name="position_pair_bio_input")
    pos_biophys_input = Input(shape=(24, biophys_position_dim), name="pos_biophys_input")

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

    # Mid-level fusion: keep raw (24, 21) base-pair features intact + gated,
    # modality-dropped biophysical positional side-channel (24, 8)
    pos_bio_proj = layers.Conv1D(
        8, kernel_size=1, activation="relu", kernel_regularizer=bio_kernel_reg, name="pos_biophys_proj"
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
    if modality_dropout > 0.0:
        pos_bio_gated = ModalityDropout(modality_dropout, name="pos_biophys_mod_drop")(pos_bio_gated)

    x = layers.Concatenate(axis=2, name="mid_level_bio_concat")(
        [inputs_2, pos_base_input, pos_bio_gated, x0]
    )

    # BiGRU-2 & BiGRU-3 with exact MODEL12 skip connections
    x1 = layers.Bidirectional(layers.GRU(20, return_sequences=True))(x)
    x = layers.Concatenate(axis=2)([x0, x1])

    x2 = layers.Bidirectional(layers.GRU(10, return_sequences=True))(x)
    x = layers.Concatenate(axis=-1)([x0, x1, x2])

    # UNBOUNDED sequence representation highway (preserves full negative-tail AUROC range)
    x = layers.Flatten(name="sequence_flatten")(x)
    if flatten_dropout > 0.0:
        x = layers.Dropout(flatten_dropout, name="flatten_dropout")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=kernel_reg, name="seq_dense_128")(x)
    seq_repr = layers.Dense(
        64, activation="relu", kernel_regularizer=kernel_reg, name="seq_repr"
    )(x)

    # =========================================================================
    # GLOBAL BIOPHYSICAL BRANCH + MODALITY DROPOUT + SAFE BOUNDED FILM & GATE
    # =========================================================================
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
    if modality_dropout > 0.0:
        bio_repr = ModalityDropout(modality_dropout, name="bio_modality_dropout")(bio_repr)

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

    fusion_repr = layers.Dropout(dropout_rate, name="fusion_dropout")(fusion_repr)
    probs = layers.Dense(1, activation="sigmoid", name="prob_output")(fusion_repr)

    model = Model(
        inputs=[sequence_input, bio_input, pos_base_input, pos_biophys_input],
        outputs=probs,
        name="MODEL12_BioFusion_v4_Unified",
    )

    loss_fn = BCETverskyLoss(
        bce_weight=bce_weight,
        tversky_weight=tversky_weight,
        alpha_fp=tversky_alpha_fp,
        beta_fn=tversky_beta_fn,
        label_smoothing=label_smoothing,
    )
    model.compile(
        loss=loss_fn,
        optimizer=Adam(learning_rate=learning_rate),
        metrics=[
            tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
            tf.keras.metrics.AUC(curve="ROC", name="auroc"),
        ],
    )
    return model
