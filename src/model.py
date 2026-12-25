"""Hybrid BiGRU-Conv1D architecture and classical CSP+LDA reference baseline.

The deep learning architecture preserves the exact core design from the
NeuroFusion-BCI paper:
    Input -> BiGRU(return_sequences=True, L2) -> BatchNorm -> SpatialDropout1D
          -> Conv1D(ReLU, same) -> BatchNorm
          -> Concat(GlobalAveragePooling1D, GlobalMaxPooling1D)
          -> Dense(ReLU, L2) -> BatchNorm -> Dropout
          -> Dense(num_classes, softmax)
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_bigru_conv1d(
    input_shape: tuple[int, int],
    num_classes: int = 4,
    gru_units: int = 128,
    conv_filters: int = 64,
    kernel_size: int = 5,
    dense_units: int = 64,
    spatial_dropout: float = 0.25,
    dropout_dense: float = 0.4,
    l2_reg: float = 1e-3,
    learning_rate: float = 5e-4,
    label_smoothing: float = 0.02,
    input_dropout: float = 0.1,
    gaussian_noise: float = 0.0,
):
    """Build and compile the hybrid BiGRU-Conv1D model from the paper.

    Args:
        input_shape: (n_timesteps, n_features) for each trial sequence.
        num_classes: Number of motor imagery classes (4 for BCI-IV 2a).
        gru_units: Hidden units per direction in the Bidirectional GRU layer.
        conv_filters: Number of 1D convolution filters.
        kernel_size: Convolution kernel width along the temporal axis.
        dense_units: Units in the penultimate fully connected layer.
        spatial_dropout: SpatialDropout1D rate after BiGRU + BatchNorm.
        dropout_dense: Dropout rate after the Dense layer.
        l2_reg: L2 kernel regularization strength.
        learning_rate: Initial learning rate for Adam optimizer.
        label_smoothing: Categorical cross-entropy label smoothing factor.
        input_dropout: Optional dropout on input feature sequence for regularization.
        gaussian_noise: Optional Gaussian noise std added during training only.

    Returns:
        Compiled `tf.keras.Model`.
    """
    import tensorflow as tf
    from tensorflow.keras import regularizers
    from tensorflow.keras.layers import (
        BatchNormalization,
        Bidirectional,
        Concatenate,
        Conv1D,
        Dense,
        Dropout,
        GaussianNoise,
        GlobalAveragePooling1D,
        GlobalMaxPooling1D,
        GRU,
        Input,
        SpatialDropout1D,
    )
    from tensorflow.keras.models import Model

    inp = Input(shape=input_shape, name="eeg_feature_sequence")
    x = inp

    if gaussian_noise > 0:
        x = GaussianNoise(gaussian_noise, name="train_noise")(x)
    if input_dropout > 0:
        x = SpatialDropout1D(input_dropout, name="input_spatial_dropout")(x)

    # 1. Temporal context modeling (Bidirectional GRU)
    x = Bidirectional(
        GRU(
            gru_units,
            return_sequences=True,
            kernel_regularizer=regularizers.l2(l2_reg),
            recurrent_regularizer=regularizers.l2(l2_reg * 0.5),
            name="gru",
        ),
        name="bigru",
    )(x)
    x = BatchNormalization(name="bn_bigru")(x)
    x = SpatialDropout1D(spatial_dropout, name="spatial_dropout")(x)

    # 2. Local temporal-pattern extraction (1D Convolution)
    x = Conv1D(
        conv_filters,
        kernel_size,
        activation="relu",
        padding="same",
        kernel_regularizer=regularizers.l2(l2_reg),
        name="conv1d",
    )(x)
    x = BatchNormalization(name="bn_conv")(x)

    # 3. Dual global pooling (average strength + peak neural activity)
    avg_pool = GlobalAveragePooling1D(name="gap")(x)
    max_pool = GlobalMaxPooling1D(name="gmp")(x)
    x = Concatenate(name="dual_pool")([avg_pool, max_pool])

    # 4. Classification head
    x = Dense(
        dense_units,
        activation="relu",
        kernel_regularizer=regularizers.l2(l2_reg),
        name="dense_head",
    )(x)
    x = BatchNormalization(name="bn_dense")(x)
    x = Dropout(dropout_dense, name="dropout_head")(x)

    out = Dense(num_classes, activation="softmax", name="mi_probabilities")(x)

    model = Model(inputs=inp, outputs=out, name="NeuroFusion_BiGRU_Conv1D")
    loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    return model


class OneVsRestCSP:
    """Regularized One-vs-Rest Common Spatial Patterns (CSP) for multi-class MI-EEG.

    Used strictly as a classical BCI benchmark baseline on the exact same
    train/test splits as the proposed BiGRU-Conv1D models.
    """

    def __init__(self, n_components: int = 4, reg: float = 0.05):
        self.n_components = n_components
        self.reg = reg
        self.filters_: list[np.ndarray] = []
        self.classes_: np.ndarray | None = None

    @staticmethod
    def _mean_cov(X: np.ndarray, reg: float) -> np.ndarray:
        n_trials, n_ch, _ = X.shape
        covs = np.empty((n_trials, n_ch, n_ch), dtype=np.float64)
        for i in range(n_trials):
            xi = X[i] - np.mean(X[i], axis=-1, keepdims=True)
            c = xi @ xi.T
            tr = np.trace(c)
            covs[i] = c / tr if tr > 1e-12 else np.eye(n_ch) / n_ch
        mean_c = np.mean(covs, axis=0)
        if reg > 0:
            mean_c = (1.0 - reg) * mean_c + reg * (np.trace(mean_c) / n_ch) * np.eye(n_ch)
        return mean_c

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OneVsRestCSP":
        self.classes_ = np.unique(y)
        self.filters_ = []
        k = self.n_components // 2
        for cls in self.classes_:
            c1 = self._mean_cov(X[y == cls], self.reg)
            c0 = self._mean_cov(X[y != cls], self.reg)
            eigvals, eigvecs = eigh(c1, c1 + c0)
            # Pick extreme eigenvectors (largest & smallest variance ratios)
            idx = np.concatenate([np.arange(k), np.arange(len(eigvals) - k, len(eigvals))])
            self.filters_.append(eigvecs[:, idx].T)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        feats = []
        for W in self.filters_:
            proj = np.einsum("fc,nct->nft", W, X)
            var = np.var(proj, axis=-1)
            norm_var = var / np.maximum(np.sum(var, axis=-1, keepdims=True), 1e-12)
            feats.append(np.log(np.maximum(norm_var, 1e-12)))
        return np.concatenate(feats, axis=-1)

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.fit(X, y).transform(X)


def build_csp_lda_baseline(n_components: int = 4, reg: float = 0.05) -> Pipeline:
    """Create a classical CSP + shrinkage LDA pipeline for BCI-IV 2a comparison."""
    return Pipeline(
        [
            ("csp", OneVsRestCSP(n_components=n_components, reg=reg)),
            ("scaler", StandardScaler()),
            ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        ]
    )


def fit_predict_fbcsp_lda(
    X_train_bands: list[np.ndarray],
    y_train: np.ndarray,
    X_test_bands: list[np.ndarray],
    n_components: int = 4,
    reg: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Filter-Bank CSP (FBCSP) + shrinkage LDA strictly on training data."""
    train_feats, test_feats = [], []
    for X_tr_b, X_te_b in zip(X_train_bands, X_test_bands):
        csp = OneVsRestCSP(n_components=n_components, reg=reg)
        train_feats.append(csp.fit_transform(X_tr_b, y_train))
        test_feats.append(csp.transform(X_te_b))
    F_tr = np.concatenate(train_feats, axis=-1)
    F_te = np.concatenate(test_feats, axis=-1)

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        ]
    )
    clf.fit(F_tr, y_train)
    return clf.predict(F_te), clf.predict_proba(F_te)
