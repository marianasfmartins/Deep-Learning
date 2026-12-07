"""Tune a scratch CNN on Tiny ImageNet with Keras Tuner Hyperband.

Run after preprocessing has created ``splits/`` and ``preprocessed_data/images``:
    python cnn_scratch_hyperband.py --max-epochs 9
    python cnn_scratch_hyperband.py --max-epochs 9 --extra-per-class 50 \
        --cutout-fraction 0.2 --class-weight balanced

The tuner reads only the training and validation splits. Its files are written
to a new timestamped directory under ``scratch_cnn_tuning_runs/``. The optional
training-data recipe (extra augmented copies per class, cutout on a share of
those copies, balanced class weights) changes only the training rows; the
validation rows are never touched.
"""

import argparse
import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf


BASE = Path(__file__).resolve().parent
IMAGE_SIZE = 64
SEED = 42

CLASS_WEIGHT_MODES = ("none", "balanced")
DEFAULT_CUTOUT_FRACTION = 0.2
CUTOUT_AREA_RANGE = (0.10, 0.25)    # share of the image area erased
CUTOUT_ASPECT_RANGE = (0.5, 2.0)    # height / width of the erased rectangle


@tf.keras.utils.register_keras_serializable(package="TinyImageNet")
class MacroF1Score(tf.keras.metrics.Metric):
    """Accumulate a confusion matrix and report macro-averaged F1."""

    def __init__(self, num_classes: int, name: str = "macro_f1", **kwargs: Any):
        super().__init__(name=name, **kwargs)
        self.num_classes = int(num_classes)
        self.confusion = self.add_weight(
            name="confusion_matrix",
            shape=(self.num_classes, self.num_classes),
            initializer="zeros",
        )

    def update_state(
        self,
        y_true: tf.Tensor,
        y_pred: tf.Tensor,
        sample_weight: tf.Tensor | None = None,
    ) -> None:
        labels = tf.reshape(tf.cast(y_true, tf.int32), [-1])
        predictions = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
        weights = None
        if sample_weight is not None:
            weights = tf.cast(tf.reshape(sample_weight, [-1]), self.dtype)
        batch_confusion = tf.math.confusion_matrix(
            labels,
            predictions,
            num_classes=self.num_classes,
            weights=weights,
            dtype=self.dtype,
        )
        self.confusion.assign_add(batch_confusion)

    def result(self) -> tf.Tensor:
        true_positives = tf.linalg.diag_part(self.confusion)
        actual = tf.reduce_sum(self.confusion, axis=1)
        predicted = tf.reduce_sum(self.confusion, axis=0)
        class_f1 = tf.math.divide_no_nan(
            2.0 * true_positives, actual + predicted
        )
        return tf.reduce_mean(class_f1)

    def reset_state(self) -> None:
        self.confusion.assign(tf.zeros_like(self.confusion))

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update({"num_classes": self.num_classes})
        return config


@tf.keras.utils.register_keras_serializable(package="scratch_cnn")
class SmoothedSparseCrossentropy(tf.keras.losses.Loss):
    """Categorical crossentropy with label smoothing for integer labels."""

    def __init__(
        self,
        num_classes: int,
        label_smoothing: float,
        name: str = "smoothed_sparse_crossentropy",
        **kwargs: Any,
    ):
        super().__init__(name=name, **kwargs)
        self.num_classes = int(num_classes)
        self.label_smoothing = float(label_smoothing)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        labels = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        one_hot = tf.one_hot(labels, self.num_classes, dtype=tf.float32)
        return tf.keras.losses.categorical_crossentropy(
            one_hot, y_pred, label_smoothing=self.label_smoothing
        )

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update({
            "num_classes": self.num_classes,
            "label_smoothing": self.label_smoothing,
        })
        return config


def _require_keras_tuner() -> Any:
    try:
        import keras_tuner as kt
    except ModuleNotFoundError as error:
        if error.name != "keras_tuner":
            raise
        raise RuntimeError(
            "Keras Tuner is required. Install the optional dependency with "
            "`python -m pip install -r requirements-cnn-tuning.txt`."
        ) from error
    return kt


def _load_splits(
    split_dir: Path, images_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    train = pd.read_csv(split_dir / "train.csv")
    validation = pd.read_csv(split_dir / "val.csv")
    classes = pd.read_csv(split_dir / "classes.csv")
    required = {"filename", "label"}

    if classes.empty or "label" not in classes.columns:
        raise ValueError("classes.csv must contain a non-empty 'label' column")
    class_labels = pd.to_numeric(classes["label"], errors="raise")
    num_classes = len(classes)
    if (
        (class_labels % 1 != 0).any()
        or set(class_labels.astype(int)) != set(range(num_classes))
    ):
        raise ValueError(
            "classes.csv labels must be unique integers from 0 to num_classes - 1"
        )

    expected_labels = set(range(num_classes))
    for split_name, frame in (("train", train), ("validation", validation)):
        missing_columns = required - set(frame.columns)
        if missing_columns:
            raise ValueError(
                f"{split_name}.csv is missing columns: {sorted(missing_columns)}"
            )
        if frame.empty:
            raise ValueError(f"{split_name}.csv must contain at least one image")
        if frame["filename"].duplicated().any():
            raise ValueError(f"{split_name}.csv contains duplicate filenames")
        labels = pd.to_numeric(frame["label"], errors="raise")
        if (labels % 1 != 0).any():
            raise ValueError(f"{split_name}.csv contains non-integer labels")
        frame["filename"] = frame["filename"].astype(str)
        frame["label"] = labels.astype(np.int32)
        if set(frame["label"].unique()) != expected_labels:
            raise ValueError(
                f"{split_name} split must contain every class label from "
                f"0 through {num_classes - 1}"
            )

    overlap = set(train["filename"]) & set(validation["filename"])
    if overlap:
        raise ValueError(
            f"Training and validation splits overlap: {sorted(overlap)[:5]}"
        )

    filenames = pd.concat(
        [train["filename"], validation["filename"]], ignore_index=True
    )
    invalid = [name for name in filenames if Path(name).name != name]
    if invalid:
        raise ValueError(
            f"Split manifests must contain filenames, not paths: {invalid[:5]}"
        )
    missing = [
        name for name in filenames.unique() if not (images_dir / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} split images are missing from {images_dir}; "
            f"examples: {missing[:5]}"
        )
    return train, validation, num_classes


def _make_base_dataset(frame: pd.DataFrame, images_dir: Path) -> tf.data.Dataset:
    """Decode every image once and cache it in memory as uint8."""
    paths = [str(images_dir / name) for name in frame["filename"]]
    labels = frame["label"].to_numpy(dtype=np.int32)
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    def decode_jpeg(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        image = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
        image = tf.cast(tf.clip_by_value(tf.round(image), 0.0, 255.0), tf.uint8)
        return image, label

    return dataset.map(decode_jpeg, num_parallel_calls=tf.data.AUTOTUNE).cache()


def _make_dataset(
    frame: pd.DataFrame,
    images_dir: Path,
    batch_size: int,
    shuffle: bool,
    base: tf.data.Dataset | None = None,
) -> tf.data.Dataset:
    if base is None:
        base = _make_base_dataset(frame, images_dir)
    dataset = base
    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(frame),
            seed=SEED,
            reshuffle_each_iteration=True,
        )

    def normalise(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        return tf.cast(images, tf.float32) / 255.0, labels

    return (
        dataset.batch(batch_size)
        .map(normalise, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )


# ---- Training-data recipe: extra augmented copies, cutout, class weights ------

def _minority_copy_compose() -> Any:
    """Albumentations pipeline for the extra copies (flip, shift/zoom/rotation,
    brightness/contrast). Imported lazily so plain runs do not need it."""
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    import albumentations as A

    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Affine(
                scale=(0.9, 1.1),
                translate_percent=(-0.05, 0.05),
                rotate=(-15, 15),
                p=0.5,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.15, contrast_limit=0.15, p=0.3
            ),
        ],
        seed=SEED,
    )


def _sample_cutout_box(
    height: int,
    width: int,
    rng: np.random.Generator,
    area_range: tuple[float, float] = CUTOUT_AREA_RANGE,
    aspect_range: tuple[float, float] = CUTOUT_ASPECT_RANGE,
) -> tuple[int, int, int, int]:
    """(top, left, box_height, box_width) of a rectangle inside the image whose
    area is within ``area_range`` of the image area (after rounding to pixels)."""
    total = height * width
    low, high = area_range
    area = rng.uniform(low, high) * total
    aspect = math.exp(rng.uniform(math.log(aspect_range[0]), math.log(aspect_range[1])))
    min_height = max(1, math.ceil(low * total / width))
    box_height = int(np.clip(round(math.sqrt(area * aspect)), min_height, height))
    min_width = max(1, math.ceil(low * total / box_height))
    max_width = min(width, math.floor(high * total / box_height))
    if min_width > max_width:
        raise ValueError(f"no {box_height}-pixel-high box fits {area_range} of {height}x{width}")
    box_width = int(np.clip(round(area / box_height), min_width, max_width))
    top = int(rng.integers(0, height - box_height + 1))
    left = int(rng.integers(0, width - box_width + 1))
    return top, left, box_height, box_width


def random_erase(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Cutout: fill one random rectangle (10-25% of the area) with the image's
    mean colour."""
    top, left, box_height, box_width = _sample_cutout_box(
        image.shape[0], image.shape[1], rng
    )
    mean_colour = image.reshape(-1, image.shape[-1]).mean(axis=0)
    erased = image.copy()
    erased[top:top + box_height, left:left + box_width] = np.round(mean_colour).astype(
        image.dtype
    )
    return erased


def oversample_training_rows(
    train: pd.DataFrame,
    extra_per_class: int = 0,
    min_samples_per_class: int | None = None,
    cutout_fraction: float = 0.0,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split prepare_minority_training_rows into (originals, copies).

    ``extra_per_class > 0`` gives every class exactly that many copies;
    otherwise ``min_samples_per_class`` is the floor mode. ``copies`` has
    ``is_augmented=True`` and a ``cutout`` column marking the
    ``round(cutout_fraction * len(copies))`` copies that also get cutout.
    """
    from preprocessing_utils import prepare_minority_training_rows

    rows = prepare_minority_training_rows(
        train,
        train["label"].to_numpy(),
        min_samples_per_class=min_samples_per_class,
        seed=seed,
        extra_per_class=extra_per_class,
    )
    originals = rows[~rows["is_augmented"]].reset_index(drop=True)
    copies = rows[rows["is_augmented"]].reset_index(drop=True)
    copies["cutout"] = False
    n_cutout = int(round(cutout_fraction * len(copies)))
    if n_cutout:
        chosen = np.random.default_rng(seed + 1).choice(
            len(copies), size=n_cutout, replace=False
        )
        copies.loc[chosen, "cutout"] = True
    return originals, copies


def augmented_copies_dataset(copies: pd.DataFrame, images_dir: Path) -> tf.data.Dataset:
    """Unbatched (uint8 image, label) copies with a fresh augmentation per epoch.

    Every copy goes through ``_minority_copy_compose``; copies whose ``cutout``
    column is True then also get one ``random_erase`` rectangle.
    """
    compose = _minority_copy_compose()
    erase_rng = np.random.default_rng(SEED + 2)
    if "cutout" in copies.columns:
        cutout = copies["cutout"].to_numpy(dtype=bool)
    else:
        cutout = np.zeros(len(copies), dtype=bool)
    dataset = tf.data.Dataset.zip((
        _make_base_dataset(copies, images_dir),
        tf.data.Dataset.from_tensor_slices(cutout),
    ))

    def augment(image: np.ndarray, erase: bool) -> np.ndarray:
        image = compose(image=image)["image"]
        if erase:
            image = random_erase(image, erase_rng)
        return np.ascontiguousarray(image, dtype=np.uint8)

    def map_fn(
        image_label: tuple[tf.Tensor, tf.Tensor], erase: tf.Tensor
    ) -> tuple[tf.Tensor, tf.Tensor]:
        image, label = image_label
        augmented = tf.py_function(
            lambda x, e: augment(x.numpy(), bool(e.numpy())),
            [image, erase],
            Tout=tf.uint8,
        )
        augmented.set_shape([IMAGE_SIZE, IMAGE_SIZE, 3])
        return augmented, label

    return dataset.map(map_fn, num_parallel_calls=1)


def balanced_class_weights(labels: np.ndarray, num_classes: int) -> dict[int, float]:
    """sklearn-style balanced weights: N_total / (n_classes * n_c)."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes)
    if len(counts) != num_classes or (counts == 0).any():
        raise ValueError("balanced class weights need every class in the training rows")
    weights = len(labels) / (num_classes * counts)
    return {int(label): float(weight) for label, weight in enumerate(weights)}


def training_recipe(info: dict[str, Any] | None) -> dict[str, Any]:
    """The settings of a training_data block (defaults for older summaries)."""
    info = info or {}
    return {
        "extra_per_class": int(info.get("extra_per_class", 0)),
        "min_samples_per_class": info.get("min_samples_per_class"),
        "cutout_fraction": float(info.get("cutout_fraction", 0.0)),
        "class_weight": info.get("class_weight", "none"),
    }


def build_training_data(
    train: pd.DataFrame,
    images_dir: Path,
    num_classes: int,
    extra_per_class: int = 0,
    cutout_fraction: float = DEFAULT_CUTOUT_FRACTION,
    class_weight: str = "none",
    min_samples_per_class: int | None = None,
    train_base: tf.data.Dataset | None = None,
) -> dict[str, Any]:
    """Apply the training-data recipe to the training rows only.

    Returns ``frame`` (one row per training element), ``base`` (unbatched uint8
    dataset in the same order: originals, then augmented copies), ``class_weight``
    (dict for ``model.fit`` or None) and ``info`` (what goes into the summaries).
    With the defaults, ``frame`` is ``train`` and ``base`` is ``train_base``.
    Cutout is used only on fixed-count copies (``extra_per_class > 0``).
    """
    if (
        isinstance(extra_per_class, bool)
        or not isinstance(extra_per_class, (int, np.integer))
        or extra_per_class < 0
    ):
        raise ValueError("extra_per_class must be a non-negative integer")
    if not 0.0 <= float(cutout_fraction) <= 1.0:
        raise ValueError("cutout_fraction must be between 0 and 1")
    if class_weight not in CLASS_WEIGHT_MODES:
        raise ValueError(f"class_weight must be one of {CLASS_WEIGHT_MODES}")
    if extra_per_class and min_samples_per_class is not None:
        raise ValueError("use extra_per_class or min_samples_per_class, not both")
    images_dir = Path(images_dir)
    if train_base is None:
        train_base = _make_base_dataset(train, images_dir)

    effective_cutout = float(cutout_fraction) if extra_per_class else 0.0
    frame, base = train, train_base
    n_copies = n_cutout = 0
    if extra_per_class or min_samples_per_class is not None:
        originals, copies = oversample_training_rows(
            train, extra_per_class, min_samples_per_class, effective_cutout
        )
        # The originals are the training rows (shuffled); reuse train_base, which
        # holds the same images in file order, instead of caching them twice.
        if sorted(originals["filename"]) != sorted(train["filename"]):
            raise ValueError("oversampling originals differ from the training rows")
        if len(copies):
            base = train_base.concatenate(augmented_copies_dataset(copies, images_dir))
            frame = pd.concat(
                [train.assign(is_augmented=False, cutout=False), copies],
                ignore_index=True,
            )
        n_copies, n_cutout = len(copies), int(copies["cutout"].sum())

    labels = frame["label"].to_numpy(dtype=np.int64)
    counts = np.bincount(labels, minlength=num_classes)
    weights = None
    if class_weight == "balanced":
        weights = balanced_class_weights(labels, num_classes)
    weight_values = list(weights.values()) if weights else [1.0]
    info = {
        **training_recipe({
            "extra_per_class": int(extra_per_class),
            "min_samples_per_class": (
                None if min_samples_per_class is None else int(min_samples_per_class)
            ),
            "cutout_fraction": effective_cutout,
            "class_weight": class_weight,
        }),
        "n_original_rows": int(len(train)),
        "n_extra_copies": int(n_copies),
        "n_cutout_copies": int(n_cutout),
        "n_train_rows": int(len(frame)),
        "class_count_min": int(counts.min()),
        "class_count_max": int(counts.max()),
        "class_weight_min": float(min(weight_values)),
        "class_weight_max": float(max(weight_values)),
    }
    return {"frame": frame, "base": base, "class_weight": weights, "info": info}


def print_training_data(info: dict[str, Any]) -> None:
    """One line with the training-data numbers saved in the summaries."""
    cutout = (
        f"cutout fraction {info['cutout_fraction']:g} ({info['n_cutout_copies']:,} copies)"
        if info["n_cutout_copies"] else "cutout: none"
    )
    print(
        f"Training data: {info['n_train_rows']:,} rows ({info['n_original_rows']:,} "
        f"original + {info['n_extra_copies']:,} augmented copies); per-class count "
        f"min {info['class_count_min']}, max {info['class_count_max']}; class weights "
        f"{info['class_weight']} (min {info['class_weight_min']:.4f}, max "
        f"{info['class_weight_max']:.4f}); {cutout}",
        flush=True,
    )


def add_training_data_arguments(parser: argparse.ArgumentParser) -> None:
    """The recipe flags shared by the Hyperband, retrain and variations scripts."""
    parser.add_argument(
        "--extra-per-class", type=int, default=0, metavar="N",
        help="add exactly N augmented copies of every class to the training rows "
             "(sampled with replacement; default: 0 = off)",
    )
    parser.add_argument(
        "--cutout-fraction", type=float, default=DEFAULT_CUTOUT_FRACTION,
        help="share of the extra copies that also get cutout (one mean-colour "
             "rectangle, 10-25%% of the area); used only with --extra-per-class "
             f"(default: {DEFAULT_CUTOUT_FRACTION})",
    )
    parser.add_argument(
        "--class-weight", choices=CLASS_WEIGHT_MODES, default="none",
        help="balanced = N_total / (n_classes * n_c) from the training counts after "
             "oversampling, passed to model.fit (default: none)",
    )


def _add_activation(x: tf.Tensor, activation: str, name: str) -> tf.Tensor:
    if activation == "leaky_relu":
        return tf.keras.layers.LeakyReLU(negative_slope=0.1, name=name)(x)
    return tf.keras.layers.Activation(activation, name=name)(x)


def _build_augmentation(strength: str) -> list[tf.keras.layers.Layer]:
    """Return the training-only augmentation layers for 'none', 'light' or 'strong'."""
    if strength == "none":
        return []
    if strength == "light":
        shift, zoom, turn = 0.06, 0.10, 0.02
    elif strength == "strong":
        shift, zoom, turn = 0.12, 0.20, 0.05
    else:
        raise ValueError(f"unknown augmentation strength: {strength!r}")
    return [
        tf.keras.layers.RandomFlip("horizontal", seed=SEED, name="aug_flip"),
        tf.keras.layers.RandomTranslation(
            height_factor=(-shift, shift),
            width_factor=(-shift, shift),
            seed=SEED + 1,
            name="aug_translation",
        ),
        tf.keras.layers.RandomZoom(
            height_factor=(-zoom, zoom), seed=SEED + 2, name="aug_zoom"
        ),
        tf.keras.layers.RandomRotation(
            factor=(-turn, turn), seed=SEED + 3, name="aug_rotation"
        ),
    ]


def _build_model(hp: Any, num_classes: int) -> tf.keras.Model:
    num_blocks = hp.Int("conv_blocks", min_value=2, max_value=4)
    base_filters = hp.Choice("base_filters", values=[32, 64])
    kernel_size = hp.Choice("kernel_size", values=[3, 5])
    activation = hp.Choice("activation", values=["relu", "leaky_relu"])
    pooling = hp.Choice(
        "pooling",
        values=["max_pooling", "average_pooling", "global_average_pooling"],
    )
    dense_layers = hp.Int("dense_layers", min_value=1, max_value=3)
    dense_units = hp.Choice("dense_units", values=[64, 128, 256, 512])
    dropout_rate = hp.Float(
        "dropout_rate", min_value=0.0, max_value=0.5, step=0.1
    )
    l2 = hp.Float("l2", min_value=1e-5, max_value=1e-3, sampling="log")
    learning_rate = hp.Float(
        "learning_rate", min_value=1e-4, max_value=1e-2, sampling="log"
    )
    optimizer_name = hp.Choice("optimizer", values=["adam", "sgd"])
    label_smoothing = hp.Choice("label_smoothing", values=[0.0, 0.1])
    augmentation = hp.Choice("augmentation", values=["none", "light", "strong"])
    residual = hp.Boolean("residual")

    regularizer = tf.keras.regularizers.L2(l2)
    inputs = tf.keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="image")
    x = inputs
    for layer in _build_augmentation(augmentation):
        x = layer(x)
    for block in range(num_blocks):
        filters = min(base_filters * (2**block), 256)
        block_input = x
        for conv in range(2):
            x = tf.keras.layers.Conv2D(
                filters=filters,
                kernel_size=kernel_size,
                padding="same",
                kernel_regularizer=regularizer,
                name=f"block_{block + 1}_conv_{conv + 1}",
            )(x)
            x = tf.keras.layers.BatchNormalization(
                name=f"block_{block + 1}_bn_{conv + 1}"
            )(x)
            if residual and conv == 1:
                shortcut = block_input
                if block_input.shape[-1] != filters:
                    shortcut = tf.keras.layers.Conv2D(
                        filters=filters,
                        kernel_size=1,
                        padding="same",
                        kernel_regularizer=regularizer,
                        name=f"block_{block + 1}_shortcut_conv",
                    )(block_input)
                    shortcut = tf.keras.layers.BatchNormalization(
                        name=f"block_{block + 1}_shortcut_bn"
                    )(shortcut)
                x = tf.keras.layers.Add(name=f"block_{block + 1}_add")([x, shortcut])
            x = _add_activation(
                x, activation, name=f"block_{block + 1}_activation_{conv + 1}"
            )
        if pooling == "average_pooling":
            x = tf.keras.layers.AveragePooling2D(
                pool_size=2, name=f"block_{block + 1}_average_pool"
            )(x)
        else:
            x = tf.keras.layers.MaxPooling2D(
                pool_size=2, name=f"block_{block + 1}_max_pool"
            )(x)
        if dropout_rate:
            x = tf.keras.layers.Dropout(
                dropout_rate, name=f"block_{block + 1}_dropout"
            )(x)

    if pooling == "global_average_pooling":
        x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    else:
        x = tf.keras.layers.Flatten(name="flatten")(x)

    for dense_index in range(dense_layers):
        x = tf.keras.layers.Dense(
            dense_units,
            kernel_regularizer=regularizer,
            name=f"dense_{dense_index + 1}",
        )(x)
        x = tf.keras.layers.BatchNormalization(
            name=f"dense_{dense_index + 1}_bn"
        )(x)
        x = _add_activation(
            x, activation, name=f"dense_{dense_index + 1}_activation"
        )
        if dropout_rate:
            x = tf.keras.layers.Dropout(
                dropout_rate, name=f"dense_{dense_index + 1}_dropout"
            )(x)

    outputs = tf.keras.layers.Dense(
        num_classes, activation="softmax", name="class_probabilities"
    )(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="tiny_imagenet_cnn")

    if optimizer_name == "adam":
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    else:
        optimizer = tf.keras.optimizers.SGD(
            learning_rate=learning_rate, momentum=0.9
        )

    if label_smoothing == 0.0:
        loss = tf.keras.losses.SparseCategoricalCrossentropy()
    else:
        loss = SmoothedSparseCrossentropy(num_classes, label_smoothing)

    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            MacroF1Score(num_classes=num_classes),
            tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5_accuracy"),
        ],
    )
    return model


def run_hyperband(
    split_dir: Path = BASE / "splits",
    images_dir: Path = BASE / "preprocessed_data" / "images",
    output_dir: Path | None = None,
    max_epochs: int = 9,
    overwrite: bool = False,
    hyperband_iterations: int = 1,
    resume: bool = False,
    extra_per_class: int = 0,
    cutout_fraction: float = DEFAULT_CUTOUT_FRACTION,
    class_weight: str = "none",
) -> dict[str, Any]:
    if max_epochs <= 0:
        raise ValueError("max_epochs must be positive")
    if resume and overwrite:
        raise ValueError("resume and overwrite cannot be used together")
    kt = _require_keras_tuner()
    split_dir = Path(split_dir)
    images_dir = Path(images_dir)
    if output_dir is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_dir = BASE / "scratch_cnn_tuning_runs" / run_id
    output_dir = Path(output_dir)
    if (
        output_dir.exists()
        and any(output_dir.iterdir())
        and not overwrite
        and not resume
    ):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Choose another path, "
            "pass overwrite=True to reuse it or resume=True to continue it."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    train, validation, num_classes = _load_splits(split_dir, images_dir)
    train_base = _make_base_dataset(train, images_dir)
    validation_base = _make_base_dataset(validation, images_dir)
    # Built once; every trial trains on the same rows (the copies are augmented
    # afresh each epoch). Validation is not part of the recipe.
    training = build_training_data(
        train, images_dir, num_classes,
        extra_per_class=extra_per_class,
        cutout_fraction=cutout_fraction,
        class_weight=class_weight,
        train_base=train_base,
    )
    print_training_data(training["info"])
    print(f"Validation rows: {len(validation):,}", flush=True)
    tf.keras.utils.set_random_seed(SEED)

    class ScratchCNNHyperModel(kt.HyperModel):
        def build(self, hp: Any) -> tf.keras.Model:
            return _build_model(hp, num_classes)

        def fit(self, hp: Any, model: tf.keras.Model, *args: Any, **kwargs: Any):
            batch_size = hp.Choice("batch_size", values=[16, 32, 64])
            train_dataset = _make_dataset(
                training["frame"], images_dir, batch_size=batch_size, shuffle=True,
                base=training["base"],
            )
            validation_dataset = _make_dataset(
                validation, images_dir, batch_size=batch_size, shuffle=False,
                base=validation_base,
            )
            if training["class_weight"] is not None:
                kwargs["class_weight"] = training["class_weight"]
            return model.fit(
                train_dataset,
                validation_data=validation_dataset,
                *args,
                **kwargs,
            )

    tuner = kt.Hyperband(
        hypermodel=ScratchCNNHyperModel(),
        objective=kt.Objective("val_macro_f1", direction="max"),
        max_epochs=max_epochs,
        factor=3,
        hyperband_iterations=hyperband_iterations,
        seed=SEED,
        directory=str(output_dir),
        project_name="hyperband",
        overwrite=overwrite,
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_macro_f1",
            mode="max",
            patience=3,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.TerminateOnNaN(),
    ]
    tuner.search(epochs=max_epochs, callbacks=callbacks, verbose=2)

    best_trials = tuner.oracle.get_best_trials(num_trials=1)
    if not best_trials or best_trials[0].score is None:
        raise RuntimeError(
            "Hyperband completed without a scored trial; inspect the tuner "
            f"records in {output_dir} for trial failures."
        )
    best_trial = best_trials[0]
    best_model = tuner.get_best_models(num_models=1)[0]
    model_path = output_dir / "best_scratch_cnn.keras"
    best_model.save(model_path)

    best_batch_size = int(best_trial.hyperparameters.get("batch_size"))
    validation_dataset = _make_dataset(
        validation, images_dir, batch_size=best_batch_size, shuffle=False,
        base=validation_base,
    )
    validation_metrics = best_model.evaluate(
        validation_dataset, verbose=0, return_dict=True
    )
    summary = {
        "objective": "val_macro_f1",
        "best_trial_id": best_trial.trial_id,
        "best_trial_score": float(best_trial.score),
        "best_hyperparameters": best_trial.hyperparameters.values,
        "validation_metrics": {
            name: float(value) for name, value in validation_metrics.items()
        },
        "best_model_path": str(model_path),
        "max_epochs": max_epochs,
        "hyperband_iterations": hyperband_iterations,
        "seed": SEED,
        "training_data": training["info"],
        "validation_rows": int(len(validation)),
    }
    summary_path = output_dir / "best_trial_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    trials = []
    for trial in tuner.oracle.trials.values():
        trials.append({
            "trial_id": trial.trial_id,
            "status": trial.status,
            "score": trial.score,
            **trial.hyperparameters.values,
        })
    pd.DataFrame(trials).to_csv(output_dir / "trials.csv", index=False)
    tuner.results_summary()
    return {
        "summary": summary,
        "summary_path": summary_path,
        "trials_path": output_dir / "trials.csv",
        "model_path": model_path,
        "output_dir": output_dir,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=9,
        help="maximum Hyperband epochs per trial (default: 9)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="output directory; otherwise a unique timestamped directory is used",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="reuse/overwrite tuner artifacts in the selected output directory",
    )
    parser.add_argument(
        "--hyperband-iterations",
        type=int,
        default=1,
        help="number of full Hyperband iterations (default: 1)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "continue an interrupted search in --output-dir; use the same "
            "--max-epochs, --hyperband-iterations and training-data flags as "
            "the first run"
        ),
    )
    add_training_data_arguments(parser)
    args = parser.parse_args()
    result = run_hyperband(
        output_dir=args.output_dir,
        max_epochs=args.max_epochs,
        overwrite=args.overwrite,
        hyperband_iterations=args.hyperband_iterations,
        resume=args.resume,
        extra_per_class=args.extra_per_class,
        cutout_fraction=args.cutout_fraction,
        class_weight=args.class_weight,
    )
    print_training_data(result["summary"]["training_data"])
    print(f"Best trial summary: {result['summary_path']}")
    print(f"Best model: {result['model_path']}")
    print(f"Trial results: {result['trials_path']}")


if __name__ == "__main__":
    main()
