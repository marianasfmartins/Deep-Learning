"""Train a ResNet-18-style CNN from scratch on Tiny ImageNet with a modern recipe.

Run after preprocessing has created ``splits/`` and ``preprocessed_data/images``:
    python cnn_scratch_resnet.py --output-dir scratch_resnet_runs/run_a --epochs 30
    python cnn_scratch_resnet.py --output-dir /content/drive/MyDrive/resnet_c --epochs 150

Recipe: reflect-pad + random crop, horizontal flip and per-image RandAugment on
the training rows; optional MixUp / CutMix per batch; label smoothing; SGD with
Nesterov momentum and decoupled weight decay (BatchNorm parameters and biases
excluded); linear warmup then cosine decay to 0, stepped per batch; mixed
precision. There is no early stopping: the best weights by validation macro F1
are kept with ModelCheckpoint.

Resuming: BackupAndRestore keeps a backup of the last finished epoch in
``<output-dir>/backup``. If a run is cut off (e.g. a Colab disconnect), rerun
the SAME command and training continues from the next epoch.

Ablation of our own searched CNN (same data, epochs and evaluation as the
ResNet runs):
    python cnn_scratch_resnet.py --output-dir ... --arch searched_cnn \
        --head flatten_dense|gap --aug none|flip|full --recipe old|new

``--arch searched_cnn`` builds Hyperband search 1, trial 0018 with the EXISTING
``_build_model`` of cnn_scratch_hyperband.py (``--cnn-summary`` reads other
hyperparameters from a best_trial_summary.json). Two wrapper changes only: a
fixed 1/255 rescale in front, because that model was trained on [0, 1] images
while this pipeline feeds 0-255; and the final softmax Dense becomes the same
Dense without softmax, because the loss here takes logits (same function,
the softmax moves into the loss). ``--recipe old`` is the original training
(the model's optimizer and L2, its batch size and label smoothing, plus
ReduceLROnPlateau); ``--recipe new`` is the SGD + cosine recipe, and then the
model's L2 kernel regularizer is removed so weight decay is not applied twice.

``--arch densenet`` is a small DenseNet-BC built from scratch (He-normal init,
no pretrained weights): ``--dense-blocks 6,12,16 --growth 24`` by default, same
recipe, augmentation, mixing, evaluation and resume as the ResNet path.

Only train.csv and val.csv are read (via ``_load_splits``); the test split is
never loaded. Validation images are never augmented or mixed. After training,
flip TTA and the logit-adjustment strength tau are CHOSEN ON VALIDATION, so the
validation scores of the chosen setting are optimistic.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf
import keras

from cnn_scratch_hyperband import (
    BASE,
    IMAGE_SIZE,
    SEED,
    MacroF1Score,
    _build_model,
    _load_splits,
    _make_base_dataset,
)
from cnn_scratch_retrain import _plot_learning_curves, load_hyperparameters


STAGE_WIDTHS = (64, 128, 256, 512)
BLOCKS_PER_STAGE = 2
PAD = 8
MIX_MODES = ("none", "mixup", "cutmix", "both")
MIXUP_ALPHA = 0.2
TAUS = tuple(np.round(np.arange(0.0, 2.0001, 0.25), 2).tolist())
BN_MOMENTUM = 0.9     # PyTorch-style running statistics (Keras default is 0.99)
BN_EPSILON = 1e-5
BEST_MODEL = "best_model.keras"
BACKUP_DIR = "backup"
ARCHS = ("resnet18", "searched_cnn", "densenet")
DENSENET_BLOCKS = (6, 12, 16)   # dense layers per block (--dense-blocks)
DENSENET_GROWTH = 24            # channels each dense layer adds (--growth)
DENSENET_COMPRESSION = 0.5      # transitions keep this share of the channels
HEADS = ("flatten_dense", "gap")
AUGS = ("none", "flip", "full")
RECIPES = ("new", "old")
NEW_RECIPE_DEFAULTS = {
    "batch_size": 128, "lr": 0.1, "label_smoothing": 0.1,
    "weight_decay": 5e-4, "warmup_epochs": 5,
}
# Our final searched CNN: Hyperband search 1, trial 0018 (rounded values; pass
# --cnn-summary <best_trial_summary.json> for the exact ones).
SEARCHED_CNN_HYPERPARAMETERS = {
    "conv_blocks": 3,
    "base_filters": 32,
    "kernel_size": 3,
    "activation": "relu",
    "pooling": "average_pooling",
    "dense_layers": 1,
    "dense_units": 512,
    "dropout_rate": 0.3,
    "l2": 5.06e-4,
    "learning_rate": 8.33e-4,
    "optimizer": "adam",
    "label_smoothing": 0.0,
    "augmentation": "none",
    "residual": False,
    "batch_size": 16,
}
OLD_RECIPE_PLATEAU = {"factor": 0.5, "patience": 4, "min_lr": 1e-6}
# Settings that must match when a run is resumed (they shape the schedule or model).
RESUME_KEYS = (
    "epochs", "batch_size", "lr", "warmup_epochs", "weight_decay", "randaug",
    "mix", "mix_prob", "label_smoothing", "width_mult", "dropout",
    "mixed_precision", "split_dir", "images_dir",
    "arch", "head", "aug", "recipe", "cnn_hyperparameters", "dense_blocks", "growth",
)
# Value of keys added later, for run_config.json files written before they existed.
# dense_blocks/growth are written only by --arch densenet runs.
RESUME_DEFAULTS = {
    "arch": "resnet18", "head": None, "aug": "full", "recipe": "new",
    "cnn_hyperparameters": None, "dense_blocks": None, "growth": None,
}


# ---- Metric -----------------------------------------------------------------

@keras.saving.register_keras_serializable(package="scratch_resnet")
class OneHotMacroF1(MacroF1Score):
    """MacroF1Score for one-hot (or MixUp/CutMix-mixed) labels.

    The label is taken as the argmax of the target vector, i.e. the dominant
    class of a mixed image, so the training-time value under mixing is only an
    approximation; validation labels are plain one-hot and exact.
    """

    def update_state(self, y_true, y_pred, sample_weight=None):
        labels = tf.argmax(y_true, axis=-1, output_type=tf.int32)
        super().update_state(labels, y_pred, sample_weight)


# ---- Data -------------------------------------------------------------------

def pad_crop_flip(image: tf.Tensor) -> tf.Tensor:
    """Reflect-pad by PAD pixels, take a random 64x64 crop, random h-flip."""
    image = tf.pad(image, [[PAD, PAD], [PAD, PAD], [0, 0]], mode="REFLECT")
    image = tf.image.random_crop(image, [IMAGE_SIZE, IMAGE_SIZE, 3])
    return tf.image.random_flip_left_right(image)


class FastEqualization(keras.layers.Equalization):
    """keras.layers.Equalization with its histogram computed by tf.math.bincount.

    Keras builds the 256-bin histogram with a Python loop of 256 masked sums per
    channel, which runs at about 100 images/s and made RandAugment the training
    bottleneck. The binning below is the same, so the output is identical
    (checked in smoke_test_scratch_resnet.py). TensorFlow backend only.
    """

    def _custom_histogram_fixed_width(self, values, value_range, nbins):
        low, high = value_range
        scaled = (tf.cast(values, tf.float32) - low) * (nbins - 1) / (high - low)
        indices = tf.clip_by_value(tf.cast(scaled, tf.int32), 0, nbins - 1)
        return tf.math.bincount(
            tf.reshape(indices, [-1]), minlength=nbins, maxlength=nbins, dtype=tf.int32
        )


class PerImageRandAugment:
    """keras.layers.RandAugment's operations, drawn independently for every image.

    keras.layers.RandAugment draws ONE set of ``num_ops`` operations per call
    (``layer_idxes`` has shape ``(num_ops,)``), so on a batch every image gets the
    same operations; it also computes all 11 operations and keeps one with
    ``where``. Its batched Equalization even uses one histogram for the whole
    batch. Here the configured Keras sub-layers (same ops, same ``factor``
    magnitudes, value_range 0-255) are applied to ONE image at a time inside a
    ``tf.switch_case``, so each image gets its own ops and only those run. Each
    op draws its own magnitude (Keras reuses one draw when an op is picked twice).
    Call it on unbatched images, i.e. before ``.batch``.
    """

    def __init__(self, factor: float, num_ops: int = 2, seed: int = SEED):
        self.num_ops = num_ops
        self.keras_layer = keras.layers.RandAugment(
            value_range=(0, 255), num_ops=num_ops, factor=factor, seed=seed
        )
        # _AUGMENT_LAYERS is Keras' own list of the sub-layer attribute names.
        self.op_names = list(self.keras_layer._AUGMENT_LAYERS)
        self.ops = [
            FastEqualization(value_range=(0, 255))
            if name == "equalization" else getattr(self.keras_layer, name)
            for name in self.op_names
        ]

    def sample_ops(self) -> tf.Tensor:
        return tf.random.uniform([self.num_ops], 0, len(self.ops), dtype=tf.int32)

    def __call__(self, image: tf.Tensor) -> tf.Tensor:
        for index in tf.unstack(self.sample_ops()):
            branches = [
                lambda op=op, image=image: tf.cast(op(image, training=True), tf.float32)
                for op in self.ops
            ]
            image = tf.ensure_shape(
                tf.switch_case(index, branches), [IMAGE_SIZE, IMAGE_SIZE, 3]
            )
        return image


def make_rand_augment(factor: float) -> PerImageRandAugment | None:
    return PerImageRandAugment(factor) if factor > 0 else None


def make_mixer(mode: str, prob: float):
    """Return a per-batch (images, one_hot) -> (images, soft_labels) function."""
    if mode not in MIX_MODES:
        raise ValueError(f"mix must be one of {MIX_MODES}, got {mode!r}")
    if mode == "none" or prob <= 0:
        return None
    # dtype="float32": otherwise a global mixed_float16 policy makes these
    # layers cast their inputs to float16 and MixUp crashes (float16 * float32).
    # Mixing runs on float32 images and one-hot labels; the model casts later.
    mixup = keras.layers.MixUp(alpha=MIXUP_ALPHA, seed=SEED, dtype="float32")
    cutmix = keras.layers.CutMix(seed=SEED + 1, dtype="float32")

    def run(layer):
        def apply(images, labels):
            out = layer({"images": tf.cast(images, tf.float32),
                         "labels": tf.cast(labels, tf.float32)}, training=True)
            return tf.cast(out["images"], tf.float32), tf.cast(out["labels"], tf.float32)
        return apply

    def mix(images: tf.Tensor, labels: tf.Tensor):
        if mode == "both":
            apply = lambda: tf.cond(  # noqa: E731
                tf.random.uniform([]) < 0.5,
                lambda: run(mixup)(images, labels),
                lambda: run(cutmix)(images, labels),
            )
        else:
            apply = lambda: run(mixup if mode == "mixup" else cutmix)(images, labels)  # noqa: E731
        return tf.cond(tf.random.uniform([]) < prob, apply, lambda: (images, labels))

    return mix


def make_train_dataset(
    base: tf.data.Dataset,
    n_rows: int,
    batch_size: int,
    num_classes: int,
    randaug: float,
    mix: str = "none",
    mix_prob: float = 0.5,
    aug: str = "full",
) -> tf.data.Dataset:
    """Shuffled, augmented training batches of float32 images in [0, 255].

    ``aug``: "full" = reflect-pad crop + flip + RandAugment (``randaug`` > 0),
    applied per image BEFORE batching (see PerImageRandAugment); "flip" =
    horizontal flip only; "none" = no augmentation (the rows are still shuffled
    and, with ``mix``, still mixed).
    """
    if aug not in AUGS:
        raise ValueError(f"aug must be one of {AUGS}, got {aug!r}")
    rand_augment = make_rand_augment(randaug) if aug == "full" else None

    def augment(image: tf.Tensor, label: tf.Tensor):
        image = tf.cast(image, tf.float32)
        if aug == "full":
            image = pad_crop_flip(image)
        elif aug == "flip":
            image = tf.image.random_flip_left_right(image)
        if rand_augment is not None:
            image = tf.clip_by_value(rand_augment(image), 0.0, 255.0)
        image = tf.ensure_shape(image, [IMAGE_SIZE, IMAGE_SIZE, 3])
        return image, tf.one_hot(label, num_classes, dtype=tf.float32)

    dataset = (
        base.shuffle(n_rows, seed=SEED, reshuffle_each_iteration=True)
        .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size, drop_remainder=True)
    )
    mixer = make_mixer(mix, mix_prob)
    if mixer is not None:
        dataset = dataset.map(mixer, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.prefetch(tf.data.AUTOTUNE)


def make_eval_dataset(
    base: tf.data.Dataset,
    batch_size: int,
    num_classes: int,
    flip: bool = False,
) -> tf.data.Dataset:
    """Unshuffled, un-augmented batches (optionally the horizontal mirror, for TTA)."""

    def prepare(images: tf.Tensor, labels: tf.Tensor):
        images = tf.cast(images, tf.float32)
        if flip:
            images = tf.image.flip_left_right(images)
        return images, tf.one_hot(labels, num_classes, dtype=tf.float32)

    return (
        base.batch(batch_size)
        .map(prepare, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )


def channel_stats(base: tf.data.Dataset) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and variance (0-255 scale) of the cached training images."""
    total = np.zeros(3)
    total_sq = np.zeros(3)
    count = 0
    for images, _ in base.batch(1024):
        pixels = images.numpy().reshape(-1, 3).astype(np.float64)
        total += pixels.sum(0)
        total_sq += (pixels ** 2).sum(0)
        count += len(pixels)
    mean = total / count
    return mean, total_sq / count - mean ** 2


# ---- Model ------------------------------------------------------------------

def _conv_bn(x, filters: int, kernel: int, stride: int, name: str, relu: bool):
    x = keras.layers.Conv2D(
        filters, kernel, strides=stride, padding="same", use_bias=False,
        kernel_initializer="he_normal", name=f"{name}_conv",
    )(x)
    x = keras.layers.BatchNormalization(
        momentum=BN_MOMENTUM, epsilon=BN_EPSILON, name=f"{name}_bn"
    )(x)
    if relu:
        x = keras.layers.ReLU(name=f"{name}_relu")(x)
    return x


def basic_block(x, filters: int, stride: int, name: str):
    """Two 3x3 conv+BN layers with a residual connection (ResNet BasicBlock)."""
    shortcut = x
    if stride != 1 or x.shape[-1] != filters:
        shortcut = _conv_bn(x, filters, 1, stride, f"{name}_proj", relu=False)
    y = _conv_bn(x, filters, 3, stride, f"{name}_a", relu=True)
    y = _conv_bn(y, filters, 3, 1, f"{name}_b", relu=False)
    y = keras.layers.Add(name=f"{name}_add")([shortcut, y])
    return keras.layers.ReLU(name=f"{name}_out")(y)


def build_resnet18(
    num_classes: int,
    width_mult: float = 1.0,
    dropout: float = 0.0,
    mean: np.ndarray | None = None,
    variance: np.ndarray | None = None,
) -> keras.Model:
    """ResNet-18 for 64x64 inputs; takes float images in [0, 255], returns logits."""
    widths = [max(1, int(round(w * width_mult))) for w in STAGE_WIDTHS]
    mean = np.full(3, 127.5) if mean is None else np.asarray(mean)
    variance = np.full(3, 127.5 ** 2) if variance is None else np.asarray(variance)

    inputs = keras.Input((IMAGE_SIZE, IMAGE_SIZE, 3), name="image")
    x = keras.layers.Normalization(
        mean=mean.tolist(), variance=variance.tolist(), name="normalise"
    )(inputs)
    x = _conv_bn(x, widths[0], 3, 1, "stem", relu=True)
    x = keras.layers.MaxPooling2D(3, strides=2, padding="same", name="stem_pool")(x)
    for stage, width in enumerate(widths, start=1):
        for block in range(1, BLOCKS_PER_STAGE + 1):
            stride = 2 if stage > 1 and block == 1 else 1
            x = basic_block(x, width, stride, f"stage{stage}_block{block}")
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    if dropout > 0:
        x = keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = keras.layers.Dense(
        num_classes, kernel_initializer="he_normal", dtype="float32", name="logits"
    )(x)
    return keras.Model(inputs, outputs, name="resnet18_scratch")


def feature_map_sizes(model: keras.Model) -> dict[str, int]:
    """Spatial size after the stem pool and at the end of each stage."""
    names = ["stem_pool"] + [
        f"stage{s}_block{BLOCKS_PER_STAGE}_out" for s in range(1, len(STAGE_WIDTHS) + 1)
    ]
    return {name: int(model.get_layer(name).output.shape[1]) for name in names}


def _bn_relu_conv(x, filters: int, kernel: int, name: str):
    """Pre-activation unit of DenseNet: BN -> ReLU -> conv (no bias, He-normal)."""
    x = keras.layers.BatchNormalization(
        momentum=BN_MOMENTUM, epsilon=BN_EPSILON, name=f"{name}_bn"
    )(x)
    x = keras.layers.ReLU(name=f"{name}_relu")(x)
    return keras.layers.Conv2D(
        filters, kernel, padding="same", use_bias=False,
        kernel_initializer="he_normal", name=f"{name}_conv",
    )(x)


def build_densenet(
    num_classes: int,
    blocks: tuple[int, ...] = DENSENET_BLOCKS,
    growth: int = DENSENET_GROWTH,
    dropout: float = 0.0,
    mean: np.ndarray | None = None,
    variance: np.ndarray | None = None,
) -> keras.Model:
    """DenseNet-BC for 64x64 inputs; takes float images in [0, 255], returns logits.

    Stem: conv3x3(2*growth) + BN + ReLU, maxpool 3x3/2 (64 -> 32). Each dense
    layer: BN-ReLU-conv1x1(4*growth), BN-ReLU-conv3x3(growth), concatenated to
    its input. A transition (BN-ReLU-conv1x1 to half the channels, avgpool 2x2)
    follows every block but the last (32 -> 16 -> 8). Then BN-ReLU, global
    average pooling and a float32 Dense of logits. Input normalisation as in
    build_resnet18 (training-set channel mean/variance).
    """
    mean = np.full(3, 127.5) if mean is None else np.asarray(mean)
    variance = np.full(3, 127.5 ** 2) if variance is None else np.asarray(variance)

    inputs = keras.Input((IMAGE_SIZE, IMAGE_SIZE, 3), name="image")
    x = keras.layers.Normalization(
        mean=mean.tolist(), variance=variance.tolist(), name="normalise"
    )(inputs)
    x = _conv_bn(x, 2 * growth, 3, 1, "stem", relu=True)
    x = keras.layers.MaxPooling2D(3, strides=2, padding="same", name="stem_pool")(x)
    for b, n_layers in enumerate(blocks, start=1):
        for layer in range(1, n_layers + 1):
            name = f"dense{b}_layer{layer}"
            y = _bn_relu_conv(x, 4 * growth, 1, f"{name}_a")
            y = _bn_relu_conv(y, growth, 3, f"{name}_b")
            x = keras.layers.Concatenate(name=f"{name}_concat")([x, y])
        if b < len(blocks):
            channels = int(x.shape[-1] * DENSENET_COMPRESSION)
            x = _bn_relu_conv(x, channels, 1, f"transition{b}")
            x = keras.layers.AveragePooling2D(2, name=f"transition{b}_pool")(x)
    x = keras.layers.BatchNormalization(
        momentum=BN_MOMENTUM, epsilon=BN_EPSILON, name="final_bn"
    )(x)
    x = keras.layers.ReLU(name="final_relu")(x)
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    if dropout > 0:
        x = keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = keras.layers.Dense(
        num_classes, kernel_initializer="he_normal", dtype="float32", name="logits"
    )(x)
    return keras.Model(inputs, outputs, name="densenet_bc_scratch")


def densenet_feature_maps(model: keras.Model, blocks: tuple[int, ...]) -> dict[str, list[int]]:
    """[spatial size, channels] after the stem pool, each block and each transition."""
    names = {"stem_pool": "stem_pool"}
    for b, n_layers in enumerate(blocks, start=1):
        names[f"dense_block{b}"] = f"dense{b}_layer{n_layers}_concat"
        if b < len(blocks):
            names[f"transition{b}"] = f"transition{b}_pool"
    return {
        key: [int(model.get_layer(name).output.shape[1]), int(model.get_layer(name).output.shape[-1])]
        for key, name in names.items()
    }


def _parse_dense_blocks(text: str) -> tuple[int, ...]:
    """'6,12,16' -> (6, 12, 16)."""
    try:
        blocks = tuple(int(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers, got {text!r}")
    if not blocks or min(blocks) < 1:
        raise argparse.ArgumentTypeError(f"every block needs at least 1 layer, got {text!r}")
    return blocks


def _all_layers(model: keras.Model) -> list:
    """Layers of the model, descending into nested models (the searched CNN body)."""
    layers = []
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            layers += _all_layers(layer)
        else:
            layers.append(layer)
    return layers


def no_decay_variables(model: keras.Model) -> list:
    """BatchNorm gamma/beta and every bias: excluded from weight decay."""
    excluded = []
    for layer in _all_layers(model):
        if isinstance(layer, keras.layers.BatchNormalization):
            excluded += [layer.gamma, layer.beta]
        elif getattr(layer, "bias", None) is not None:
            excluded.append(layer.bias)
    return excluded


def regularized_variables(model: keras.Model) -> list:
    """Variables carrying a weight regularizer (the searched CNN's L2)."""
    return [v for v in model.weights if getattr(v, "regularizer", None) is not None]


def load_cnn_hyperparameters(summary_path: Path | None = None) -> dict[str, Any]:
    """Trial 0018 by default, or the best hyperparameters of a Hyperband summary."""
    if summary_path is None:
        return dict(SEARCHED_CNN_HYPERPARAMETERS)
    values = load_hyperparameters(Path(summary_path))
    missing = set(SEARCHED_CNN_HYPERPARAMETERS) - set(values)
    if missing:
        raise ValueError(f"{summary_path} lacks hyperparameters {sorted(missing)}")
    return values


def _without_l2(layer: keras.layers.Layer) -> keras.layers.Layer:
    """A fresh copy of ``layer`` without its kernel regularizer."""
    config = layer.get_config()
    if "kernel_regularizer" in config:
        config["kernel_regularizer"] = None
    return layer.__class__.from_config(config)


def build_searched_cnn(
    num_classes: int,
    hyperparameters: dict[str, Any],
    head: str = "flatten_dense",
    keep_l2: bool = True,
) -> tuple[keras.Model, keras.optimizers.Optimizer]:
    """Our searched CNN, built by cnn_scratch_hyperband._build_model.

    Returns the model (0-255 float input, float32 logits) and a fresh copy of
    the optimizer _build_model compiled (used by ``--recipe old``).

    head "flatten_dense": the original Flatten -> Dense stack.
    head "gap": the same conv blocks and per-block pooling, then
    GlobalAveragePooling2D instead of Flatten, then the same Dense stack.
    (_build_model's own "global_average_pooling" option would also switch the
    blocks to max pooling, so it is not used for this.)
    keep_l2=False rebuilds every layer without its L2 kernel regularizer.
    """
    import keras_tuner as kt

    if head not in HEADS:
        raise ValueError(f"head must be one of {HEADS}, got {head!r}")
    values = dict(hyperparameters)
    if values.get("pooling") == "global_average_pooling":
        raise ValueError("this wrapper expects a Flatten model (max/average pooling)")
    if values.get("augmentation", "none") != "none":
        print(f"Note: the model's own augmentation {values['augmentation']!r} is "
              "replaced by --aug (in-model augmentation off)")
        values["augmentation"] = "none"
    hp = kt.HyperParameters()
    for name, value in values.items():
        hp.Fixed(name, value)
    original = _build_model(hp, num_classes)
    optimizer = getattr(original.optimizer, "inner_optimizer", original.optimizer)
    optimizer = optimizer.__class__.from_config(optimizer.get_config())

    names = [layer.name for layer in original.layers]
    flatten_index = names.index("flatten")
    head_layers = original.layers[flatten_index + 1:-1]   # Dense, BN, act, dropout ...
    final = original.layers[-1]
    assert final.name == "class_probabilities", final.name
    body = keras.Model(original.input, original.layers[flatten_index].input,
                       name="searched_cnn_body")
    if not keep_l2:
        body = keras.models.clone_model(body, clone_function=_without_l2)
    clone = _without_l2 if not keep_l2 else (
        lambda layer: layer.__class__.from_config(layer.get_config())
    )

    inputs = keras.Input((IMAGE_SIZE, IMAGE_SIZE, 3), name="image")
    x = keras.layers.Rescaling(1.0 / 255.0, name="rescale_0_1")(inputs)
    x = body(x)
    if head == "flatten_dense":
        x = keras.layers.Flatten(name="flatten")(x)
    else:
        x = keras.layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    for layer in head_layers:
        x = clone(layer)(x)
    final_config = final.get_config()
    final_config.update(activation="linear", name="logits", dtype="float32")
    outputs = keras.layers.Dense.from_config(final_config)(x)  # no regularizer in _build_model
    model = keras.Model(inputs, outputs, name=f"searched_cnn_{head}")
    return model, optimizer


class ResumableReduceLROnPlateau(keras.callbacks.ReduceLROnPlateau):
    """ReduceLROnPlateau whose wait counter and best value survive a resume.

    The learning rate itself is an optimizer variable and comes back with the
    BackupAndRestore weights; the callback's own counters do not, so they are
    rebuilt by replaying the earlier epochs' val_macro_f1 through the same rule.
    """

    def __init__(self, past_values: list[float], initial_lr: float, **kwargs):
        super().__init__(**kwargs)
        self.past_values = list(past_values)
        self.initial_lr = float(initial_lr)
        self.replayed_lr = float(initial_lr)

    def on_train_begin(self, logs=None):
        super().on_train_begin(logs)
        if not self.past_values:
            return
        if self.monitor_op is None:
            self._set_monitor_op()
        lr = self.initial_lr
        for value in self.past_values:
            if self.in_cooldown():
                self.cooldown_counter -= 1
                self.wait = 0
            if self._is_improvement(value, self.best):
                self.best = value
                self.wait = 0
            elif not self.in_cooldown():
                self.wait += 1
                if self.wait >= self.patience and lr > np.float32(self.min_lr):
                    lr = max(lr * self.factor, self.min_lr)
                    self.cooldown_counter = self.cooldown
                    self.wait = 0
        self.replayed_lr = lr
        current = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
        print(f"ReduceLROnPlateau resumed: best {self.best:.4f}, wait {self.wait}, "
              f"lr {current:.3g} (replayed {lr:.3g})")
        if not np.isclose(current, lr, rtol=1e-4):
            print("WARNING: restored learning rate differs from the replayed one")


def make_schedule(lr: float, steps_per_epoch: int, epochs: int, warmup_epochs: int):
    """Linear warmup from 0 to ``lr``, then cosine decay to 0 at the last step."""
    total = steps_per_epoch * epochs
    warmup = steps_per_epoch * warmup_epochs
    if warmup == 0:
        return keras.optimizers.schedules.CosineDecay(lr, decay_steps=total, alpha=0.0)
    return keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.0,
        decay_steps=max(1, total - warmup),
        alpha=0.0,
        warmup_target=lr,
        warmup_steps=warmup,
    )


# ---- Post-hoc evaluation (numpy, unit-tested) -------------------------------

def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def tta_scores(logits: np.ndarray, flipped_logits: np.ndarray) -> np.ndarray:
    """Log of the mean softmax of each image and its horizontal flip.

    Returned as log-probabilities so they can be logit-adjusted like logits
    (argmax and the adjustment are unchanged by the log-softmax shift).
    """
    probabilities = 0.5 * (softmax(logits) + softmax(flipped_logits))
    return np.log(np.clip(probabilities, 1e-12, None))


def adjust_logits(scores: np.ndarray, log_prior: np.ndarray, tau: float) -> np.ndarray:
    """Post-hoc logit adjustment: scores - tau * log(train class prior)."""
    return scores - tau * log_prior[None, :]


def per_class_scores(
    labels: np.ndarray, predictions: np.ndarray, num_classes: int
) -> pd.DataFrame:
    confusion = np.bincount(
        labels * num_classes + predictions, minlength=num_classes ** 2
    ).reshape(num_classes, num_classes)
    tp = np.diag(confusion).astype(float)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(support + predicted > 0, 2 * tp / (support + predicted), 0.0)
    return pd.DataFrame({
        "label": np.arange(num_classes), "support": support,
        "precision": precision, "recall": recall, "f1": f1,
    })


def macro_f1(labels: np.ndarray, predictions: np.ndarray, num_classes: int) -> float:
    return float(per_class_scores(labels, predictions, num_classes)["f1"].mean())


def top_k_accuracy(scores: np.ndarray, labels: np.ndarray, k: int = 5) -> float:
    top = np.argsort(scores, axis=1)[:, -k:]
    return float(np.mean((top == labels[:, None]).any(axis=1)))


def score_report(scores: np.ndarray, labels: np.ndarray, num_classes: int) -> dict[str, float]:
    predictions = scores.argmax(axis=1)
    return {
        "macro_f1": macro_f1(labels, predictions, num_classes),
        "accuracy": float(np.mean(predictions == labels)),
        "top5_accuracy": top_k_accuracy(scores, labels, 5),
    }


def choose_tau(
    scores: np.ndarray,
    labels: np.ndarray,
    log_prior: np.ndarray,
    num_classes: int,
    taus: tuple[float, ...] = TAUS,
) -> tuple[float, list[dict[str, float]]]:
    """Pick tau by macro F1 on the given (validation) rows; ties -> smaller tau."""
    sweep = []
    for tau in taus:
        predictions = adjust_logits(scores, log_prior, tau).argmax(axis=1)
        sweep.append({"tau": float(tau), "macro_f1": macro_f1(labels, predictions, num_classes)})
    best = max(sweep, key=lambda row: (row["macro_f1"], -row["tau"]))
    return best["tau"], sweep


def posthoc_evaluation(
    logits: np.ndarray,
    flipped_logits: np.ndarray,
    labels: np.ndarray,
    train_labels: np.ndarray,
    num_classes: int,
    taus: tuple[float, ...] = TAUS,
) -> dict[str, Any]:
    """Plain / TTA / adjusted / TTA+adjusted on validation; tau and TTA picked there."""
    prior = np.bincount(train_labels, minlength=num_classes).astype(float)
    log_prior = np.log(prior / prior.sum())
    plain, tta = logits, tta_scores(logits, flipped_logits)
    tau_plain, sweep_plain = choose_tau(plain, labels, log_prior, num_classes, taus)
    tau_tta, sweep_tta = choose_tau(tta, labels, log_prior, num_classes, taus)
    settings = {
        "plain": (False, 0.0, plain),
        "tta": (True, 0.0, tta),
        "adjusted": (False, tau_plain, adjust_logits(plain, log_prior, tau_plain)),
        "tta_adjusted": (True, tau_tta, adjust_logits(tta, log_prior, tau_tta)),
    }
    combos = {
        name: {"tta": use_tta, "tau": tau, **score_report(scores, labels, num_classes)}
        for name, (use_tta, tau, scores) in settings.items()
    }
    order = list(settings)
    chosen = max(order, key=lambda name: (combos[name]["macro_f1"], -order.index(name)))
    return {
        "combinations": combos,
        "tau_sweep": {"plain": sweep_plain, "tta": sweep_tta},
        "chosen": {
            "setting": chosen,
            "tta": combos[chosen]["tta"],
            "tau": combos[chosen]["tau"],
            "chosen_on": "validation",
            "note": (
                "tau and the TTA setting were chosen on the validation split, so "
                "the validation scores of the chosen setting are optimistic; use "
                "the chosen tau/TTA unchanged on any held-out data."
            ),
        },
        "predictions": {name: settings[name][2].argmax(axis=1) for name in settings},
    }


# ---- Training ---------------------------------------------------------------

class EpochStats(keras.callbacks.Callback):
    """Add learning rate, epoch time and training throughput to the epoch logs."""

    def __init__(self, schedule, images_per_epoch: int):
        super().__init__()
        self.schedule = schedule
        self.images_per_epoch = images_per_epoch
        self.printed = False

    def on_epoch_begin(self, epoch, logs=None):
        self.start = time.perf_counter()
        self.train_end = self.start

    def on_train_batch_end(self, batch, logs=None):
        self.train_end = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            return
        train_seconds = max(self.train_end - self.start, 1e-9)
        optimizer = getattr(self.model.optimizer, "inner_optimizer", self.model.optimizer)
        if self.schedule is not None:
            logs["lr"] = float(self.schedule(optimizer.iterations))
        else:  # constant / plateau-reduced rate used during this epoch
            logs["lr"] = float(keras.ops.convert_to_numpy(optimizer.learning_rate))
        logs["epoch_seconds"] = time.perf_counter() - self.start
        logs["train_images_per_sec"] = self.images_per_epoch / train_seconds
        if not self.printed:
            self.printed = True
            print(
                f"Epoch {epoch + 1}: {logs['train_images_per_sec']:,.0f} training "
                f"images/sec ({train_seconds:.1f}s training, "
                f"{logs['epoch_seconds']:.1f}s incl. validation; the first epoch "
                "of a process also includes graph tracing)",
                flush=True,
            )


def _read_backup_epoch(backup_dir: Path) -> int | None:
    for name in ("training_metadata.json", "training_metadata.json.bkp"):
        path = backup_dir / name
        if path.is_file():
            return int(json.loads(path.read_text())["epoch"])
    return None


def _prepare_output_dir(output_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Decide between a fresh run, a resume and an evaluation-only rerun."""
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "run_config.json"
    history_path = output_dir / "history.csv"
    if (output_dir / "summary.json").exists():
        raise FileExistsError(
            f"{output_dir} holds a finished run (summary.json). Choose another --output-dir."
        )
    if config_path.exists():
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        changed = {
            key: (saved.get(key, RESUME_DEFAULTS.get(key)), config.get(key, RESUME_DEFAULTS.get(key)))
            for key in RESUME_KEYS
            if saved.get(key, RESUME_DEFAULTS.get(key)) != config.get(key, RESUME_DEFAULTS.get(key))
        }
        if changed:
            raise ValueError(
                f"{output_dir} was started with different settings {changed} "
                "(saved, now). Rerun the same command or choose another --output-dir."
            )
    elif any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    else:
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    done = _read_backup_epoch(output_dir / BACKUP_DIR)
    history = None
    if history_path.is_file() and history_path.stat().st_size > 0:
        history = pd.read_csv(history_path)
    if done is not None:
        if history is None or len(history) < done:
            print(
                f"WARNING: the backup is after epoch {done} but history.csv has "
                f"{0 if history is None else len(history)} rows; missing rows stay missing"
            )
        if history is not None and len(history) > done:
            # Epoch rows written after the last backup are redone, so drop them.
            history = history.iloc[:done]
            history.to_csv(history_path, index=False)
        best = None
        if history is not None and len(history):
            best = float(history["val_macro_f1"].max())
        print(f"Resuming from the backup after epoch {done} (best val macro F1 so far {best})")
        return {"mode": "resume", "epochs_done": done, "best_so_far": best}
    if (
        history is not None
        and len(history) >= config["epochs"]
        and (output_dir / BEST_MODEL).is_file()
    ):
        print("Training already finished; running the evaluation only")
        return {"mode": "evaluate_only", "epochs_done": len(history), "best_so_far": None}
    if history is not None:
        raise RuntimeError(
            f"{output_dir} has a partial history.csv but no backup to resume from; "
            "choose another --output-dir."
        )
    return {"mode": "fresh", "epochs_done": 0, "best_so_far": None}


def _save_model_summary(
    model: keras.Model, path: Path, extra: list[str], expand_nested: bool = False
) -> None:
    lines: list[str] = []
    model.summary(
        print_fn=lambda text, line_break=True: lines.append(text),
        expand_nested=expand_nested,
    )
    path.write_text("\n".join(lines + [""] + extra), encoding="utf-8")


def _predict_logits(model: keras.Model, dataset: tf.data.Dataset) -> np.ndarray:
    return model.predict(dataset, verbose=0).astype(np.float64)


def train_resnet(
    output_dir: Path,
    split_dir: Path = BASE / "splits",
    images_dir: Path = BASE / "preprocessed_data" / "images",
    epochs: int = 150,
    batch_size: int | None = None,
    lr: float | None = None,
    warmup_epochs: int | None = None,
    weight_decay: float | None = None,
    randaug: float = 0.5,
    mix: str = "none",
    mix_prob: float = 0.5,
    label_smoothing: float | None = None,
    width_mult: float = 1.0,
    dropout: float = 0.0,
    mixed_precision: bool = True,
    verbose: int = 2,
    arch: str = "resnet18",
    head: str | None = None,
    aug: str = "full",
    recipe: str = "new",
    cnn_summary: Path | None = None,
    plain_only: bool = False,
    dense_blocks: tuple[int, ...] | None = None,
    growth: int | None = None,
) -> dict[str, Any]:
    """Train one configuration. ``None`` settings take the recipe's default:
    new = batch 128, lr 0.1, label smoothing 0.1, weight decay 5e-4, 5 warmup
    epochs; old = the searched CNN's own batch size, learning rate and label
    smoothing (no weight decay, no warmup: the model's L2 regularizes).

    ``plain_only`` skips TTA and logit adjustment (no flipped predictions, no
    tau search): only the plain validation scores, clean train F1 and gap. It
    only changes the evaluation, so it is not part of run_config.json."""
    start = time.time()
    output_dir = Path(output_dir)
    for name, value, choices in (("arch", arch, ARCHS), ("aug", aug, AUGS),
                                 ("recipe", recipe, RECIPES), ("mix", mix, MIX_MODES)):
        if value not in choices:
            raise ValueError(f"--{name} must be one of {choices}, got {value!r}")
    cnn_hp = None
    if arch != "densenet" and (dense_blocks is not None or growth is not None):
        raise ValueError("--dense-blocks/--growth apply to --arch densenet only")
    if arch in ("resnet18", "densenet"):
        if head is not None:
            raise ValueError("--head applies to --arch searched_cnn only")
        if recipe == "old":
            raise ValueError("--recipe old is the searched CNN's training; use --arch searched_cnn")
        if arch == "densenet":
            if width_mult != 1.0:
                raise ValueError("--width-mult applies to resnet18; use --growth for densenet")
            dense_blocks = DENSENET_BLOCKS if dense_blocks is None else tuple(dense_blocks)
            growth = DENSENET_GROWTH if growth is None else growth
            if not dense_blocks or min(dense_blocks) < 1 or growth < 1:
                raise ValueError("--dense-blocks needs layer counts >= 1 and --growth >= 1")
    else:
        head = head or "flatten_dense"
        if head not in HEADS:
            raise ValueError(f"--head must be one of {HEADS}")
        if width_mult != 1.0 or dropout != 0.0:
            raise ValueError("--width-mult/--dropout apply to resnet18; the searched "
                             "CNN keeps its own dropout_rate")
        cnn_hp = load_cnn_hyperparameters(cnn_summary)
    if recipe == "new":
        defaults = NEW_RECIPE_DEFAULTS
        batch_size = defaults["batch_size"] if batch_size is None else batch_size
        lr = defaults["lr"] if lr is None else lr
        label_smoothing = (defaults["label_smoothing"] if label_smoothing is None
                           else label_smoothing)
        weight_decay = defaults["weight_decay"] if weight_decay is None else weight_decay
        warmup_epochs = defaults["warmup_epochs"] if warmup_epochs is None else warmup_epochs
        if warmup_epochs >= epochs:
            raise ValueError("--warmup-epochs must be smaller than --epochs")
    else:
        if weight_decay is not None or warmup_epochs is not None:
            raise ValueError("--recipe old has no weight decay or warmup (the model's "
                             "L2 regularizes); drop --weight-decay/--warmup-epochs")
        batch_size = int(cnn_hp["batch_size"]) if batch_size is None else batch_size
        lr = float(cnn_hp["learning_rate"]) if lr is None else lr
        label_smoothing = (float(cnn_hp["label_smoothing"]) if label_smoothing is None
                           else label_smoothing)

    config = {
        "epochs": epochs, "batch_size": batch_size, "lr": lr,
        "warmup_epochs": warmup_epochs, "weight_decay": weight_decay,
        "randaug": randaug, "mix": mix, "mix_prob": mix_prob,
        "label_smoothing": label_smoothing, "width_mult": width_mult,
        "dropout": dropout, "mixed_precision": mixed_precision,
        "split_dir": str(split_dir), "images_dir": str(images_dir),
        "seed": SEED, "pad": PAD, "randaug_num_ops": 2, "mixup_alpha": MIXUP_ALPHA,
        "optimizer": "SGD(momentum=0.9, nesterov=True), weight decay excludes BN + biases",
        "schedule": "linear warmup then cosine decay to 0, per step",
        "arch": arch, "head": head, "aug": aug, "recipe": recipe,
        "cnn_hyperparameters": cnn_hp,
    }
    if recipe == "old":
        config["optimizer"] = (
            f"{cnn_hp['optimizer']} (as compiled by _build_model), lr {lr}; "
            f"model L2 {cnn_hp['l2']} on kernels"
        )
        config["schedule"] = (
            "ReduceLROnPlateau on val_macro_f1 (factor {factor}, patience {patience}, "
            "min_lr {min_lr})".format(**OLD_RECIPE_PLATEAU)
        )
    elif arch == "searched_cnn":
        config["optimizer"] += "; model L2 kernel regularizer removed"
    if arch == "densenet":   # only here, so the other archs' run_config.json is unchanged
        config["dense_blocks"] = list(dense_blocks)
        config["growth"] = growth
    state = _prepare_output_dir(output_dir, config)

    keras.mixed_precision.set_global_policy("mixed_float16" if mixed_precision else "float32")
    train, validation, num_classes = _load_splits(Path(split_dir), Path(images_dir))
    n_train, n_val = len(train), len(validation)
    steps_per_epoch = n_train // batch_size
    if steps_per_epoch == 0:
        raise ValueError(f"--batch-size {batch_size} is larger than the {n_train} training rows")

    train_base = _make_base_dataset(train, Path(images_dir))
    val_base = _make_base_dataset(validation, Path(images_dir))
    t0 = time.time()
    mean, variance = channel_stats(train_base)   # also fills the in-memory cache
    for _ in val_base.batch(1024):
        pass
    cache_seconds = time.time() - t0
    print(f"Decoded and cached {n_train:,} train + {n_val:,} validation images in {cache_seconds:.1f}s")

    train_ds = make_train_dataset(
        train_base, n_train, batch_size, num_classes, randaug, mix, mix_prob, aug=aug
    )
    val_ds = make_eval_dataset(val_base, batch_size, num_classes)

    keras.utils.set_random_seed(SEED)
    other_head_params = None
    if arch == "resnet18":
        model = build_resnet18(num_classes, width_mult, dropout, mean, variance)
        sizes = feature_map_sizes(model)
        param_count = int(model.count_params())
        print(f"Parameters: {param_count:,}; feature maps {sizes}")
    elif arch == "densenet":
        model = build_densenet(num_classes, dense_blocks, growth, dropout, mean, variance)
        sizes = densenet_feature_maps(model, dense_blocks)
        param_count = int(model.count_params())
        print(f"Parameters: {param_count:,} (densenet, blocks {list(dense_blocks)}, growth "
              f"{growth}); feature maps [size, channels] {sizes}")
    else:
        other = "gap" if head == "flatten_dense" else "flatten_dense"
        other_head_params = int(build_searched_cnn(num_classes, cnn_hp, other)[0].count_params())
        keras.utils.set_random_seed(SEED)   # the count-only build must not shift the seed
        model, original_optimizer = build_searched_cnn(
            num_classes, cnn_hp, head, keep_l2=(recipe == "old")
        )
        sizes = None
        param_count = int(model.count_params())
        print(f"Parameters: {param_count:,} (searched_cnn, head {head}); "
              f"head {other} would have {other_head_params:,}")
    l2_variables = regularized_variables(model)
    print(f"Variables with an L2 kernel regularizer: {len(l2_variables)}")
    _save_model_summary(model, output_dir / "model_summary.txt", [
        f"Total parameters: {param_count:,}",
        f"Feature-map sizes: {sizes}",
        f"Mixed precision: {mixed_precision}",
        f"Variables with an L2 regularizer: {len(l2_variables)}",
    ], expand_nested=arch == "searched_cnn")

    excluded = []
    if recipe == "new":
        schedule = make_schedule(lr, steps_per_epoch, epochs, warmup_epochs)
        optimizer = keras.optimizers.SGD(
            learning_rate=schedule, momentum=0.9, nesterov=True, weight_decay=weight_decay
        )
        excluded = no_decay_variables(model)
        optimizer.exclude_from_weight_decay(var_list=excluded)
    else:
        schedule = None
        optimizer = original_optimizer
        optimizer.learning_rate = lr
    model.compile(
        optimizer=optimizer,
        loss=keras.losses.CategoricalCrossentropy(
            from_logits=True, label_smoothing=label_smoothing
        ),
        metrics=[
            keras.metrics.CategoricalAccuracy(name="accuracy"),
            keras.metrics.TopKCategoricalAccuracy(k=5, name="top5_accuracy"),
            OneHotMacroF1(num_classes),
        ],
    )

    model_path = output_dir / BEST_MODEL
    if state["mode"] != "evaluate_only":
        # Order matters at epoch end: the best model and the history row are
        # written BEFORE the backup records the epoch as done. A disconnect in
        # between then leaves an extra history row (trimmed on resume) instead
        # of a lost one.
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                str(model_path), monitor="val_macro_f1", mode="max",
                save_best_only=True, initial_value_threshold=state["best_so_far"],
            ),
            EpochStats(schedule, steps_per_epoch * batch_size),
        ]
        if recipe == "old":
            past = []
            history_path = output_dir / "history.csv"
            if (state["mode"] == "resume" and history_path.is_file()
                    and history_path.stat().st_size > 0):
                past = pd.read_csv(history_path)["val_macro_f1"].tolist()
            callbacks.append(ResumableReduceLROnPlateau(
                past, lr, monitor="val_macro_f1", mode="max", verbose=1,
                **OLD_RECIPE_PLATEAU,
            ))
        callbacks += [
            keras.callbacks.CSVLogger(str(output_dir / "history.csv"), append=True),
            keras.callbacks.TerminateOnNaN(),
            keras.callbacks.BackupAndRestore(
                str(output_dir / BACKUP_DIR), save_freq="epoch", double_checkpoint=True
            ),
        ]
        keras.utils.set_random_seed(SEED + state["epochs_done"])
        model.fit(
            train_ds, validation_data=val_ds, epochs=epochs,
            callbacks=callbacks, verbose=verbose,
        )
        if model.stop_training:
            raise RuntimeError("Training stopped early (NaN loss?); see history.csv")

    history = pd.read_csv(output_dir / "history.csv")
    best_epoch = int(history["val_macro_f1"].to_numpy().argmax()) + 1

    # ---- Evaluation of the best checkpoint: validation + clean train only ----
    best = keras.models.load_model(model_path, compile=False)
    val_labels = validation["label"].to_numpy()
    train_labels = train["label"].to_numpy()
    val_logits = _predict_logits(best, val_ds)
    if not plain_only:
        val_flip_logits = _predict_logits(
            best, make_eval_dataset(val_base, batch_size, num_classes, flip=True)
        )
    train_logits = _predict_logits(best, make_eval_dataset(train_base, batch_size, num_classes))
    clean_train = score_report(train_logits, train_labels, num_classes)
    if plain_only:
        posthoc = None
        predictions = {"plain": val_logits.argmax(axis=1)}
        combos = {"plain": score_report(val_logits, val_labels, num_classes)}
    else:
        posthoc = posthoc_evaluation(
            val_logits, val_flip_logits, val_labels, train_labels, num_classes
        )
        predictions = posthoc.pop("predictions")
        combos = posthoc["combinations"]
    best_history_f1 = float(history["val_macro_f1"].max())
    checkpoint_check = abs(combos["plain"]["macro_f1"] - best_history_f1) <= 5e-3

    classes = pd.read_csv(Path(split_dir) / "classes.csv")
    per_class = per_class_scores(val_labels, predictions["plain"], num_classes)
    if not plain_only:
        chosen_name = posthoc["chosen"]["setting"]
        per_class[f"f1_{chosen_name}"] = per_class_scores(
            val_labels, predictions[chosen_name], num_classes
        )["f1"]
    per_class = classes[["label", "class_id", "description"]].merge(per_class, on="label")
    per_class.to_csv(output_dir / "per_class_val_f1.csv", index=False)
    _plot_learning_curves(history, best_epoch, output_dir / "learning_curves.png")

    epoch_seconds = history["epoch_seconds"].to_numpy() if "epoch_seconds" in history else []
    summary = {
        "settings": config,
        "data": {
            "train_rows": n_train,
            "validation_rows": n_val,
            "num_classes": num_classes,
            "steps_per_epoch": steps_per_epoch,
            "train_images_per_epoch": steps_per_epoch * batch_size,
            "train_rows_dropped_per_epoch": n_train - steps_per_epoch * batch_size,
            "train_channel_mean": mean.tolist(),
            "train_channel_std": np.sqrt(variance).tolist(),
            "test_split_loaded": False,
            "validation_augmented": False,
        },
        "model": {
            "arch": arch,
            "head": head,
            "param_count": param_count,
            "other_head_param_count": other_head_params,
            "feature_map_sizes": sizes,
            "no_weight_decay_variables": len(excluded),
            "l2_regularized_variables": len(l2_variables),
        },
        "training": {
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "best_history_val_macro_f1": best_history_f1,
            "checkpoint_matches_history": bool(checkpoint_check),
            "seconds_per_epoch_mean": float(np.mean(epoch_seconds)) if len(epoch_seconds) else None,
            "seconds_per_epoch": [round(float(s), 2) for s in epoch_seconds],
            "train_images_per_sec_mean": (
                float(history["train_images_per_sec"].mean())
                if "train_images_per_sec" in history else None
            ),
            "cache_seconds": round(cache_seconds, 1),
            "resumed": state["mode"] == "resume",
        },
        "train_clean": clean_train,
        "validation": combos,
        "gap": clean_train["macro_f1"] - combos["plain"]["macro_f1"],
        "gap_macro_f1": clean_train["macro_f1"] - combos["plain"]["macro_f1"],
        "posthoc": posthoc,
        "seconds_this_process": round(time.time() - start, 1),
        "versions": {"tensorflow": tf.__version__, "keras": keras.__version__,
                     "numpy": np.__version__},
        "gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
    }
    if plain_only:   # key added only here, so default summaries are unchanged
        summary["plain_only"] = True
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not checkpoint_check:
        print(
            f"WARNING: best checkpoint scores {combos['plain']['macro_f1']:.4f} on "
            f"validation but history's best epoch was {best_history_f1:.4f}"
        )
    print_report(summary)
    return summary


def print_report(summary: dict[str, Any]) -> None:
    clean = summary["train_clean"]
    print(f"\nBest epoch {summary['training']['best_epoch']} of {summary['training']['epochs_run']}")
    print(f"Clean train (best model): macro F1 {clean['macro_f1']:.4f}, accuracy {clean['accuracy']:.4f}")
    print(f"Gap (clean train macro F1 - plain val macro F1): {summary['gap']:.4f}")
    if summary.get("plain_only"):
        plain = summary["validation"]["plain"]
        print(f"Validation (plain only; TTA and logit adjustment skipped): macro F1 "
              f"{plain['macro_f1']:.4f}, accuracy {plain['accuracy']:.4f}, "
              f"top-5 {plain['top5_accuracy']:.4f}")
        return
    print("Validation (tau and TTA CHOSEN ON VALIDATION -> chosen row is optimistic):")
    print(f"  {'setting':<13} {'tta':>5} {'tau':>5} {'macro_f1':>9} {'acc':>7} {'top5':>7}")
    for name, row in summary["validation"].items():
        mark = "  <- chosen" if name == summary["posthoc"]["chosen"]["setting"] else ""
        print(
            f"  {name:<13} {str(row['tta']):>5} {row['tau']:>5.2f} {row['macro_f1']:>9.4f} "
            f"{row['accuracy']:>7.4f} {row['top5_accuracy']:>7.4f}{mark}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="run folder (may be on Google Drive); rerun the same command to resume")
    parser.add_argument("--split-dir", type=Path, default=BASE / "splits")
    parser.add_argument("--images-dir", type=Path, default=BASE / "preprocessed_data" / "images")
    parser.add_argument("--arch", choices=ARCHS, default="resnet18")
    parser.add_argument("--dense-blocks", type=_parse_dense_blocks, default=None,
                        help="densenet: dense layers per block, e.g. 6,12,16 (the default)")
    parser.add_argument("--growth", type=int, default=None,
                        help=f"densenet: growth rate (default {DENSENET_GROWTH})")
    parser.add_argument("--head", choices=HEADS, default=None,
                        help="searched_cnn only (default flatten_dense = the original head)")
    parser.add_argument("--cnn-summary", type=Path, default=None,
                        help="searched_cnn: best_trial_summary.json to take the "
                             "hyperparameters from (default: search 1, trial 0018)")
    parser.add_argument("--aug", choices=AUGS, default="full",
                        help="full = pad-crop + flip + RandAugment; flip; none")
    parser.add_argument("--recipe", choices=RECIPES, default="new",
                        help="new = SGD + warmup/cosine + weight decay; old = the "
                             "searched CNN's original training (searched_cnn only)")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=None,
                        help="default: 128 (new recipe) / the model's 16 (old recipe)")
    parser.add_argument("--lr", type=float, default=None,
                        help="default: 0.1 peak after warmup (new) / the model's 8.33e-4 (old)")
    parser.add_argument("--warmup-epochs", type=int, default=None, help="new recipe; default 5")
    parser.add_argument("--weight-decay", type=float, default=None,
                        help="new recipe; default 5e-4")
    parser.add_argument("--randaug", type=float, default=0.5,
                        help="RandAugment factor (num_ops=2) for --aug full; 0 disables it")
    parser.add_argument("--mix", choices=MIX_MODES, default="none")
    parser.add_argument("--mix-prob", type=float, default=0.5,
                        help="probability that a batch is mixed")
    parser.add_argument("--label-smoothing", type=float, default=None,
                        help="default: 0.1 (new recipe) / the model's 0 (old recipe)")
    parser.add_argument("--width-mult", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--mixed-precision", action=argparse.BooleanOptionalAction, default=True,
                        help="mixed_float16 (default on; use --no-mixed-precision on CPU)")
    parser.add_argument("--plain-only", action="store_true",
                        help="skip TTA and logit adjustment: report only plain validation "
                             "macro F1 / accuracy / top-5, clean train macro F1 and the gap")
    args = parser.parse_args()
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    train_resnet(
        output_dir=args.output_dir, split_dir=args.split_dir, images_dir=args.images_dir,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        warmup_epochs=args.warmup_epochs, weight_decay=args.weight_decay,
        randaug=args.randaug, mix=args.mix, mix_prob=args.mix_prob,
        label_smoothing=args.label_smoothing, width_mult=args.width_mult,
        dropout=args.dropout, mixed_precision=args.mixed_precision,
        arch=args.arch, head=args.head, aug=args.aug, recipe=args.recipe,
        cnn_summary=args.cnn_summary, plain_only=args.plain_only,
        dense_blocks=args.dense_blocks, growth=args.growth,
    )


if __name__ == "__main__":
    main()
