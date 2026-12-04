"""Training and validation datasets for the Step 2 data variations.

Four variations feed the same scratch CNN; only the data changes:
    baseline      the images as they are
    blur_noise    light Gaussian blur and Gaussian noise on training images
    oversampling  augmented copies of minority classes added to training
    black_white   grayscale images (repeated to 3 channels) in every split
"""

import os

# Albumentations checks online for a newer version on import and warns; skip it.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from pathlib import Path
from typing import Any, Callable

import albumentations as A
import numpy as np
import pandas as pd
import tensorflow as tf

from cnn_scratch_hyperband import (
    BASE,
    IMAGE_SIZE,
    SEED,
    _load_splits,
    _make_base_dataset,
    _make_dataset,
)
from preprocessing_utils import prepare_minority_training_rows

VARIATIONS = ("baseline", "blur_noise", "oversampling", "black_white")


def to_grayscale_rgb(image: tf.Tensor) -> tf.Tensor:
    """Turn a uint8 RGB image into a uint8 grayscale image with 3 equal channels."""
    gray = tf.image.rgb_to_grayscale(tf.cast(image, tf.float32))
    rgb = tf.image.grayscale_to_rgb(gray)
    return tf.cast(tf.clip_by_value(tf.round(rgb), 0.0, 255.0), tf.uint8)


def _blur_noise_compose(p: float) -> A.Compose:
    return A.Compose(
        [
            A.GaussianBlur(blur_limit=0, sigma_limit=(0.4, 1.2), p=p),
            A.GaussNoise(std_range=(0.02, 0.08), p=p),
        ],
        seed=SEED,
    )


def _minority_copy_compose() -> A.Compose:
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


def _apply_albumentations(base: tf.data.Dataset, compose: A.Compose) -> tf.data.Dataset:
    """Map an Albumentations pipeline over the uint8 images of a cached base."""

    def augment(image: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(compose(image=image)["image"], dtype=np.uint8)

    def map_fn(image: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        augmented = tf.py_function(
            lambda x: augment(x.numpy()), [image], Tout=tf.uint8
        )
        augmented.set_shape([IMAGE_SIZE, IMAGE_SIZE, 3])
        return augmented, label

    return base.map(map_fn, num_parallel_calls=1)


def _map_images(
    base: tf.data.Dataset, transform: Callable[[tf.Tensor], tf.Tensor]
) -> tf.data.Dataset:
    return base.map(
        lambda image, label: (transform(image), label),
        num_parallel_calls=tf.data.AUTOTUNE,
    )


def minority_rows(
    train: pd.DataFrame, min_samples_per_class: int = 200
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split prepare_minority_training_rows into (originals, copies)."""
    rows = prepare_minority_training_rows(
        train,
        train["label"].to_numpy(),
        min_samples_per_class=min_samples_per_class,
        seed=SEED,
    )
    originals = rows[~rows["is_augmented"]].reset_index(drop=True)
    copies = rows[rows["is_augmented"]].reset_index(drop=True)
    return originals, copies


def minority_copies_dataset(copies: pd.DataFrame, images_dir: Path) -> tf.data.Dataset:
    """Unbatched (uint8 image, label) copies with a fresh augmentation per epoch."""
    return _apply_albumentations(
        _make_base_dataset(copies, images_dir), _minority_copy_compose()
    )


def build_variation_datasets(
    variation: str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    images_dir: Path,
    batch_size: int,
    min_samples_per_class: int = 200,
    blur_noise_p: float = 0.2,
) -> dict[str, Any]:
    """Build train_ds, val_ds and train_eval_ds for one data variation."""
    if variation not in VARIATIONS:
        raise ValueError(f"unknown variation {variation!r}; choose from {VARIATIONS}")
    images_dir = Path(images_dir)
    train_base = _make_base_dataset(train, images_dir)
    validation_base = _make_base_dataset(validation, images_dir)
    train_frame = train
    train_eval_base = train_base

    if variation == "blur_noise":
        train_input = _apply_albumentations(train_base, _blur_noise_compose(blur_noise_p))
    elif variation == "oversampling":
        originals, copies = minority_rows(train, min_samples_per_class)
        # The originals are the training rows (shuffled); reuse train_base, which
        # holds the same images in file order, instead of caching them twice.
        if sorted(originals["filename"]) != sorted(train["filename"]):
            raise ValueError("oversampling originals differ from the training rows")
        train_input = train_base.concatenate(
            minority_copies_dataset(copies, images_dir)
        )
        train_frame = pd.concat(
            [train.assign(is_augmented=False), copies], ignore_index=True
        )
    elif variation == "black_white":
        train_input = _map_images(train_base, to_grayscale_rgb)
        validation_base = _map_images(validation_base, to_grayscale_rgb)
        train_eval_base = train_input
    else:
        train_input = train_base

    return {
        "train_ds": _make_dataset(
            train_frame, images_dir, batch_size, shuffle=True, base=train_input
        ),
        "val_ds": _make_dataset(
            validation, images_dir, batch_size, shuffle=False, base=validation_base
        ),
        "train_eval_ds": _make_dataset(
            train, images_dir, batch_size, shuffle=False, base=train_eval_base
        ),
        "n_train_rows": len(train_frame),
    }
