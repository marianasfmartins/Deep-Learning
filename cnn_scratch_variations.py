"""Training and validation datasets for the Step 2 data variations.

Four variations feed the same scratch CNN; only the data changes:
    baseline      the images as they are
    blur_noise    light Gaussian blur and Gaussian noise on training images
    oversampling  augmented copies added to training: up to the class floor
                  (--min-samples-per-class), or with --extra-per-class N exactly
                  N copies of every class, a share of them with cutout
    black_white   grayscale images (repeated to 3 channels) in every split

--class-weight balanced applies to every variation, computed from that
variation's own training counts.
"""

import argparse
import json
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
    DEFAULT_CUTOUT_FRACTION,
    IMAGE_SIZE,
    SEED,
    _load_splits,
    _make_base_dataset,
    _make_dataset,
    add_training_data_arguments,
    augmented_copies_dataset,
    build_training_data,
    oversample_training_rows,
    print_training_data,
    training_recipe,
)
from cnn_scratch_retrain import load_hyperparameters, train_and_evaluate

VARIATIONS = ("baseline", "blur_noise", "oversampling", "black_white")
RESULT_COLUMNS = (
    "variation", "n_train_rows", "train_macro_f1", "val_macro_f1", "gap",
    "val_accuracy", "val_top5", "epochs_run", "best_epoch", "seconds",
)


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
    train: pd.DataFrame,
    min_samples_per_class: int = 200,
    extra_per_class: int = 0,
    cutout_fraction: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(originals, copies) of the oversampling variation: floor mode, or exactly
    ``extra_per_class`` copies per class (with cutout marks) when that is > 0."""
    if extra_per_class:
        return oversample_training_rows(
            train, extra_per_class=extra_per_class, cutout_fraction=cutout_fraction
        )
    return oversample_training_rows(train, min_samples_per_class=min_samples_per_class)


def minority_copies_dataset(copies: pd.DataFrame, images_dir: Path) -> tf.data.Dataset:
    """Unbatched (uint8 image, label) copies with a fresh augmentation per epoch."""
    return augmented_copies_dataset(copies, images_dir)


def build_variation_datasets(
    variation: str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    images_dir: Path,
    batch_size: int,
    min_samples_per_class: int = 200,
    blur_noise_p: float = 0.2,
    extra_per_class: int = 0,
    cutout_fraction: float = DEFAULT_CUTOUT_FRACTION,
    class_weight: str = "none",
    num_classes: int | None = None,
) -> dict[str, Any]:
    """Build train_ds, val_ds and train_eval_ds for one data variation.

    Also returns ``class_weight`` (for model.fit, or None) and ``training_data``
    (the summary info). Only the oversampling variation adds copies.
    """
    if variation not in VARIATIONS:
        raise ValueError(f"unknown variation {variation!r}; choose from {VARIATIONS}")
    images_dir = Path(images_dir)
    if num_classes is None:
        num_classes = int(max(train["label"].max(), validation["label"].max())) + 1
    train_base = _make_base_dataset(train, images_dir)
    validation_base = _make_base_dataset(validation, images_dir)
    train_eval_base = train_base

    oversampling = {}
    if variation == "oversampling":
        oversampling = {"extra_per_class": extra_per_class, "cutout_fraction": cutout_fraction}
        if not extra_per_class:
            oversampling["min_samples_per_class"] = min_samples_per_class
    training = build_training_data(
        train, images_dir, num_classes, class_weight=class_weight,
        train_base=train_base, **oversampling,
    )
    train_frame = training["frame"]

    if variation == "blur_noise":
        train_input = _apply_albumentations(train_base, _blur_noise_compose(blur_noise_p))
    elif variation == "black_white":
        train_input = _map_images(train_base, to_grayscale_rgb)
        validation_base = _map_images(validation_base, to_grayscale_rgb)
        train_eval_base = train_input
    else:
        train_input = training["base"]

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
        "class_weight": training["class_weight"],
        "training_data": training["info"],
    }


def _result_row(variation: str, n_train_rows: int, summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "variation": variation,
        "n_train_rows": int(n_train_rows),
        "train_macro_f1": summary["train"]["macro_f1"],
        "val_macro_f1": summary["validation"]["macro_f1"],
        "gap": summary["gap_macro_f1"],
        "val_accuracy": summary["validation"]["accuracy"],
        "val_top5": summary["validation"]["top5_accuracy"],
        "epochs_run": summary["epochs_run"],
        "best_epoch": summary["best_epoch"],
        "seconds": summary["seconds"],
    }


def save_variation_examples(
    variations: list[str],
    train: pd.DataFrame,
    validation: pd.DataFrame,
    images_dir: Path,
    path: Path,
    min_samples_per_class: int = 200,
    extra_per_class: int = 0,
    cutout_fraction: float = DEFAULT_CUTOUT_FRACTION,
) -> None:
    """Save one row of 8 training images per variation as the model sees them.

    For oversampling with cutout copies, the row shows 4 plain and 4 cutout copies.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sample = train.sample(n=min(8, len(train)), random_state=SEED)
    figure, axes = plt.subplots(
        len(variations), 8, figsize=(12, 1.6 * len(variations)), squeeze=False
    )
    for row, variation in enumerate(variations):
        title = variation
        dataset = None
        if variation == "oversampling":
            _, copies = minority_rows(
                train, min_samples_per_class, extra_per_class, cutout_fraction
            )
            shown = copies.head(8)
            if copies["cutout"].any():
                shown = pd.concat([
                    copies[~copies["cutout"]].head(4), copies[copies["cutout"]].head(4)
                ])
            if len(copies):
                dataset = minority_copies_dataset(shown, images_dir).batch(8)
                title = "oversampling\n(copies)"
        if dataset is None:
            # Same 8 rows and the same shuffle for every variation.
            tf.random.set_seed(None)
            dataset = build_variation_datasets(
                variation, sample, validation.head(8), images_dir, batch_size=8,
                min_samples_per_class=min_samples_per_class,
            )["train_ds"]
        # Read the whole (8-image) dataset so no partly read cache is left behind.
        images = np.concatenate([batch.numpy() for batch, _ in dataset])[:8]
        if images.dtype != np.uint8:
            images = np.round(images * 255.0).astype(np.uint8)
        for column, axis in enumerate(axes[row]):
            axis.set_xticks([])
            axis.set_yticks([])
            if column < len(images):
                axis.imshow(images[column])
            else:
                axis.axis("off")
        axes[row][0].set_ylabel(title, rotation=0, ha="right", va="center", fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)


def run_variations(
    summary_path: Path,
    output_dir: Path,
    variations: tuple[str, ...] | list[str] = VARIATIONS,
    epochs: int | None = None,
    patience: int | None = None,
    reduce_lr: bool | None = None,
    baseline_from: Path | None = None,
    skip_finished: bool = False,
    split_dir: Path = BASE / "splits",
    images_dir: Path = BASE / "preprocessed_data" / "images",
    min_samples_per_class: int = 200,
    extra_per_class: int = 0,
    cutout_fraction: float = DEFAULT_CUTOUT_FRACTION,
    class_weight: str = "none",
) -> pd.DataFrame:
    """Train the same configuration on each data variation and tabulate the scores."""
    summary_path = Path(summary_path)
    output_dir = Path(output_dir)
    images_dir = Path(images_dir)
    unknown = [name for name in variations if name not in VARIATIONS]
    if unknown:
        raise ValueError(f"unknown variations {unknown}; choose from {VARIATIONS}")
    if output_dir.exists() and any(output_dir.iterdir()) and not skip_finished:
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Choose another path "
            "or pass skip_finished=True to continue an earlier run."
        )

    source = json.loads(summary_path.read_text(encoding="utf-8"))
    is_retrain = "epochs_requested" in source
    if epochs is None:
        epochs = int(source["epochs_requested"]) if is_retrain else 40
    if patience is None:
        patience = int(source["patience"]) if is_retrain else 8
    if reduce_lr is None:
        reduce_lr = bool(source["reduce_lr"]) if is_retrain else True
    print(f"Recipe: epochs={epochs}, patience={patience}, reduce_lr={reduce_lr}")

    hyperparameters = load_hyperparameters(summary_path)
    batch_size = int(hyperparameters["batch_size"])
    train, validation, num_classes = _load_splits(Path(split_dir), images_dir)

    rows: list[dict[str, Any]] = []
    to_train = list(dict.fromkeys(variations))
    if baseline_from is not None:
        baseline_summary = json.loads(
            (Path(baseline_from) / "retrain_summary.json").read_text(encoding="utf-8")
        )
        if baseline_summary["hyperparameters"] != hyperparameters:
            raise ValueError(
                f"{baseline_from} was trained with different hyperparameters: "
                f"{baseline_summary['hyperparameters']} != {hyperparameters}"
            )
        recipe = (baseline_summary["epochs_requested"], baseline_summary["patience"],
                  baseline_summary["reduce_lr"])
        if recipe != (epochs, patience, reduce_lr):
            print(
                f"WARNING: baseline_from used epochs/patience/reduce_lr {recipe}, "
                f"the variations use {(epochs, patience, reduce_lr)}"
            )
        baseline_data = training_recipe(baseline_summary.get("training_data"))
        expected_data = training_recipe({"class_weight": class_weight})
        if baseline_data != expected_data:
            print(
                f"WARNING: baseline_from used training-data recipe {baseline_data}, "
                f"the baseline variation would use {expected_data}"
            )
        rows.append(_result_row("baseline", len(train), baseline_summary))
        to_train = [name for name in to_train if name != "baseline"]

    output_dir.mkdir(parents=True, exist_ok=True)
    shown = [name for name in VARIATIONS if name in to_train or (
        name == "baseline" and baseline_from is not None)]
    examples_path = output_dir / "variation_examples.png"
    save_variation_examples(
        shown, train, validation, images_dir, examples_path, min_samples_per_class,
        extra_per_class, cutout_fraction,
    )
    print(f"Example images: {examples_path}")

    results_path = output_dir / "variation_results.csv"

    def write_table() -> pd.DataFrame:
        table = pd.DataFrame(rows, columns=list(RESULT_COLUMNS))
        table.to_csv(results_path, index=False)
        with pd.option_context("display.width", 160, "display.max_columns", None):
            print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        return table

    table = write_table() if rows else pd.DataFrame(columns=list(RESULT_COLUMNS))
    for variation in to_train:
        folder = output_dir / variation
        # Build every variation's shuffle from the same seed state as a fresh
        # process (train_and_evaluate sets the global seed, which changes it).
        tf.random.set_seed(None)
        datasets = build_variation_datasets(
            variation, train, validation, images_dir, batch_size,
            min_samples_per_class=min_samples_per_class,
            extra_per_class=extra_per_class,
            cutout_fraction=cutout_fraction,
            class_weight=class_weight,
            num_classes=num_classes,
        )
        finished = folder / "retrain_summary.json"
        if skip_finished and finished.is_file():
            print(f"Skipping {variation}: {finished} exists")
            summary = json.loads(finished.read_text(encoding="utf-8"))
            if summary["hyperparameters"] != hyperparameters:
                raise ValueError(f"{finished} was trained with different hyperparameters")
            if summary.get("training_data") is not None and training_recipe(
                summary["training_data"]
            ) != training_recipe(datasets["training_data"]):
                raise ValueError(f"{finished} was trained with a different training-data recipe")
        else:
            print(f"=== Training variation {variation} ({datasets['n_train_rows']} rows)")
            print_training_data(datasets["training_data"])
            summary = train_and_evaluate(
                hyperparameters, datasets["train_ds"], datasets["val_ds"],
                datasets["train_eval_ds"], num_classes, folder,
                epochs=epochs, patience=patience, reduce_lr=reduce_lr,
                source_summary=str(summary_path),
                class_weight=datasets["class_weight"],
                training_data=datasets["training_data"],
            )
        rows.append(_result_row(variation, datasets["n_train_rows"], summary))
        table = write_table()
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True,
                        help="best_trial_summary.json or retrain_summary.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variations", nargs="+", default=list(VARIATIONS),
                        choices=VARIATIONS, help="variations to run (default: all)")
    parser.add_argument("--baseline-from", type=Path,
                        help="finished retrain folder to use as the baseline row")
    parser.add_argument("--skip-finished", action="store_true",
                        help="reuse variation folders that already have results")
    parser.add_argument("--epochs", type=int, help="default: from the summary, else 40")
    parser.add_argument("--patience", type=int, help="default: from the summary, else 8")
    parser.add_argument("--no-lr-schedule", action="store_true",
                        help="disable ReduceLROnPlateau")
    parser.add_argument("--min-samples-per-class", type=int, default=200,
                        help="class floor of the oversampling variation (default: 200; "
                             "not used with --extra-per-class)")
    add_training_data_arguments(parser)
    args = parser.parse_args()
    table = run_variations(
        summary_path=args.summary,
        output_dir=args.output_dir,
        variations=args.variations,
        epochs=args.epochs,
        patience=args.patience,
        reduce_lr=False if args.no_lr_schedule else None,
        baseline_from=args.baseline_from,
        skip_finished=args.skip_finished,
        min_samples_per_class=args.min_samples_per_class,
        extra_per_class=args.extra_per_class,
        cutout_fraction=args.cutout_fraction,
        class_weight=args.class_weight,
    )
    print(f"Results: {Path(args.output_dir) / 'variation_results.csv'} ({len(table)} rows)")


if __name__ == "__main__":
    main()
