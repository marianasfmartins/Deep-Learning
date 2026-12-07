"""Retrain the best Hyperband configuration of the scratch CNN for longer.

Reads best_trial_summary.json from a cnn_scratch_hyperband.py run, rebuilds that
exact configuration and trains it with early stopping. Only the training and
validation splits are read.

    python cnn_scratch_retrain.py --summary <run>/best_trial_summary.json --output-dir <dir>
    python cnn_scratch_retrain.py --summary ... --output-dir ... --set dropout_rate=0.1
    python cnn_scratch_retrain.py --summary ... --output-dir ... \
        --extra-per-class 50 --cutout-fraction 0.2 --class-weight balanced

The training-data flags change only the rows the model is fitted on; the clean
train evaluation uses the original training rows and validation is untouched.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf

from cnn_scratch_hyperband import (
    BASE,
    DEFAULT_CUTOUT_FRACTION,
    IMAGE_SIZE,
    SEED,
    MacroF1Score,
    _build_model,
    _load_splits,
    _make_base_dataset,
    _make_dataset,
    add_training_data_arguments,
    build_training_data,
    print_training_data,
    training_recipe,
)

SUMMARY_KEYS = (
    "hyperparameters", "overrides", "source_summary", "epochs_requested",
    "epochs_run", "best_epoch", "patience", "reduce_lr", "seed", "param_count",
    "train", "validation", "gap_macro_f1", "weights_restored_check", "seconds",
    "versions", "gpus", "training_data",
)


def _convert_override(name: str, value: Any, current: Any) -> Any:
    """Convert an override value to the type of the value it replaces."""
    if isinstance(current, bool):
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"true", "1", "yes"}:
                return True
            if text in {"false", "0", "no"}:
                return False
            raise ValueError(f"override {name}={value!r} is not a boolean")
        return bool(value)
    if isinstance(current, int):
        number = float(value)
        if not number.is_integer():
            raise ValueError(f"override {name}={value!r} is not an integer")
        return int(number)
    if isinstance(current, float):
        return float(value)
    return str(value)


def _top5_accuracy(model: tf.keras.Model, dataset: tf.data.Dataset) -> float:
    """Share of rows whose true label is among the 5 highest probabilities."""
    probabilities = model.predict(dataset, verbose=0)
    labels = np.concatenate([batch_labels.numpy() for _, batch_labels in dataset])
    top5 = np.argsort(probabilities, axis=1)[:, -5:]
    return float(np.mean((top5 == labels[:, None]).any(axis=1)))


def _plot_learning_curves(history: pd.DataFrame, best_epoch: int, path: Path) -> bool:
    """Save loss and macro F1 curves; return False if matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed; skipping learning_curves.png")
        return False
    epochs = np.arange(1, len(history) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for axis, metric, title in (
        (axes[0], "loss", "Loss"),
        (axes[1], "macro_f1", "Macro F1"),
    ):
        axis.plot(epochs, history[metric], label="train")
        axis.plot(epochs, history[f"val_{metric}"], label="validation")
        axis.axvline(best_epoch, color="grey", linestyle="--", label=f"best epoch {best_epoch}")
        axis.set_title(title)
        axis.set_xlabel("epoch")
        axis.legend()
    figure.suptitle(
        "Learning curves (train curve measured during training, with dropout on)"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    return True


def _require_empty(output_dir: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Choose another path."
        )


def load_hyperparameters(
    summary_path: Path, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Read a Hyperband or retrain summary, drop tuner/ keys and apply overrides."""
    source = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    key = "best_hyperparameters" if "best_hyperparameters" in source else "hyperparameters"
    values = {
        name: value
        for name, value in source[key].items()
        if not name.startswith("tuner/")
    }
    applied = {}
    for name, value in (overrides or {}).items():
        if name not in values:
            raise ValueError(
                f"unknown override {name!r}; choose from {sorted(values)}"
            )
        applied[name] = _convert_override(name, value, values[name])
    values.update(applied)
    return values


def train_and_evaluate(
    hyperparameters: dict[str, Any],
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    train_eval_ds: tf.data.Dataset,
    num_classes: int,
    output_dir: Path,
    epochs: int,
    patience: int,
    reduce_lr: bool,
    source_summary: str,
    overrides: dict[str, Any] | None = None,
    expected_param_count: int | None = None,
    class_weight: dict[int, float] | None = None,
    training_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the configuration, train it, evaluate it cleanly and save the outputs.

    ``class_weight`` goes to ``model.fit`` only; ``training_data`` (the info of
    build_training_data) is saved in the summary.
    """
    import keras
    import keras_tuner as kt

    start = time.time()
    output_dir = Path(output_dir)
    _require_empty(output_dir)
    values = dict(hyperparameters)
    hp = kt.HyperParameters()
    for name, value in values.items():
        hp.Fixed(name, value)
    output_dir.mkdir(parents=True, exist_ok=True)

    tf.keras.utils.set_random_seed(SEED)
    model = _build_model(hp, num_classes)
    param_count = int(model.count_params())
    if expected_param_count is not None:
        print(
            f"Parameter count: rebuilt {param_count:,}, expected {expected_param_count:,}"
        )
        if param_count != expected_param_count:
            raise AssertionError(
                f"Rebuilt model has {param_count} parameters, "
                f"expected {expected_param_count}"
            )

    summary_lines: list[str] = []
    model.summary(print_fn=lambda text, line_break=True: summary_lines.append(text))
    (output_dir / "model_summary.txt").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_macro_f1",
            mode="max",
            patience=patience,
            restore_best_weights=True,
        ),
    ]
    if reduce_lr:
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_macro_f1",
                mode="max",
                factor=0.5,
                patience=max(2, patience // 2),
                min_lr=1e-6,
            )
        )
    callbacks += [
        tf.keras.callbacks.TerminateOnNaN(),
        tf.keras.callbacks.CSVLogger(str(output_dir / "history.csv")),
    ]
    tf.keras.utils.set_random_seed(SEED)
    fit_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=2,
        class_weight=class_weight,
    )
    history = pd.DataFrame(fit_history.history)
    best_epoch = int(history["val_macro_f1"].to_numpy().argmax()) + 1

    scores = {}
    for name, dataset in (("train", train_eval_ds), ("validation", val_ds)):
        metrics = model.evaluate(dataset, verbose=0, return_dict=True)
        scores[name] = {
            "loss": float(metrics["loss"]),
            "accuracy": float(metrics["accuracy"]),
            "top5_accuracy": _top5_accuracy(model, dataset),
            "macro_f1": float(metrics["macro_f1"]),
        }

    best_val_f1 = float(history["val_macro_f1"].max())
    weights_restored = abs(scores["validation"]["macro_f1"] - best_val_f1) <= 1e-4
    if not weights_restored:
        print(
            "WARNING " * 5
            + f"\nFinal validation macro F1 {scores['validation']['macro_f1']:.6f} "
            f"differs from the best epoch's {best_val_f1:.6f}: the best weights "
            "were probably NOT restored."
        )

    model_path = output_dir / "final_scratch_cnn.keras"
    model.save(model_path)
    _plot_learning_curves(history, best_epoch, output_dir / "learning_curves.png")

    summary = {
        "hyperparameters": values,
        "overrides": dict(overrides or {}),
        "source_summary": str(source_summary),
        "epochs_requested": epochs,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "patience": patience,
        "reduce_lr": reduce_lr,
        "seed": SEED,
        "param_count": param_count,
        "train": scores["train"],
        "validation": scores["validation"],
        "gap_macro_f1": scores["train"]["macro_f1"] - scores["validation"]["macro_f1"],
        "weights_restored_check": bool(weights_restored),
        "seconds": round(time.time() - start, 1),
        "versions": {
            "tensorflow": tf.__version__,
            "keras": keras.__version__,
            "keras_tuner": kt.__version__,
            "numpy": np.__version__,
        },
        "gpus": [device.name for device in tf.config.list_physical_devices("GPU")],
        "training_data": training_data,
    }
    summary_out = output_dir / "retrain_summary.json"
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def retrain_best_config(
    summary_path: Path,
    output_dir: Path,
    split_dir: Path = BASE / "splits",
    images_dir: Path = BASE / "preprocessed_data" / "images",
    epochs: int = 40,
    patience: int = 8,
    reduce_lr: bool = True,
    overrides: dict[str, Any] | None = None,
    extra_per_class: int = 0,
    cutout_fraction: float = DEFAULT_CUTOUT_FRACTION,
    class_weight: str = "none",
) -> dict[str, Any]:
    """Rebuild the best Hyperband configuration and train it with early stopping."""
    summary_path = Path(summary_path)
    output_dir = Path(output_dir)
    split_dir = Path(split_dir)
    images_dir = Path(images_dir)
    _require_empty(output_dir)

    values = load_hyperparameters(summary_path, overrides)
    applied = {name: values[name] for name in (overrides or {})}
    batch_size = int(values["batch_size"])

    saved_model_path = summary_path.parent / "best_scratch_cnn.keras"
    expected_param_count = None
    if applied:
        print("Parameter-count check skipped because overrides were applied")
    elif saved_model_path.is_file():
        expected_param_count = int(
            tf.keras.models.load_model(saved_model_path, compile=False).count_params()
        )
    else:
        print(f"Parameter-count check skipped: {saved_model_path} not found")

    train, validation, num_classes = _load_splits(split_dir, images_dir)
    train_base = _make_base_dataset(train, images_dir)
    validation_base = _make_base_dataset(validation, images_dir)
    training = build_training_data(
        train, images_dir, num_classes,
        extra_per_class=extra_per_class,
        cutout_fraction=cutout_fraction,
        class_weight=class_weight,
        train_base=train_base,
    )
    print_training_data(training["info"])
    print(f"Validation rows: {len(validation):,}", flush=True)
    _warn_if_recipe_differs(summary_path, training["info"])
    train_ds = _make_dataset(
        training["frame"], images_dir, batch_size=batch_size, shuffle=True,
        base=training["base"],
    )
    val_ds = _make_dataset(
        validation, images_dir, batch_size=batch_size, shuffle=False,
        base=validation_base,
    )
    # Clean train scores: the original training rows only, no copies.
    train_eval_ds = _make_dataset(
        train, images_dir, batch_size=batch_size, shuffle=False, base=train_base
    )

    summary = train_and_evaluate(
        values, train_ds, val_ds, train_eval_ds, num_classes, output_dir,
        epochs=epochs, patience=patience, reduce_lr=reduce_lr,
        source_summary=str(summary_path), overrides=applied,
        expected_param_count=expected_param_count,
        class_weight=training["class_weight"],
        training_data=training["info"],
    )
    return {
        "summary": summary,
        "summary_path": output_dir / "retrain_summary.json",
        "model_path": output_dir / "final_scratch_cnn.keras",
        "output_dir": output_dir,
        "param_count_check": True if expected_param_count is not None else None,
    }


def _warn_if_recipe_differs(summary_path: Path, info: dict[str, Any]) -> None:
    """Warn when the source run was trained with another training-data recipe."""
    source = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    if "training_data" not in source:
        return
    tuned, used = training_recipe(source["training_data"]), training_recipe(info)
    if tuned != used:
        print(
            f"WARNING: {summary_path} was trained with training-data recipe {tuned}; "
            f"this run uses {used}"
        )


def print_result_lines(summary: dict[str, Any]) -> None:
    """Print the four headline numbers of a retrain summary."""
    train, validation = summary["train"], summary["validation"]
    print(f"Train macro F1 (clean): {train['macro_f1']:.4f}")
    print(f"Validation macro F1: {validation['macro_f1']:.4f}")
    print(f"Gap (train - validation): {summary['gap_macro_f1']:.4f}")
    print(
        f"Validation accuracy: {validation['accuracy']:.4f}, "
        f"top-5: {validation['top5_accuracy']:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True,
                        help="best_trial_summary.json of a Hyperband run")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="new or empty output directory")
    parser.add_argument("--epochs", type=int, default=40, help="maximum epochs (default: 40)")
    parser.add_argument("--patience", type=int, default=8,
                        help="early-stopping patience (default: 8)")
    parser.add_argument("--no-lr-schedule", action="store_true",
                        help="disable ReduceLROnPlateau")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="override a hyperparameter (repeatable)")
    add_training_data_arguments(parser)
    args = parser.parse_args()

    overrides = {}
    for item in args.set:
        name, separator, value = item.partition("=")
        if not separator or not name:
            parser.error(f"--set expects NAME=VALUE, got {item!r}")
        overrides[name.strip()] = value.strip()

    result = retrain_best_config(
        summary_path=args.summary,
        output_dir=args.output_dir,
        epochs=args.epochs,
        patience=args.patience,
        reduce_lr=not args.no_lr_schedule,
        overrides=overrides or None,
        extra_per_class=args.extra_per_class,
        cutout_fraction=args.cutout_fraction,
        class_weight=args.class_weight,
    )
    print(f"Retrain summary: {result['summary_path']}")
    print_training_data(result["summary"]["training_data"])
    print_result_lines(result["summary"])


if __name__ == "__main__":
    main()
