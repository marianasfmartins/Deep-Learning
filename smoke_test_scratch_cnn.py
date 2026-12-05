"""Tiny CPU smoke test for cnn_scratch_hyperband.py.

Builds a small subset of the training and validation splits (2 and 1 images per
class) in a temporary folder, runs Hyperband on it and checks the saved files.
The test split is never read.

    python smoke_test_scratch_cnn.py
    python smoke_test_scratch_cnn.py --only test_pipeline_end_to_end
"""

import argparse
import json
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import tensorflow as tf

import cnn_scratch_hyperband
import cnn_scratch_retrain
import cnn_scratch_variations

BASE = Path(__file__).resolve().parent
SPLITS_DIR = BASE / "splits"
IMAGES_DIR = BASE / "preprocessed_data" / "images"
SEED = 42

# Shared between tests so later tests can reuse earlier outputs.
STATE: dict[str, Any] = {}


def make_subset(train_per_class: int = 2, val_per_class: int = 1) -> Path:
    """Write small train/val manifests with every class to a new temp folder."""
    subset_dir = Path(tempfile.mkdtemp(prefix="scratch_cnn_subset_"))
    for name, per_class in (("train", train_per_class), ("val", val_per_class)):
        frame = pd.read_csv(SPLITS_DIR / f"{name}.csv")
        sample = frame.groupby("label").sample(n=per_class, random_state=SEED)
        sample.to_csv(subset_dir / f"{name}.csv", index=False)
    shutil.copyfile(SPLITS_DIR / "classes.csv", subset_dir / "classes.csv")
    return subset_dir


def _subset_dir() -> Path:
    if "subset_dir" not in STATE:
        STATE["subset_dir"] = make_subset()
    return STATE["subset_dir"]


def _hyperband_dir() -> Path:
    if "hyperband_dir" not in STATE:
        print("Needs the output of test_pipeline_end_to_end; running it first", flush=True)
        test_pipeline_end_to_end()
    return STATE["hyperband_dir"]


def test_pipeline_end_to_end() -> None:
    """Run Hyperband with max_epochs=3 so a later round resumes a checkpoint."""
    output_dir = Path(tempfile.mkdtemp(prefix="scratch_cnn_hyperband_"))
    cnn_scratch_hyperband.run_hyperband(
        split_dir=_subset_dir(),
        images_dir=IMAGES_DIR,
        output_dir=output_dir,
        max_epochs=3,
    )
    for name in ("best_scratch_cnn.keras", "best_trial_summary.json", "trials.csv"):
        assert (output_dir / name).is_file(), f"missing {name}"
    summary = json.loads(
        (output_dir / "best_trial_summary.json").read_text(encoding="utf-8")
    )
    assert "best_hyperparameters" in summary
    assert "validation_metrics" in summary
    metrics = summary["validation_metrics"]
    for key in ("loss", "accuracy", "macro_f1", "top5_accuracy"):
        assert key in metrics, f"validation_metrics has no {key}: {metrics}"
    print(f"validation metrics: {metrics}")
    STATE["hyperband_dir"] = output_dir


def test_saved_model_loads() -> None:
    """Load the saved best model and check one batch of softmax outputs."""
    model = tf.keras.models.load_model(_hyperband_dir() / "best_scratch_cnn.keras")
    validation = pd.read_csv(_subset_dir() / "val.csv")
    dataset = cnn_scratch_hyperband._make_dataset(
        validation, IMAGES_DIR, batch_size=16, shuffle=False
    )
    images, _ = next(iter(dataset))
    probabilities = model.predict(images, verbose=0)
    assert probabilities.shape == (images.shape[0], 200), probabilities.shape
    row_sums = probabilities.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-4), row_sums


def _epoch_labels(dataset: tf.data.Dataset) -> list[int]:
    return [int(label) for _, labels in dataset for label in labels.numpy()]


def test_dataset_pixels_match_direct_decode() -> None:
    """Cached uint8 images, normalised, equal a direct JPEG decode / 255."""
    frame = pd.read_csv(_subset_dir() / "train.csv").head(16)
    dataset = cnn_scratch_hyperband._make_dataset(
        frame, IMAGES_DIR, batch_size=16, shuffle=False
    )
    images, labels = next(iter(dataset))
    assert images.dtype == tf.float32, images.dtype
    images = images.numpy()
    assert images.min() >= 0.0 and images.max() <= 1.0
    expected = np.stack([
        tf.io.decode_jpeg(tf.io.read_file(str(IMAGES_DIR / name)), channels=3).numpy()
        / 255.0
        for name in frame["filename"]
    ])
    assert images.shape == expected.shape, (images.shape, expected.shape)
    max_difference = float(np.abs(images - expected).max())
    assert max_difference <= 1e-6, max_difference
    assert labels.numpy().tolist() == frame["label"].tolist()


def test_dataset_shuffle() -> None:
    """Epochs differ in order; a rebuilt dataset repeats epoch 1 (seed 42)."""
    frame = pd.read_csv(_subset_dir() / "train.csv")
    dataset = cnn_scratch_hyperband._make_dataset(
        frame, IMAGES_DIR, batch_size=64, shuffle=True
    )
    epoch_1 = _epoch_labels(dataset)
    epoch_2 = _epoch_labels(dataset)
    assert sorted(epoch_1) == sorted(epoch_2) == sorted(frame["label"].tolist())
    assert epoch_1 != epoch_2, "epoch 2 has the same order as epoch 1"
    rebuilt = cnn_scratch_hyperband._make_dataset(
        frame, IMAGES_DIR, batch_size=64, shuffle=True
    )
    assert _epoch_labels(rebuilt) == epoch_1, "rebuilt dataset changed epoch-1 order"


def test_cache_is_used() -> None:
    """A second full pass over up to 2,000 training images is faster."""
    frame = pd.read_csv(SPLITS_DIR / "train.csv").head(2000)
    dataset = cnn_scratch_hyperband._make_dataset(
        frame, IMAGES_DIR, batch_size=64, shuffle=False
    )
    timings = []
    for _ in range(2):
        start = time.perf_counter()
        for _ in dataset:
            pass
        timings.append(time.perf_counter() - start)
    first, second = timings
    print(
        f"{len(frame)} images: first pass {first:.2f}s, second pass {second:.2f}s, "
        f"ratio {first / second:.1f}x"
    )
    assert second < first, timings


def _retrain(**kwargs: Any) -> dict[str, Any]:
    return cnn_scratch_retrain.retrain_best_config(
        summary_path=_hyperband_dir() / "best_trial_summary.json",
        split_dir=_subset_dir(),
        images_dir=IMAGES_DIR,
        **kwargs,
    )


def test_retrain_runs() -> None:
    """Retrain the best Hyperband config for 3 epochs and check every output."""
    output_dir = Path(tempfile.mkdtemp(prefix="scratch_cnn_retrain_"))
    result = _retrain(output_dir=output_dir, epochs=3, patience=10)
    for name in (
        "final_scratch_cnn.keras", "model_summary.txt", "history.csv",
        "learning_curves.png", "retrain_summary.json",
    ):
        assert (output_dir / name).is_file(), f"missing {name}"
    summary = json.loads((output_dir / "retrain_summary.json").read_text(encoding="utf-8"))
    assert set(summary) == set(cnn_scratch_retrain.SUMMARY_KEYS), sorted(summary)
    assert result["param_count_check"] is True, result["param_count_check"]
    history = pd.read_csv(output_dir / "history.csv")
    assert len(history) == summary["epochs_run"], (len(history), summary["epochs_run"])
    train, validation = summary["train"], summary["validation"]
    gap = train["macro_f1"] - validation["macro_f1"]
    assert abs(summary["gap_macro_f1"] - gap) <= 1e-12, (summary["gap_macro_f1"], gap)
    for split in (train, validation):
        assert split["top5_accuracy"] >= split["accuracy"], split
    cnn_scratch_retrain.print_result_lines(summary)
    STATE["retrain_dir"] = output_dir


def test_retrain_override_and_errors() -> None:
    """Overrides are recorded; bad override names and non-empty folders raise."""
    output_dir = Path(tempfile.mkdtemp(prefix="scratch_cnn_retrain_override_"))
    _retrain(output_dir=output_dir, epochs=1, overrides={"dropout_rate": 0.1})
    summary = json.loads((output_dir / "retrain_summary.json").read_text(encoding="utf-8"))
    assert summary["overrides"] == {"dropout_rate": 0.1}, summary["overrides"]
    assert summary["hyperparameters"]["dropout_rate"] == 0.1

    try:
        _retrain(
            output_dir=Path(tempfile.mkdtemp(prefix="scratch_cnn_retrain_bad_")),
            epochs=1,
            overrides={"no_such_hyperparameter": 1},
        )
    except ValueError as error:
        print(f"unknown override raised ValueError: {error}")
    else:
        raise AssertionError("unknown override name did not raise ValueError")

    try:
        _retrain(output_dir=output_dir, epochs=1)
    except FileExistsError as error:
        print(f"non-empty output_dir raised FileExistsError: {error}")
    else:
        raise AssertionError("non-empty output_dir did not raise FileExistsError")


def _subset_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    if "subset_frames" not in STATE:
        train, validation, _ = cnn_scratch_hyperband._load_splits(
            _subset_dir(), IMAGES_DIR
        )
        STATE["subset_frames"] = (train, validation)
    return STATE["subset_frames"]


def _variation(variation: str, **kwargs: Any) -> dict[str, Any]:
    train, validation = _subset_frames()
    kwargs.setdefault("batch_size", 64)
    kwargs.setdefault("min_samples_per_class", 5)
    return cnn_scratch_variations.build_variation_datasets(
        variation, train, validation, IMAGES_DIR, **kwargs
    )


def _images(dataset: tf.data.Dataset, count: int | None = None) -> np.ndarray:
    """Stack the images of a batched dataset (optionally only the first count).

    The whole dataset is read so a partly read cache does not log a warning.
    """
    images = np.concatenate([batch.numpy() for batch, _ in dataset])
    return images[:count]


def _share_different(a: np.ndarray, b: np.ndarray) -> float:
    """Share of images where at least one pixel value differs."""
    assert a.shape == b.shape, (a.shape, b.shape)
    return float(np.mean(np.any(a != b, axis=(1, 2, 3))))


def _is_gray(images: np.ndarray) -> bool:
    return bool(
        np.array_equal(images[..., 0], images[..., 1])
        and np.array_equal(images[..., 1], images[..., 2])
    )


def test_variations_validation_untouched() -> None:
    """Validation equals baseline for blur_noise/oversampling; gray for black_white."""
    baseline = _images(_variation("baseline")["val_ds"], 64)
    for variation in ("blur_noise", "oversampling"):
        other = _images(_variation(variation)["val_ds"], 64)
        assert np.array_equal(baseline, other), f"{variation} changed validation"
    black_white = _images(_variation("black_white")["val_ds"], 64)
    assert _is_gray(black_white), "black_white validation is not gray"
    assert not np.array_equal(baseline, black_white)


def test_blur_noise_train_only() -> None:
    """blur_noise changes ~all training images at p=1 and ~36% at p=0.2.

    train_ds is shuffled, but the shuffle uses seed 42 after the augmentation
    map, so baseline and blur_noise see the rows in the same order (checked
    through the labels); images are compared pixel by pixel.
    """

    def first_train(variation: str, count: int, **kwargs: Any) -> tuple[np.ndarray, list[int]]:
        dataset = _variation(variation, **kwargs)["train_ds"]
        images, labels = [], []
        for batch, batch_labels in dataset:
            images.append(batch.numpy())
            labels += batch_labels.numpy().tolist()
        return np.concatenate(images)[:count], labels[:count]

    baseline_64, labels_64 = first_train("baseline", 64)
    strong, strong_labels = first_train("blur_noise", 64, blur_noise_p=1.0)
    assert strong_labels == labels_64, "row order differs from baseline"
    share = _share_different(baseline_64, strong)
    print(f"p=1.0: {share:.1%} of the first 64 training images differ")
    assert share > 0.9, share

    baseline_200, labels_200 = first_train("baseline", 200)
    default, default_labels = first_train("blur_noise", 200)
    assert default_labels == labels_200, "row order differs from baseline"
    share = _share_different(baseline_200, default)
    print(f"p=0.2: {share:.1%} of the first 200 training images differ (expected ~36%)")
    assert 0.2 <= share <= 0.5, share


def test_oversampling_counts() -> None:
    """Copies are added to reach the class floor and most are augmented."""
    train, _ = _subset_frames()
    datasets = _variation("oversampling", min_samples_per_class=5)
    assert len(train) == 400, len(train)
    assert datasets["n_train_rows"] == 400 + 600, datasets["n_train_rows"]

    train_labels = _epoch_labels(datasets["train_ds"])
    assert len(train_labels) == 1000, len(train_labels)
    assert np.bincount(train_labels, minlength=200).tolist() == [5] * 200

    train_eval = _images(datasets["train_eval_ds"])
    assert len(train_eval) == 400, len(train_eval)
    assert np.array_equal(train_eval, _images(_variation("baseline")["train_eval_ds"]))

    _, copies = cnn_scratch_variations.minority_rows(train, 5)
    copies_ds = cnn_scratch_variations.minority_copies_dataset(copies, IMAGES_DIR)
    different = 0
    for (image, label), (name, expected_label) in zip(
        copies_ds, copies[["filename", "label"]].itertuples(index=False)
    ):
        assert int(label) == expected_label
        original = tf.io.decode_jpeg(
            tf.io.read_file(str(IMAGES_DIR / name)), channels=3
        ).numpy()
        different += int(not np.array_equal(image.numpy(), original))
    share = different / len(copies)
    print(f"{different}/{len(copies)} copies ({share:.1%}) differ from their original")
    assert share >= 0.5, share


def test_black_white_train_grayscale() -> None:
    """Every training pixel of black_white has R == G == B."""
    datasets = _variation("black_white")
    assert _is_gray(_images(datasets["train_ds"], 64)), "train_ds is not gray"
    assert _is_gray(_images(datasets["train_eval_ds"], 64)), "train_eval_ds is not gray"


def test_save_variation_examples() -> None:
    """Save 8 training images per variation as the model sees them."""
    from PIL import Image

    output_dir = Path(tempfile.mkdtemp(prefix="scratch_cnn_variations_"))
    train, _ = _subset_frames()
    for variation in cnn_scratch_variations.VARIATIONS:
        if variation == "oversampling":
            _, copies = cnn_scratch_variations.minority_rows(train, 5)
            dataset = cnn_scratch_variations.minority_copies_dataset(
                copies, IMAGES_DIR
            ).batch(8)
            images = _images(dataset, 8).astype(np.uint8)
        else:
            images = _images(_variation(variation)["train_ds"], 8)
            images = np.round(images * 255.0).astype(np.uint8)
        strip = np.concatenate(list(images), axis=1)
        path = output_dir / f"{variation}.png"
        Image.fromarray(strip).resize(
            (strip.shape[1] * 3, strip.shape[0] * 3), Image.NEAREST
        ).save(path)
        print(f"{variation}: {path}")


def _retrain_dir() -> Path:
    if "retrain_dir" not in STATE:
        print("Needs the output of test_retrain_runs; running it first", flush=True)
        test_retrain_runs()
    return STATE["retrain_dir"]


class _CountCalls:
    """Replace module.name with a wrapper that counts calls (restore afterwards)."""

    def __init__(self, module: Any, name: str, fail: bool = False):
        self.module, self.name, self.fail, self.calls = module, name, fail, 0
        self.original = getattr(module, name)

    def __enter__(self) -> "_CountCalls":
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            if self.fail:
                raise AssertionError(f"{self.name} should not have been called")
            return self.original(*args, **kwargs)

        setattr(self.module, self.name, wrapper)
        return self

    def __exit__(self, *exc: Any) -> None:
        setattr(self.module, self.name, self.original)


def _run_variations(output_dir: Path, **kwargs: Any) -> pd.DataFrame:
    kwargs.setdefault("summary_path", _hyperband_dir() / "best_trial_summary.json")
    return cnn_scratch_variations.run_variations(
        output_dir=output_dir,
        epochs=1,
        patience=10,
        split_dir=_subset_dir(),
        images_dir=IMAGES_DIR,
        min_samples_per_class=5,
        **kwargs,
    )


def test_train_and_evaluate_refactor() -> None:
    """retrain_best_config goes through train_and_evaluate (P8 tests run above)."""
    output_dir = Path(tempfile.mkdtemp(prefix="scratch_cnn_refactor_"))
    with _CountCalls(cnn_scratch_retrain, "train_and_evaluate") as counter:
        result = _retrain(output_dir=output_dir, epochs=1, patience=10)
    assert counter.calls == 1, counter.calls
    assert result["param_count_check"] is True
    assert (output_dir / "retrain_summary.json").is_file()
    from_retrain = cnn_scratch_retrain.load_hyperparameters(output_dir / "retrain_summary.json")
    from_hyperband = cnn_scratch_retrain.load_hyperparameters(
        _hyperband_dir() / "best_trial_summary.json"
    )
    assert from_retrain == from_hyperband, (from_retrain, from_hyperband)


def test_run_variations_end_to_end() -> None:
    """All four variations train and the results table is consistent."""
    output_dir = Path(tempfile.mkdtemp(prefix="scratch_cnn_variation_runs_"))
    _run_variations(output_dir)
    table = pd.read_csv(output_dir / "variation_results.csv")
    assert len(table) == 4, len(table)
    assert list(table.columns) == list(cnn_scratch_variations.RESULT_COLUMNS), list(table.columns)
    assert table["variation"].tolist() == list(cnn_scratch_variations.VARIATIONS)
    for variation in cnn_scratch_variations.VARIATIONS:
        assert (output_dir / variation / "retrain_summary.json").is_file(), variation
    gap = table["train_macro_f1"] - table["val_macro_f1"]
    assert np.allclose(table["gap"], gap, atol=1e-9), (table["gap"], gap)
    assert table.set_index("variation").loc["oversampling", "n_train_rows"] == 1000
    assert (output_dir / "variation_examples.png").is_file()
    print(f"variation_examples.png: {output_dir / 'variation_examples.png'}")


def test_baseline_from_and_skip_finished() -> None:
    """baseline_from skips the baseline; skip_finished trains nothing; bad config raises."""
    retrain_dir = _retrain_dir()
    baseline = json.loads((retrain_dir / "retrain_summary.json").read_text(encoding="utf-8"))
    output_dir = Path(tempfile.mkdtemp(prefix="scratch_cnn_variation_baseline_"))
    with _CountCalls(cnn_scratch_variations, "train_and_evaluate") as counter:
        table = _run_variations(output_dir, baseline_from=retrain_dir)
    assert counter.calls == 3, counter.calls
    assert not (output_dir / "baseline").exists()
    assert len(table) == 4 and table["variation"].iloc[0] == "baseline"
    row = table.iloc[0]
    expected = {
        "train_macro_f1": baseline["train"]["macro_f1"],
        "val_macro_f1": baseline["validation"]["macro_f1"],
        "gap": baseline["gap_macro_f1"],
        "val_accuracy": baseline["validation"]["accuracy"],
        "val_top5": baseline["validation"]["top5_accuracy"],
        "epochs_run": baseline["epochs_run"],
        "best_epoch": baseline["best_epoch"],
    }
    for column, value in expected.items():
        assert row[column] == value, (column, row[column], value)
    assert row["n_train_rows"] == 400, row["n_train_rows"]

    with _CountCalls(cnn_scratch_variations, "train_and_evaluate", fail=True) as counter:
        again = _run_variations(output_dir, baseline_from=retrain_dir, skip_finished=True)
    assert counter.calls == 0
    assert again.drop(columns="seconds").equals(table.drop(columns="seconds"))

    different_dir = Path(tempfile.mkdtemp(prefix="scratch_cnn_baseline_different_"))
    changed = dict(baseline)
    changed["hyperparameters"] = {**baseline["hyperparameters"], "dropout_rate": 0.123}
    (different_dir / "retrain_summary.json").write_text(json.dumps(changed), encoding="utf-8")
    try:
        _run_variations(
            Path(tempfile.mkdtemp(prefix="scratch_cnn_variation_bad_")),
            baseline_from=different_dir,
        )
    except ValueError as error:
        print(f"different baseline configuration raised ValueError: {str(error)[:90]}...")
    else:
        raise AssertionError("different baseline configuration did not raise ValueError")


def _fixed_hp(values: dict[str, Any]) -> Any:
    """HyperParameters holding fixed values (as cnn_scratch_retrain does inline)."""
    import keras_tuner as kt

    hp = kt.HyperParameters()
    for name, value in values.items():
        hp.Fixed(name, value)
    return hp


def test_macro_f1_matches_sklearn() -> None:
    """MacroF1Score equals sklearn's macro F1 over all 200 labels."""
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(SEED)
    for n_present in (200, 150):
        labels = rng.choice(n_present, size=2000).astype(np.int32)
        probabilities = rng.random((2000, 200)).astype(np.float32)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        predictions = probabilities.argmax(axis=1)
        expected = f1_score(
            labels, predictions, labels=list(range(200)), average="macro",
            zero_division=0,
        )
        for n_batches in (1, 4):
            metric = cnn_scratch_hyperband.MacroF1Score(num_classes=200)
            for y, p in zip(
                np.array_split(labels, n_batches), np.array_split(probabilities, n_batches)
            ):
                metric.update_state(y, p)
            got = float(metric.result())
            print(
                f"{n_present} classes present, {n_batches} batch(es): "
                f"MacroF1Score {got:.8f}, sklearn {expected:.8f}, "
                f"difference {abs(got - expected):.2e}"
            )
            assert abs(got - expected) <= 1e-6, (n_present, n_batches, got, expected)


def test_label_smoothing_loss() -> None:
    """SmoothedSparseCrossentropy matches the formula and the sparse loss at 0."""
    rng = np.random.default_rng(SEED)
    labels = rng.integers(0, 200, size=5).astype(np.int32)
    probabilities = tf.nn.softmax(rng.normal(size=(5, 200)).astype(np.float32)).numpy()

    smoothed = cnn_scratch_hyperband.SmoothedSparseCrossentropy(200, 0.1)
    target = np.eye(200, dtype=np.float32)[labels] * (1 - 0.1) + 0.1 / 200
    expected = float(np.mean(-np.sum(target * np.log(probabilities), axis=1)))
    got = float(smoothed(labels, probabilities))
    print(f"label_smoothing=0.1: loss {got:.6f}, formula {expected:.6f}")
    assert abs(got - expected) <= 1e-5, (got, expected)

    plain = cnn_scratch_hyperband.SmoothedSparseCrossentropy(200, 0.0)
    sparse = tf.keras.losses.SparseCategoricalCrossentropy()
    got, expected = float(plain(labels, probabilities)), float(sparse(labels, probabilities))
    print(f"label_smoothing=0.0: loss {got:.7f}, sparse crossentropy {expected:.7f}")
    assert abs(got - expected) <= 1e-6, (got, expected)


def test_label_smoothing_in_model() -> None:
    """Both smoothing values build, train a step, log top-5, and 0.1 round-trips."""
    frame = pd.read_csv(_subset_dir() / "train.csv").head(8)
    images, labels = next(iter(cnn_scratch_hyperband._make_dataset(
        frame, IMAGES_DIR, batch_size=8, shuffle=False
    )))
    counts = {}
    for smoothing in (0.0, 0.1):
        tf.keras.utils.set_random_seed(SEED)
        model = cnn_scratch_hyperband._build_model(
            _fixed_hp({"label_smoothing": smoothing}), 200
        )
        counts[smoothing] = model.count_params()
        history = model.fit(images, labels, batch_size=8, epochs=1, verbose=0)
        assert "top5_accuracy" in history.history, sorted(history.history)
    assert counts[0.0] == counts[0.1], counts
    assert isinstance(model.loss, cnn_scratch_hyperband.SmoothedSparseCrossentropy)

    path = Path(tempfile.mkdtemp(prefix="scratch_cnn_smoothing_")) / "model.keras"
    model.save(path)
    loaded = tf.keras.models.load_model(path, compile=False)
    before = model.predict(images, verbose=0)
    after = loaded.predict(images, verbose=0)
    difference = float(np.abs(before - after).max())
    print(f"parameters {counts[0.1]:,} for both; saved/loaded max difference {difference:.2e}")
    assert np.allclose(before, after, atol=1e-5), difference


def test_old_summary_still_builds() -> None:
    """A summary without label_smoothing builds with 0.0 and the old loss."""
    old = {
        "conv_blocks": 2, "base_filters": 64, "kernel_size": 5, "activation": "relu",
        "pooling": "global_average_pooling", "dense_layers": 1, "dense_units": 256,
        "dropout_rate": 0.4, "l2": 0.0003639800466752345,
        "learning_rate": 0.0004123608534849254, "optimizer": "adam", "batch_size": 64,
        "tuner/epochs": 3, "tuner/initial_epoch": 0, "tuner/bracket": 0, "tuner/round": 0,
    }
    summary_path = Path(tempfile.mkdtemp(prefix="scratch_cnn_old_summary_")) / "best_trial_summary.json"
    summary_path.write_text(json.dumps({"best_hyperparameters": old}), encoding="utf-8")
    values = cnn_scratch_retrain.load_hyperparameters(summary_path)
    assert "label_smoothing" not in values
    hp = _fixed_hp(values)
    model = cnn_scratch_hyperband._build_model(hp, 200)
    assert hp.get("label_smoothing") == 0.0, hp.get("label_smoothing")
    assert type(model.loss) is tf.keras.losses.SparseCategoricalCrossentropy, type(model.loss)
    assert "augmentation" not in values
    assert hp.get("augmentation") == "none", hp.get("augmentation")
    aug_layers = [layer.name for layer in model.layers if layer.name.startswith("aug_")]
    assert not aug_layers, aug_layers
    assert "residual" not in values
    assert hp.get("residual") is False, hp.get("residual")
    add_layers = [
        layer.name for layer in model.layers if isinstance(layer, tf.keras.layers.Add)
    ]
    assert not add_layers, add_layers


def _validation_images(count: int = 8) -> tf.Tensor:
    frame = pd.read_csv(_subset_dir() / "val.csv").head(count)
    batches = cnn_scratch_hyperband._make_dataset(
        frame, IMAGES_DIR, batch_size=count, shuffle=False
    )
    return tf.concat([images for images, _ in batches], axis=0)


def _augmenter(strength: str) -> tf.keras.Sequential:
    return tf.keras.Sequential(cnn_scratch_hyperband._build_augmentation(strength))


def test_augmentation_inactive_at_inference() -> None:
    """Augmentation changes images only with training=True; predict is stable."""
    images = _validation_images()
    augmenter = _augmenter("strong")
    inference = augmenter(images, training=False).numpy()
    assert np.array_equal(inference, images.numpy()), "training=False changed the images"
    training = augmenter(images, training=True).numpy()
    assert training.shape == (8, 64, 64, 3), training.shape
    assert not np.array_equal(training, images.numpy()), "training=True left images unchanged"
    low, high = float(training.min()), float(training.max())
    print(f"strong, training=True: values in [{low:.6f}, {high:.6f}]")
    assert low >= -1e-4 and high <= 1 + 1e-4, (low, high)

    model = cnn_scratch_hyperband._build_model(_fixed_hp({"augmentation": "strong"}), 200)
    first = model.predict(images, verbose=0)
    second = model.predict(images, verbose=0)
    assert np.allclose(first, second, atol=1e-6), float(np.abs(first - second).max())

    grid_path = Path(tempfile.mkdtemp(prefix="scratch_cnn_augmentation_")) / "augmentation_grid.png"
    _save_augmentation_grid(images.numpy(), grid_path)
    print(f"augmentation grid: {grid_path}")


def _save_augmentation_grid(images: np.ndarray, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [
        ("original", images),
        ("light", _augmenter("light")(images, training=True).numpy()),
        ("strong", _augmenter("strong")(images, training=True).numpy()),
    ]
    figure, axes = plt.subplots(3, 8, figsize=(12, 5))
    for row, (title, batch) in enumerate(rows):
        for column in range(8):
            axis = axes[row][column]
            axis.imshow(np.clip(batch[column], 0.0, 1.0))
            axis.set_xticks([])
            axis.set_yticks([])
        axes[row][0].set_ylabel(title, rotation=0, ha="right", va="center")
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)


def test_augmentation_adds_no_parameters() -> None:
    """Augmentation layers have no weights."""
    counts = {
        strength: cnn_scratch_hyperband._build_model(
            _fixed_hp({"augmentation": strength}), 200
        ).count_params()
        for strength in ("none", "light", "strong")
    }
    print(f"parameter counts: {counts}")
    assert len(set(counts.values())) == 1, counts


def test_save_load_with_augmentation() -> None:
    """A model with strong augmentation saves and loads like the retrain script does."""
    images = _validation_images()
    for residual in (False, True):
        model = cnn_scratch_hyperband._build_model(
            _fixed_hp({"augmentation": "strong", "residual": residual}), 200
        )
        assert [layer.name for layer in model.layers[1:5]] == [
            "aug_flip", "aug_translation", "aug_zoom", "aug_rotation"
        ], [layer.name for layer in model.layers[:6]]
        path = Path(tempfile.mkdtemp(prefix="scratch_cnn_augmentation_save_")) / "model.keras"
        model.save(path)
        loaded = tf.keras.models.load_model(path, compile=False)
        before = model.predict(images, verbose=0)
        after = loaded.predict(images, verbose=0)
        difference = float(np.abs(before - after).max())
        print(f"residual={residual}: saved/loaded max difference {difference:.2e}")
        assert np.allclose(before, after, atol=1e-5), difference


def _add_layers(model: tf.keras.Model) -> list[str]:
    return [layer.name for layer in model.layers if isinstance(layer, tf.keras.layers.Add)]


def test_residual_structure() -> None:
    """residual=True adds one Add per block (plus 1x1 shortcuts where needed)."""
    models = {
        residual: cnn_scratch_hyperband._build_model(
            _fixed_hp({"conv_blocks": 3, "residual": residual}), 200
        )
        for residual in (False, True)
    }
    on, off = models[True], models[False]
    assert len(_add_layers(on)) == 3, _add_layers(on)
    assert not _add_layers(off), _add_layers(off)
    assert not [layer.name for layer in off.layers if "shortcut" in layer.name]
    shortcuts = [layer.name for layer in on.layers if "shortcut" in layer.name]
    print(
        f"parameters: residual=False {off.count_params():,}, "
        f"residual=True {on.count_params():,}"
    )
    print(f"Add layers: {_add_layers(on)}")
    print(f"shortcut layers: {shortcuts}")
    assert on.count_params() > off.count_params()


def test_extreme_config_builds() -> None:
    """The largest configuration builds and gives (2, 200) probabilities."""
    model = cnn_scratch_hyperband._build_model(_fixed_hp({
        "conv_blocks": 4, "base_filters": 64, "kernel_size": 5, "residual": True,
        "dense_layers": 3, "dense_units": 512, "augmentation": "strong",
        "label_smoothing": 0.1,
    }), 200)
    output = model.predict(_validation_images(2), verbose=0)
    print(f"extreme configuration: {model.count_params():,} parameters, output {output.shape}")
    assert output.shape == (2, 200), output.shape


def test_search_space_sweep() -> None:
    """30 random configurations of the full search space build and run."""
    import random

    import keras_tuner as kt

    space_hp = kt.HyperParameters()
    cnn_scratch_hyperband._build_model(space_hp, 200)
    space = list(space_hp.space)
    for parameter in space:
        config = parameter.get_config()
        detail = {
            key: config[key]
            for key in ("values", "min_value", "max_value", "step", "sampling")
            if config.get(key) is not None
        }
        print(f"  {parameter.name:20} {type(parameter).__name__:8} {detail}")
    print("  batch_size           Choice   {'values': [16, 32, 64]} (set in HyperModel.fit, not in the model)")

    rng = random.Random(SEED)
    images = np.zeros((2, 64, 64, 3), dtype=np.float32)
    counts = []
    for _ in range(30):
        values = {p.name: p.random_sample(seed=rng.randint(0, 2**31 - 1)) for p in space}
        tf.keras.backend.clear_session()
        model = cnn_scratch_hyperband._build_model(_fixed_hp(values), 200)
        output = model(images, training=False)
        assert tuple(output.shape) == (2, 200), (values, output.shape)
        counts.append(model.count_params())
    print(
        f"30 models: parameters min {min(counts):,}, median {int(np.median(counts)):,}, "
        f"max {max(counts):,}"
    )


def test_resume() -> None:
    """A finished search resumes without retraining; flag misuse raises."""
    output_dir = _hyperband_dir()
    before = pd.read_csv(output_dir / "trials.csv")
    first_best = json.loads(
        (output_dir / "best_trial_summary.json").read_text(encoding="utf-8")
    )
    for key in ("max_epochs", "hyperband_iterations", "seed"):
        assert key in first_best, f"best_trial_summary.json has no {key}"
    assert (first_best["max_epochs"], first_best["hyperband_iterations"], first_best["seed"]) == (3, 1, SEED)

    start = time.time()
    result = cnn_scratch_hyperband.run_hyperband(
        split_dir=_subset_dir(), images_dir=IMAGES_DIR, output_dir=output_dir,
        max_epochs=3, resume=True,
    )
    seconds = time.time() - start
    after = pd.read_csv(output_dir / "trials.csv")
    print(
        f"resume took {seconds:.1f}s; trials before {len(before)}, after {len(after)}; "
        f"best trial {first_best['best_trial_id']} -> {result['summary']['best_trial_id']}"
    )
    assert result["summary"]["best_trial_id"] == first_best["best_trial_id"]
    # keras_tuner lists reloaded trials in a different order, so compare by trial_id.
    def by_trial(frame: pd.DataFrame) -> pd.DataFrame:
        return frame[["trial_id", "score"]].sort_values("trial_id").reset_index(drop=True)

    assert by_trial(before).equals(by_trial(after)), (by_trial(before), by_trial(after))
    assert seconds < 60, f"resume took {seconds:.1f}s, so it probably retrained"

    try:
        cnn_scratch_hyperband.run_hyperband(
            split_dir=_subset_dir(), images_dir=IMAGES_DIR, output_dir=output_dir,
            max_epochs=3,
        )
    except FileExistsError:
        print("non-empty folder without resume/overwrite raised FileExistsError")
    else:
        raise AssertionError("non-empty folder did not raise FileExistsError")
    try:
        cnn_scratch_hyperband.run_hyperband(
            split_dir=_subset_dir(), images_dir=IMAGES_DIR, output_dir=output_dir,
            max_epochs=3, resume=True, overwrite=True,
        )
    except ValueError:
        print("resume=True with overwrite=True raised ValueError")
    else:
        raise AssertionError("resume with overwrite did not raise ValueError")


TIME_CHECK_MODELS = {
    "smallest": ({
        "conv_blocks": 2, "base_filters": 32, "kernel_size": 3, "residual": False,
        "augmentation": "none", "label_smoothing": 0.0, "dense_layers": 1,
        "dense_units": 64,
    }, 64),
    "largest": ({
        "conv_blocks": 4, "base_filters": 64, "kernel_size": 5, "residual": True,
        "augmentation": "strong", "label_smoothing": 0.1, "dense_layers": 3,
        "dense_units": 512,
    }, 16),
}
EPOCHS_PER_ITERATION = 75  # max_epochs=9, factor=3, measured in P1


class _EpochTimer(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs: Any = None) -> None:
        self.seconds: list[float] = []

    def on_epoch_begin(self, epoch: int, logs: Any = None) -> None:
        self._start = time.perf_counter()

    def on_epoch_end(self, epoch: int, logs: Any = None) -> None:
        self.seconds.append(time.perf_counter() - self._start)


def time_check(split_dir: Path = SPLITS_DIR) -> None:
    """Time 2 epochs of the smallest and largest model on the full train/val splits."""
    import math

    train, validation, num_classes = cnn_scratch_hyperband._load_splits(split_dir, IMAGES_DIR)
    print(f"time check on {len(train):,} training and {len(validation):,} validation images")
    per_epoch = {}
    for name, (values, batch_size) in TIME_CHECK_MODELS.items():
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)
        # Fresh caches per model, so epoch 1 includes decoding for both.
        train_ds = cnn_scratch_hyperband._make_dataset(train, IMAGES_DIR, batch_size, shuffle=True)
        val_ds = cnn_scratch_hyperband._make_dataset(validation, IMAGES_DIR, batch_size, shuffle=False)
        model = cnn_scratch_hyperband._build_model(_fixed_hp(values), num_classes)
        timer = _EpochTimer()
        model.fit(train_ds, validation_data=val_ds, epochs=2, callbacks=[timer], verbose=2)
        steps = math.ceil(len(train) / batch_size)
        per_epoch[name] = timer.seconds[1]
        print(
            f"{name}: {model.count_params():,} parameters, batch {batch_size}, {steps} steps/epoch; "
            f"epoch 1 (with decoding) {timer.seconds[0]:.1f}s, epoch 2 (cached) {timer.seconds[1]:.1f}s"
        )
        del model, train_ds, val_ds
    for iterations in (1, 2, 3):
        epochs = EPOCHS_PER_ITERATION * iterations
        estimates = ", ".join(
            f"{name} {epochs * seconds / 3600:.1f} h" for name, seconds in per_epoch.items()
        )
        print(f"hyperband_iterations={iterations} (max_epochs=9, {epochs} epochs): {estimates}")


TESTS: list[tuple[str, Callable[[], None]]] = [
    ("test_pipeline_end_to_end", test_pipeline_end_to_end),
    ("test_saved_model_loads", test_saved_model_loads),
    ("test_dataset_pixels_match_direct_decode", test_dataset_pixels_match_direct_decode),
    ("test_dataset_shuffle", test_dataset_shuffle),
    ("test_cache_is_used", test_cache_is_used),
    ("test_retrain_runs", test_retrain_runs),
    ("test_retrain_override_and_errors", test_retrain_override_and_errors),
    ("test_variations_validation_untouched", test_variations_validation_untouched),
    ("test_blur_noise_train_only", test_blur_noise_train_only),
    ("test_oversampling_counts", test_oversampling_counts),
    ("test_black_white_train_grayscale", test_black_white_train_grayscale),
    ("test_save_variation_examples", test_save_variation_examples),
    ("test_train_and_evaluate_refactor", test_train_and_evaluate_refactor),
    ("test_run_variations_end_to_end", test_run_variations_end_to_end),
    ("test_baseline_from_and_skip_finished", test_baseline_from_and_skip_finished),
    ("test_macro_f1_matches_sklearn", test_macro_f1_matches_sklearn),
    ("test_label_smoothing_loss", test_label_smoothing_loss),
    ("test_label_smoothing_in_model", test_label_smoothing_in_model),
    ("test_old_summary_still_builds", test_old_summary_still_builds),
    ("test_augmentation_inactive_at_inference", test_augmentation_inactive_at_inference),
    ("test_augmentation_adds_no_parameters", test_augmentation_adds_no_parameters),
    ("test_save_load_with_augmentation", test_save_load_with_augmentation),
    ("test_residual_structure", test_residual_structure),
    ("test_extreme_config_builds", test_extreme_config_builds),
    ("test_search_space_sweep", test_search_space_sweep),
    ("test_resume", test_resume),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", nargs="+", metavar="NAME", help="run only these tests (default: all)"
    )
    parser.add_argument(
        "--time-check",
        action="store_true",
        help=(
            "time 2 epochs of the smallest and largest model on the FULL train/val "
            "splits and estimate Hyperband run times (for Colab; not run by default). "
            "Alone it runs only the time check; with --only it runs those tests first"
        ),
    )
    args = parser.parse_args()

    tests = TESTS
    if args.only:
        known = [name for name, _ in TESTS]
        unknown = [name for name in args.only if name not in known]
        if unknown:
            parser.error(f"unknown tests {unknown}; choose from {known}")
        tests = [(name, test) for name, test in TESTS if name in args.only]
    if args.time_check:
        tests = (tests if args.only else []) + [("time_check", time_check)]

    failed = []
    for name, test in tests:
        start = time.time()
        try:
            test()
            status = "PASS"
        except Exception as error:  # report every failure, then continue
            traceback.print_exc()
            status = f"FAIL ({type(error).__name__}: {error})"
            failed.append(name)
        print(f"{status:4} {name} {time.time() - start:.1f}s", flush=True)

    print(f"{len(tests) - len(failed)}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
