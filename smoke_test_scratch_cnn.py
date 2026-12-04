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
    for key in ("loss", "accuracy", "macro_f1"):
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


TESTS: list[tuple[str, Callable[[], None]]] = [
    ("test_pipeline_end_to_end", test_pipeline_end_to_end),
    ("test_saved_model_loads", test_saved_model_loads),
    ("test_dataset_pixels_match_direct_decode", test_dataset_pixels_match_direct_decode),
    ("test_dataset_shuffle", test_dataset_shuffle),
    ("test_cache_is_used", test_cache_is_used),
    ("test_retrain_runs", test_retrain_runs),
    ("test_retrain_override_and_errors", test_retrain_override_and_errors),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="run only the test with this name")
    args = parser.parse_args()

    tests = TESTS
    if args.only:
        tests = [(name, test) for name, test in TESTS if name == args.only]
        if not tests:
            parser.error(f"unknown test {args.only}; choose from {[n for n, _ in TESTS]}")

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
