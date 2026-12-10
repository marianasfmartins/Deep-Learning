"""CPU smoke and unit tests for cnn_scratch_resnet.py.

Subsets of train/val are written to temp folders WITHOUT test.csv, so any
attempt to read the test split would fail. Nothing under splits/ or
preprocessed_data/ is modified.

    python smoke_test_scratch_resnet.py
    python smoke_test_scratch_resnet.py --only test_logit_adjustment test_tta
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
import keras

import cnn_scratch_resnet as R
from cnn_scratch_hyperband import _load_splits, _make_base_dataset

BASE = Path(__file__).resolve().parent
SPLITS_DIR = BASE / "splits"
IMAGES_DIR = BASE / "preprocessed_data" / "images"
SEED = 42
OUTPUT_FILES = (
    R.BEST_MODEL, "history.csv", "learning_curves.png", "model_summary.txt",
    "per_class_val_f1.csv", "summary.json", "run_config.json",
)


def make_subset(train_per_class: int, val_per_class: int) -> Path:
    subset = Path(tempfile.mkdtemp(prefix="resnet_subset_"))
    for name, per_class in (("train", train_per_class), ("val", val_per_class)):
        frame = pd.read_csv(SPLITS_DIR / f"{name}.csv")
        frame.groupby("label").sample(n=per_class, random_state=SEED).to_csv(
            subset / f"{name}.csv", index=False
        )
    shutil.copyfile(SPLITS_DIR / "classes.csv", subset / "classes.csv")
    assert not (subset / "test.csv").exists()
    return subset


# ---- (b) architecture -------------------------------------------------------

def test_model_shapes_and_params() -> None:
    model = R.build_resnet18(200)
    sizes = R.feature_map_sizes(model)
    params = model.count_params()
    print(f"  feature maps {sizes}, parameters {params:,}")
    assert sizes == {
        "stem_pool": 32, "stage1_block2_out": 32, "stage2_block2_out": 16,
        "stage3_block2_out": 8, "stage4_block2_out": 4,
    }, sizes
    assert 11.1e6 < params < 11.35e6, params
    assert model.output.shape[-1] == 200
    assert model.get_layer("logits").dtype_policy.compute_dtype == "float32"
    projections = [layer.name for layer in model.layers if "_proj_conv" in layer.name]
    assert projections == [f"stage{s}_block1_proj_conv" for s in (2, 3, 4)], projections
    assert not any(isinstance(layer, keras.layers.Dropout) for layer in model.layers)
    assert any(l.name == "dropout" for l in R.build_resnet18(200, dropout=0.2).layers)
    half = R.build_resnet18(200, width_mult=0.5)
    assert half.get_layer("stage4_block2_b_conv").filters == 256


def test_weight_decay_exclusion() -> None:
    model = R.build_resnet18(10, width_mult=0.25)
    excluded = R.no_decay_variables(model)
    bn = [l for l in model.layers if isinstance(l, keras.layers.BatchNormalization)]
    assert len(excluded) == 2 * len(bn) + 1  # gamma/beta per BN + the Dense bias
    optimizer = keras.optimizers.SGD(0.1, weight_decay=0.5)
    optimizer.exclude_from_weight_decay(var_list=excluded)
    optimizer.build(model.trainable_variables)
    decayed = [v for v in model.trainable_variables if optimizer._use_weight_decay(v)]
    names = {v.path.rsplit("/", 1)[-1] for v in decayed}
    assert names == {"kernel"}, names
    assert len(decayed) == len(model.trainable_variables) - len(excluded)


def test_schedule() -> None:
    schedule = R.make_schedule(0.1, steps_per_epoch=10, epochs=20, warmup_epochs=5)
    lr = lambda step: float(schedule(step))  # noqa: E731
    assert lr(0) == 0.0 and abs(lr(25) - 0.05) < 1e-7 and abs(lr(50) - 0.1) < 1e-7
    assert abs(lr(125) - 0.05) < 1e-6 and lr(200) < 1e-9
    assert all(lr(s) >= lr(s + 1) for s in range(50, 200))


# ---- augmentation and isolation of validation -------------------------------

def test_randaugment_per_image() -> None:
    augment = R.make_rand_augment(0.5)
    assert R.make_rand_augment(0) is None
    # Keras' own layer draws one op pair per call, i.e. per batch.
    batched = augment.keras_layer.get_random_transformation(
        tf.zeros((64, 64, 64, 3)), training=True
    )
    assert tuple(batched["layer_idxes"].shape) == (2,)
    # Ours draws a pair per image inside the tf.data map, new ones every epoch.
    per_image = tf.data.Dataset.from_tensors(tf.zeros((64, 64, 3))).repeat(64).map(
        lambda x: augment.sample_ops()
    )
    epochs = [[tuple(ops.numpy()) for ops in per_image] for _ in range(2)]
    print(f"  Keras batched call: op shape {tuple(batched['layer_idxes'].shape)} "
          f"(one pair per batch); per image: {len(set(epochs[0]))} distinct pairs "
          f"of 64 images, epochs differ: {epochs[0] != epochs[1]}")
    assert len(set(epochs[0])) > 20 and epochs[0] != epochs[1]
    assert augment.op_names[-1] == "equalization" and len(augment.ops) == 11
    # Same image, 32 passes -> different outputs; output stays a 64x64x3 float image.
    rng = np.random.default_rng(0)
    image = tf.constant(rng.integers(0, 256, (64, 64, 3)).astype("float32"))
    outs = [o.numpy() for o in tf.data.Dataset.from_tensors(image).repeat(32).map(augment)]
    assert len({o.round(2).tobytes() for o in outs}) > 16
    assert all(o.shape == (64, 64, 3) and o.dtype == np.float32 for o in outs)


def test_fast_equalization_matches_keras() -> None:
    slow = keras.layers.Equalization(value_range=(0, 255))
    fast = R.FastEqualization(value_range=(0, 255))
    rng = np.random.default_rng(1)
    for _ in range(6):
        image = (rng.beta(2, 5, (64, 64, 3)) * 200 + 20).round().astype("float32")
        a = slow(image, training=True).numpy()
        b = fast(image, training=True).numpy()
        assert np.array_equal(a, b) and not np.array_equal(a, image)
    flat = np.full((64, 64, 3), 77.0, dtype="float32")  # single bin -> unchanged
    assert np.array_equal(fast(flat, training=True).numpy(), flat)


def test_validation_never_augmented() -> None:
    subset = make_subset(1, 1)
    train, validation, num_classes = _load_splits(subset, IMAGES_DIR)
    val_base = _make_base_dataset(validation, IMAGES_DIR)
    raw = np.concatenate([x.numpy() for x, _ in val_base.batch(256)]).astype(np.float32)
    for epoch in range(2):
        images = np.concatenate(
            [x.numpy() for x, _ in R.make_eval_dataset(val_base, 64, num_classes)]
        )
        assert np.array_equal(images, raw), "validation images changed"
    flipped = np.concatenate(
        [x.numpy() for x, _ in R.make_eval_dataset(val_base, 64, num_classes, flip=True)]
    )
    assert np.array_equal(flipped, raw[:, :, ::-1, :])
    labels = np.concatenate(
        [y.numpy() for _, y in R.make_eval_dataset(val_base, 64, num_classes)]
    )
    assert np.array_equal(labels.argmax(1), validation["label"].to_numpy())
    assert set(np.unique(labels)) == {0.0, 1.0}, "validation labels were mixed"
    # The training pipeline does change images and (with mixing) labels.
    train_base = _make_base_dataset(train, IMAGES_DIR)
    train_ds = R.make_train_dataset(train_base, len(train), 50, num_classes, 0.5, "both", 1.0)
    x, y = next(iter(train_ds))
    assert y.shape == (50, num_classes) and np.allclose(y.numpy().sum(1), 1.0, atol=1e-5)
    assert (y.numpy().max(1) < 0.999).any(), "mix-prob 1.0 left every label one-hot"
    source = Path(R.__file__).read_text(encoding="utf-8")
    assert "test.csv" not in source and "make_train_dataset(val" not in source
    shutil.rmtree(subset)


def test_mixing_under_mixed_precision() -> None:
    """With a global mixed_float16 policy (GPU runs), MixUp/CutMix used to get
    float16 inputs and crash ("Input 'y' of 'Mul' Op has type float16 ...")."""
    subset = make_subset(1, 1)
    train, _, num_classes = _load_splits(subset, IMAGES_DIR)
    train_base = _make_base_dataset(train, IMAGES_DIR)
    previous = keras.mixed_precision.global_policy().name
    keras.mixed_precision.set_global_policy("mixed_float16")
    try:
        # "both" is the reported case; mixup/cutmix alone cover each layer for sure.
        for mix in ("both", "mixup", "cutmix"):
            dataset = R.make_train_dataset(
                train_base, len(train), 64, num_classes, 0.5, mix, mix_prob=1.0
            )
            x, y = next(iter(dataset))
            assert x.dtype == tf.float32 and y.dtype == tf.float32, (mix, x.dtype, y.dtype)
            assert x.shape == (64, R.IMAGE_SIZE, R.IMAGE_SIZE, 3) and y.shape == (64, num_classes)
            sums = y.numpy().sum(axis=1)
            assert np.allclose(sums, 1.0, atol=1e-5), (mix, sums.min(), sums.max())
            assert (y.numpy().max(axis=1) < 0.999).any(), f"{mix}: no label was mixed"
            print(f"  {mix}: images {x.dtype.name}, labels {y.dtype.name}, "
                  f"row sums {sums.min():.6f}..{sums.max():.6f}")
    finally:
        keras.mixed_precision.set_global_policy(previous)
    shutil.rmtree(subset)


# ---- (d) unit tests for TTA and logit adjustment ----------------------------

def test_tta() -> None:
    logits = np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    flipped = np.array([[0.0, 2.0, 0.0], [0.0, 1.0, 0.0]])
    scores = R.tta_scores(logits, flipped)
    expected = 0.5 * (R.softmax(logits) + R.softmax(flipped))
    assert np.allclose(np.exp(scores), expected)
    assert np.allclose(np.exp(scores).sum(1), 1.0)
    # Same logits for both views -> TTA equals the plain log-softmax.
    assert np.allclose(R.tta_scores(logits, logits), np.log(R.softmax(logits)))
    # Row 0 is a tie between classes 0 and 1 after averaging.
    assert np.isclose(scores[0, 0], scores[0, 1])
    # Shift invariance of softmax carries over.
    assert np.allclose(R.tta_scores(logits + 7.0, flipped - 3.0), scores)
    big = R.tta_scores(np.array([[1000.0, 0.0]]), np.array([[0.0, 1000.0]]))
    assert np.all(np.isfinite(big))


def test_logit_adjustment() -> None:
    log_prior = np.log(np.array([0.7, 0.2, 0.1]))
    logits = np.array([[1.0, 0.8, 0.5]])
    assert np.array_equal(R.adjust_logits(logits, log_prior, 0.0), logits)
    adjusted = R.adjust_logits(logits, log_prior, 1.0)
    assert np.allclose(adjusted, logits - log_prior)
    assert adjusted.argmax() == 2  # rare class wins once the prior is removed
    # Uniform prior: any tau leaves the argmax unchanged.
    uniform = np.log(np.full(3, 1 / 3))
    assert R.adjust_logits(logits, uniform, 2.0).argmax() == logits.argmax()

    # choose_tau: a biased model that over-predicts class 0 needs tau > 0.
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1, 2], [70, 20, 10])
    scores = np.eye(3)[labels] * 1.0 + rng.normal(0, 0.6, (100, 3))
    scores[:, 0] += 1.0  # bias toward the head class
    prior = np.log(np.bincount(labels) / len(labels))
    tau, sweep = R.choose_tau(scores, labels, prior, 3)
    assert [row["tau"] for row in sweep] == list(R.TAUS)
    assert tau > 0 and sweep[[r["tau"] for r in sweep].index(tau)]["macro_f1"] == max(
        r["macro_f1"] for r in sweep
    )
    # Ties go to the smallest tau: perfect scores -> tau 0.
    tau0, _ = R.choose_tau(np.eye(3)[labels] * 50, labels, prior, 3)
    assert tau0 == 0.0

    # macro F1 / per-class helpers against a hand computation.
    y, p = np.array([0, 0, 1, 2]), np.array([0, 1, 1, 1])
    table = R.per_class_scores(y, p, 3)
    # class 0: tp 1, support 2, predicted 1 -> 2/3; class 1: tp 1, support 1,
    # predicted 3 -> 1/2; class 2: never predicted -> 0.
    assert np.allclose(table["f1"], [2 / 3, 1 / 2, 0.0])
    assert np.allclose(table["precision"], [1.0, 1 / 3, 0.0])
    assert np.allclose(table["recall"], [0.5, 1.0, 0.0])
    assert np.isclose(R.macro_f1(y, p, 3), 7 / 18)

    # posthoc_evaluation reports four combos and marks the choice as validation-based.
    report = R.posthoc_evaluation(scores, scores[:, ::-1], labels, labels, 3)
    assert set(report["combinations"]) == {"plain", "tta", "adjusted", "tta_adjusted"}
    assert report["chosen"]["chosen_on"] == "validation"
    best = max(r["macro_f1"] for r in report["combinations"].values())
    assert report["combinations"][report["chosen"]["setting"]]["macro_f1"] == best
    assert report["combinations"]["plain"]["tau"] == 0.0


# ---- (a) end-to-end smoke run and (e) resume --------------------------------

def _cli(output_dir: Path, subset: Path, *extra: str) -> list[str]:
    return [
        sys.executable, str(BASE / "cnn_scratch_resnet.py"),
        "--output-dir", str(output_dir), "--split-dir", str(subset),
        "--no-mixed-precision", *extra,
    ]


def test_smoke_run() -> None:
    subset = make_subset(10, 5)  # 2,000 train / 1,000 validation images
    out = Path(tempfile.mkdtemp(prefix="resnet_smoke_")) / "run"
    command = _cli(out, subset, "--epochs", "2", "--warmup-epochs", "1",
                   "--batch-size", "32", "--randaug", "0.5", "--mix", "none")
    print("  " + " ".join(command[1:]), flush=True)
    subprocess.run(command, check=True, cwd=BASE)
    missing = [name for name in OUTPUT_FILES if not (out / name).is_file()]
    assert not missing, missing
    assert not (out / R.BACKUP_DIR).exists(), "backup should be removed after training"
    history = pd.read_csv(out / "history.csv")
    summary = json.loads((out / "summary.json").read_text())
    print(f"  loss per epoch {history['loss'].round(4).tolist()}, "
          f"val loss {history['val_loss'].round(4).tolist()}")
    assert len(history) == 2 and history["loss"].iloc[1] < history["loss"].iloc[0]
    assert summary["data"]["train_rows"] == 2000 and summary["data"]["validation_rows"] == 1000
    assert set(summary["validation"]) == {"plain", "tta", "adjusted", "tta_adjusted"}
    assert summary["posthoc"]["chosen"]["chosen_on"] == "validation"
    assert summary["training"]["checkpoint_matches_history"]
    assert len(pd.read_csv(out / "per_class_val_f1.csv")) == 200
    print(f"  {summary['training']['train_images_per_sec_mean']:.0f} train images/sec on CPU; "
          f"output in {out}")
    shutil.rmtree(subset)


def test_mixing_run() -> None:
    """One short epoch with --mix both and dropout, to exercise those paths in fit."""
    subset = make_subset(2, 1)
    out = Path(tempfile.mkdtemp(prefix="resnet_mix_")) / "run"
    subprocess.run(
        _cli(out, subset, "--epochs", "2", "--warmup-epochs", "1", "--batch-size", "32",
             "--mix", "both", "--mix-prob", "1.0", "--dropout", "0.2",
             "--width-mult", "0.25"),
        check=True, cwd=BASE,
    )
    assert (out / "summary.json").is_file()
    shutil.rmtree(subset)
    shutil.rmtree(out.parent)


def test_resume() -> None:
    subset = make_subset(2, 1)
    out = Path(tempfile.mkdtemp(prefix="resnet_resume_")) / "run"
    command = _cli(out, subset, "--epochs", "2", "--warmup-epochs", "1",
                   "--batch-size", "32", "--width-mult", "0.25")
    meta = out / R.BACKUP_DIR / "training_metadata.json"
    process = subprocess.Popen(command, cwd=BASE)
    deadline = time.time() + 900
    while time.time() < deadline and process.poll() is None:
        if meta.is_file() and json.loads(meta.read_text() or "{}").get("epoch", 0) >= 1:
            break
        time.sleep(0.2)
    assert process.poll() is None, "run finished before it could be interrupted"
    process.kill()  # simulate a Colab disconnect right after epoch 1
    process.wait()
    first = pd.read_csv(out / "history.csv")
    print(f"  killed after {len(first)} epoch(s); rerunning the same command", flush=True)
    assert len(first) == 1 and not (out / "summary.json").exists()

    result = subprocess.run(command, cwd=BASE, capture_output=True, text=True)
    print(result.stdout[-1500:])
    assert result.returncode == 0, result.stderr[-3000:]
    assert "Resuming from the backup after epoch 1" in result.stdout
    assert "Epoch 2/2" in result.stdout and "Epoch 1/2" not in result.stdout
    history = pd.read_csv(out / "history.csv")
    assert history["epoch"].tolist() == [0, 1], history["epoch"].tolist()
    # Epoch 1 ends at the warmup peak; epoch 2 must end at lr 0, which only
    # happens if the optimizer step counter was restored with the weights.
    assert abs(history["lr"].iloc[0] - 0.1) < 1e-6, history["lr"].tolist()
    assert history["lr"].iloc[1] < 1e-9, history["lr"].tolist()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["training"]["resumed"] and summary["training"]["epochs_run"] == 2
    # A rerun of a finished run is refused instead of overwriting it.
    again = subprocess.run(command, cwd=BASE, capture_output=True, text=True)
    assert again.returncode != 0 and "finished run" in again.stderr
    shutil.rmtree(subset)
    shutil.rmtree(out.parent)


def test_resume_bookkeeping() -> None:
    """History rows written after the last backup are trimmed; bad states refused."""
    out = Path(tempfile.mkdtemp(prefix="resnet_state_"))
    config = {key: 1 for key in R.RESUME_KEYS} | {"epochs": 5}
    assert R._prepare_output_dir(out, config)["mode"] == "fresh"
    pd.DataFrame({"epoch": [0, 1], "val_macro_f1": [0.1, 0.3]}).to_csv(
        out / "history.csv", index=False
    )
    (out / R.BACKUP_DIR).mkdir()
    (out / R.BACKUP_DIR / "training_metadata.json").write_text('{"epoch": 1, "batch": 0}')
    state = R._prepare_output_dir(out, config)
    assert state == {"mode": "resume", "epochs_done": 1, "best_so_far": 0.1}, state
    assert len(pd.read_csv(out / "history.csv")) == 1
    try:
        R._prepare_output_dir(out, config | {"lr": 2})
        raise AssertionError("changed settings were accepted")
    except ValueError as error:
        assert "different settings" in str(error)
    shutil.rmtree(out / R.BACKUP_DIR)  # no backup + partial history -> refuse
    try:
        R._prepare_output_dir(out, config)
        raise AssertionError("partial history without a backup was accepted")
    except RuntimeError:
        pass
    shutil.rmtree(out)


TESTS = [
    ("test_resume_bookkeeping", test_resume_bookkeeping),
    ("test_model_shapes_and_params", test_model_shapes_and_params),
    ("test_weight_decay_exclusion", test_weight_decay_exclusion),
    ("test_schedule", test_schedule),
    ("test_randaugment_per_image", test_randaugment_per_image),
    ("test_fast_equalization_matches_keras", test_fast_equalization_matches_keras),
    ("test_validation_never_augmented", test_validation_never_augmented),
    ("test_mixing_under_mixed_precision", test_mixing_under_mixed_precision),
    ("test_tta", test_tta),
    ("test_logit_adjustment", test_logit_adjustment),
    ("test_smoke_run", test_smoke_run),
    ("test_mixing_run", test_mixing_run),
    ("test_resume", test_resume),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", metavar="NAME")
    args = parser.parse_args()
    tests = TESTS
    if args.only:
        known = [name for name, _ in TESTS]
        unknown = [name for name in args.only if name not in known]
        if unknown:
            parser.error(f"unknown tests {unknown}; choose from {known}")
        tests = [(name, test) for name, test in TESTS if name in args.only]
    failed = []
    for name, test in tests:
        start = time.time()
        try:
            test()
            status = "PASS"
        except Exception as error:
            traceback.print_exc()
            status = f"FAIL ({type(error).__name__}: {error})"
            failed.append(name)
        print(f"{status:4} {name} {time.time() - start:.1f}s", flush=True)
    print(f"{len(tests) - len(failed)}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
