"""CPU tests for the searched-CNN ablation flags of cnn_scratch_resnet.py
(--arch, --head, --aug, --recipe, --cnn-summary, --plain-only) and for
compare_runs.py.

Subsets of train/val go to temp folders WITHOUT test.csv; splits/ and
preprocessed_data/ are only read.

    python smoke_test_scratch_resnet_steps.py
    python smoke_test_scratch_resnet_steps.py --only test_step_runs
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
import compare_runs
from cnn_scratch_hyperband import _build_model, _load_splits, _make_base_dataset

BASE = Path(__file__).resolve().parent
SPLITS_DIR = BASE / "splits"
IMAGES_DIR = BASE / "preprocessed_data" / "images"
SEED = 42
STEPS = {  # the four ablation steps (Step 4 = the existing ResNet-18 Run A)
    "step0": ["--arch", "searched_cnn", "--head", "flatten_dense", "--aug", "none", "--recipe", "old"],
    "step1": ["--arch", "searched_cnn", "--head", "flatten_dense", "--aug", "none", "--recipe", "new"],
    "step2": ["--arch", "searched_cnn", "--head", "gap", "--aug", "none", "--recipe", "new"],
    "step3": ["--arch", "searched_cnn", "--head", "gap", "--aug", "full", "--recipe", "new"],
}
STATE: dict = {}


def make_subset(train_per_class: int, val_per_class: int) -> Path:
    subset = Path(tempfile.mkdtemp(prefix="steps_subset_"))
    for name, per_class in (("train", train_per_class), ("val", val_per_class)):
        frame = pd.read_csv(SPLITS_DIR / f"{name}.csv")
        frame.groupby("label").sample(n=per_class, random_state=SEED).to_csv(
            subset / f"{name}.csv", index=False
        )
    shutil.copyfile(SPLITS_DIR / "classes.csv", subset / "classes.csv")
    return subset


def _subset() -> Path:
    if "subset" not in STATE:
        STATE["subset"] = make_subset(2, 1)
    return STATE["subset"]


def _original_model(hyperparameters: dict) -> keras.Model:
    import keras_tuner as kt
    hp = kt.HyperParameters()
    for name, value in hyperparameters.items():
        hp.Fixed(name, value)
    return _build_model(hp, 200)


# ---- (a) parameter counts and "exactly our model" ---------------------------

def test_searched_cnn_params() -> None:
    hp = R.load_cnn_hyperparameters()
    flat, _ = R.build_searched_cnn(200, hp, "flatten_dense")
    gap, _ = R.build_searched_cnn(200, hp, "gap")
    dense = {m.name: [l for l in R._all_layers(m) if l.name == "dense_1"][0] for m in (flat, gap)}
    print(f"  flatten_dense {flat.count_params():,} (Flatten->Dense 512: "
          f"{dense[flat.name].count_params():,}); gap {gap.count_params():,} "
          f"(GAP->Dense 512: {dense[gap.name].count_params():,})")
    assert flat.count_params() == 4_588_264, flat.count_params()
    assert dense[flat.name].count_params() == 8 * 8 * 128 * 512 + 512 == 4_194_816
    assert gap.count_params() < flat.count_params() / 9
    assert dense[gap.name].count_params() == 128 * 512 + 512

    # Same layers, names and weight shapes as _build_model's model; only the
    # input rescale is added and the softmax output becomes linear logits.
    original = _original_model(hp)
    assert original.count_params() == flat.count_params()
    shapes = lambda m: sorted(  # noqa: E731
        (v.path.split("/")[-2].replace("class_probabilities", "logits"), tuple(v.shape))
        for v in m.weights
    )
    assert shapes(original) == shapes(flat)
    assert original.layers[-1].activation.__name__ == "softmax"
    assert flat.get_layer("logits").activation.__name__ == "linear"
    assert flat.get_layer("logits").dtype_policy.compute_dtype == "float32"
    pools = [l.name for l in R._all_layers(gap) if "pool" in l.name]
    assert pools == ["block_1_average_pool", "block_2_average_pool",
                     "block_3_average_pool", "global_average_pool"], pools
    dropouts = [l.rate for l in R._all_layers(flat) if isinstance(l, keras.layers.Dropout)]
    assert dropouts == [0.3] * 4, dropouts  # 3 conv blocks + the Dense block

    # Same function as the original when the weights are equal: softmax(logits) = probs.
    flat.get_layer("searched_cnn_body").set_weights(
        keras.Model(original.input, original.get_layer("flatten").input).get_weights()
    )
    for name in ("dense_1", "dense_1_bn"):
        [l for l in R._all_layers(flat) if l.name == name][0].set_weights(
            original.get_layer(name).get_weights())
    flat.get_layer("logits").set_weights(original.get_layer("class_probabilities").get_weights())
    x = np.random.default_rng(0).integers(0, 256, (4, 64, 64, 3)).astype("float32")
    probs = original(x / 255.0, training=False).numpy()
    ours = tf.nn.softmax(flat(x, training=False)).numpy()
    assert np.allclose(probs, ours, atol=1e-5), np.abs(probs - ours).max()


# ---- (c) L2 present with the old recipe, removed with the new one -----------

def test_l2_by_recipe() -> None:
    hp = R.load_cnn_hyperparameters()
    for head in R.HEADS:
        with_l2, optimizer = R.build_searched_cnn(200, hp, head, keep_l2=True)
        without, _ = R.build_searched_cnn(200, hp, head, keep_l2=False)
        names = sorted(v.path.split("/")[-2] for v in R.regularized_variables(with_l2))
        assert names == sorted(["block_1_conv_1", "block_1_conv_2", "block_2_conv_1",
                                "block_2_conv_2", "block_3_conv_1", "block_3_conv_2",
                                "dense_1"]), names
        assert len(with_l2.losses) == 7 and abs(with_l2.losses[0].numpy()) > 0
        assert R.regularized_variables(without) == [] and without.losses == []
        assert without.count_params() == with_l2.count_params()
        assert isinstance(optimizer, keras.optimizers.Adam)
        assert np.isclose(float(optimizer.learning_rate), 8.33e-4)
    # The runs record it too (filled in by test_step_runs).
    for step, expected in (("step0", 7), ("step1", 0), ("step2", 0), ("step3", 0)):
        if step in STATE.get("runs", {}):
            summary = json.loads((STATE["runs"][step] / "summary.json").read_text())
            assert summary["model"]["l2_regularized_variables"] == expected, step


def test_weight_decay_covers_nested_body() -> None:
    model, _ = R.build_searched_cnn(200, R.load_cnn_hyperparameters(), "gap", keep_l2=False)
    excluded = R.no_decay_variables(model)
    kinds = {v.path.split("/")[-1] for v in excluded}
    assert kinds == {"gamma", "beta", "bias"}, kinds
    n_bn = sum(isinstance(l, keras.layers.BatchNormalization) for l in R._all_layers(model))
    n_bias = sum(getattr(l, "bias", None) is not None for l in R._all_layers(model)
                 if not isinstance(l, keras.layers.BatchNormalization))
    assert len(excluded) == 2 * n_bn + n_bias == 2 * 7 + 8


# ---- --aug modes --------------------------------------------------------------

def test_aug_modes() -> None:
    subset = _subset()
    train, _, num_classes = _load_splits(subset, IMAGES_DIR)
    base = _make_base_dataset(train, IMAGES_DIR)
    raw = np.concatenate([x.numpy() for x, _ in base.batch(512)]).astype(np.float32)
    key = lambda img: img.tobytes()  # noqa: E731
    raw_keys = {key(img) for img in raw}
    mirror_keys = {key(img[:, ::-1]) for img in raw}

    def images(aug):
        ds = R.make_train_dataset(base, len(train), 40, num_classes, 0.5, "none", 0.5, aug=aug)
        return np.concatenate([x.numpy() for x, _ in ds])

    none = images("none")
    assert {key(i) for i in none} <= raw_keys and len(none) == len(raw) // 40 * 40
    flip = images("flip")
    flags = [(key(i) in raw_keys, key(i) in mirror_keys) for i in flip]
    assert all(a or b for a, b in flags)
    assert sum(b and not a for a, b in flags) > len(flip) // 4, "flip never flips"
    full = images("full")
    changed = sum(key(i) not in raw_keys and key(i) not in mirror_keys for i in full)
    assert changed > len(full) * 0.9, changed
    try:
        R.make_train_dataset(base, len(train), 40, num_classes, 0.5, aug="strong")
        raise AssertionError("unknown aug accepted")
    except ValueError:
        pass


# ---- flag validation and recipe defaults -------------------------------------

def test_flag_validation() -> None:
    out = Path(tempfile.mkdtemp(prefix="steps_flags_"))
    bad = [
        dict(arch="resnet18", head="gap"),
        dict(arch="resnet18", recipe="old"),
        dict(arch="searched_cnn", recipe="old", weight_decay=5e-4),
        dict(arch="searched_cnn", recipe="old", warmup_epochs=2),
        dict(arch="searched_cnn", width_mult=0.5),
        dict(arch="searched_cnn", aug="strong"),
    ]
    for kwargs in bad:
        try:
            R.train_resnet(output_dir=out / "x", split_dir=_subset(), epochs=2, **kwargs)
            raise AssertionError(f"accepted {kwargs}")
        except ValueError:
            pass
        assert not (out / "x").exists(), f"{kwargs} created the output dir"
    shutil.rmtree(out)


def test_cnn_summary_override() -> None:
    folder = Path(tempfile.mkdtemp(prefix="steps_summary_"))
    values = dict(R.SEARCHED_CNN_HYPERPARAMETERS, dense_units=256, l2=1.234e-4)
    values["tuner/epochs"] = 9
    path = folder / "best_trial_summary.json"
    path.write_text(json.dumps({"best_hyperparameters": values}))
    loaded = R.load_cnn_hyperparameters(path)
    assert "tuner/epochs" not in loaded and loaded["dense_units"] == 256
    model, _ = R.build_searched_cnn(200, loaded, "flatten_dense")
    assert model.count_params() < 4_588_264
    regularizer = R.regularized_variables(model)[0].regularizer
    assert np.isclose(regularizer.l2, 1.234e-4)
    path.write_text(json.dumps({"best_hyperparameters": {"conv_blocks": 3}}))
    try:
        R.load_cnn_hyperparameters(path)
        raise AssertionError("incomplete summary accepted")
    except ValueError:
        pass
    shutil.rmtree(folder)


def test_reduce_lr_replay() -> None:
    """Replaying history gives the same counters and LR as an uninterrupted run."""
    values = [0.10, 0.12, 0.12, 0.11, 0.115, 0.119, 0.13, 0.13, 0.12, 0.12, 0.125,
              0.12, 0.13, 0.12, 0.12, 0.12, 0.12, 0.12]
    kwargs = dict(monitor="val_macro_f1", mode="max", **R.OLD_RECIPE_PLATEAU)

    def model_with_lr(lr):
        model = keras.Sequential([keras.Input((2,)), keras.layers.Dense(1)])
        model.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
        return model

    full = keras.callbacks.ReduceLROnPlateau(**kwargs)
    full.set_model(model_with_lr(8.33e-4))
    full.on_train_begin()
    lrs = []
    for epoch, value in enumerate(values):
        full.on_epoch_end(epoch, {"val_macro_f1": value})
        lrs.append(float(full.model.optimizer.learning_rate))
    assert len(set(lrs)) >= 2, "test sequence never reduced the LR"
    for cut in (3, 7, 12):
        resumed = R.ResumableReduceLROnPlateau(values[:cut], 8.33e-4, **kwargs)
        resumed.set_model(model_with_lr(lrs[cut - 1]))  # LR comes back with the backup
        resumed.on_train_begin()
        assert np.isclose(resumed.replayed_lr, lrs[cut - 1])
        for epoch in range(cut, len(values)):
            resumed.on_epoch_end(epoch, {"val_macro_f1": values[epoch]})
            assert np.isclose(float(resumed.model.optimizer.learning_rate), lrs[epoch]), (cut, epoch)
    print(f"  LR trajectory {sorted(set(lrs), reverse=True)} reproduced after resuming at 3/7/12")


# ---- (b) a 2-epoch smoke run of every step, then compare_runs.py ------------

def _cli(output_dir: Path, *extra: str) -> list[str]:
    return [sys.executable, str(BASE / "cnn_scratch_resnet.py"), "--output-dir",
            str(output_dir), "--split-dir", str(_subset()), "--no-mixed-precision",
            "--epochs", "2", *extra]


def test_step_runs() -> None:
    root = Path(tempfile.mkdtemp(prefix="steps_runs_"))
    STATE["runs"] = {}
    for step, flags in STEPS.items():
        out = root / step
        extra = ["--warmup-epochs", "1"] if "new" in flags else []
        result = subprocess.run(_cli(out, *flags, *extra), cwd=BASE,
                                capture_output=True, text=True)
        assert result.returncode == 0, f"{step}\n{result.stderr[-3000:]}"
        summary = json.loads((out / "summary.json").read_text())
        settings, history = summary["settings"], pd.read_csv(out / "history.csv")
        line = [l for l in result.stdout.splitlines() if l.startswith("Parameters")][0]
        print(f"  {step}: {line}; batch {settings['batch_size']}, lr {settings['lr']}, "
              f"loss {history['loss'].round(3).tolist()}, gap {summary['gap']:.4f}")
        assert len(history) == 2 and "Gap (clean train" in result.stdout
        assert summary["gap"] == summary["train_clean"]["macro_f1"] - summary["validation"]["plain"]["macro_f1"]
        for name in R.BEST_MODEL, "learning_curves.png", "per_class_val_f1.csv", "model_summary.txt":
            assert (out / name).is_file(), (step, name)
        if "old" in flags:
            assert settings["batch_size"] == 16 and np.isclose(settings["lr"], 8.33e-4)
            assert settings["label_smoothing"] == 0.0 and settings["weight_decay"] is None
            assert np.allclose(history["lr"], 8.33e-4) and "learning_rate" in history
            assert summary["model"]["l2_regularized_variables"] == 7
        else:
            assert settings["batch_size"] == 128 and settings["lr"] == 0.1  # 3 steps/epoch here
            assert settings["label_smoothing"] == 0.1 and settings["weight_decay"] == 5e-4
            assert summary["model"]["l2_regularized_variables"] == 0
        params = summary["model"]["param_count"]
        assert params == (4_588_264 if "flatten_dense" in flags else 459_496), params
        STATE["runs"][step] = out
    test_l2_by_recipe()  # now also checks the L2 count each run recorded

    # A ResNet run in the format written before --arch existed (no new keys).
    legacy = root / "run_a"
    shutil.copytree(root / "step3", legacy)
    summary = json.loads((legacy / "summary.json").read_text())
    for key in ("arch", "head", "aug", "recipe", "cnn_hyperparameters"):
        summary["settings"].pop(key)
    summary.pop("gap")
    (legacy / "summary.json").write_text(json.dumps(summary))
    runs = [root / s for s in STEPS] + [legacy]
    result = subprocess.run([sys.executable, str(BASE / "compare_runs.py"), *map(str, runs)],
                            cwd=BASE, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    print(result.stdout)
    table = pd.read_csv(root / "comparison.csv")
    assert table["run"].tolist() == ["step0", "step1", "step2", "step3", "run_a"]
    assert table.loc[4, ["arch", "aug", "recipe"]].tolist() == ["resnet18", "full", "new"]
    assert list(compare_runs.COLUMNS.values()) == [
        "run", "arch", "head", "aug", "recipe", "params", "best epoch", "train F1 (clean)",
        "val F1 (plain)", "gap", "val acc", "top-5", "val F1 (TTA+adj)", "s/epoch"]


def test_resume_old_recipe() -> None:
    out = Path(tempfile.mkdtemp(prefix="steps_resume_")) / "run"
    command = _cli(out, *STEPS["step0"])
    meta = out / R.BACKUP_DIR / "training_metadata.json"
    process = subprocess.Popen(command, cwd=BASE, stdout=subprocess.DEVNULL)
    deadline = time.time() + 900
    while time.time() < deadline and process.poll() is None:
        if meta.is_file() and json.loads(meta.read_text() or "{}").get("epoch", 0) >= 1:
            break
        time.sleep(0.2)
    assert process.poll() is None, "run finished before it could be interrupted"
    process.kill()
    process.wait()
    result = subprocess.run(command, cwd=BASE, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "Resuming from the backup after epoch 1" in result.stdout
    assert "ReduceLROnPlateau resumed: best" in result.stdout
    assert "WARNING: restored learning rate differs" not in result.stdout
    history = pd.read_csv(out / "history.csv")
    assert history["epoch"].tolist() == [0, 1] and np.allclose(history["lr"], 8.33e-4)
    print("  " + [l for l in result.stdout.splitlines() if "ReduceLROnPlateau resumed" in l][0])
    shutil.rmtree(out.parent)


def test_plain_only() -> None:
    """--plain-only: no flipped predictions, no tau search, only the plain rows."""
    root = Path(tempfile.mkdtemp(prefix="steps_plain_"))
    flags = STEPS["step2"] + ["--warmup-epochs", "1"]
    default, rerun, fresh = root / "default", root / "rerun", root / "fresh"
    result = subprocess.run(_cli(default, *flags), cwd=BASE, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    full = json.loads((default / "summary.json").read_text())
    assert "plain_only" not in full and full["posthoc"] is not None
    assert set(full["validation"]) == {"plain", "tta", "adjusted", "tta_adjusted"}

    # Evaluate the same best model again with plain_only; anything TTA/tau raises.
    shutil.copytree(default, rerun)
    (rerun / "summary.json").unlink()   # -> "training already finished": evaluation only
    def forbidden(*args, **kwargs):
        raise AssertionError("TTA / logit adjustment must not run with plain_only")
    real_eval = R.make_eval_dataset
    def eval_no_flip(*args, flip=False, **kwargs):
        assert not flip, "flipped predictions must not be made with plain_only"
        return real_eval(*args, flip=flip, **kwargs)
    patched = {"posthoc_evaluation": forbidden, "tta_scores": forbidden,
               "choose_tau": forbidden, "adjust_logits": forbidden,
               "make_eval_dataset": eval_no_flip}
    saved = {name: getattr(R, name) for name in patched}
    try:
        for name, function in patched.items():
            setattr(R, name, function)
        summary = R.train_resnet(
            rerun, split_dir=_subset(), images_dir=IMAGES_DIR, epochs=2, warmup_epochs=1,
            mixed_precision=False, verbose=0, arch="searched_cnn", head="gap",
            aug="none", recipe="new", plain_only=True,
        )
    finally:
        for name, function in saved.items():
            setattr(R, name, function)
    assert summary["plain_only"] is True and summary["posthoc"] is None
    assert list(summary["validation"]) == ["plain"]
    plain = summary["validation"]["plain"]
    assert {"macro_f1", "accuracy", "top5_accuracy"} <= set(plain)
    assert "tta" not in plain and "tau" not in plain
    assert plain == {k: full["validation"]["plain"][k] for k in plain}  # same model
    assert summary["train_clean"] == full["train_clean"] and summary["gap"] == full["gap"]
    assert json.loads((rerun / "summary.json").read_text())["validation"].keys() == {"plain"}
    per_class = pd.read_csv(rerun / "per_class_val_f1.csv")
    assert not [c for c in per_class.columns if c.startswith("f1_")], per_class.columns

    # The CLI flag on a fresh run: report shows only the plain line.
    result = subprocess.run(_cli(fresh, *flags, "--plain-only"), cwd=BASE,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "Validation (plain only" in result.stdout and "Gap (clean train" in result.stdout
    assert "tta_adjusted" not in result.stdout and "<- chosen" not in result.stdout
    fresh_summary = json.loads((fresh / "summary.json").read_text())
    assert fresh_summary["plain_only"] is True and list(fresh_summary["validation"]) == ["plain"]
    assert "plain_only" not in json.loads((fresh / "run_config.json").read_text())

    # compare_runs: "-" in the TTA+adj column for plain-only runs.
    result = subprocess.run(
        [sys.executable, str(BASE / "compare_runs.py"), str(default), str(fresh)],
        cwd=BASE, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    print(result.stdout)
    table = pd.read_csv(root / "comparison.csv")
    assert not pd.isna(table.loc[0, "val_f1_tta_adjusted"])
    assert pd.isna(table.loc[1, "val_f1_tta_adjusted"])
    row = [l for l in result.stdout.splitlines() if l.lstrip().startswith("fresh")][0]
    assert row.split()[-2] == "-", row   # TTA+adj column, before s/epoch
    shutil.rmtree(root)


TESTS = [
    ("test_searched_cnn_params", test_searched_cnn_params),
    ("test_l2_by_recipe", test_l2_by_recipe),
    ("test_weight_decay_covers_nested_body", test_weight_decay_covers_nested_body),
    ("test_aug_modes", test_aug_modes),
    ("test_flag_validation", test_flag_validation),
    ("test_cnn_summary_override", test_cnn_summary_override),
    ("test_reduce_lr_replay", test_reduce_lr_replay),
    ("test_step_runs", test_step_runs),
    ("test_resume_old_recipe", test_resume_old_recipe),
    ("test_plain_only", test_plain_only),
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
