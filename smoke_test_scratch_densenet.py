"""CPU tests for --arch densenet of cnn_scratch_resnet.py.

Subsets of train/val go to temp folders WITHOUT test.csv; splits/ and
preprocessed_data/ are only read.

    python smoke_test_scratch_densenet.py
    python smoke_test_scratch_densenet.py --only test_densenet_structure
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
STATE: dict = {}
DENSENET_FLAGS = ["--arch", "densenet", "--aug", "full", "--mix", "both", "--plain-only"]


def _subset() -> Path:
    if "subset" not in STATE:
        subset = Path(tempfile.mkdtemp(prefix="densenet_subset_"))
        for name, per_class in (("train", 2), ("val", 1)):
            frame = pd.read_csv(SPLITS_DIR / f"{name}.csv")
            frame.groupby("label").sample(n=per_class, random_state=SEED).to_csv(
                subset / f"{name}.csv", index=False
            )
        shutil.copyfile(SPLITS_DIR / "classes.csv", subset / "classes.csv")
        STATE["subset"] = subset
    return STATE["subset"]


def expected_params(blocks, growth, num_classes=200) -> int:
    """DenseNet-BC parameter count, worked out independently of the model code."""
    def bn(c):
        return 4 * c                                 # gamma, beta, moving mean, moving var
    channels = 2 * growth
    total = 0                                        # Normalization with fixed stats: no weights
    total += 3 * 3 * 3 * channels + bn(channels)     # stem conv (no bias) + BN
    for b, n_layers in enumerate(blocks):
        for _ in range(n_layers):
            total += bn(channels) + channels * 4 * growth                 # BN-ReLU-1x1
            total += bn(4 * growth) + 3 * 3 * 4 * growth * growth          # BN-ReLU-3x3
            channels += growth
        if b < len(blocks) - 1:
            out = int(channels * 0.5)
            total += bn(channels) + channels * out                        # transition
            channels = out
    total += bn(channels) + channels * num_classes + num_classes          # final BN + logits
    return total


# ---- architecture ------------------------------------------------------------

def test_densenet_structure() -> None:
    model = R.build_densenet(200)
    params = model.count_params()
    assert params == expected_params((6, 12, 16), 24) == 1_865_336, params
    maps = R.densenet_feature_maps(model, R.DENSENET_BLOCKS)
    assert maps == {
        "stem_pool": [32, 48], "dense_block1": [32, 192], "transition1": [16, 96],
        "dense_block2": [16, 384], "transition2": [8, 192], "dense_block3": [8, 576],
    }, maps
    convs = [l for l in model.layers if isinstance(l, keras.layers.Conv2D)]
    assert len(convs) == 1 + 2 * (6 + 12 + 16) + 2
    assert not any(l.use_bias for l in convs)
    assert all(isinstance(l.kernel_initializer, keras.initializers.HeNormal) for l in convs)
    assert isinstance(model.get_layer("logits").kernel_initializer, keras.initializers.HeNormal)
    assert model.get_layer("stem_conv").strides == (1, 1)
    assert model.get_layer("stem_conv").kernel_size == (3, 3)
    assert model.get_layer("dense1_layer1_a_conv").kernel_size == (1, 1)
    assert model.get_layer("dense1_layer1_a_conv").filters == 96          # 4 * growth
    assert model.get_layer("dense1_layer1_b_conv").kernel_size == (3, 3)
    assert model.get_layer("dense1_layer1_b_conv").filters == 24
    # One dense layer = BN-ReLU-conv1x1, BN-ReLU-conv3x3, concat with its input.
    names = [l.name for l in model.layers]
    i = names.index("dense2_layer3_a_bn")
    assert names[i:i + 7] == [
        "dense2_layer3_a_bn", "dense2_layer3_a_relu", "dense2_layer3_a_conv",
        "dense2_layer3_b_bn", "dense2_layer3_b_relu", "dense2_layer3_b_conv",
        "dense2_layer3_concat"]
    assert "transition3_conv" not in names, "no transition after the last block"
    assert names[-4:] == ["final_bn", "final_relu", "gap", "logits"]
    assert model.get_layer("logits").dtype_policy.name == "float32"
    assert R.regularized_variables(model) == []
    assert not [l for l in model.layers if "applications" in type(l).__module__]
    # Input normalisation as in build_resnet18.
    mean, var = np.array([120.0, 110.0, 100.0]), np.array([4000.0, 3900.0, 3800.0])
    norm = R.build_densenet(200, mean=mean, variance=var).get_layer("normalise")
    resnet_norm = R.build_resnet18(200, mean=mean, variance=var).get_layer("normalise")
    assert np.allclose(norm.mean, resnet_norm.mean) and np.allclose(norm.variance, resnet_norm.variance)
    # Other sizes and dropout.
    small = R.build_densenet(200, (2, 3), 12, dropout=0.2)
    assert small.count_params() == expected_params((2, 3), 12)
    assert "dropout" in [l.name for l in small.layers]
    out = small(np.zeros((2, 64, 64, 3), "float32"))
    assert out.shape == (2, 200)
    print(f"  parameters {params:,}; feature maps [size, channels] {maps}")


def test_weight_decay_exclusion() -> None:
    model = R.build_densenet(200, (2, 2), 12)
    excluded = R.no_decay_variables(model)
    bns = [l for l in model.layers if isinstance(l, keras.layers.BatchNormalization)]
    assert len(excluded) == 2 * len(bns) + 1                # BN gamma/beta + logits bias
    excluded_ids = {id(v) for v in excluded}
    for layer in model.layers:
        if isinstance(layer, (keras.layers.Conv2D, keras.layers.Dense)):
            assert id(layer.kernel) not in excluded_ids, layer.name
    assert id(model.get_layer("logits").bias) in excluded_ids
    # The optimizer really skips them.
    optimizer = keras.optimizers.SGD(0.0, weight_decay=0.5)
    optimizer.exclude_from_weight_decay(var_list=excluded)
    optimizer.build(model.trainable_variables)
    gamma = model.get_layer("final_bn").gamma
    kernel = model.get_layer("logits").kernel
    before_gamma, before_kernel = gamma.numpy().copy(), kernel.numpy().copy()
    model.get_layer("logits").bias.assign(np.ones(200))
    optimizer.apply_gradients([(tf.zeros_like(v), v) for v in model.trainable_variables])
    assert np.array_equal(gamma.numpy(), before_gamma), "BN gamma was decayed"
    assert np.allclose(model.get_layer("logits").bias.numpy(), 1.0), "bias was decayed"
    assert np.allclose(kernel.numpy(), before_kernel) and np.any(before_kernel != 0)
    # (lr 0 -> no step at all; check decay with lr > 0)
    optimizer = keras.optimizers.SGD(0.1, weight_decay=0.5)
    optimizer.exclude_from_weight_decay(var_list=excluded)
    optimizer.build(model.trainable_variables)
    optimizer.apply_gradients([(tf.zeros_like(v), v) for v in model.trainable_variables])
    assert np.allclose(kernel.numpy(), before_kernel * (1 - 0.1 * 0.5), atol=1e-6)
    assert np.array_equal(gamma.numpy(), before_gamma)
    assert np.allclose(model.get_layer("logits").bias.numpy(), 1.0)


def test_flag_validation() -> None:
    out = Path(tempfile.mkdtemp(prefix="densenet_flags_"))
    bad = [
        dict(arch="densenet", head="gap"),
        dict(arch="densenet", recipe="old"),
        dict(arch="densenet", width_mult=0.5),
        dict(arch="densenet", growth=0),
        dict(arch="densenet", dense_blocks=(6, 0)),
        dict(arch="resnet18", dense_blocks=(2, 2)),
        dict(arch="searched_cnn", growth=12),
    ]
    for kwargs in bad:
        try:
            R.train_resnet(out / "x", split_dir=_subset(), images_dir=IMAGES_DIR, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"accepted {kwargs}")
    assert not (out / "x").exists(), "a rejected run created its output folder"
    assert R._parse_dense_blocks("6,12,16") == (6, 12, 16)
    for text in ("6,,16", "a,b", "0,4"):
        try:
            R._parse_dense_blocks(text)
        except argparse.ArgumentTypeError:
            continue
        raise AssertionError(f"accepted --dense-blocks {text}")
    result = subprocess.run(
        [sys.executable, "cnn_scratch_resnet.py", "--output-dir", str(out / "y"),
         "--arch", "densenet", "--dense-blocks", "4,x"],
        cwd=BASE, capture_output=True, text=True)
    assert result.returncode == 2 and "--dense-blocks" in result.stderr
    shutil.rmtree(out)


def test_mixed_precision_step() -> None:
    """mixed_float16 + --mix both + --aug full: one real training step."""
    train, _, num_classes = _load_splits(_subset(), IMAGES_DIR)
    base = _make_base_dataset(train, IMAGES_DIR)
    previous = keras.mixed_precision.global_policy().name
    keras.mixed_precision.set_global_policy("mixed_float16")
    try:
        model = R.build_densenet(num_classes, (1, 1), 8)
        assert model.get_layer("dense1_layer1_b_conv").compute_dtype == "float16"
        assert model.get_layer("logits").compute_dtype == "float32"
        optimizer = keras.optimizers.SGD(
            R.make_schedule(0.1, 3, 2, 1), momentum=0.9, nesterov=True, weight_decay=5e-4)
        optimizer.exclude_from_weight_decay(var_list=R.no_decay_variables(model))
        model.compile(optimizer=optimizer,
                      loss=keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=0.1),
                      metrics=[R.OneHotMacroF1(num_classes)])
        dataset = R.make_train_dataset(base, len(train), 16, num_classes, 0.5, "both", 1.0)
        history = model.fit(dataset.take(1), epochs=1, verbose=0)
        loss = history.history["loss"][0]
        assert np.isfinite(loss), loss
        print(f"  mixed_float16 step: loss {loss:.3f}, optimizer {type(model.optimizer).__name__}")
    finally:
        keras.mixed_precision.set_global_policy(previous)


# ---- CLI runs ----------------------------------------------------------------

def _cli(output_dir: Path, *extra: str) -> list[str]:
    return [sys.executable, str(BASE / "cnn_scratch_resnet.py"), "--output-dir",
            str(output_dir), "--split-dir", str(_subset()), "--no-mixed-precision",
            "--epochs", "2", "--warmup-epochs", "1", *extra]


def test_smoke_run() -> None:
    root = Path(tempfile.mkdtemp(prefix="densenet_run_"))
    out = root / "densenet"
    result = subprocess.run(_cli(out, *DENSENET_FLAGS), cwd=BASE, capture_output=True, text=True)
    assert result.returncode == 0, (result.returncode, result.stderr[-3000:], result.stdout[-2000:])
    line = [l for l in result.stdout.splitlines() if l.startswith("Parameters")][0]
    print("  " + line)
    assert "Parameters: 1,865,336 (densenet, blocks [6, 12, 16], growth 24)" in line
    summary = json.loads((out / "summary.json").read_text())
    history = pd.read_csv(out / "history.csv")
    config = json.loads((out / "run_config.json").read_text())
    assert len(history) == 2 and np.isfinite(history["loss"]).all()
    print(f"  loss {history['loss'].round(3).tolist()}, val macro F1 "
          f"{history['val_macro_f1'].round(4).tolist()}")
    assert config["arch"] == "densenet" and config["dense_blocks"] == [6, 12, 16]
    assert config["growth"] == 24 and config["mix"] == "both" and config["aug"] == "full"
    assert summary["model"]["param_count"] == 1_865_336
    assert summary["model"]["no_weight_decay_variables"] == 145
    assert summary["model"]["feature_map_sizes"]["dense_block3"] == [8, 576]
    assert summary["plain_only"] is True and list(summary["validation"]) == ["plain"]
    for name in (R.BEST_MODEL, "learning_curves.png", "per_class_val_f1.csv", "model_summary.txt"):
        assert (out / name).is_file(), name
    loaded = keras.models.load_model(out / R.BEST_MODEL, compile=False)
    assert loaded.count_params() == 1_865_336
    result = subprocess.run([sys.executable, str(BASE / "compare_runs.py"), str(out)],
                            cwd=BASE, capture_output=True, text=True)
    assert result.returncode == 0 and "densenet" in result.stdout, result.stderr
    shutil.rmtree(root)


def test_resume() -> None:
    out = Path(tempfile.mkdtemp(prefix="densenet_resume_")) / "run"
    command = _cli(out, *DENSENET_FLAGS, "--dense-blocks", "2,2,2", "--growth", "12")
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
    # A different --growth must not resume this run.
    wrong = subprocess.run(_cli(out, *DENSENET_FLAGS, "--dense-blocks", "2,2,2", "--growth", "16"),
                           cwd=BASE, capture_output=True, text=True)
    assert wrong.returncode != 0 and "growth" in wrong.stderr, wrong.stderr[-500:]
    result = subprocess.run(command, cwd=BASE, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "Resuming from the backup after epoch 1" in result.stdout
    history = pd.read_csv(out / "history.csv")
    assert history["epoch"].tolist() == [0, 1], history
    print(f"  resumed after epoch 1; history epochs {history['epoch'].tolist()}")
    shutil.rmtree(out.parent)


TESTS = [
    ("test_densenet_structure", test_densenet_structure),
    ("test_weight_decay_exclusion", test_weight_decay_exclusion),
    ("test_flag_validation", test_flag_validation),
    ("test_mixed_precision_step", test_mixed_precision_step),
    ("test_smoke_run", test_smoke_run),
    ("test_resume", test_resume),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", metavar="NAME")
    args = parser.parse_args()
    tests = [(n, t) for n, t in TESTS if not args.only or n in args.only]
    failed = []
    for name, test in tests:
        start = time.time()
        try:
            test()
            print(f"PASS {name} {time.time() - start:.1f}s", flush=True)
        except Exception as error:  # noqa: BLE001
            traceback.print_exc()
            failed.append(name)
            print(f"FAIL ({type(error).__name__}: {error}) {name} {time.time() - start:.1f}s", flush=True)
    print(f"{len(tests) - len(failed)}/{len(tests)} tests passed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
