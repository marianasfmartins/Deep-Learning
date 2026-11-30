"""Quick end-to-end check of the Section 2 preprocessing on a small sample.

Runs the same steps as notebook Section 2 (deduplicate -> RGB -> split -> TrainLabelCleaner
-> ImageQualityPipeline -> save manifests) on a few images per class. Everything is
written to a temporary folder, so ``splits/`` and ``preprocessed_data/`` are not touched.
Each step prints how long it took, so the full run time can be estimated.

    python smoke_test_preprocessing.py                  # 10 images per class (2,000 images)
    python smoke_test_preprocessing.py --per-class 20 --no-deblur
    python smoke_test_preprocessing.py --keep-dir smoke_output   # keep the files to look at
"""

import argparse
import tempfile
import time
from pathlib import Path

import pandas as pd
from PIL import Image

from preprocessing_pipeline import ImageQualityPipeline, TrainLabelCleaner
from preprocessing_utils import (
    BASE,
    convert_to_rgb,
    load_and_hash_labels,
    remove_duplicates,
    save_split_manifests,
    stratified_split,
)

CLIP_CACHE = BASE / "clip_scores.csv"


def run(per_class, work_dir, deblur, denoise):
    start = time.time()

    def step(message):
        print(f"[{time.time() - start:6.0f}s] {message}", flush=True)

    work_dir = Path(work_dir)
    rgb_dir, images_dir, split_dir = work_dir / "rgb", work_dir / "images", work_dir / "splits"

    labels = load_and_hash_labels()
    deduplicated = remove_duplicates(labels, pd.read_csv(BASE / "duplicate_resolution.csv"))
    sample = deduplicated.groupby("class_id").sample(n=per_class, random_state=42).reset_index(drop=True)
    step(f"loaded {len(labels):,} images, {len(deduplicated):,} after deduplication; "
         f"sample of {len(sample):,} ({per_class} per class)")

    sample = convert_to_rgb(sample, output_dir=rgb_dir)
    step(f"converted to RGB; original modes: {sample['original_mode'].value_counts().to_dict()}")

    train, val, test, classes = stratified_split(sample)
    splits = {"train": train, "validation": val, "test": test}
    step(f"split: {', '.join(f'{name} {len(frame)}' for name, frame in splits.items())}")

    if CLIP_CACHE.exists():
        label_cleaner = TrainLabelCleaner(images_dir=rgb_dir, clip_cache_path=CLIP_CACHE)
        splits["train"] = label_cleaner.clean(train)
        print(f"         train: {len(label_cleaner.relabelled_)} relabelled by CLIP, "
              f"{len(label_cleaner.removed_)} removed by the neighbour vote")
        for name in ("validation", "test"):
            splits[name], removed_eval = label_cleaner.filter_eval(splits[name])
            assert len(splits[name]) + len(removed_eval) == len(val if name == "validation" else test)
            print(f"         {name}: {len(removed_eval)} removed (flagged by both CLIP and the neighbours)")
        step("label cleaning done (few neighbours per class in a small sample, so few removals)")
    else:
        step(f"SKIPPED the label cleaning: {CLIP_CACHE.name} not found (run notebook 1.9.3 first)")

    quality_pipeline = ImageQualityPipeline(
        images_dir=rgb_dir, n_calibration=20, deblur_iterations=(10, 20, 50)
    ).fit(splits["train"])
    step("image-quality pipeline fitted")
    print(quality_pipeline.thresholds_table().to_string(index=False))
    print(quality_pipeline.calibration_.drop(columns="PSNR by strength").to_string())

    restored = {}
    for name, split in splits.items():
        split_start = time.time()
        restored[name] = quality_pipeline.transform(split, output_dir=images_dir, deblur=deblur, denoise=denoise)
        fixes = restored[name]["fixes_applied"].replace("", "none").value_counts().to_dict()
        print(f"         {name}: {len(split)} images in {time.time() - split_start:.0f}s, fixes {fixes}")
    step("transform done")

    for name, frame in restored.items():
        evaluation = quality_pipeline.evaluate(frame, images_dir)
        still = {flag: int(evaluation[f"{flag}_after"].sum()) for flag in ("blurry", "noisy")}
        print(f"         {name}: {len(evaluation)} changed images; still flagged after: {still}")
    step("evaluation done")

    save_split_manifests(restored["train"], restored["validation"], restored["test"], classes, split_dir)
    problems = []
    for name, frame in restored.items():
        for filename in frame["filename"]:
            path = images_dir / filename
            if not path.is_file():
                problems.append(f"{name}: missing {filename}")
                continue
            with Image.open(path) as image:
                if image.mode != "RGB" or image.size != (64, 64):
                    problems.append(f"{name}: {filename} is {image.mode} {image.size}")
    step(f"saved manifests to {split_dir}")

    if problems:
        print(f"\nFAILED: {len(problems)} problems, e.g. {problems[:5]}")
        raise SystemExit(1)
    total_images = sum(len(frame) for frame in restored.values())
    print(f"\nOK: all {total_images:,} output images exist and are 64x64 RGB.")
    print(f"The full run has about {len(deduplicated) / len(sample):.0f}x more images than this sample.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-class", type=int, default=10, help="images per class (default 10; at least 7)")
    parser.add_argument("--keep-dir", type=Path, help="write here and keep the files (default: temporary folder)")
    parser.add_argument("--no-deblur", action="store_true", help="skip deblurring (the slowest step)")
    parser.add_argument("--no-denoise", action="store_true", help="skip denoising")
    args = parser.parse_args()
    if args.per_class < 7:
        parser.error("--per-class must be at least 7, so every split gets every class")

    options = dict(per_class=args.per_class, deblur=not args.no_deblur, denoise=not args.no_denoise)
    if args.keep_dir:
        run(work_dir=args.keep_dir, **options)
    else:
        with tempfile.TemporaryDirectory() as work_dir:
            run(work_dir=work_dir, **options)


if __name__ == "__main__":
    main()
