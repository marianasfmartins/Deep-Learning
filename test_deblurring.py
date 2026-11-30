"""Compare deblurring (and denoising) variants on a small, targeted sample.

The sample is drawn from the **validation** split and contains three groups:

* ``blurry`` - quality-95 files flagged blurry by the cutoffs fitted on training images
* ``noisy``  - quality-95 files flagged noisy
* ``clean``  - quality-75 files with no blur or noise flag (the reference group)

Each blurred image is restored with several variants (as is, the pipeline's
Richardson-Lucy with one fixed sigma, Richardson-Lucy with a per-image sigma estimated
from the image's sharpness, fewer iterations, deblocking first, Wiener, unsharp mask); each noisy
image as is and with the pipeline's non-local means. Every restored image is re-encoded
as JPEG quality 95, like ``ImageQualityPipeline.transform`` saves it.

Three checks per variant:

1. **Quality measures** - median sharpness / noise after, and the share still flagged
   by the training cutoffs.
2. **Synthetic ground truth** - clean images are blurred on purpose, each with a sigma
   drawn from the sigmas estimated for the real blurry images (so light and heavy blur
   both occur), restored, and compared with the original (PSNR and SSIM; higher is better).
3. **Recognition** - a frozen ImageNet ResNet-18 (the same extractor as notebook 1.9)
   embeds each image, and a 15-nearest-neighbour vote among *clean training images*
   predicts the class. If a restoration recovers useful detail, its top-1 / top-5
   accuracy should move towards the clean group's. This is a proxy for a classifier:
   it says whether the restored image looks more like clean images of its class,
   not how a CNN trained on restored images would score.

Figures (PNG) and a results table (CSV) are written to ``--out-dir``.

    python test_deblurring.py                    # 100 images per group
    python test_deblurring.py --n 40 --show      # smaller, and open the figures
    %run test_deblurring.py --n 40 --show        # from a notebook cell
"""

import argparse
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity
from skimage.restoration import wiener
from sklearn.neighbors import NearestNeighbors

from preprocessing_pipeline import ImageQualityPipeline
from preprocessing_utils import (
    BASE,
    IMAGES_DIR,
    SEED,
    add_gaussian_blur,
    deblock_image,
    deblur_image,
    denoise_image,
    gaussian_psf,
    load_and_hash_labels,
    load_embeddings,
    measure_quality,
    psnr,
    read_rgb,
    remove_duplicates,
    stratified_split,
)

EMBEDDINGS_PATH = BASE / "embeddings_resnet18.npz"
FINDINGS_PATH = BASE / "eda_findings.csv"
K_NEIGHBOURS = 15


# ---- restoration variants ------------------------------------------------------

def jpeg_roundtrip(rgb, quality=95):
    """Encode and decode as JPEG, as the pipeline saves restored images."""
    ok, buffer = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return cv2.cvtColor(cv2.imdecode(buffer, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def wiener_deblur(rgb, psf_sigma, balance=0.05):
    """Wiener deconvolution per channel (regularised: rings less than Richardson-Lucy)."""
    psf = gaussian_psf(psf_sigma)
    pad = psf.shape[0]
    padded = np.pad(rgb.astype(np.float64) / 255.0, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    restored = np.stack([wiener(padded[..., c], psf, balance, clip=True) for c in range(3)], axis=-1)
    return np.clip(restored[pad:-pad, pad:-pad] * 255.0 + 0.5, 0, 255).astype(np.uint8)


def unsharp_mask(rgb, sigma, amount=1.0):
    """Classic sharpening: add back the difference between the image and a blurred copy."""
    blurred = cv2.GaussianBlur(rgb, (0, 0), float(sigma))
    return cv2.addWeighted(rgb, 1.0 + amount, blurred, -amount, 0)


def blur_variants(pipeline):
    sigma, iterations = pipeline.deblur_sigma_, pipeline.deblur_iterations_
    return {
        "as is": None,
        f"RL {iterations} it (pipeline)": lambda im: deblur_image(im, sigma, iterations),
        f"RL {iterations} it, per-image sigma": lambda im: deblur_image(
            im, pipeline.estimate_blur_sigma(measure_quality(im)["sharpness"]), iterations),
        "RL 10 it": lambda im: deblur_image(im, sigma, 10),
        f"deblock + RL {iterations} it": lambda im: deblur_image(deblock_image(im, *pipeline.deblock_params),
                                                                 sigma, iterations),
        "Wiener": lambda im: wiener_deblur(im, sigma),
        "unsharp mask": lambda im: unsharp_mask(im, sigma),
    }


def noise_variants(pipeline):
    return {
        "as is": None,
        f"NLM h={pipeline.denoise_strength_:g} (pipeline)": lambda im: denoise_image(im, pipeline.denoise_strength_),
    }


def apply_variant(function, images, n_workers=8):
    if function is None:
        return list(images)
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        return list(pool.map(lambda im: jpeg_roundtrip(function(im)), images))


# ---- recognition (ResNet-18 + k-NN on clean training images) -------------------

class Recogniser:
    def __init__(self, reference_rows):
        import torch
        from torchvision import models, transforms

        self.torch = torch
        self.transform = transforms.Compose([   # identical to notebook 1.9.1
            transforms.ToPILImage(),
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = torch.nn.Identity()
        self.model = model.eval()

        reference = load_embeddings(EMBEDDINGS_PATH, reference_rows["filename"])
        self.reference_labels = reference_rows["class_id"].to_numpy()
        self.index = NearestNeighbors(n_neighbors=K_NEIGHBOURS, metric="cosine", algorithm="brute").fit(reference)

    def embed(self, images, batch_size=64):
        out = []
        with self.torch.no_grad():
            for start in range(0, len(images), batch_size):
                batch = self.torch.stack([self.transform(im) for im in images[start:start + batch_size]])
                out.append(self.model(batch).numpy())
        return np.concatenate(out)

    def predict(self, images):
        """Top-5 classes by neighbour vote, for each image."""
        neighbours = self.index.kneighbors(self.embed(images), return_distance=False)
        return [[cls for cls, _ in Counter(self.reference_labels[row]).most_common(5)] for row in neighbours]


def accuracy(predictions, true_classes):
    top1 = np.mean([p[0] == t for p, t in zip(predictions, true_classes)])
    top5 = np.mean([t in p for p, t in zip(predictions, true_classes)])
    return 100 * top1, 100 * top5


# ---- sampling --------------------------------------------------------------------

def load_splits():
    labels = load_and_hash_labels()
    deduplicated = remove_duplicates(labels, pd.read_csv(BASE / "duplicate_resolution.csv"))
    train, val, test, classes = stratified_split(deduplicated)
    return train, val, classes


def sample_group(pool, pipeline, flag, n, rng):
    """Pick ``n`` images of ``pool`` that the fitted pipeline flags with ``flag``
    (``None`` = flagged neither blurry nor noisy)."""
    chosen = []
    candidates = pool.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
    for start in range(0, len(candidates), 2 * n):
        chunk = candidates.iloc[start:start + 2 * n]
        flags = pipeline.flag(pipeline.measure(chunk["filename"]))
        if flag is None:
            keep = ~(flags["blurry"] | flags["noisy"])
        else:
            keep = flags[flag]
        chosen.append(chunk[keep.to_numpy()])
        if sum(len(c) for c in chosen) >= n:
            break
    return pd.concat(chosen).head(n).reset_index(drop=True)


# ---- figures ---------------------------------------------------------------------

def wrap_title(name):
    """Break long variant names over two lines so the column titles do not overlap."""
    return name.replace(" (", "\n(").replace(" + ", " +\n").replace(", ", ",\n")


def caption_for(image, prediction, true_class, names, measure):
    value = measure_quality(image)[measure]
    verdict = "ok" if prediction[0] == true_class else "x"
    return f"{measure[:5]} {value:,.1f}\n{verdict} {str(names[prediction[0]])[:13]}"


def comparison_grid(plt, rows, columns, images, predictions, group, names, measure, title, path, n_show=8):
    """One row per image, one column per variant."""
    n_show = min(n_show, len(rows))
    fig, axes = plt.subplots(n_show, len(columns), figsize=(2.0 * len(columns), 2.25 * n_show), squeeze=False)
    for col, variant in enumerate(columns):
        for r in range(n_show):
            ax = axes[r, col]
            image = images[variant][r]
            ax.imshow(image)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlabel(caption_for(image, predictions[variant][r], rows["class_id"].iloc[r], names, measure),
                          fontsize=7)
            if r == 0:
                ax.set_title(wrap_title(variant), fontsize=9, fontweight="bold")
            if col == 0:
                ax.set_ylabel(str(rows["description"].iloc[r])[:16], fontsize=8)
    fig.suptitle(f"{title}\ncaption: {measure} | k-NN prediction (ok = correct, x = wrong)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    return fig


def synthetic_grid(plt, originals, blurred, restored, sigmas, path, n_show=6):
    columns = ["original", "blurred"] + list(restored)
    order = np.argsort(sigmas)[np.linspace(0, len(sigmas) - 1, n_show).astype(int)]  # light -> heavy blur
    fig, axes = plt.subplots(n_show, len(columns), figsize=(2.0 * len(columns), 2.1 * n_show), squeeze=False)
    for r, i in enumerate(order):
        cells = [originals[i], blurred[i]] + [restored[v][i] for v in restored]
        for col, (name, image) in enumerate(zip(columns, cells)):
            ax = axes[r, col]
            ax.imshow(image)
            ax.set_xticks([]); ax.set_yticks([])
            if col == 1:
                ax.set_xlabel(f"true sigma {sigmas[i]:.2f}\nPSNR {psnr(originals[i], image):.1f} dB", fontsize=7)
            elif col > 1:
                ax.set_xlabel(f"PSNR {psnr(originals[i], image):.1f} dB", fontsize=7)
            if r == 0:
                ax.set_title(wrap_title(name), fontsize=9, fontweight="bold")
    fig.suptitle("Synthetic test: clean images blurred on purpose, then restored (higher PSNR = closer to the original)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    return fig


def accuracy_chart(plt, results, path):
    recog = results.dropna(subset=["k-NN top-1 (%)"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    clean = recog[recog["group"] == "clean"]
    for ax, column in zip(axes, ["k-NN top-1 (%)", "k-NN top-5 (%)"]):
        subset = recog[recog["group"] != "clean"]
        labels = [f"{g}: {v}" for g, v in zip(subset["group"], subset["variant"])]
        colors = ["#4C78A8" if g == "blurry" else "#F58518" for g in subset["group"]]
        bars = ax.barh(labels, subset[column], color=colors)
        ax.bar_label(bars, fmt="%.0f", fontsize=8, padding=2)
        if len(clean):
            ax.axvline(clean[column].iloc[0], color="#54A24B", linestyle="--",
                       label=f"clean images ({clean[column].iloc[0]:.0f}%)")
            ax.legend(fontsize=8, loc="lower right")
        ax.invert_yaxis()
        ax.set_xlabel(column)
        ax.set_xlim(0, 100)
    axes[0].set_title("Is the true class the neighbours' first choice?", fontsize=10)
    axes[1].set_title("Is the true class among the neighbours' top 5?", fontsize=10)
    fig.suptitle("Recognition by a frozen ResNet-18 + 15-NN vote among clean training images", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    return fig


# ---- main ------------------------------------------------------------------------

def run(n, fit_size, out_dir, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    start = time.time()

    def step(message):
        print(f"[{time.time() - start:6.0f}s] {message}", flush=True)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    train, val, classes = load_splits()
    names = classes.set_index("class_id")["description"]
    findings = pd.read_csv(FINDINGS_PATH, usecols=["filename", "jpeg_quality", "suspected_mislabel"])
    train = train.merge(findings, on="filename")
    val = val.merge(findings, on="filename")
    step(f"split loaded: {len(train):,} train, {len(val):,} validation")

    fit_sample = train.sample(n=min(fit_size, len(train)), random_state=SEED)
    pipeline = ImageQualityPipeline(images_dir=IMAGES_DIR, n_calibration=50).fit(fit_sample)
    step(f"pipeline fitted on {len(fit_sample):,} training images: deblur PSF sigma {pipeline.deblur_sigma_:.2f}, "
         f"{pipeline.deblur_iterations_} iterations; denoise h = {pipeline.denoise_strength_:g}")
    print(pipeline.thresholds_table().to_string(index=False))

    # Groups from the validation split. jpeg_quality comes from the file header (no fitted
    # threshold); the blurry / noisy flags come from the cutoffs fitted on training images.
    val = val[~val["suspected_mislabel"]]
    q95, q75 = val[val["jpeg_quality"] > 90], val[val["jpeg_quality"] < 90]
    groups = {
        "blurry": sample_group(q95, pipeline, "blurry", n, rng),
        "noisy": sample_group(q95, pipeline, "noisy", n, rng),
        "clean": sample_group(q75, pipeline, None, n, rng),
    }
    step("sample: " + ", ".join(f"{len(g)} {name}" for name, g in groups.items()))

    reference_rows = train[(train["jpeg_quality"] < 90) & ~train["suspected_mislabel"]]
    recogniser = Recogniser(reference_rows)
    step(f"ResNet-18 loaded; reference = {len(reference_rows):,} clean (quality-75) training images")

    originals = {name: [read_rgb(IMAGES_DIR / f) for f in g["filename"]] for name, g in groups.items()}
    plans = {"blurry": (blur_variants(pipeline), "sharpness"),
             "noisy": (noise_variants(pipeline), "noise"),
             "clean": ({"as is": None}, "sharpness")}

    rows, outputs = [], {}
    for group, (variants, measure) in plans.items():
        frame = groups[group]
        images, predictions = {}, {}
        for variant, function in variants.items():
            t0 = time.time()
            images[variant] = apply_variant(function, originals[group])
            seconds = (time.time() - t0) / max(len(frame), 1)
            predictions[variant] = recogniser.predict(images[variant])
            scores = pd.DataFrame([measure_quality(im) for im in images[variant]])
            flags = pipeline.flag(scores)
            top1, top5 = accuracy(predictions[variant], frame["class_id"])
            rows.append({
                "group": group, "variant": variant, "images": len(frame),
                "median sharpness": round(float(scores["sharpness"].median()), 1),
                "% still blurry": round(100 * float(flags["blurry"].mean()), 1),
                "median noise": round(float(scores["noise"].median()), 2),
                "% still noisy": round(100 * float(flags["noisy"].mean()), 1),
                "k-NN top-1 (%)": round(top1, 1), "k-NN top-5 (%)": round(top5, 1),
                "seconds / image": round(seconds, 3),
            })
        outputs[group] = (images, predictions, measure)
        step(f"{group}: {len(variants)} variants done")

    # Synthetic ground truth: blur clean images, then restore. Each clean image gets a blur
    # sigma drawn from the sigmas estimated for the real blurry images, so the synthetic
    # blur varies as much as the real blur does (not one sigma for all).
    real_sigmas = np.array([pipeline.estimate_blur_sigma(measure_quality(im)["sharpness"])
                            for im in originals["blurry"]])
    print("\nEstimated blur sigma of the real blurry images: "
          + ", ".join(f"{q}% {np.percentile(real_sigmas, q):.2f}" for q in (0, 10, 25, 50, 75, 90, 100))
          + f"  (fixed pipeline sigma: {pipeline.deblur_sigma_:.2f})")
    clean = originals["clean"]
    synthetic_sigmas = rng.choice(real_sigmas, size=len(clean), replace=True)
    blurred = [jpeg_roundtrip(add_gaussian_blur(im, s)) for im, s in zip(clean, synthetic_sigmas)]
    synthetic = {}
    for variant, function in blur_variants(pipeline).items():
        restored = apply_variant(function, blurred)
        if function is not None:
            synthetic[variant] = restored
        for row in rows:
            if row["group"] == "blurry" and row["variant"] == variant:
                row["synthetic PSNR (dB)"] = round(float(np.mean([psnr(c, r) for c, r in zip(clean, restored)])), 2)
                row["synthetic SSIM"] = round(float(np.mean([structural_similarity(c, r, channel_axis=2)
                                                             for c, r in zip(clean, restored)])), 3)
    step("synthetic test done")

    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "results.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("\n" + results.to_string(index=False))

    figures = [
        comparison_grid(plt, groups["blurry"], list(outputs["blurry"][0]), *outputs["blurry"][:2], "blurry",
                        names, "sharpness", "Blurred validation images: restoration variants",
                        out_dir / "blurry_variants.png"),
        comparison_grid(plt, groups["noisy"], list(outputs["noisy"][0]), *outputs["noisy"][:2], "noisy",
                        names, "noise", "Noisy validation images: before and after denoising",
                        out_dir / "noisy_variants.png"),
        synthetic_grid(plt, clean, blurred, synthetic, synthetic_sigmas, out_dir / "synthetic_blur.png"),
        accuracy_chart(plt, results, out_dir / "recognition_accuracy.png"),
    ]
    step(f"figures and results.csv saved to {out_dir}")
    if show:
        plt.show()
    else:
        for fig in figures:
            plt.close(fig)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=100, help="images per group (default 100)")
    parser.add_argument("--fit-size", type=int, default=4000,
                        help="training images used to fit the cutoffs and calibrate (default 4000)")
    parser.add_argument("--out-dir", type=Path, default=BASE / "deblur_test_output")
    parser.add_argument("--show", action="store_true", help="open the figures as well as saving them")
    args = parser.parse_args()
    run(args.n, args.fit_size, args.out_dir, args.show)


if __name__ == "__main__":
    main()
