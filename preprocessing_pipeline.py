"""Train-fitted preprocessing steps for Tiny ImageNet (run after the split).

Both steps learn only from the training split:

* ``TrainLabelCleaner``: ``clean(train)`` fixes the training labels CLIP is confident are
  wrong, then deletes the training images the neighbour vote still flags.
  ``filter_eval(split)`` deletes the validation/test images flagged by both CLIP and the
  neighbour vote (neighbours from the cleaned training split); their labels are not changed.
* ``ImageQualityPipeline``: ``fit(train)`` computes the IQR thresholds and calibrates the
  fix strengths; ``transform(split, ...)`` writes the restored images and returns the split.

Deduplication happens before the split (``preprocessing_utils.remove_duplicates``).
"""

from collections import Counter
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from preprocessing_utils import (
    BASE,
    RGB_IMAGES_DIR,
    QUALITY_MEASURES,
    SEED,
    add_gaussian_blur,
    add_gaussian_noise,
    adjust_gamma,
    compress_contrast,
    deblock_image,
    deblur_image,
    denoise_image,
    depixelate_image,
    enhance_contrast,
    iqr_cutoffs,
    compute_clip_scores,
    measure_quality,
    psnr,
    read_rgb,
    resnet18_embeddings,
    write_rgb,
)


class TrainLabelCleaner:
    """Clean the labels in two steps (the plan of notebook 1.9.4 and 2.2).

    **Training split** (``clean(train)``):

    1. **Fix with CLIP** (``relabel``): a training image whose most probable CLIP class is
       another class with probability >= ``clip_threshold``, while its assigned label is not
       among CLIP's ``clip_top_k`` most probable classes, gets CLIP's class as its new label.
    2. **Delete with the neighbour vote**: with the corrected labels, every training image
       is compared with its ``k`` nearest training images (cosine distance between
       ResNet-18 feature vectors). It is deleted when at least ``min_disagree`` of them
       carry another label and at least ``min_consensus`` agree on one other class.

    **Validation and test** (``filter_eval(split)``, after ``clean``): labels are never
    changed. An image is deleted only when **both** methods flag it: CLIP's rule of step 1,
    and the neighbour vote with its ``k`` nearest images taken from the cleaned training
    split. Nothing is fitted on validation or test, and no model result is used.

    After ``clean(train)``: ``relabelled_`` lists the fixed images (old and new label),
    ``removed_`` the deleted ones (with their neighbour counts), ``neighbour_scores_`` the
    vote of every training image with the corrected labels, and ``summary_`` the counts
    (CLIP flags, neighbour flags before and after the fix, deleted).
    ``filter_eval(split)`` returns ``(kept, removed)`` and records the split's counts in
    ``summary_``.
    """

    def __init__(self, images_dir=RGB_IMAGES_DIR, clip_threshold=0.9, clip_top_k=5,
                 clip_cache_path=BASE / "clip_scores.csv", k=15, min_disagree=14, min_consensus=11):
        self.images_dir = Path(images_dir)
        self.clip_threshold = clip_threshold
        self.clip_top_k = clip_top_k
        self.clip_cache_path = clip_cache_path
        self.k = k
        self.min_disagree = min_disagree
        self.min_consensus = min_consensus

    def clip_flags(self, split):
        """CLIP scores of ``split`` (same row order) and the boolean CLIP flag of every row."""
        scores = compute_clip_scores(split, images_dir=self.images_dir, cache_path=self.clip_cache_path)
        scores = scores.set_index("filename").loc[split["filename"].astype(str).to_numpy()].reset_index()
        flag = ((scores["clip_pred"] != scores["class_id"])
                & (scores["clip_label_rank"] > self.clip_top_k)
                & (scores["clip_pred_prob"] >= self.clip_threshold)).to_numpy()
        return scores, flag

    def relabel(self, train):
        """Step 1: return ``(train with CLIP's fixes, table of the relabelled images)``."""
        train = train.reset_index(drop=True)
        scores, fix = self.clip_flags(train)

        # Every class occurs in the training split, so its description and integer label are known
        class_info = train.drop_duplicates("class_id").set_index("class_id")
        new_class = scores.loc[fix, "clip_pred"].to_numpy()
        relabelled = pd.DataFrame({
            "filename": train.loc[fix, "filename"].to_numpy(),
            "old_class_id": train.loc[fix, "class_id"].to_numpy(),
            "old_description": train.loc[fix, "description"].to_numpy(),
            "new_class_id": new_class,
            "new_description": class_info.loc[new_class, "description"].to_numpy(),
            "clip_prob": scores.loc[fix, "clip_pred_prob"].to_numpy(),
        })

        fixed = train.copy()
        fixed["original_class_id"] = fixed["class_id"]
        fixed.loc[fix, "class_id"] = new_class
        fixed.loc[fix, "description"] = class_info.loc[new_class, "description"].to_numpy()
        if "label" in fixed.columns:
            fixed.loc[fix, "label"] = class_info.loc[new_class, "label"].to_numpy()
        fixed["relabelled_by_clip"] = fix
        return fixed, relabelled

    def _vote(self, filenames, classes, neighbour_lists, reference_classes):
        """Count, for each image, how many of its neighbours carry another label."""
        rows = []
        for filename, own_class, neighbours in zip(filenames, classes, neighbour_lists):
            neighbour_classes = reference_classes[neighbours]
            n_disagree = int((neighbour_classes != own_class).sum())
            other_counts = Counter(neighbour_classes[neighbour_classes != own_class])
            suggested, n_consensus = other_counts.most_common(1)[0] if other_counts else (own_class, 0)
            rows.append({
                "filename": filename,
                "neighbours_disagree": n_disagree,
                "neighbours_agree_on_other": n_consensus,
                "suggested_class": suggested,
                "flagged": n_disagree >= self.min_disagree and n_consensus >= self.min_consensus,
            })
        return pd.DataFrame(rows)

    def clean(self, train):
        """Run both steps and return the cleaned training split."""
        train = train.reset_index(drop=True)
        fixed, self.relabelled_ = self.relabel(train)

        filenames = fixed["filename"].astype(str).to_numpy()
        vectors = resnet18_embeddings(filenames, self.images_dir)
        index = NearestNeighbors(n_neighbors=self.k + 1, metric="cosine", algorithm="brute").fit(vectors)
        candidates = index.kneighbors(vectors, return_distance=False)
        # the image itself is not its own neighbour
        neighbour_lists = [[j for j in row if j != position][: self.k] for position, row in enumerate(candidates)]

        # the same vote with the labels before the CLIP fix, only to show what step 1 changed
        original = train["class_id"].astype(str).to_numpy()
        flags_before = self._vote(filenames, original, neighbour_lists, original)["flagged"].to_numpy()

        corrected = fixed["class_id"].astype(str).to_numpy()
        self.neighbour_scores_ = self._vote(filenames, corrected, neighbour_lists, corrected)
        flagged = self.neighbour_scores_["flagged"].to_numpy()
        self.removed_ = fixed.loc[flagged].reset_index(drop=True).merge(
            self.neighbour_scores_.loc[flagged].drop(columns="flagged"), on="filename")

        # the cleaned training images are the neighbours of validation and test images
        self._reference = NearestNeighbors(n_neighbors=self.k, metric="cosine", algorithm="brute").fit(
            vectors[~flagged])
        self._reference_classes = corrected[~flagged]

        self.summary_ = {"train": {
            "before": len(train),
            "CLIP flagged": len(self.relabelled_),
            "relabelled by CLIP": len(self.relabelled_),
            "neighbour flags before the fix": int(flags_before.sum()),
            "neighbour flags after the fix": int(flagged.sum()),
            "deleted": int(flagged.sum()),
            "after": int((~flagged).sum()),
        }}
        return fixed.loc[~flagged].reset_index(drop=True)

    def filter_eval(self, split, name="evaluation"):
        """Delete the validation/test images flagged by both CLIP and the neighbour vote.

        Labels are not changed. Returns ``(kept, removed)``; ``removed`` has CLIP's
        prediction and the neighbour counts. Call ``clean(train)`` first.
        """
        if not hasattr(self, "_reference"):
            raise RuntimeError("call clean(train) before filter_eval(split)")
        split = split.reset_index(drop=True)
        scores, clip_flag = self.clip_flags(split)

        filenames = split["filename"].astype(str).to_numpy()
        vectors = resnet18_embeddings(filenames, self.images_dir)
        neighbour_lists = self._reference.kneighbors(vectors, return_distance=False)
        votes = self._vote(filenames, split["class_id"].astype(str).to_numpy(), neighbour_lists,
                           self._reference_classes)
        neighbour_flag = votes["flagged"].to_numpy()

        delete = clip_flag & neighbour_flag
        removed = split.loc[delete].reset_index(drop=True)
        removed["clip_pred"] = scores.loc[delete, "clip_pred"].to_numpy()
        removed["clip_pred_prob"] = scores.loc[delete, "clip_pred_prob"].to_numpy()
        removed = removed.merge(votes.loc[delete].drop(columns="flagged"), on="filename")

        self.summary_[name] = {
            "before": len(split),
            "CLIP flagged": int(clip_flag.sum()),
            "relabelled by CLIP": 0,
            "neighbour flags before the fix": int(neighbour_flag.sum()),
            "neighbour flags after the fix": int(neighbour_flag.sum()),
            "deleted": int(delete.sum()),
            "after": int((~delete).sum()),
        }
        return split.loc[~delete].reset_index(drop=True), removed

    def summary(self):
        """Counts per split as a table (rows: splits)."""
        return pd.DataFrame(self.summary_).T


# flag name: (measure, side of the cutoff, cutoff on a log scale)
QUALITY_FLAGS = {
    "very_dark": ("brightness", "low", False),
    "very_bright": ("brightness", "high", False),
    "low_contrast": ("contrast", "low", False),
    "high_contrast": ("contrast", "high", False),
    "blurry": ("sharpness", "low", True),
    "noisy": ("noise", "high", True),
    "compression_blocks": ("blockiness", "high", False),
    "pixelated": ("pixelation", "high", True),
}


class ImageQualityPipeline:
    """Flag and restore low-quality images with thresholds fitted on the training split.

    ``fit(train)``:
      * measures the six quality scores of every training image;
      * computes the IQR (boxplot) cutoffs from the training scores only;
      * sets the brightness and contrast targets to the median of unflagged training images;
      * calibrates the deblurring and denoising strengths: clean training images are
        degraded on purpose until they match the typical flagged image, and the strength
        that restores them best (highest PSNR against the clean original) is kept.

    ``transform(split, ...)`` flags each image with the fitted cutoffs, applies the
    selected fixes, and writes every image of the split to ``output_dir`` under its
    original filename (restored images are re-saved, unchanged ones copied). It returns
    the split with one column per flag and a ``fixes_applied`` column.

    ``images_dir`` must hold RGB images: the output of ``convert_to_rgb`` (before the split).
    """

    def __init__(
        self,
        images_dir=RGB_IMAGES_DIR,
        n_calibration=100,
        blur_sigmas=tuple(np.arange(0.5, 6.01, 0.25)),
        deblur_iterations=(10, 20, 50, 100),
        noise_sigmas=tuple(range(2, 61, 2)),
        denoise_strengths=(3, 5, 7, 10, 15, 20, 25),
        clahe_clip_limit=2.0,
        deblock_params=(5, 25, 5),
        depixelate_kernel=3,
        n_workers=8,
        seed=SEED,
    ):
        self.images_dir = Path(images_dir)
        self.n_calibration = n_calibration
        self.blur_sigmas = blur_sigmas
        self.deblur_iterations = deblur_iterations
        self.noise_sigmas = noise_sigmas
        self.denoise_strengths = denoise_strengths
        self.clahe_clip_limit = clahe_clip_limit
        self.deblock_params = deblock_params
        self.depixelate_kernel = depixelate_kernel
        self.n_workers = n_workers
        self.seed = seed

    # ---- measuring and flagging -------------------------------------------------

    def _map(self, function, items):
        with ThreadPoolExecutor(max_workers=self.n_workers) as pool:
            return list(pool.map(function, items))

    def measure(self, filenames, images_dir=None):
        """The six quality scores of each image, indexed by filename (from ``images_dir``,
        by default the pipeline's input folder)."""
        images_dir = self.images_dir if images_dir is None else Path(images_dir)
        filenames = [str(name) for name in filenames]
        scores = self._map(lambda name: measure_quality(read_rgb(images_dir / name)), filenames)
        return pd.DataFrame(scores, index=pd.Index(filenames, name="filename"))[QUALITY_MEASURES]

    def flag(self, scores):
        """One True/False column per quality flag, using the fitted cutoffs."""
        flags = {}
        for flag, (measure, side, _) in QUALITY_FLAGS.items():
            low, high = self.cutoffs_[measure]
            flags[flag] = scores[measure] < low if side == "low" else scores[measure] > high
        return pd.DataFrame(flags, index=scores.index)

    # ---- fitting ----------------------------------------------------------------

    def fit(self, train):
        """Fit the cutoffs, targets and fix strengths on the training split."""
        self.train_scores_ = self.measure(train["filename"])
        log_scale = {measure: is_log for measure, _, is_log in QUALITY_FLAGS.values()}
        self.cutoffs_ = {
            measure: iqr_cutoffs(self.train_scores_[measure], log_scale=log_scale.get(measure, False))
            for measure in QUALITY_MEASURES
        }
        train_flags = self.flag(self.train_scores_)
        unflagged = self.train_scores_[~train_flags.any(axis=1)]
        self.targets_ = {
            "brightness": float(unflagged["brightness"].median()),
            "contrast": float(unflagged["contrast"].median()),
        }

        # Calibration references: clean RGB training images (no flag, not grayscale)
        candidates = unflagged[unflagged["noise"] > 0].index
        rng = np.random.default_rng(self.seed)
        chosen = rng.choice(candidates, size=min(self.n_calibration, len(candidates)), replace=False)
        clean = self._map(lambda name: read_rgb(self.images_dir / name), chosen)

        blur_target = float(self.train_scores_.loc[train_flags["blurry"], "sharpness"].median())
        noise_target = float(self.train_scores_.loc[train_flags["noisy"], "noise"].median())
        deblur_row = self._calibrate_deblur(clean, blur_target)
        denoise_row = self._calibrate_denoise(clean, noise_target, rng)
        self.calibration_ = pd.DataFrame([deblur_row, denoise_row]).set_index("fix")
        self.train_flag_counts_ = train_flags.sum()
        return self

    def _closest_degradation(self, clean, degrade, levels, measure, target):
        """The degradation level whose median ``measure`` is closest to ``target`` (log scale).

        Also returns the median ``measure`` of every level (the calibration curve).
        """
        def median_score(level):
            return float(np.median([measure_quality(degrade(image, level))[measure] for image in clean]))
        medians = {level: median_score(level) for level in levels}
        best = min(medians, key=lambda level: abs(np.log10(medians[level] + 1e-6) - np.log10(target + 1e-6)))
        return best, medians[best], medians

    def _best_strength(self, clean, degraded, restore, strengths):
        """Mean PSNR before restoring and for each strength; return the best strength."""
        psnr_degraded = float(np.mean([psnr(c, d) for c, d in zip(clean, degraded)]))
        psnr_by_strength = {
            strength: float(np.mean(self._map(lambda pair: psnr(pair[0], restore(pair[1], strength)),
                                              list(zip(clean, degraded)))))
            for strength in strengths
        }
        best = max(psnr_by_strength, key=psnr_by_strength.get)
        return best, psnr_degraded, psnr_by_strength

    def _calibrate_deblur(self, clean, target_sharpness):
        sigma, matched, curve = self._closest_degradation(
            clean, add_gaussian_blur, self.blur_sigmas, "sharpness", target_sharpness)
        # Blur sigma -> median sharpness of the blurred clean images; used to estimate
        # each image's own blur sigma from its sharpness (``estimate_blur_sigma``)
        self.blur_curve_ = pd.Series(curve, name="median sharpness").rename_axis("blur sigma")
        blurred = [add_gaussian_blur(image, sigma) for image in clean]
        iterations, psnr_blurred, psnr_by_iterations = self._best_strength(
            clean, blurred, lambda image, n: deblur_image(image, sigma, n), self.deblur_iterations)
        self.deblur_sigma_, self.deblur_iterations_ = float(sigma), int(iterations)
        return {
            "fix": "deblur (Richardson-Lucy)",
            "flagged median": f"sharpness {target_sharpness:,.1f}",
            "synthetic degradation": f"Gaussian blur sigma {sigma:.2f} (sharpness {matched:,.1f})",
            "chosen strength": f"PSF sigma {sigma:.2f}, {iterations} iterations",
            "PSNR degraded (dB)": round(psnr_blurred, 2),
            "PSNR restored (dB)": round(psnr_by_iterations[iterations], 2),
            "PSNR by strength": {k: round(v, 2) for k, v in psnr_by_iterations.items()},
        }

    def _calibrate_denoise(self, clean, target_noise, rng):
        def add_noise(image, sigma):
            return add_gaussian_noise(image, sigma, np.random.default_rng(self.seed))
        sigma, matched, _ = self._closest_degradation(
            clean, add_noise, self.noise_sigmas, "noise", target_noise)
        noisy = [add_gaussian_noise(image, sigma, rng) for image in clean]
        strength, psnr_noisy, psnr_by_strength = self._best_strength(
            clean, noisy, denoise_image, self.denoise_strengths)
        self.denoise_strength_ = float(strength)
        return {
            "fix": "denoise (non-local means)",
            "flagged median": f"noise {target_noise:,.2f}",
            "synthetic degradation": f"Gaussian noise sigma {sigma} (noise {matched:,.2f})",
            "chosen strength": f"h = {strength}",
            "PSNR degraded (dB)": round(psnr_noisy, 2),
            "PSNR restored (dB)": round(psnr_by_strength[strength], 2),
            "PSNR by strength": {k: round(v, 2) for k, v in psnr_by_strength.items()},
        }

    def estimate_blur_sigma(self, sharpness):
        """The Gaussian blur sigma whose calibration sharpness matches ``sharpness``.

        Interpolates the calibration curve (``blur_curve_``) on a log scale. Sharpness
        falls as sigma grows, so a sharper image gets a smaller sigma. Values outside
        the curve are clipped to the smallest / largest calibrated sigma.
        """
        curve = self.blur_curve_.sort_values()           # increasing sharpness = decreasing sigma
        log_sharpness = np.log10(curve.to_numpy() + 1e-6)
        sigmas = curve.index.to_numpy(dtype=float)
        return float(np.interp(np.log10(float(sharpness) + 1e-6), log_sharpness, sigmas))

    def thresholds_table(self):
        """The fitted cutoffs and how many training images each flag catches."""
        rows = []
        for flag, (measure, side, is_log) in QUALITY_FLAGS.items():
            low, high = self.cutoffs_[measure]
            rows.append({
                "flag": flag,
                "rule": f"{measure} {'<' if side == 'low' else '>'} {low if side == 'low' else high:,.2f}",
                "log-scale IQR": is_log,
                "training images flagged": int(self.train_flag_counts_[flag]),
            })
        return pd.DataFrame(rows)

    # ---- transforming -----------------------------------------------------------

    def _restore(self, rgb, scores, flags, enabled):
        """Apply the enabled fixes this image is flagged for, in a fixed order.

        Returns the image, the list of fixes applied, and the blur sigma used (NaN if
        the image was not deblurred).
        """
        applied, sigma = [], np.nan
        if enabled["denoise"] and flags["noisy"]:            # before deblurring: it would amplify noise
            rgb = denoise_image(rgb, self.denoise_strength_); applied.append("denoise")
        if enabled["deblock"] and flags["compression_blocks"]:
            rgb = deblock_image(rgb, *self.deblock_params); applied.append("deblock")
        if enabled["depixelate"] and flags["pixelated"]:
            rgb = depixelate_image(rgb, self.depixelate_kernel); applied.append("depixelate")
        if enabled["deblur"] and flags["blurry"]:
            sigma = (self.estimate_blur_sigma(scores["sharpness"]) if enabled["per_image_sigma"]
                     else self.deblur_sigma_)
            rgb = deblur_image(rgb, sigma, self.deblur_iterations_); applied.append("deblur")
        if enabled["fix_brightness"] and (flags["very_dark"] or flags["very_bright"]):
            rgb = adjust_gamma(rgb, scores["brightness"], self.targets_["brightness"]); applied.append("gamma")
        if enabled["fix_contrast"] and flags["low_contrast"]:
            rgb = enhance_contrast(rgb, self.clahe_clip_limit); applied.append("clahe")
        if enabled["fix_contrast"] and flags["high_contrast"]:
            rgb = compress_contrast(rgb, scores["contrast"], self.targets_["contrast"]); applied.append("compress contrast")
        return rgb, applied, sigma

    def transform(self, split, output_dir, deblur=True, denoise=True, deblock=False,
                  depixelate=False, fix_brightness=False, fix_contrast=False,
                  per_image_sigma=True, jpeg_quality=95):
        """Restore the flagged images of ``split`` and save all its images to ``output_dir``.

        Deblurring and denoising are on by default. The other fixes are off by default
        because the EDA (1.8.6) found those flags to be mostly natural images (dark,
        bright, plain backgrounds) or false alarms (pixelation).

        ``per_image_sigma=False`` deblurs every blurry image with the one sigma calibrated
        on the median blurry training image. ``True`` estimates each image's own sigma
        from its sharpness (``estimate_blur_sigma``), so lightly blurred images are not
        over-sharpened and heavily blurred ones are not under-corrected. The sigma used
        is stored in the ``deblur_sigma`` column.
        """
        enabled = {"deblur": deblur, "denoise": denoise, "deblock": deblock,
                   "depixelate": depixelate, "fix_brightness": fix_brightness,
                   "fix_contrast": fix_contrast, "per_image_sigma": per_image_sigma}
        output_dir = Path(output_dir)
        if output_dir.resolve() == self.images_dir.resolve():
            raise ValueError("output_dir must differ from images_dir, so a re-run never restores an image twice")
        output_dir.mkdir(parents=True, exist_ok=True)
        filenames = split["filename"].astype(str).tolist()
        known = self.train_scores_.reindex(filenames)
        unknown = known.index[known.isna().any(axis=1)]
        if len(unknown):
            known.loc[unknown] = self.measure(unknown).to_numpy()
        flags = self.flag(known)

        def process(name):
            rgb, applied, sigma = self._restore(read_rgb(self.images_dir / name), known.loc[name],
                                                flags.loc[name], enabled)
            if applied:
                write_rgb(output_dir / name, rgb, jpeg_quality)
            else:  # unchanged: copy the file, so it is not re-compressed
                shutil.copyfile(self.images_dir / name, output_dir / name)
            return "; ".join(applied), sigma

        result = split.copy().reset_index(drop=True)
        for measure in QUALITY_MEASURES:
            result[f"{measure}_before"] = known[measure].to_numpy()
        for flag in QUALITY_FLAGS:
            result[f"flag_{flag}"] = flags[flag].to_numpy()
        fixes, sigmas = zip(*self._map(process, filenames)) if filenames else ((), ())
        result["fixes_applied"] = list(fixes)
        result["deblur_sigma"] = list(sigmas)
        return result

    def evaluate(self, transformed, output_dir):
        """Compare the restored images with themselves before the fixes.

        Re-measures every image that ``transform`` changed (unchanged images are exact
        copies, so their scores cannot move) and flags it again with the same fitted
        cutoffs. Returns one row per changed image with ``<measure>_before``,
        ``<measure>_after``, and ``<flag>_before`` / ``<flag>_after`` columns.
        """
        changed = transformed.loc[transformed["fixes_applied"] != ""].reset_index(drop=True)
        before = changed.set_index("filename")[[f"{m}_before" for m in QUALITY_MEASURES]]
        before.columns = QUALITY_MEASURES
        after = self.measure(changed["filename"], images_dir=output_dir)
        flags_before, flags_after = self.flag(before), self.flag(after)

        result = changed[["filename", "class_id", "description", "fixes_applied"]].copy()
        for measure in QUALITY_MEASURES:
            result[f"{measure}_before"] = before[measure].to_numpy()
            result[f"{measure}_after"] = after[measure].to_numpy()
        for flag in QUALITY_FLAGS:
            result[f"{flag}_before"] = flags_before[flag].to_numpy()
            result[f"{flag}_after"] = flags_after[flag].to_numpy()
        return result
