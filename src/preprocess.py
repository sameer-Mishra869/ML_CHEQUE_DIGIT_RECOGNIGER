"""Cheque digit image preprocessing matching the UCI / scikit-learn load_digits format.

The scikit-learn ``load_digits()`` dataset was originally constructed by dividing
normalized 32x32 binary bitmaps (bright ink = 1, dark background = 0) into
non-overlapping 4x4 blocks and counting the ink pixels per block, yielding an 8x8
matrix with integer values in [0, 16].

This module reproduces that exact representation from real-world uploads
(dark ink on light paper, phone photos with EXIF rotation, or transparent PNGs),
and provides the shared pixel-scaling helper (divide by 16) used inside both
the training Pipeline and the Streamlit app.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage


class PreprocessingError(ValueError):
    """Raised when an uploaded image is blank, unreadable, or too noisy."""


@dataclass
class PreprocessResult:
    """Structured output returned by :func:`preprocess_digit_image`."""

    features_8x8: np.ndarray
    flat_features: np.ndarray
    original_rgb: Image.Image
    processed_32x32: np.ndarray
    processed_8x8_pil: Image.Image
    metadata: Dict[str, Any]


@dataclass
class AmountDigitCrop:
    """One segmented digit crop extracted from a multi-digit amount image."""

    index: int
    crop_image: Image.Image
    bbox: Tuple[int, int, int, int]
    area: int


@dataclass
class AmountSplitResult:
    """Structured output returned by :func:`split_amount_into_digits`."""

    source_image: Image.Image
    crops: List[AmountDigitCrop]
    ignored_components: int


def scale_pixels(X: np.ndarray) -> np.ndarray:
    """Scale raw 0..16 pixel block counts into [0.0, 1.0] by dividing by 16.

    Used inside the scikit-learn Pipeline via FunctionTransformer so training
    and inference share the exact same deterministic scaling without relying
    on dataset-dependent mean/variance statistics.
    """
    return np.asarray(X, dtype=np.float64) / 16.0


def otsu_threshold(gray_uint8: np.ndarray) -> int:
    """Compute Otsu's optimal global threshold using pure NumPy.

    Parameters
    ----------
    gray_uint8:
        2D uint8 grayscale array where ink pixels are bright (higher values)
        and background pixels are dark (lower values).

    Returns
    -------
    int
        Intensity threshold in [0, 255] maximizing between-class variance.
    """
    if gray_uint8.size == 0:
        raise PreprocessingError("Empty image cannot be thresholded.")

    hist, _ = np.histogram(gray_uint8.ravel(), bins=256, range=(0, 256))
    total = float(gray_uint8.size)
    prob = hist.astype(np.float64) / total
    bins = np.arange(256, dtype=np.float64)

    w0 = np.cumsum(prob)
    w1 = 1.0 - w0
    cum_mean = np.cumsum(prob * bins)
    total_mean = cum_mean[-1]

    valid = (w0 > 0.0) & (w1 > 0.0)
    if not np.any(valid):
        raise PreprocessingError(
            "Image has uniform intensity and no separable digit foreground."
        )

    between_var = np.zeros(256, dtype=np.float64)
    mu0 = np.zeros(256, dtype=np.float64)
    mu1 = np.zeros(256, dtype=np.float64)
    mu0[valid] = cum_mean[valid] / w0[valid]
    mu1[valid] = (total_mean - cum_mean[valid]) / w1[valid]
    between_var[valid] = w0[valid] * w1[valid] * (mu0[valid] - mu1[valid]) ** 2

    return int(np.argmax(between_var))


def _flatten_transparency_to_white(img: Image.Image) -> Image.Image:
    """Composite transparent images onto a clean white background."""
    if img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    ):
        rgba = img.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(white_bg, rgba)
        return composited.convert("RGB")
    return img.convert("RGB")


def _extract_border_pixels(arr: np.ndarray, frac: float = 0.1) -> np.ndarray:
    """Return pixels along the outer border strip of a 2D image array."""
    h, w = arr.shape
    bh = max(1, int(round(h * frac)))
    bw = max(1, int(round(w * frac)))
    top = arr[:bh, :].ravel()
    bottom = arr[h - bh :, :].ravel()
    left = arr[bh : h - bh, :bw].ravel()
    right = arr[bh : h - bh, w - bw :].ravel()
    return np.concatenate([top, bottom, left, right])


def _remove_small_components_and_validate(binary: np.ndarray) -> np.ndarray:
    """Remove small isolated specks and reject blank or severely noisy masks."""
    h, w = binary.shape
    total_pixels = float(h * w)
    labeled, num_features = ndimage.label(binary, structure=np.ones((3, 3), dtype=int))

    if num_features == 0:
        raise PreprocessingError(
            "No digit stroke detected. The image appears blank or too faint."
        )

    counts = np.bincount(labeled.ravel())[1:]  # skip label 0 (background)
    largest_area = int(counts.max())
    total_fg = int(counts.sum())

    if largest_area < max(4, int(0.0005 * total_pixels)):
        raise PreprocessingError(
            "No clear digit stroke found; the detected marks are too tiny or faint."
        )

    # Pure random/static noise produces dozens of scattered fragments with no dominant stroke.
    if num_features > 45 and (largest_area / max(total_fg, 1)) < 0.30:
        raise PreprocessingError(
            "Image is too noisy or cluttered. Please upload a cropped photo of a single digit on plain paper."
        )

    min_component_area = max(3, int(0.03 * largest_area))
    keep_labels = np.where(counts >= min_component_area)[0] + 1
    cleaned = np.isin(labeled, keep_labels).astype(np.uint8)

    cleaned_fg = int(cleaned.sum())
    fg_ratio = cleaned_fg / total_pixels
    if cleaned_fg < 4 or fg_ratio < 0.0015:
        raise PreprocessingError(
            "No clear digit found after noise removal. Please check the uploaded image."
        )
    if fg_ratio > 0.65:
        raise PreprocessingError(
            "Too much dark area or uneven shadow detected. Please crop tightly around a single digit."
        )

    # Re-check component fragmentation after speck filtering
    _, clean_components = ndimage.label(cleaned, structure=np.ones((3, 3), dtype=int))
    if clean_components > 15 and (largest_area / max(cleaned_fg, 1)) < 0.35:
        raise PreprocessingError(
            "Image appears unreadable or contains too many disconnected marks. Upload one digit per image."
        )

    return cleaned


def _render_cream_maroon_8x8(features_8x8: np.ndarray, scale_factor: int = 32) -> Image.Image:
    """Render an 8x8 (0..16) array in the vintage cream-to-maroon palette (no black/blue)."""
    norm = np.clip(features_8x8 / 16.0, 0.0, 1.0)
    # Linear gradient from cream #FBF5E9 (251, 245, 233) to maroon #8C2F39 (140, 47, 57)
    cream = np.array([251.0, 245.0, 233.0])
    maroon = np.array([140.0, 47.0, 57.0])
    rgb = (cream * (1.0 - norm[..., None]) + maroon * norm[..., None]).astype(np.uint8)
    small = Image.fromarray(rgb)
    target_size = (8 * scale_factor, 8 * scale_factor)
    return small.resize(target_size, resample=Image.Resampling.NEAREST)


def _extract_foreground_mask(
    image_source: Union[str, Path, Image.Image, Any],
    max_working_dim: int = 512,
) -> Tuple[Image.Image, Image.Image, np.ndarray, bool, int]:
    """Load, orient, flatten, denoise, and Otsu-binarize an uploaded cheque image."""
    try:
        if isinstance(image_source, Image.Image):
            raw_img = image_source.copy()
        else:
            raw_img = Image.open(image_source)
    except Exception as exc:
        raise PreprocessingError(f"Could not read the uploaded image file: {exc}") from exc

    oriented = ImageOps.exif_transpose(raw_img)
    original_rgb = _flatten_transparency_to_white(oriented)
    orig_w, orig_h = original_rgb.size

    if orig_w < 4 or orig_h < 4:
        raise PreprocessingError("Image is too small to contain a readable digit.")

    # Downscale very large phone photos while keeping aspect ratio for fast, clean denoising
    working_rgb = original_rgb
    if max(orig_w, orig_h) > max_working_dim:
        scale = max_working_dim / float(max(orig_w, orig_h))
        new_size = (max(8, int(round(orig_w * scale))), max(8, int(round(orig_h * scale))))
        working_rgb = original_rgb.resize(new_size, resample=Image.Resampling.LANCZOS)

    gray_img = working_rgb.convert("L")
    gray_arr = np.asarray(gray_img, dtype=np.float64)

    # Check for blank or nearly uniform images before inversion
    dyn_range = float(np.percentile(gray_arr, 99.5) - np.percentile(gray_arr, 0.5))
    if float(gray_arr.max() - gray_arr.min()) < 18.0 or dyn_range < 12.0 or float(np.std(gray_arr)) < 2.5:
        raise PreprocessingError(
            "Blank or nearly uniform image detected. Please upload a clear digit image."
        )

    # Detect light background (standard paper/cheque) and invert so ink is bright
    border_pixels = _extract_border_pixels(gray_arr, frac=0.1)
    border_median = float(np.median(border_pixels))
    overall_median = float(np.median(gray_arr))
    was_inverted = border_median >= 128.0 or (border_median >= 110.0 and overall_median >= 128.0)

    ink_bright = (255.0 - gray_arr) if was_inverted else gray_arr.copy()

    # Noise suppression: gentle 3x3 median filter when image is large enough not to erase thin strokes
    h_w = min(ink_bright.shape)
    if h_w >= 48:
        ink_pil = Image.fromarray(np.clip(ink_bright, 0, 255).astype(np.uint8))
        ink_pil = ink_pil.filter(ImageFilter.MedianFilter(size=3))
        denoised = np.asarray(ink_pil, dtype=np.uint8)
    else:
        denoised = np.clip(ink_bright, 0, 255).astype(np.uint8)

    # Suppress subtle uneven paper illumination on large photos using gentle floor clipping
    bg_floor = float(np.percentile(_extract_border_pixels(denoised.astype(np.float64), frac=0.08), 85))
    if bg_floor > 15.0 and float(denoised.max()) - bg_floor > 40.0:
        adjusted = np.clip(denoised.astype(np.float64) - bg_floor * 0.7, 0, 255).astype(np.uint8)
    else:
        adjusted = denoised

    thresh = otsu_threshold(adjusted)
    binary = (adjusted > thresh).astype(np.uint8)

    fg_pixels = adjusted[binary == 1]
    bg_pixels = adjusted[binary == 0]
    if fg_pixels.size == 0 or bg_pixels.size == 0:
        raise PreprocessingError("Could not separate digit ink from background.")

    if float(fg_pixels.mean() - bg_pixels.mean()) < 18.0:
        raise PreprocessingError(
            "Contrast between digit and background is too low to read reliably."
        )

    return original_rgb, working_rgb, binary, was_inverted, thresh


def preprocess_digit_image(
    image_source: Union[str, Path, Image.Image, Any],
    max_working_dim: int = 512,
    canvas_padding: int = 0,
) -> PreprocessResult:
    """Preprocess an uploaded cheque digit image into an 8x8 (0..16) feature array.

    Steps:
    1. Load image, apply EXIF orientation, flatten transparency onto white, convert to grayscale.
    2. Validate image dimensions and contrast (reject blank/uniform images).
    3. Detect light paper background from outer border/median and invert so ink is bright.
    4. Remove high-frequency noise (adaptive median filter) and binarize with NumPy Otsu.
    5. Remove isolated noise specks and validate against blank/unreadable/static inputs.
    6. Crop tightly to the digit's bounding box.
    7. Fit into a 32x32 canvas (preserving aspect ratio) and center the digit.
    8. Sum ink pixels in each 4x4 block to produce an 8x8 matrix with values in 0..16.
    """
    original_rgb, _, binary, was_inverted, thresh = _extract_foreground_mask(
        image_source, max_working_dim=max_working_dim
    )
    orig_w, orig_h = original_rgb.size

    cleaned = _remove_small_components_and_validate(binary)

    # Crop tightly to the digit's bounding box
    ys, xs = np.where(cleaned > 0)
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    cropped = cleaned[y_min : y_max + 1, x_min : x_max + 1]

    ch, cw = cropped.shape
    # Fit into a 32x32 canvas keeping aspect ratio and centering it
    # Use a small inner margin (default 2px -> max 28x28) matching UCI load_digits framing,
    # unless the digit is extremely narrow/tall where aspect preservation naturally pads the other axis.
    inner_max = max(16, 32 - 2 * canvas_padding)
    scale_ratio = min(inner_max / float(ch), inner_max / float(cw))
    new_h = max(1, int(round(ch * scale_ratio)))
    new_w = max(1, int(round(cw * scale_ratio)))

    cropped_pil = Image.fromarray((cropped * 255).astype(np.uint8))
    # If downsizing significantly, BOX/BILINEAR preserves stroke continuity before re-binarizing
    resample = Image.Resampling.BILINEAR if (new_h < ch or new_w < cw) else Image.Resampling.NEAREST
    resized_pil = cropped_pil.resize((new_w, new_h), resample=resample)
    resized_bin = (np.asarray(resized_pil, dtype=np.uint8) >= 128).astype(np.uint8)

    canvas_32 = np.zeros((32, 32), dtype=np.uint8)
    y_offset = (32 - new_h) // 2
    x_offset = (32 - new_w) // 2
    canvas_32[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized_bin

    # Thicken thin pen strokes one step at a time until reaching load_digits() mean ink fraction (~0.30)
    target_ink_fraction = 0.30
    dilation_steps = 0
    while float(canvas_32.mean()) < target_ink_fraction and dilation_steps < 8:
        canvas_32 = ndimage.binary_dilation(canvas_32).astype(np.uint8)
        dilation_steps += 1

    # Sum ink pixels in each 4x4 block -> 8x8 array with integer values in 0..16
    blocks = canvas_32.reshape(8, 4, 8, 4)
    features_8x8 = blocks.sum(axis=(1, 3)).astype(np.float64)
    flat_features = features_8x8.reshape(1, 64)

    processed_8x8_pil = _render_cream_maroon_8x8(features_8x8, scale_factor=32)

    metadata: Dict[str, Any] = {
        "original_size": (orig_w, orig_h),
        "was_inverted": was_inverted,
        "otsu_threshold": int(thresh),
        "bbox": (x_min, y_min, x_max, y_max),
        "ink_ratio": round(float(cleaned.mean()), 4),
        "max_block_sum": int(features_8x8.max()),
    }

    return PreprocessResult(
        features_8x8=features_8x8,
        flat_features=flat_features,
        original_rgb=original_rgb,
        processed_32x32=canvas_32,
        processed_8x8_pil=processed_8x8_pil,
        metadata=metadata,
    )


def split_amount_into_digits(
    image_source: Union[str, Path, Image.Image, Any],
    max_working_dim: int = 1200,
) -> AmountSplitResult:
    """Split a handwritten number image into left-to-right digit crops.

    Uses 8-connected components on the Otsu-binarized foreground mask, ignoring
    tiny noise marks such as commas, decimal dots, and scanner specks.
    Touching digits remain merged in a single component and are not split.
    """
    original_rgb, working_rgb, binary, was_inverted, _ = _extract_foreground_mask(
        image_source, max_working_dim=max_working_dim
    )

    h, w = binary.shape
    total_pixels = float(h * w)
    labeled, num_features = ndimage.label(binary, structure=np.ones((3, 3), dtype=int))
    if num_features == 0:
        raise PreprocessingError("No digits detected. The uploaded amount image appears blank.")

    counts = np.bincount(labeled.ravel())[1:]
    largest_area = int(counts.max())
    total_fg = int(counts.sum())

    if largest_area < max(8, int(0.0003 * total_pixels)):
        raise PreprocessingError("Detected ink marks are too tiny or faint to read.")

    if num_features > 80 and (largest_area / max(total_fg, 1)) < 0.12:
        raise PreprocessingError(
            "Image contains too much scattered noise. Upload a clean photo of separated digits."
        )

    slices = ndimage.find_objects(labeled)
    raw_components = []
    for label_id, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        y_sl, x_sl = sl
        comp_h = int(y_sl.stop - y_sl.start)
        comp_w = int(x_sl.stop - x_sl.start)
        area = int(counts[label_id - 1])
        raw_components.append((label_id, y_sl.start, y_sl.stop, x_sl.start, x_sl.stop, comp_h, comp_w, area))

    if not raw_components:
        raise PreprocessingError("Could not locate any digit components in the image.")

    # Reference height from prominent strokes so tall narrow digits ('1') are kept
    # while short punctuation (commas, periods) and tiny specks are ignored.
    prominent_heights = [c[5] for c in raw_components if c[7] >= 0.25 * largest_area]
    ref_height = float(np.percentile(prominent_heights, 75)) if prominent_heights else float(max(c[5] for c in raw_components))

    min_digit_area = max(8, int(0.04 * largest_area))
    min_digit_height = max(6.0, 0.42 * ref_height)

    kept = [
        c for c in raw_components
        if c[7] >= min_digit_area and c[5] >= min_digit_height and c[6] >= 2
    ]

    if not kept:
        raise PreprocessingError(
            "Only tiny marks or noise were found. Upload clearly separated handwritten digits."
        )

    if len(kept) > 20:
        raise PreprocessingError(
            "Too many separate marks detected to parse as a single cheque amount."
        )

    # Sort strictly left-to-right (x_start, then y_start)
    kept.sort(key=lambda c: (c[3], c[1]))

    working_arr = np.asarray(working_rgb, dtype=np.uint8)
    if not was_inverted:
        working_arr = 255 - working_arr

    crops: List[AmountDigitCrop] = []
    for idx, (label_id, y0, y1, x0, x1, comp_h, comp_w, area) in enumerate(kept, start=1):
        sub_labels = labeled[y0:y1, x0:x1]
        comp_mask = sub_labels == label_id
        other_mask = (sub_labels != 0) & (sub_labels != label_id)
        dilated_mask = ndimage.binary_dilation(comp_mask, iterations=1) & (~other_mask)

        isolated_rgb = np.full((comp_h, comp_w, 3), 255, dtype=np.uint8)
        isolated_rgb[dilated_mask] = working_arr[y0:y1, x0:x1][dilated_mask]

        pad = max(6, int(round(0.14 * max(comp_h, comp_w))))
        padded_rgb = np.full((comp_h + 2 * pad, comp_w + 2 * pad, 3), 255, dtype=np.uint8)
        padded_rgb[pad : pad + comp_h, pad : pad + comp_w] = isolated_rgb

        crops.append(
            AmountDigitCrop(
                index=idx,
                crop_image=Image.fromarray(padded_rgb),
                bbox=(x0, y0, x1, y1),
                area=area,
            )
        )

    ignored_count = len(raw_components) - len(kept)
    return AmountSplitResult(
        source_image=original_rgb,
        crops=crops,
        ignored_components=ignored_count,
    )
