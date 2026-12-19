"""Image preprocessing for IML-Scout.

The steps below reproduce, exactly, the preprocessing used when the model was
trained (see the original ``oai_imlscout.py``). Do not change them unless the
model is retrained: the network is sensitive to the input distribution.

Pipeline for each scout:

1. percentile normalisation: the 5th percentile maps to -1, the 95th to +1;
2. rescaling to fit a 1024 x 256 frame (rows x columns), then centred
   padding (5th percentile value) or centred cropping;
3. clipping of the values to [-5, 5];
4. standardisation with the global mean / std of the training set.
"""

from __future__ import annotations

import numpy as np
from skimage.transform import rescale

TARGET_ROWS = 1024
TARGET_COLS = 256


def percentile_normalize(image: np.ndarray) -> np.ndarray:
    """Map the 5th percentile to -1 and the 95th percentile to +1."""
    image = np.asarray(image, dtype=np.float64)
    low, high = np.percentile(image, [5, 95])
    value_range = high - low
    if value_range <= 0:
        raise ValueError(
            "The image is (almost) uniform: its 5th and 95th percentiles are equal. "
            "It is probably not a scout image."
        )
    return 2.0 * (image - low) / value_range - 1.0


def autorescale(
    image: np.ndarray,
    target_rows: int = TARGET_ROWS,
    target_cols: int = TARGET_COLS,
    margin: float = 16.0,
    pad_with_low_percentile: bool = True,
    prevent_downscaling: bool = False,
) -> tuple[np.ndarray, float]:
    """Rescale, pad and crop ``image`` to exactly ``(target_rows, target_cols)``.

    - If the image is larger than the target (plus ``margin``) it is downscaled
      so that it fits entirely in the frame, then padded.
    - If it is smaller than the target (minus ``margin``) it is upscaled so that
      it covers the frame, then cropped.
    - Otherwise it is only padded / cropped (centred).

    Padding uses the 5th percentile value when ``pad_with_low_percentile`` is
    True (the behaviour used for the model), otherwise edge values.

    Returns the processed image and the scaling factor applied.
    """
    image = np.asarray(image)
    rows, cols = image.shape
    scaling = 1.0

    if (rows > target_rows + margin or cols > target_cols + margin) and not prevent_downscaling:
        scaling = min(target_rows / rows, target_cols / cols)
    elif rows < target_rows - margin or cols < target_cols - margin:
        scaling = max(target_rows / rows, target_cols / cols)

    if scaling != 1:
        # Same call (default arguments) as during training.
        image = rescale(image, scaling)

    rows, cols = image.shape

    # Centred padding
    pad_rows = max(target_rows - rows, 0)
    pad_cols = max(target_cols - cols, 0)
    if pad_rows or pad_cols:
        pad_width = (
            (pad_rows // 2, pad_rows - pad_rows // 2),
            (pad_cols // 2, pad_cols - pad_cols // 2),
        )
        if pad_with_low_percentile:
            fill = np.percentile(image, 5)
            image = np.pad(image, pad_width, mode="constant", constant_values=(fill, fill))
        else:
            image = np.pad(image, pad_width, mode="edge")

    # Centred cropping
    if rows > target_rows:
        start = (rows - target_rows) // 2
        image = image[start:start + target_rows, :]
    if cols > target_cols:
        start = (cols - target_cols) // 2
        image = image[:, start:start + target_cols]

    assert image.shape == (target_rows, target_cols), image.shape
    return image, scaling


def preprocess_scout(
    pixels: np.ndarray,
    global_mean: float,
    global_std: float,
    clip: float = 5.0,
) -> np.ndarray:
    """Full preprocessing of one scout. Returns a float32 array (1024, 256)."""
    pixels = np.asarray(pixels)
    if pixels.ndim != 2:
        raise ValueError(f"A 2D grayscale image is expected, got shape {pixels.shape}")
    image = percentile_normalize(pixels)
    image, _ = autorescale(image, TARGET_ROWS, TARGET_COLS, pad_with_low_percentile=True)
    image = np.clip(image, -clip, clip)
    image = (image - global_mean) / global_std
    return image.astype(np.float32)
