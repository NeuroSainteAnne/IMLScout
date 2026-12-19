import numpy as np
import pytest
from skimage.transform import rescale

from imlscout.preprocessing import autorescale, percentile_normalize, preprocess_scout


def original_autorescale(image, zeropadding=False, givescale=False, targetX=512.0, targetY=256.0,
                         margin=16.0, preventNegativeScaling=False):
    """Verbatim copy of the original implementation (oai_imlscout.py)."""
    scaling = 1
    if image.shape[0] > (targetX + margin) or image.shape[1] > (targetY + margin) and not preventNegativeScaling:
        scalingX = targetX/image.shape[0]
        scalingY = targetY/image.shape[1]
        scaling = min(scalingX, scalingY)
    elif image.shape[0] < (targetX - margin) or image.shape[1] < (targetY - margin):
        scalingX = targetX/image.shape[0]
        scalingY = targetY/image.shape[1]
        scaling = max(scalingX, scalingY)
    if scaling != 1:
        image = rescale(image, scaling)
    orig_shape = image.shape
    padx1 = padx2 = pady1 = pady2 = 0
    if orig_shape[0] < targetX or orig_shape[1] < targetY:
        if orig_shape[0] < targetX:
            padx1 = int((targetX - orig_shape[0])/2)
            padx2 = int(targetX - orig_shape[0] - padx1)
        if orig_shape[1] < 256:
            pady1 = int((targetY - orig_shape[1])/2)
            pady2 = int(targetY - orig_shape[1] - pady1)
        if zeropadding:
            constantval = np.percentile(image, 5)
            image = np.pad(image, ((padx1, padx2), (pady1, pady2)), mode="constant",
                           constant_values=(constantval, constantval))
        else:
            image = np.pad(image, ((padx1, padx2), (pady1, pady2)), mode="edge")
    if orig_shape[0] > targetX or orig_shape[1] > targetY:
        if orig_shape[0] > targetX:
            cutx1 = int((orig_shape[0]-targetX)/2)
            cutx2 = int(orig_shape[0] - targetX - cutx1)
            image = image[cutx1:-cutx2, :]
        if orig_shape[1] > targetY:
            cuty1 = int((orig_shape[1]-targetY)/2)
            cuty2 = int(orig_shape[1] - targetY - cuty1)
            image = image[:, cuty1:-cuty2]
    return (image, scaling) if givescale else image


SHAPES = [(888, 512), (1024, 256), (1500, 512), (700, 512), (512, 512), (1030, 260),
          (1100, 200), (1035, 250), (400, 100), (2000, 300), (1020, 270)]


@pytest.mark.parametrize("shape", SHAPES)
def test_autorescale_matches_original(shape):
    rng = np.random.default_rng(1)
    image = percentile_normalize(rng.normal(size=shape))
    expected = original_autorescale(image, targetX=1024.0, targetY=256.0, zeropadding=True)
    got, _ = autorescale(image, 1024, 256, pad_with_low_percentile=True)
    assert got.shape == (1024, 256)
    np.testing.assert_array_equal(got, expected)


def test_percentile_normalize():
    image = np.arange(101, dtype=float)
    out = percentile_normalize(image)
    assert out[5] == pytest.approx(-1)
    assert out[95] == pytest.approx(1)


def test_uniform_image_rejected():
    with pytest.raises(ValueError):
        percentile_normalize(np.ones((100, 100)))


def test_preprocess_scout_shape_and_clip():
    rng = np.random.default_rng(2)
    out = preprocess_scout(rng.integers(0, 4000, (888, 512)), -0.39, 0.70)
    assert out.shape == (1024, 256) and out.dtype == np.float32
    assert out.max() <= (5 + 0.39) / 0.70 + 1e-5
