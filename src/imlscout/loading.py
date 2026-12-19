"""Reading of scout images (DICOM, PNG/TIFF/JPEG, NumPy) and automatic
selection of the frontal and lateral scouts in a DICOM folder."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom
from PIL import Image
from pydicom.errors import InvalidDicomError

log = logging.getLogger(__name__)

FRONTAL = "frontal"
LATERAL = "lateral"


@dataclass
class ScoutImage:
    """A 2D scout image and, when available, its DICOM header."""

    pixels: np.ndarray
    source: str = "<array>"
    dataset: pydicom.Dataset | None = field(default=None, repr=False)

    @property
    def orientation(self) -> str | None:
        return dicom_orientation(self.dataset) if self.dataset is not None else None

    @property
    def rows(self) -> int:
        return int(self.pixels.shape[0])

    @property
    def patient_id(self) -> str | None:
        if self.dataset is None:
            return None
        return str(self.dataset.get("PatientID", "")) or None


def dicom_orientation(ds: pydicom.Dataset) -> str | None:
    """Frontal / lateral view from ImageOrientationPatient.

    The first direction cosines give the direction of the image rows: along the
    patient's left-right axis (x) for a frontal scout, along the
    antero-posterior axis (y) for a lateral scout.
    """
    iop = ds.get("ImageOrientationPatient")
    if iop is None or len(iop) < 2:
        return None
    x, y = float(iop[0]), float(iop[1])
    if abs(abs(x) - 1) < 0.1 and abs(y) < 0.1:
        return FRONTAL
    if abs(x) < 0.1 and abs(abs(y) - 1) < 0.1:
        return LATERAL
    return None


def scout_length(ds: pydicom.Dataset) -> float:
    """Length covered by the scout, used to choose the longest one.

    Uses the GE private tags (0027,1050)/(0027,1051) (scan start / end
    location) like the original module, otherwise Rows x PixelSpacing.
    """
    try:
        return abs(float(ds[0x0027, 0x1050].value) - float(ds[0x0027, 0x1051].value))
    except (KeyError, TypeError, ValueError):
        pass
    rows = float(ds.get("Rows", 0) or 0)
    spacing = ds.get("PixelSpacing")
    if spacing is not None and len(spacing) >= 1:
        return rows * float(spacing[0])
    return rows


def _pixels_from_dataset(ds: pydicom.Dataset, source: str) -> np.ndarray:
    pixels = ds.pixel_array
    if pixels.ndim == 3:
        if int(ds.get("SamplesPerPixel", 1)) == 1:
            log.warning("%s: multi-frame DICOM, only the first frame is used", source)
            pixels = pixels[0]
        else:
            raise ValueError(f"{source}: color DICOM images are not supported")
    if ds.get("PhotometricInterpretation") == "MONOCHROME1":
        log.warning(
            "%s: MONOCHROME1 image (inverted grayscale). The model was trained on "
            "CT scouts (MONOCHROME2); the result may be unreliable.",
            source,
        )
    return pixels


def read_scout(path: str | os.PathLike) -> ScoutImage:
    """Read a scout from a DICOM file, a standard image file or a ``.npy`` file.

    For non-DICOM files the image must be oriented as displayed (head at the
    top) and should ideally keep the original dynamic range (16-bit PNG/TIFF
    rather than 8-bit JPEG).
    """
    path = Path(path)
    source = str(path)
    if path.suffix.lower() == ".npy":
        return ScoutImage(np.load(path), source)

    try:
        ds = pydicom.dcmread(path)
    except InvalidDicomError:
        ds = None
    if ds is not None:
        if "PixelData" not in ds:
            raise ValueError(f"{source}: DICOM file without image data")
        return ScoutImage(_pixels_from_dataset(ds, source), source, ds)

    with Image.open(path) as img:
        if img.mode in ("I;16", "I;16B", "I;16L", "I", "F", "L"):
            pixels = np.asarray(img)
        else:
            pixels = np.asarray(img.convert("L"))
    log.info("%s: non-DICOM image, shape %s, dtype %s", source, pixels.shape, pixels.dtype)
    return ScoutImage(pixels.astype(np.float64), source)


def as_scout(obj: "ScoutImage | np.ndarray | str | os.PathLike") -> ScoutImage:
    if isinstance(obj, ScoutImage):
        return obj
    if isinstance(obj, np.ndarray):
        return ScoutImage(obj)
    return read_scout(obj)


def find_scouts(directory: str | os.PathLike) -> tuple[ScoutImage, ScoutImage]:
    """Find the frontal and lateral scouts in a folder of DICOM files.

    Only images whose ImageType contains ``LOCALIZER`` are considered; for each
    orientation the longest scout is kept. All the files must belong to a
    single study.
    """
    best: dict[str, tuple[float, Path]] = {}
    studies: set[str] = set()
    for root, _, files in os.walk(directory):
        for name in sorted(files):
            path = Path(root) / name
            try:
                ds = pydicom.dcmread(path, stop_before_pixels=True)
            except (InvalidDicomError, OSError):
                continue
            image_type = [str(v).upper() for v in (ds.get("ImageType") or [])]
            if "LOCALIZER" not in image_type:
                continue
            # Skip IML-Scout's own outputs: the original Orthanc module copied the
            # frontal scout's header (LOCALIZER, orientation...) into its synthesis
            description = str(ds.get("SeriesDescription", "")).upper().replace("-", "")
            if "IMLSCOUT" in description or int(ds.get("SamplesPerPixel", 1) or 1) != 1:
                log.info("%s: IML-Scout synthesis or color image, ignored", path)
                continue
            orientation = dicom_orientation(ds)
            if orientation is None:
                log.info("%s: localizer with unknown orientation, ignored", path)
                continue
            studies.add(str(ds.get("StudyInstanceUID", "")))
            length = scout_length(ds)
            if orientation not in best or length > best[orientation][0]:
                best[orientation] = (length, path)

    if len(studies) > 1:
        raise ValueError(
            f"{directory}: localizers from {len(studies)} different studies were found; "
            "give a folder containing a single study, or use --frontal/--lateral."
        )
    missing = [o for o in (FRONTAL, LATERAL) if o not in best]
    if missing:
        raise ValueError(f"{directory}: no {' / '.join(missing)} localizer found")
    log.info("Frontal scout: %s", best[FRONTAL][1])
    log.info("Lateral scout: %s", best[LATERAL][1])
    return read_scout(best[FRONTAL][1]), read_scout(best[LATERAL][1])
