"""Export of the synthesis image as a DICOM Secondary Capture, in the same
study as the source scouts (to send it back to a PACS / Orthanc)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pydicom
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, PYDICOM_IMPLEMENTATION_UID, generate_uid

SECONDARY_CAPTURE = "1.2.840.10008.5.1.4.1.1.7"

COPIED_TAGS = (
    "PatientName", "PatientID", "PatientBirthDate", "PatientSex", "PatientAge",
    "StudyInstanceUID", "StudyDate", "StudyTime", "StudyID", "AccessionNumber",
    "StudyDescription", "ReferringPhysicianName", "InstitutionName", "Modality",
    "SpecificCharacterSet",
)


def synthesis_to_dicom(image: Image.Image, reference: pydicom.Dataset) -> FileDataset:
    """Build a Secondary Capture holding ``image``, attached to the study of ``reference``.

    As in the original module: new series, SeriesNumber = 1001 + that of the
    scout, SeriesDescription = "IML-SCOUT - " + that of the scout.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    now = dt.datetime.now()

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SECONDARY_CAPTURE
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID

    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    for keyword in COPIED_TAGS:
        if keyword in reference:
            setattr(ds, keyword, reference.data_element(keyword).value)
    if "StudyInstanceUID" not in ds:
        ds.StudyInstanceUID = generate_uid()
    ds.Modality = ds.get("Modality", "OT")

    ds.SOPClassUID = SECONDARY_CAPTURE
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.SeriesInstanceUID = generate_uid()
    ds.SeriesNumber = 1001 + int(reference.get("SeriesNumber", 0) or 0)
    ds.SeriesDescription = ("IML-SCOUT - " + str(reference.get("SeriesDescription", ""))).strip(" -")
    ds.InstanceNumber = 1
    ds.ImageType = ["DERIVED", "SECONDARY"]
    ds.ConversionType = "WSD"
    ds.SeriesDate = ds.ContentDate = now.strftime("%Y%m%d")
    ds.SeriesTime = ds.ContentTime = now.strftime("%H%M%S")

    ds.Rows, ds.Columns = rgb.shape[:2]
    ds.SamplesPerPixel = 3
    ds.PhotometricInterpretation = "RGB"
    ds.PlanarConfiguration = 0
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = rgb.tobytes()

    if int(pydicom.__version__.split(".")[0]) < 3:  # pydicom 2.x
        ds.is_little_endian = True
        ds.is_implicit_VR = False
    return ds


def save_dicom(ds: FileDataset, path) -> None:
    try:
        ds.save_as(path, enforce_file_format=True)  # pydicom >= 3
    except TypeError:
        ds.save_as(path, write_like_original=False)  # pydicom 2.x
