"""Fixtures: a randomly initialised network and a fake quantile model with the
same structure as the real ones, and synthetic DICOM scouts."""

import pickle

import numpy as np
import pydicom
import pytest
import torch
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
from sklearn.linear_model import LinearRegression
import timm

from imlscout import load_config


def make_dummy_network():
    torch.manual_seed(0)
    # Same structure as the real model: timm Inception v3, 1 input channel,
    # 2 outputs (age, sex), saved wrapped in DataParallel
    net = timm.create_model("inception_v3", pretrained=False, num_classes=2, in_chans=1)
    # Calibrate the BatchNorm statistics on random data, and use a small output
    # layer, so that the outputs stay in a plausible range (age ~40, sex ~0)
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None
    net.train()
    with torch.no_grad():
        net(torch.randn(4, 1, 1024, 256))
        torch.nn.init.normal_(net.fc.weight, std=0.05)
        net.fc.bias.copy_(torch.tensor([40.0, 0.5]))
    net.eval()
    return torch.nn.DataParallel(net)


def make_dummy_quantile_model():
    x = np.arange(0, 100, dtype=float)[:, None]
    return {q: LinearRegression().fit(x, x[:, 0] + (q - 500) / 25) for q in range(1, 1000)}


@pytest.fixture(scope="session")
def model_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("models")
    torch.save(make_dummy_network(), d / "iml-scout-model.pth")
    with open(d / "iml-scout-quantilemodel.pkl", "wb") as f:
        pickle.dump(make_dummy_quantile_model(), f)
    return d / "iml-scout-model.pth", d / "iml-scout-quantilemodel.pkl"


@pytest.fixture(scope="session")
def config(model_files):
    return load_config(overrides={"imlscoutmodel": str(model_files[0]),
                                  "quantilemodel": str(model_files[1])})


@pytest.fixture(scope="session")
def scout_model(config):
    from imlscout import IMLScout
    return IMLScout(config)


def synthetic_scout(rows=888, cols=512, seed=0):
    """A body-like ellipse with noise, in CT-like values."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:rows, 0:cols]
    body = ((xx - cols / 2) / (cols * 0.35)) ** 2 + ((yy - rows / 2) / (rows * 0.48)) ** 2 < 1
    img = np.where(body, 1100, 0) + rng.normal(0, 30, (rows, cols))
    return np.clip(img, 0, 4095).astype(np.uint16)


def write_scout_dicom(path, orientation, rows=888, cols=512, study_uid=None, length=600.0,
                      localizer=True, seed=0):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.PatientName = "Test^Patient"
    ds.PatientID = "TEST001"
    ds.StudyInstanceUID = study_uid or "1.2.3.4"
    ds.SeriesInstanceUID = generate_uid()
    ds.SeriesNumber = 1
    ds.SeriesDescription = "Scout"
    ds.Modality = "CT"
    ds.ImageType = ["ORIGINAL", "PRIMARY", "LOCALIZER"] if localizer else ["ORIGINAL", "PRIMARY", "AXIAL"]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 0, -1] if orientation == "frontal" else [0, 1, 0, 0, 0, -1]
    ds.PixelSpacing = [0.7, 0.7]
    ds.add_new(0x00271050, "FL", 0.0)
    ds.add_new(0x00271051, "FL", length)
    pixels = synthetic_scout(rows, cols, seed)
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.PixelData = pixels.tobytes()
    try:
        ds.save_as(path, enforce_file_format=True)
    except TypeError:
        ds.is_little_endian, ds.is_implicit_VR = True, False
        ds.save_as(path, write_like_original=False)
    return path
