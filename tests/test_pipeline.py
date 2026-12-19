import json

import numpy as np
import pydicom
import pytest
import torch
from PIL import Image

from conftest import make_dummy_network, synthetic_scout, write_scout_dicom
from imlscout import find_scouts, read_scout, render_synthesis
from imlscout.cli import main
from imlscout.model import load_network


def test_analyze_arrays(scout_model):
    analysis = scout_model.analyze(synthetic_scout(seed=1), synthetic_scout(seed=2))
    p = analysis.prediction
    assert np.isfinite(p.age)
    assert 0 <= p.age_ci95_low <= p.age_ci95_high <= 100
    assert p.sex in ("F", "M", "I")
    assert analysis.gradcam_age["frontal"].shape == (1024, 256)
    assert analysis.gradcam_sex["lateral"].shape == (1024, 256)
    image = render_synthesis(analysis)
    assert image.size == (800, 600) and image.mode == "RGB"
    json.dumps(p.to_dict())


def test_combination_weights(scout_model, config):
    a = scout_model.analyze(synthetic_scout(seed=1), synthetic_scout(seed=2), gradcam=False)
    p = a.prediction
    assert p.age == pytest.approx(p.age_frontal * config["AgeLRF"] + p.age_lateral * config["AgeLRP"])
    assert p.sex_score == pytest.approx(p.sex_score_frontal * config["SexLRF"]
                                        + p.sex_score_lateral * config["SexLRP"])
    assert a.gradcam_age is None


def test_find_scouts(tmp_path):
    write_scout_dicom(tmp_path / "f_short.dcm", "frontal", length=300)
    write_scout_dicom(tmp_path / "f_long.dcm", "frontal", length=900)
    write_scout_dicom(tmp_path / "l.dcm", "lateral")
    write_scout_dicom(tmp_path / "axial.dcm", "frontal", localizer=False, length=2000)
    (tmp_path / "notes.txt").write_text("not a dicom")
    # Synthesis written by the original Orthanc module: copy of the frontal header
    synth = write_scout_dicom(tmp_path / "synth.dcm", "frontal", length=5000)
    ds = pydicom.dcmread(synth)
    ds.SeriesDescription = "IML-SCOUT - Scout"
    ds.save_as(synth)
    frontal, lateral = find_scouts(tmp_path)
    assert frontal.source.endswith("f_long.dcm")
    assert lateral.source.endswith("l.dcm")
    assert frontal.orientation == "frontal" and lateral.orientation == "lateral"


def test_find_scouts_errors(tmp_path):
    write_scout_dicom(tmp_path / "f.dcm", "frontal")
    with pytest.raises(ValueError, match="lateral"):
        find_scouts(tmp_path)
    write_scout_dicom(tmp_path / "l.dcm", "lateral", study_uid="9.9.9")
    with pytest.raises(ValueError, match="studies"):
        find_scouts(tmp_path)


def test_swapped_views_warning(scout_model, tmp_path):
    f = read_scout(write_scout_dicom(tmp_path / "f.dcm", "frontal"))
    l = read_scout(write_scout_dicom(tmp_path / "l.dcm", "lateral"))
    p = scout_model.analyze(l, f, gradcam=False).prediction
    assert any("looks like" in w for w in p.warnings)


def test_read_png16(tmp_path):
    arr = synthetic_scout(500, 200)
    Image.fromarray(arr.astype(np.uint16)).save(tmp_path / "s.png")
    s = read_scout(tmp_path / "s.png")
    assert s.pixels.shape == (500, 200)
    assert s.pixels.max() > 255  # 16-bit range kept


def test_cli_dicom_dir(tmp_path, model_files, capsys):
    study = tmp_path / "study"
    study.mkdir()
    write_scout_dicom(study / "f.dcm", "frontal")
    write_scout_dicom(study / "l.dcm", "lateral", seed=3)
    out = tmp_path / "out"
    code = main(["--dicom-dir", str(study), "-o", str(out), "--dicom", "--json",
                 "--model", str(model_files[0]), "--quantile-model", str(model_files[1])])
    assert code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["inputs"]["patient_id"] == "TEST001"
    assert Image.open(result["outputs"]["jpeg"]).size == (800, 600)
    ds = pydicom.dcmread(result["outputs"]["dicom"])
    assert ds.StudyInstanceUID == "1.2.3.4"
    assert ds.PatientID == "TEST001"
    assert ds.SeriesNumber == 1002
    assert ds.pixel_array.shape == (600, 800, 3)
    assert json.load(open(result["outputs"]["json"]))["sex"]["prediction"] in ("F", "M", "I")


def test_cli_files(tmp_path, model_files, capsys):
    np.save(tmp_path / "f.npy", synthetic_scout(seed=4))
    np.save(tmp_path / "l.npy", synthetic_scout(seed=5))
    code = main(["-f", str(tmp_path / "f.npy"), "-l", str(tmp_path / "l.npy"), "-o", str(tmp_path),
                 "--no-gradcam", "--prefix", "case 1",
                 "--model", str(model_files[0]), "--quantile-model", str(model_files[1])])
    assert code == 0
    assert "Age estimé" in capsys.readouterr().out
    assert (tmp_path / "case_1_imlscout.jpg").exists()


def test_cli_missing_model(tmp_path, capsys):
    np.save(tmp_path / "f.npy", synthetic_scout())
    code = main(["-f", str(tmp_path / "f.npy"), "-l", str(tmp_path / "f.npy"),
                 "--model", str(tmp_path / "nope.pth"), "--quantile-model", str(tmp_path / "nope.pkl")])
    assert code == 1
    assert "Model not found" in capsys.readouterr().err


def test_lfs_pointer_detected(tmp_path):
    path = tmp_path / "m.pth"
    path.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1\n")
    with pytest.raises(RuntimeError, match="git lfs pull"):
        load_network(path)


def test_state_dict_model(tmp_path):
    net = make_dummy_network()
    torch.save(net.state_dict(), tmp_path / "sd.pth")
    loaded = load_network(tmp_path / "sd.pth")
    x = torch.randn(1, 1, 1024, 256)
    with torch.no_grad():
        torch.testing.assert_close(loaded(x), net.module.eval()(x))
