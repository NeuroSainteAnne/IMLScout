"""Checks with the real model files in models/ (skipped when they are absent,
e.g. in CI where Git LFS files are not downloaded)."""

from pathlib import Path

import numpy as np
import pytest

from conftest import synthetic_scout
from imlscout import load_config

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "iml-scout-model.pth"
QUANTILE = ROOT / "models" / "iml-scout-quantilemodel.pkl"


def _available(path):
    return path.exists() and not path.read_bytes()[:30].startswith(b"version https://git-lfs")


pytestmark = pytest.mark.skipif(not (_available(MODEL) and _available(QUANTILE)),
                                reason="real model files not available (git lfs pull)")


@pytest.fixture(scope="module")
def real():
    from imlscout import IMLScout
    return IMLScout(load_config(overrides={"imlscoutmodel": str(MODEL), "quantilemodel": str(QUANTILE)}))


def test_real_network_structure(real):
    assert real.network.Conv2d_1a_3x3.conv.in_channels == 1
    assert real.network.num_classes == 2
    assert len(real.quantile_model) == 999


def test_real_quantiles_are_consistent(real):
    # The 999 quantile regressions are fitted independently, so neighbouring
    # quantiles can cross slightly (a few years at the extremes of age);
    # only the overall consistency is checked.
    for age in (10.0, 40.0, 80.0):
        q = real.age_quantiles(age)
        assert q[25 - 1] < q[500 - 1] < q[975 - 1]
        assert abs(q[500 - 1] - age) < 2


def test_real_analysis_runs(real):
    analysis = real.analyze(synthetic_scout(seed=1), synthetic_scout(seed=2))
    p = analysis.prediction
    assert np.isfinite(p.age) and np.isfinite(p.sex_score)
    assert analysis.gradcam_age["frontal"].shape == (1024, 256)
