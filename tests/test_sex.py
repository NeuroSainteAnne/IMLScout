import pytest

from imlscout.config import DEFAULT_CONFIG
from imlscout.model import classify_sex, format_percent


@pytest.mark.parametrize("score, sex, confidence, strict", [
    (4.0, "F", "high", "F"),
    (3.5, "F", "high", "F"),
    (2.3, "F", "low", "I"),
    (1.0, "I", None, "I"),
    (0.0, "M", "low", "I"),
    (-0.5, "M", "low", "I"),
    (-1.01, "M", "high", "M"),
    (-3.0, "M", "high", "M"),
])
def test_thresholds(score, sex, confidence, strict):
    s, c, p, st = classify_sex(score, DEFAULT_CONFIG)
    assert (s, c, st) == (sex, confidence, strict)
    assert (p is None) == (sex == "I")
    if p is not None:
        assert 50 <= p <= 100


def test_format_percent():
    assert format_percent(97.2) == ">95%"
    assert format_percent(95.4) == "95%"
    assert format_percent(None) == ""
