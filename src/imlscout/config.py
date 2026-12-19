"""Configuration of IML-Scout.

The parameter names are those of the original Orthanc/OAI configuration file
(``oai_imlscout.json``), so that file can be passed as is with ``--config``:
keys that IML-Scout does not use (``ClassName``, ``CallingAET``...) are ignored,
and ``//`` or ``/* */`` comments are accepted.

Order of precedence (highest first): command line options, environment
variables ``IMLSCOUT_MODEL`` / ``IMLSCOUT_QUANTILE_MODEL``, configuration file,
default values below.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

MODEL_FILENAME = "iml-scout-model.pth"
QUANTILE_MODEL_FILENAME = "iml-scout-quantilemodel.pkl"

DEFAULT_CONFIG: dict[str, Any] = {
    # Model files (relative paths: see resolve_model_paths)
    "imlscoutmodel": f"models/{MODEL_FILENAME}",
    "quantilemodel": f"models/{QUANTILE_MODEL_FILENAME}",
    # Weights combining the frontal (F) and lateral (P = profil) predictions
    "AgeLRF": 0.624940,
    "AgeLRP": 0.376669,
    "SexLRF": 0.836406,
    "SexLRP": 0.500140,
    # Thresholds on the combined sex score (> 0 = female, < 0 = male)
    "threshold_F_weak": 2.3,
    "threshold_F_strong": 3.5,
    "threshold_M_weak": 0.0,
    "threshold_M_strong": -1.01,
    # Standardisation of the input images (training set statistics)
    "global_mean": -0.3948318362236023,
    "global_std": 0.7056387066841125,
    # Below this number of rows a scout is considered too short (warning)
    "minimal_row_number": 100,
}

USED_KEYS = set(DEFAULT_CONFIG)
_REPO_ROOT = Path(__file__).resolve().parents[2]


def strip_json_comments(text: str) -> str:
    """Remove ``//`` and ``/* */`` comments from JSON text (outside strings)."""
    out = []
    i, n = 0, len(text)
    in_string = False
    while i < n:
        c = text[i]
        if in_string:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                in_string = False
            i += 1
        elif c == '"':
            in_string = True
            out.append(c)
            i += 1
        elif text.startswith("//", i):
            while i < n and text[i] != "\n":
                i += 1
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = n if end == -1 else end + 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _default_model_path(filename: str) -> str:
    """Look for ``models/<filename>`` in the current directory, then in the repository."""
    for base in (Path.cwd(), _REPO_ROOT):
        candidate = base / "models" / filename
        if candidate.exists():
            return str(candidate)
    return str(Path.cwd() / "models" / filename)


def load_config(
    path: str | os.PathLike | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the configuration (defaults < file < environment < overrides)."""
    config = dict(DEFAULT_CONFIG)
    config["imlscoutmodel"] = _default_model_path(MODEL_FILENAME)
    config["quantilemodel"] = _default_model_path(QUANTILE_MODEL_FILENAME)

    if path is not None:
        path = Path(path)
        with open(path, encoding="utf-8") as f:
            data = json.loads(strip_json_comments(f.read()))
        for key in ("imlscoutmodel", "quantilemodel"):
            # Relative model paths in a file are relative to that file
            if key in data and not Path(data[key]).is_absolute():
                data[key] = str((path.parent / data[key]).resolve())
        config.update({k: v for k, v in data.items() if k in USED_KEYS})

    if os.environ.get("IMLSCOUT_MODEL"):
        config["imlscoutmodel"] = os.environ["IMLSCOUT_MODEL"]
    if os.environ.get("IMLSCOUT_QUANTILE_MODEL"):
        config["quantilemodel"] = os.environ["IMLSCOUT_QUANTILE_MODEL"]

    if overrides:
        config.update({k: v for k, v in overrides.items() if v is not None})
    return config
