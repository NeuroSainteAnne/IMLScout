"""Age and sex estimation from a frontal and a lateral CT scout."""

from __future__ import annotations

import logging
import os
import pickle
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.special import expit
from scipy.stats import gaussian_kde

from .config import load_config
from .loading import FRONTAL, LATERAL, ScoutImage, as_scout
from .preprocessing import preprocess_scout

log = logging.getLogger(__name__)

QUANTILES = range(1, 1000)  # per mille: 1 to 999
AGE_GRID = np.arange(0, 100, 1)
TARGET_AGE = 0  # model output index for age
TARGET_SEX = 1  # model output index for sex (logit, > 0 = female)
GRADCAM_LAYERS = ("Mixed_7a", "Mixed_7b", "Mixed_7c", "Mixed_6e")


@dataclass
class Prediction:
    """Result of an analysis. Ages are in years, probabilities in percent."""

    age: float
    age_ci95_low: float
    age_ci95_high: float
    age_frontal: float
    age_lateral: float
    sex: str  # "F", "M" or "I" (indeterminate zone)
    sex_confidence: str | None  # "high", "low" or None when indeterminate
    sex_probability: float | None  # probability of the predicted sex, None if "I"
    sex_strict: str  # "F" / "M" only with high confidence, otherwise "I"
    sex_score: float  # combined logit (> 0 = female)
    sex_score_frontal: float
    sex_score_lateral: float
    warnings: list[str] = field(default_factory=list)

    @property
    def sex_text(self) -> str:
        """Text shown on the synthesis image (French)."""
        text = {"F": "Femme", "M": "Homme", "I": "Indéterminé"}[self.sex]
        if self.sex_confidence is not None:
            degree = "probabilité élevée" if self.sex_confidence == "high" else "probabilité basse"
            text += f" ({degree} {format_percent(self.sex_probability)})"
        return text

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return {
            "age": {
                "estimate": round(d["age"], 2),
                "ci95": [d["age_ci95_low"], d["age_ci95_high"]],
                "frontal": round(d["age_frontal"], 2),
                "lateral": round(d["age_lateral"], 2),
            },
            "sex": {
                "prediction": d["sex"],
                "confidence": d["sex_confidence"],
                "probability": None if d["sex_probability"] is None else round(d["sex_probability"], 1),
                "strict": d["sex_strict"],
                "text": self.sex_text,
                "score": round(d["sex_score"], 4),
                "score_frontal": round(d["sex_score_frontal"], 4),
                "score_lateral": round(d["sex_score_lateral"], 4),
            },
            "warnings": d["warnings"],
        }


@dataclass
class Analysis:
    """Everything needed to draw the synthesis image."""

    prediction: Prediction
    inputs: dict[str, np.ndarray]  # preprocessed images (1024 x 256)
    gradcam_age: dict[str, np.ndarray] | None
    gradcam_sex: dict[str, np.ndarray] | None
    age_grid: np.ndarray
    age_density: np.ndarray | None
    frontal: ScoutImage | None = None
    lateral: ScoutImage | None = None


def format_percent(value: float | None) -> str:
    if value is None:
        return ""
    value = round(value)
    return ">95%" if value > 95 else f"{value}%"


def classify_sex(score: float, config: dict[str, Any]) -> tuple[str, str | None, float | None, str]:
    """Apply the thresholds of the original module to the combined sex score.

    Returns (sex, confidence, probability in %, strict code).
    """
    if config["threshold_M_weak"] < score < config["threshold_F_weak"]:
        return "I", None, None, "I"
    if score >= config["threshold_F_weak"]:
        strong = score >= config["threshold_F_strong"]
        return "F", "high" if strong else "low", 100 * float(expit(score)), "F" if strong else "I"
    strong = score <= config["threshold_M_strong"]
    return "M", "high" if strong else "low", 100 * float(expit(-score)), "M" if strong else "I"


def _check_not_lfs_pointer(path: Path) -> None:
    with open(path, "rb") as f:
        head = f.read(64)
    if head.startswith(b"version https://git-lfs"):
        raise RuntimeError(
            f"{path} is a Git LFS pointer, not the model itself. "
            "Install Git LFS then run 'git lfs pull' in the repository."
        )


def _model_from_state_dict(state_dict: dict[str, torch.Tensor]) -> torch.nn.Module:
    """Rebuild the network (timm Inception v3) when the file only holds weights."""
    import timm

    state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
    model = timm.create_model(
        "inception_v3", pretrained=False,
        num_classes=state_dict["fc.weight"].shape[0],
        in_chans=state_dict["Conv2d_1a_3x3.conv.weight"].shape[1],
    )
    model.load_state_dict(state_dict)
    return model


def load_network(path: str | os.PathLike, device: str = "cpu") -> torch.nn.Module:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found: {path}. Copy iml-scout-model.pth into models/ "
            "or give its path with --model / IMLSCOUT_MODEL."
        )
    _check_not_lfs_pointer(path)
    # The file holds a whole pickled model: weights_only=False is required
    # (PyTorch >= 2.6 defaults to True). Only load files you trust.
    try:
        obj = torch.load(path, map_location=device, weights_only=False)
    except ModuleNotFoundError as e:
        raise RuntimeError(
            f"Could not load {path}: module '{e.name}' is missing. "
            "The network is a timm Inception v3: run 'pip install timm'."
        ) from e
    if isinstance(obj, torch.nn.DataParallel):
        obj = obj.module
    elif isinstance(obj, dict):
        obj = _model_from_state_dict(obj.get("state_dict", obj))
    obj.to(device)
    obj.eval()
    return obj


def load_quantile_model(path: str | os.PathLike) -> Any:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Quantile model not found: {path}. Copy iml-scout-quantilemodel.pkl into "
            "models/ or give its path with --quantile-model / IMLSCOUT_QUANTILE_MODEL."
        )
    _check_not_lfs_pointer(path)
    with open(path, "rb") as f, warnings.catch_warnings():
        # The file was saved with scikit-learn 1.2.2. QuantileRegressor is a
        # linear model (coef_ * x + intercept_): its predictions are identical
        # with later versions (checked), so the version warning is silenced.
        warnings.filterwarnings("ignore", message="Trying to unpickle estimator")
        return pickle.load(f)  # only load files you trust


class IMLScout:
    """Age and sex estimation from a pair of CT scouts.

    Example::

        scout = IMLScout()  # default configuration, models in ./models
        analysis = scout.analyze("frontal.dcm", "lateral.dcm")
        print(analysis.prediction.age, analysis.prediction.sex)
    """

    def __init__(self, config: dict[str, Any] | None = None, device: str = "cpu"):
        self.config = config or load_config()
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.network = load_network(self.config["imlscoutmodel"], self.device)
        self.quantile_model = load_quantile_model(self.config["quantilemodel"])

    # ------------------------------------------------------------------ age
    def age_quantiles(self, predicted_age: float) -> np.ndarray:
        """Quantiles (1 to 999 per mille) of the true age given the predicted age."""
        x = np.array([[predicted_age]])
        return np.array([float(self.quantile_model[q].predict(x)[0]) for q in QUANTILES])

    def age_interval(self, quantiles: np.ndarray) -> tuple[float, float]:
        """95 % interval (2.5 % - 97.5 %), rounded outward and limited to [0, 100]."""
        low = float(np.clip(np.floor(quantiles[25 - 1]), 0, 100))
        high = float(np.clip(np.ceil(quantiles[975 - 1]), 0, 100))
        return low, max(low, high)

    @staticmethod
    def age_density(quantiles: np.ndarray) -> np.ndarray | None:
        try:
            return gaussian_kde(quantiles, bw_method=0.5)(AGE_GRID)
        except (np.linalg.LinAlgError, ValueError):
            log.warning("Could not estimate the age density (degenerate quantiles)")
            return None

    # ------------------------------------------------------------- analysis
    def _forward(self, batch: torch.Tensor) -> torch.Tensor:
        out = self.network(batch)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return getattr(out, "logits", out)

    def _gradcam(self, batch: torch.Tensor) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        layers = [getattr(self.network, name) for name in GRADCAM_LAYERS]
        cam = GradCAM(model=self.network, target_layers=layers)
        try:
            age = cam(input_tensor=batch, targets=[ClassifierOutputTarget(TARGET_AGE)] * 2)
            sex = cam(input_tensor=batch, targets=[ClassifierOutputTarget(TARGET_SEX)] * 2)
        finally:
            cam.activations_and_grads.release()
        return ({FRONTAL: age[0], LATERAL: age[1]}, {FRONTAL: sex[0], LATERAL: sex[1]})

    def analyze(
        self,
        frontal: ScoutImage | np.ndarray | str | os.PathLike,
        lateral: ScoutImage | np.ndarray | str | os.PathLike,
        gradcam: bool = True,
    ) -> Analysis:
        """Estimate age and sex from a frontal and a lateral scout.

        Each scout can be a path (DICOM, PNG, TIFF, .npy...), a ``ScoutImage``
        or a 2D NumPy array (head at the top).
        """
        cfg = self.config
        frontal, lateral = as_scout(frontal), as_scout(lateral)
        issues = []
        for expected, scout in ((FRONTAL, frontal), (LATERAL, lateral)):
            found = scout.orientation
            if found is not None and found != expected:
                issues.append(f"The image given as {expected} scout looks like a {found} scout "
                                f"(ImageOrientationPatient): {scout.source}")
            if scout.rows < cfg["minimal_row_number"]:
                issues.append(f"Short {expected} scout ({scout.rows} rows < "
                                f"{cfg['minimal_row_number']}): result may be unreliable")
        for w in issues:
            log.warning(w)

        inputs = {
            name: preprocess_scout(s.pixels, cfg["global_mean"], cfg["global_std"])
            for name, s in ((FRONTAL, frontal), (LATERAL, lateral))
        }
        batch = torch.from_numpy(np.stack([inputs[FRONTAL], inputs[LATERAL]])[:, None]).to(self.device)

        with torch.no_grad():
            outputs = self._forward(batch).float().cpu().numpy()
        age_f, sex_f = float(outputs[0, TARGET_AGE]), float(outputs[0, TARGET_SEX])
        age_l, sex_l = float(outputs[1, TARGET_AGE]), float(outputs[1, TARGET_SEX])

        age = age_f * cfg["AgeLRF"] + age_l * cfg["AgeLRP"]
        sex_score = sex_f * cfg["SexLRF"] + sex_l * cfg["SexLRP"]

        if not 0 <= age <= 100:
            msg = f"Predicted age outside [0, 100] ({age:.1f}): the input is probably not a valid scout"
            issues.append(msg)
            log.warning(msg)

        quantiles = self.age_quantiles(age)
        low, high = self.age_interval(quantiles)
        sex, confidence, probability, strict = classify_sex(sex_score, cfg)

        prediction = Prediction(
            age=age, age_ci95_low=low, age_ci95_high=high, age_frontal=age_f, age_lateral=age_l,
            sex=sex, sex_confidence=confidence, sex_probability=probability, sex_strict=strict,
            sex_score=sex_score, sex_score_frontal=sex_f, sex_score_lateral=sex_l,
            warnings=issues,
        )
        cams_age = cams_sex = None
        if gradcam:
            cams_age, cams_sex = self._gradcam(batch)
        return Analysis(prediction, inputs, cams_age, cams_sex, AGE_GRID,
                        self.age_density(quantiles), frontal, lateral)
