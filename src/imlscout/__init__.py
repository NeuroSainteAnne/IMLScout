"""IML-Scout: age and sex estimation from CT scouts (frontal + lateral)."""

__version__ = "1.0.0"

from .config import DEFAULT_CONFIG, load_config  # noqa: E402
from .loading import ScoutImage, find_scouts, read_scout  # noqa: E402


def __getattr__(name):
    # Lazy imports: torch is only loaded when the model is needed
    if name in ("IMLScout", "Analysis", "Prediction"):
        from . import model
        return getattr(model, name)
    if name in ("render_synthesis", "save_jpeg"):
        from . import synthesis
        return getattr(synthesis, name)
    if name in ("synthesis_to_dicom", "save_dicom"):
        from . import dicom_export
        return getattr(dicom_export, name)
    raise AttributeError(name)


__all__ = [
    "DEFAULT_CONFIG", "load_config", "ScoutImage", "find_scouts", "read_scout",
    "IMLScout", "Analysis", "Prediction", "render_synthesis", "save_jpeg",
    "synthesis_to_dicom", "save_dicom",
]
