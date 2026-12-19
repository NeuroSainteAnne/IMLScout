"""Drawing of the synthesis image (JPEG)."""

from __future__ import annotations

import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from PIL import Image

from .loading import FRONTAL, LATERAL
from .model import Analysis, format_percent
from .preprocessing import TARGET_COLS, TARGET_ROWS

AGE_COLOR = "C0"
SEX_COLOR = "red"


def _transparent_cmap(name: str) -> ListedColormap:
    """Colormap whose opacity grows from 0 to 0.6 with the value."""
    base = colormaps[name]
    colors = base(np.arange(base.N))
    colors[:, -1] = np.linspace(0, 0.6, base.N)
    return ListedColormap(colors)


CMAP_AGE = _transparent_cmap("Blues")
CMAP_SEX = _transparent_cmap("Reds")


def _view_sex_label(score: float) -> str:
    """Sex predicted by one view only, with its probability."""
    probability = 100 / (1 + np.exp(-abs(score)))
    return ("F" if score > 0 else "M") + format_percent(probability)


def render_synthesis(analysis: Analysis, dpi: int = 100) -> Image.Image:
    """Build the synthesis image (800 x 600 pixels at 100 dpi).

    Left: frontal and lateral scouts with Grad-CAM maps (blue = regions used
    for the age, red = regions used for the sex) and the per-view predictions.
    Right: distribution of the probable age with its 95 % interval, and the
    sex prediction.
    """
    p = analysis.prediction
    fig = Figure(figsize=(8, 6), dpi=dpi)
    FigureCanvasAgg(fig)
    gs = GridSpec(4, 4, figure=fig)

    views = (
        (FRONTAL, "Face", p.age_frontal, p.sex_score_frontal, gs[0:4, 0]),
        (LATERAL, "Profil", p.age_lateral, p.sex_score_lateral, gs[0:4, 1]),
    )
    for name, title, age, sex_score, cell in views:
        ax = fig.add_subplot(cell)
        ax.tick_params(left=False, right=False, labelleft=False, labelbottom=False, bottom=False)
        ax.set_title(title, fontsize=9)
        ax.imshow(analysis.inputs[name], cmap="gray", vmin=-2, vmax=2)
        if analysis.gradcam_age is not None:
            cam = analysis.gradcam_age[name]
            ax.imshow(cam, cmap=CMAP_AGE, vmin=np.median(cam))
        if analysis.gradcam_sex is not None:
            cam = analysis.gradcam_sex[name]
            ax.imshow(cam, cmap=CMAP_SEX, vmin=np.median(cam))
        ax.text(12, TARGET_ROWS + 12, str(round(age)), ha="left", va="top", color=AGE_COLOR)
        ax.text(TARGET_COLS - 12, TARGET_ROWS + 12, _view_sex_label(sex_score),
                ha="right", va="top", color=SEX_COLOR)

    # Age distribution
    ax = fig.add_subplot(gs[0:2, 2:4])
    ax.set_title("Prédiction de l'âge", color=AGE_COLOR)
    ax.tick_params(left=False, right=False, labelleft=False)
    ax.margins(0.1)
    low, high = p.age_ci95_low, p.age_ci95_high
    if analysis.age_density is not None:
        grid, density = analysis.age_grid, analysis.age_density
        ax.plot(grid, density)
        inside = (grid >= round(low)) & (grid < round(high))
        ax.fill_between(grid[inside], density[inside])
        top = float(np.max(density))
    else:
        ax.axvspan(low, high, alpha=0.4)
        top = 1.0
    if low > 0:
        ax.text(low, 0, str(round(low)), ha="center", va="top", fontsize=8)
    if high < 100:
        ax.text(high, 0, str(round(high)), ha="center", va="top", fontsize=8)
    ax.text(float(np.clip(p.age, 0, 100)), top, str(round(p.age)), ha="center", va="bottom")

    # Sex
    ax = fig.add_subplot(gs[3:4, 2:4])
    ax.set_title("Prédiction du sexe", color=SEX_COLOR)
    ax.tick_params(left=False, right=False, labelleft=False, labelbottom=False, bottom=False)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.text(0.5, 0.75, p.sex_text, ha="center", va="center", color=SEX_COLOR)

    fig.text(0.99, 0.01, "IML-Scout - estimation automatique, à interpréter par un expert",
             ha="right", va="bottom", fontsize=6, color="gray")

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(rgba).convert("RGB")


def save_jpeg(image: Image.Image, path, quality: int = 95) -> None:
    image.save(path, format="JPEG", quality=quality)
