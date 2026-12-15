"""Export notebook figures as high-resolution PNGs and PDFs in outputs/figures/."""

from pathlib import Path

FIGURES_DIR = Path(__file__).parents[1] / "outputs" / "figures"


def save_figure(fig, notebook, name, **savefig_kwargs):
    """Save `fig` as outputs/figures/<notebook stem>_<name>.png and .pdf (call it with the
    notebook's `__file__`). Tight bounding box; 500 dpi and a transparent background unless
    `dpi` / `transparent` (or any other `fig.savefig` option) are passed."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    savefig_kwargs = {"dpi": 500, "transparent": True, **savefig_kwargs}
    path = FIGURES_DIR / f"{Path(notebook).stem}_{name}.png"
    fig.savefig(path, bbox_inches="tight", **savefig_kwargs)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", **savefig_kwargs)
    return path
