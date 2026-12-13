"""Shared loading, ID-join, and plotting helpers for the World Cup notebooks."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIGURES_DIR = ROOT / "outputs" / "figures"
MODELS_DIR = ROOT / "outputs" / "models"


def load_csv(name: str) -> pd.DataFrame:
    """Load a dataset CSV from the data directory."""
    path = DATA_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset not found: {path}")
    return pd.read_csv(path)


def id_join(left: pd.DataFrame, right: pd.DataFrame, on: str, **kwargs) -> pd.DataFrame:
    """Merge tables only on their declared identifier column."""
    if on not in left.columns or on not in right.columns:
        raise KeyError(f"Join key {on!r} must exist in both tables.")
    return left.merge(right, on=on, **kwargs)


def prepare_output_dirs() -> None:
    """Create the output locations used by notebooks."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def label_axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    """Apply consistent, readable labels to a Matplotlib axis."""
    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.tick_params(labelsize=10)
