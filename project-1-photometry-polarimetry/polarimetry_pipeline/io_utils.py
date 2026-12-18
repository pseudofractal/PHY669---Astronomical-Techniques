"""Filesystem and FITS/CSV input-output helpers."""

from pathlib import Path

import pandas as pd
from astropy.io import fits


def ensure_directory(path: Path) -> None:
  """Create `path` and any missing parent directories."""
  path.mkdir(parents=True, exist_ok=True)


def ensure_output_directories(
  visualization_directory: Path, table_directory: Path
) -> None:
  """Create the visualization and table output directories if needed."""
  ensure_directory(visualization_directory)
  ensure_directory(table_directory)


def read_fits_image(path: Path):
  """Read the primary HDU image from a FITS file as a float array."""
  with fits.open(path) as hdul:
    return hdul[0].data.astype(float)


def list_fits_files(directory: Path):
  """Return sorted FITS file paths found recursively under `directory`."""
  return sorted(directory.rglob("*.fits"))


def save_table(dataframe: pd.DataFrame, path: Path) -> None:
  """Write `dataframe` to CSV at `path` without the index column."""
  dataframe.to_csv(path, index=False)
