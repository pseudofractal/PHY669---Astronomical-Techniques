from pathlib import Path

import pandas as pd
from astropy.io import fits


def ensure_directory(path: Path) -> None:
  path.mkdir(parents=True, exist_ok=True)


def ensure_output_directories(
  visualization_directory: Path, table_directory: Path
) -> None:
  ensure_directory(visualization_directory)
  ensure_directory(table_directory)


def read_fits_image(path: Path):
  with fits.open(path) as hdul:
    return hdul[0].data.astype(float)


def list_fits_files(directory: Path):
  return sorted(directory.rglob("*.fits"))


def save_table(dataframe: pd.DataFrame, path: Path) -> None:
  dataframe.to_csv(path, index=False)
