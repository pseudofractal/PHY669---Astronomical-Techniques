"""Bias calibration and science-frame filename parsing."""

import re

import numpy as np
import pandas as pd


def build_master_bias(bias_files, read_fits_image):
  """Stack bias frames along a new leading axis and take the pixel median.

  Returns a dict with `bias_stack` (shape (n_bias, y, x)) and `master_bias`
  (shape (y, x)).
  """
  bias_stack = np.stack([read_fits_image(path) for path in bias_files], axis=0)
  master_bias = np.median(bias_stack, axis=0)
  return {
    "bias_stack": bias_stack,
    "master_bias": master_bias,
  }


def parse_science_filename(path):
  """Parse plate, exposure type and exposure index from a science filename.

  Filenames encode the plate as p1-p4 and the exposure as an `l` (long) or
  `s` (short) code followed by an integer index, e.g. `p2_l1.fits`.
  Returns a dict with `path`, `plate`, `exposure` ("long" or "short") and
  `exposure_index`. Raises ValueError if the plate or exposure code is absent.
  """
  stem = path.stem.lower()

  plate_match = re.search(r"p([1-4])", stem)
  if plate_match is None:
    raise ValueError(f"Could not determine plate from file name: {path.name}")

  plate = f"p{plate_match.group(1)}"

  exposure_match = re.search(r"p[1-4]([ls])(\d+)", stem)
  if exposure_match is not None:
    exposure_code = exposure_match.group(1)
    exposure_index = int(exposure_match.group(2))
  else:
    fallback_match = re.search(r"([ls])(\d+)", stem)
    if fallback_match is None:
      raise ValueError(f"Could not determine exposure type: {path.name}")
    exposure_code = fallback_match.group(1)
    exposure_index = int(fallback_match.group(2))

  if exposure_code == "l":
    exposure = "long"
  elif exposure_code == "s":
    exposure = "short"
  else:
    raise ValueError(f"Could not determine exposure type: {path.name}")

  return {
    "path": path,
    "plate": plate,
    "exposure": exposure,
    "exposure_index": exposure_index,
  }


def calibrate_science_frames(fits_files, master_bias, read_fits_image):
  """Subtract the master bias and group calibrated science frames by plate.

  Long exposures are stored as lists per plate; each plate may have at most
  one short exposure. Returns `(grouped, manifest)` where `grouped` maps
  plate name to {"long": [arrays], "short": array or None} and `manifest`
  is a DataFrame of file metadata and image shapes. Raises ValueError if a
  plate has more than one short exposure.
  """
  grouped = {
    "p1": {"long": [], "short": None},
    "p2": {"long": [], "short": None},
    "p3": {"long": [], "short": None},
    "p4": {"long": [], "short": None},
  }

  manifest_rows = []

  for path in fits_files:
    info = parse_science_filename(path)
    image = read_fits_image(path) - master_bias

    if info["exposure"] == "long":
      grouped[info["plate"]]["long"].append(image)
    else:
      if grouped[info["plate"]]["short"] is not None:
        raise ValueError(f"Multiple short exposures found for {info['plate']}")
      grouped[info["plate"]]["short"] = image

    manifest_rows.append(
      {
        "file_name": path.name,
        "plate": info["plate"],
        "exposure": info["exposure"],
        "exposure_index": info["exposure_index"],
        "shape_y": image.shape[0],
        "shape_x": image.shape[1],
      }
    )

  manifest = (
    pd.DataFrame(manifest_rows)
    .sort_values(["plate", "exposure", "exposure_index", "file_name"])
    .reset_index(drop=True)
  )

  return grouped, manifest
