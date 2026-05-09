import re

import numpy as np
import pandas as pd


def build_master_bias(bias_files, read_fits_image):
  bias_stack = np.stack([read_fits_image(path) for path in bias_files], axis=0)
  master_bias = np.median(bias_stack, axis=0)
  return {
    "bias_stack": bias_stack,
    "master_bias": master_bias,
  }


def parse_science_filename(path):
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
