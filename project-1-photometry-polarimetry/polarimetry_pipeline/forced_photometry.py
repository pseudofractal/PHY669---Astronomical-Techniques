import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.registration import phase_cross_correlation

from polarimetry_pipeline.sources import measure_source_photometry

PLATE_THETA_DEGREES = {
  "p1": 0.0,
  "p2": 22.5,
  "p3": 45.0,
  "p4": 67.5,
}
# Fallback values mirror PhotometryConfig defaults for config-like objects.
DEFAULT_MIN_BEAM_SNR = 3.0
DEFAULT_MAX_COMPONENT_MATCH_DISTANCE_PX = 4.0
# Minimum number of valid rows required to fit plate bias offsets.
MIN_ROWS_FOR_PLATE_BIAS_FIT = 8


def build_reference_star_catalog(reference_pair_table):
  """Build the reference-star catalog from the reference plate pair table.

  Adds per-star reference midpoint, E/O centroid coordinates, and pair
  geometry (dx, dy, separation) in pixel units; returns sorted by star_id.
  """
  if len(reference_pair_table) == 0:
    return pd.DataFrame()

  result = reference_pair_table.copy()

  catalog = pd.DataFrame(
    {
      "star_id": result["pair_id"].astype(int),
      "reference_plate": "p1",
      "theta_deg": PLATE_THETA_DEGREES["p1"],
      "reference_midpoint_x": 0.5 * (result["E_centroid_x"] + result["O_centroid_x"]),
      "reference_midpoint_y": 0.5 * (result["E_centroid_y"] + result["O_centroid_y"]),
      "reference_E_x": result["E_centroid_x"].astype(float),
      "reference_E_y": result["E_centroid_y"].astype(float),
      "reference_O_x": result["O_centroid_x"].astype(float),
      "reference_O_y": result["O_centroid_y"].astype(float),
      "reference_pair_dx": result["pair_dx"].astype(float),
      "reference_pair_dy": result["pair_dy"].astype(float),
      "reference_pair_separation": result["pair_separation"].astype(float),
    }
  )

  return catalog.sort_values("star_id").reset_index(drop=True)


def estimate_plate_translation(reference_image, target_image, upsample_factor):
  """Measure the target-to-reference pixel translation of two stacked plates.

  Returns shifts in (y, x) plus the opposite sign reference-to-target delta
  convention used by the forced-photometry predictor.
  """
  measured_shift, error, diffphase = phase_cross_correlation(
    reference_image,
    target_image,
    upsample_factor=upsample_factor,
  )

  return {
    "target_to_reference_shift_y": float(measured_shift[0]),
    "target_to_reference_shift_x": float(measured_shift[1]),
    "reference_to_target_delta_y": float(-measured_shift[0]),
    "reference_to_target_delta_x": float(-measured_shift[1]),
    "registration_error": float(error),
    "registration_diffphase": float(diffphase),
  }


def _registration_image(plate_products):
  """Return the image used to register a plate across waveplate angles."""
  image = plate_products.get("long_stacked")
  if image is None:
    image = plate_products.get("short_image")
  if image is None:
    raise ValueError("No image available for plate registration")
  return image


def build_plate_translation_table(
  stacked_products, reference_plate_name, upsample_factor
):
  """Build per-plate registration shifts relative to the reference plate.

  The reference plate has zero shift; other plates use phase correlation
  against the reference stacked image (or short image when no long stack
  exists). Rows are sorted by theta_deg.
  """
  reference_image = _registration_image(stacked_products[reference_plate_name])
  rows = []

  for plate_name, plate_products in stacked_products.items():
    target_image = _registration_image(plate_products)

    if plate_name == reference_plate_name:
      translation = {
        "target_to_reference_shift_y": 0.0,
        "target_to_reference_shift_x": 0.0,
        "reference_to_target_delta_y": 0.0,
        "reference_to_target_delta_x": 0.0,
        "registration_error": 0.0,
        "registration_diffphase": 0.0,
      }
    else:
      translation = estimate_plate_translation(
        reference_image,
        target_image,
        upsample_factor,
      )

    rows.append(
      {
        "plate_name": plate_name,
        "theta_deg": PLATE_THETA_DEGREES[plate_name],
        **translation,
      }
    )

  return pd.DataFrame(rows).sort_values("theta_deg").reset_index(drop=True)


def build_plate_beam_offset_table(plate_pair_products):
  """Summarize each plate's median E/O beam offset (pixels) and pair count."""
  rows = []

  for plate_name, plate_products in plate_pair_products.items():
    pair_table = plate_products["pair_table"]

    if len(pair_table) == 0:
      rows.append(
        {
          "plate_name": plate_name,
          "theta_deg": PLATE_THETA_DEGREES[plate_name],
          "beam_dx": np.nan,
          "beam_dy": np.nan,
          "beam_separation": np.nan,
          "n_pairs_used": 0,
        }
      )
      continue

    beam_dx = float(pair_table["pair_dx"].median())
    beam_dy = float(pair_table["pair_dy"].median())
    beam_separation = float(np.sqrt(beam_dx * beam_dx + beam_dy * beam_dy))

    rows.append(
      {
        "plate_name": plate_name,
        "theta_deg": PLATE_THETA_DEGREES[plate_name],
        "beam_dx": beam_dx,
        "beam_dy": beam_dy,
        "beam_separation": beam_separation,
        "n_pairs_used": int(len(pair_table)),
      }
    )

  return pd.DataFrame(rows).sort_values("theta_deg").reset_index(drop=True)


def refine_centroid_near_position(
  image,
  predicted_x,
  predicted_y,
  search_half_size=6,
  max_refinement_shift=3.0,
):
  """Refine a source centroid within a local cutout around a predicted position.

  Uses positive background-subtracted weights in a cutout of half-size
  `search_half_size` pixels. If the local centroid shifts more than
  `max_refinement_shift` pixels (or weights are non-positive), the predicted
  position is kept and `centroid_locked` is False.
  """
  x0 = int(round(predicted_x))
  y0 = int(round(predicted_y))

  x_min = max(0, x0 - search_half_size)
  x_max = min(image.shape[1], x0 + search_half_size + 1)
  y_min = max(0, y0 - search_half_size)
  y_max = min(image.shape[0], y0 + search_half_size + 1)

  if x_min >= x_max or y_min >= y_max:
    return {
      "refined_x": float(predicted_x),
      "refined_y": float(predicted_y),
      "centroid_shift": np.nan,
      "centroid_locked": False,
    }

  cutout = image[y_min:y_max, x_min:x_max].astype(float)
  local_background = float(np.median(cutout))

  yy, xx = np.indices(cutout.shape)
  xx = xx + x_min
  yy = yy + y_min

  weights = cutout - local_background
  weights[weights < 0] = 0

  total_weight = float(np.sum(weights))
  if total_weight <= 0:
    return {
      "refined_x": float(predicted_x),
      "refined_y": float(predicted_y),
      "centroid_shift": np.nan,
      "centroid_locked": False,
    }

  refined_x = float(np.sum(weights * xx) / total_weight)
  refined_y = float(np.sum(weights * yy) / total_weight)

  centroid_shift = float(
    np.sqrt((refined_x - predicted_x) ** 2 + (refined_y - predicted_y) ** 2)
  )

  if centroid_shift > max_refinement_shift:
    return {
      "refined_x": float(predicted_x),
      "refined_y": float(predicted_y),
      "centroid_shift": centroid_shift,
      "centroid_locked": False,
    }

  return {
    "refined_x": refined_x,
    "refined_y": refined_y,
    "centroid_shift": centroid_shift,
    "centroid_locked": True,
  }


def compute_r_and_sigma_r(e_flux, o_flux, background_e, background_o):
  """Compute R_alpha and its uncertainty from E/O net fluxes.

  `e_flux`, `o_flux` are net beam fluxes (counts) and `background_e`,
  `background_o` are background counts inside the apertures. R_alpha =
  (I_E - I_O)/(I_E + I_O); beam variances use `sigma^2 = I + 2*I_B`.
  Returns R_alpha and sigma_R_alpha as NaN with valid_R False if fluxes are
  non-positive or the sum is non-positive.
  """
  i_e = float(e_flux)
  i_o = float(o_flux)
  i_b_e = float(background_e)
  i_b_o = float(background_o)
  i_b = 0.5 * (i_b_e + i_b_o)
  i_sum = i_e + i_o

  if i_e <= 0 or i_o <= 0 or i_sum <= 0:
    return {
      "I_E": i_e,
      "I_O": i_o,
      "I_B": i_b,
      "I_sum": i_sum,
      "valid_R": False,
      "sigma_E": np.nan,
      "sigma_O": np.nan,
      "R_alpha": np.nan,
      "sigma_R_alpha": np.nan,
    }

  r_alpha = (i_e - i_o) / i_sum

  sigma_e_sq = i_e + 2.0 * i_b_e
  sigma_o_sq = i_o + 2.0 * i_b_o

  if sigma_e_sq <= 0 or sigma_o_sq <= 0:
    return {
      "I_E": i_e,
      "I_O": i_o,
      "I_B": i_b,
      "I_sum": i_sum,
      "valid_R": False,
      "sigma_E": np.nan,
      "sigma_O": np.nan,
      "R_alpha": np.nan,
      "sigma_R_alpha": np.nan,
    }

  sigma_e = float(np.sqrt(sigma_e_sq))
  sigma_o = float(np.sqrt(sigma_o_sq))

  sigma_r_alpha = float(
    2.0 * np.sqrt((i_o**2) * sigma_e_sq + (i_e**2) * sigma_o_sq) / (i_sum**2)
  )

  return {
    "I_E": i_e,
    "I_O": i_o,
    "I_B": i_b,
    "I_sum": i_sum,
    "valid_R": True,
    "sigma_E": sigma_e,
    "sigma_O": sigma_o,
    "R_alpha": r_alpha,
    "sigma_R_alpha": sigma_r_alpha,
  }


ANGLES = [0.0, 22.5, 45.0, 67.5]
PLATES = ["p1", "p2", "p3", "p4"]


def _resolve_plate_image(plate_products, exposure_mode="long"):
  mode = str(exposure_mode).lower()
  if mode == "long":
    return plate_products["long_stacked"]
  if mode == "short":
    image = plate_products.get("short_image", None)
    if image is None:
      raise ValueError("Short exposure image is not available for one or more plates")
    return image
  raise ValueError(f"Unsupported exposure mode: {exposure_mode}")


def load_manual_label_table(labels_path, exposure_mode=None):
  """Load and validate manual E/O label coordinates from a CSV file.

  Returns an empty DataFrame when `labels_path` is None or missing. Validates
  required columns, optional exposure_mode filtering and known plate names,
  drops rows missing core coordinates, and adds `theta_deg` from plate name.
  """
  if labels_path is None:
    return pd.DataFrame()

  path = Path(labels_path)
  if not path.exists():
    return pd.DataFrame()

  table = pd.read_csv(path)
  required = ["star_id", "plate_name", "E_x", "E_y", "O_x", "O_y"]
  missing = [column for column in required if column not in table.columns]
  if len(missing) > 0:
    raise ValueError(f"Manual labels missing required columns: {missing}. File: {path}")

  table = table.copy()
  if exposure_mode is not None and "exposure_mode" in table.columns:
    table = table[table["exposure_mode"].astype(str) == str(exposure_mode)].copy()
  table = table[table["plate_name"].isin(PLATE_THETA_DEGREES.keys())].copy()
  table = table.dropna(subset=["star_id", "E_x", "E_y", "O_x", "O_y"]).copy()

  table["star_id"] = table["star_id"].astype(int)
  table["E_x"] = table["E_x"].astype(float)
  table["E_y"] = table["E_y"].astype(float)
  table["O_x"] = table["O_x"].astype(float)
  table["O_y"] = table["O_y"].astype(float)
  table["theta_deg"] = table["plate_name"].map(PLATE_THETA_DEGREES)

  return table.sort_values(["star_id", "theta_deg"]).reset_index(drop=True)


def build_reference_star_catalog_from_manual_labels(
  manual_label_table,
  reference_plate_name="p1",
):
  """Build reference midpoints and pair geometry from manual labels on one plate."""
  ref = manual_label_table[
    manual_label_table["plate_name"] == reference_plate_name
  ].copy()
  if len(ref) == 0:
    return pd.DataFrame()

  ref["reference_midpoint_x"] = 0.5 * (ref["E_x"] + ref["O_x"])
  ref["reference_midpoint_y"] = 0.5 * (ref["E_y"] + ref["O_y"])
  ref["reference_pair_dx"] = ref["O_x"] - ref["E_x"]
  ref["reference_pair_dy"] = ref["O_y"] - ref["E_y"]
  ref["reference_pair_separation"] = np.sqrt(
    ref["reference_pair_dx"] ** 2 + ref["reference_pair_dy"] ** 2
  )

  catalog = pd.DataFrame(
    {
      "star_id": ref["star_id"].astype(int),
      "reference_plate": reference_plate_name,
      "theta_deg": PLATE_THETA_DEGREES[reference_plate_name],
      "reference_midpoint_x": ref["reference_midpoint_x"].astype(float),
      "reference_midpoint_y": ref["reference_midpoint_y"].astype(float),
      "reference_E_x": ref["E_x"].astype(float),
      "reference_E_y": ref["E_y"].astype(float),
      "reference_O_x": ref["O_x"].astype(float),
      "reference_O_y": ref["O_y"].astype(float),
      "reference_pair_dx": ref["reference_pair_dx"].astype(float),
      "reference_pair_dy": ref["reference_pair_dy"].astype(float),
      "reference_pair_separation": ref["reference_pair_separation"].astype(float),
    }
  )

  return catalog.sort_values("star_id").reset_index(drop=True)


def build_plate_translation_table_from_manual_labels(
  manual_label_table,
  reference_star_catalog,
  reference_plate_name="p1",
):
  """Estimate per-plate midpoint translation from manual labels (pixels).

  Uses median target-minus-reference midpoint offsets over shared star_ids;
  the reference plate is zero and plates without matches are NaN.
  """
  if len(manual_label_table) == 0 or len(reference_star_catalog) == 0:
    return pd.DataFrame()

  ref_mid = reference_star_catalog[
    ["star_id", "reference_midpoint_x", "reference_midpoint_y"]
  ]
  rows = []

  for plate_name in sorted(
    PLATE_THETA_DEGREES.keys(), key=lambda p: PLATE_THETA_DEGREES[p]
  ):
    plate_rows = manual_label_table[
      manual_label_table["plate_name"] == plate_name
    ].copy()
    merged = plate_rows.merge(ref_mid, on="star_id", how="inner")

    if plate_name == reference_plate_name:
      delta_x = 0.0
      delta_y = 0.0
    elif len(merged) == 0:
      delta_x = np.nan
      delta_y = np.nan
    else:
      midpoint_x = 0.5 * (merged["E_x"] + merged["O_x"])
      midpoint_y = 0.5 * (merged["E_y"] + merged["O_y"])
      delta_x = float((midpoint_x - merged["reference_midpoint_x"]).median())
      delta_y = float((midpoint_y - merged["reference_midpoint_y"]).median())

    rows.append(
      {
        "plate_name": plate_name,
        "theta_deg": PLATE_THETA_DEGREES[plate_name],
        "target_to_reference_shift_y": float(-delta_y)
        if np.isfinite(delta_y)
        else np.nan,
        "target_to_reference_shift_x": float(-delta_x)
        if np.isfinite(delta_x)
        else np.nan,
        "reference_to_target_delta_y": float(delta_y)
        if np.isfinite(delta_y)
        else np.nan,
        "reference_to_target_delta_x": float(delta_x)
        if np.isfinite(delta_x)
        else np.nan,
        "registration_error": np.nan,
        "registration_diffphase": np.nan,
      }
    )

  return pd.DataFrame(rows).sort_values("theta_deg").reset_index(drop=True)


def build_plate_beam_offset_table_from_manual_labels(manual_label_table):
  """Summarize per-plate median manual O-E beam offsets (pixels)."""
  if len(manual_label_table) == 0:
    return pd.DataFrame()

  rows = []
  for plate_name in sorted(
    PLATE_THETA_DEGREES.keys(), key=lambda p: PLATE_THETA_DEGREES[p]
  ):
    plate_rows = manual_label_table[
      manual_label_table["plate_name"] == plate_name
    ].copy()

    if len(plate_rows) == 0:
      rows.append(
        {
          "plate_name": plate_name,
          "theta_deg": PLATE_THETA_DEGREES[plate_name],
          "beam_dx": np.nan,
          "beam_dy": np.nan,
          "beam_separation": np.nan,
          "n_pairs_used": 0,
        }
      )
      continue

    beam_dx = float((plate_rows["O_x"] - plate_rows["E_x"]).median())
    beam_dy = float((plate_rows["O_y"] - plate_rows["E_y"]).median())
    beam_sep = float(np.sqrt(beam_dx * beam_dx + beam_dy * beam_dy))

    rows.append(
      {
        "plate_name": plate_name,
        "theta_deg": PLATE_THETA_DEGREES[plate_name],
        "beam_dx": beam_dx,
        "beam_dy": beam_dy,
        "beam_separation": beam_sep,
        "n_pairs_used": int(len(plate_rows)),
      }
    )

  return pd.DataFrame(rows).sort_values("theta_deg").reset_index(drop=True)


def build_forced_photometry_table_from_manual_labels(
  manual_label_table,
  stacked_products,
  photometry_config,
  exposure_mode="long",
  reference_plate_name="p1",
):
  """Measure forced aperture photometry at manual E/O labels for all plates.

  Labels must match the reference plate star catalog; out-of-bounds
  positions are skipped. Returns `(forced_table, reference_star_catalog,
  plate_translation_table, plate_beam_offset_table)`; empty DataFrames are
  returned if labels or the reference plate catalog are absent.
  """
  if len(manual_label_table) == 0:
    return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

  reference_star_catalog = build_reference_star_catalog_from_manual_labels(
    manual_label_table,
    reference_plate_name=reference_plate_name,
  )
  if len(reference_star_catalog) == 0:
    return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

  plate_translation_table = build_plate_translation_table_from_manual_labels(
    manual_label_table,
    reference_star_catalog,
    reference_plate_name=reference_plate_name,
  )
  plate_beam_offset_table = build_plate_beam_offset_table_from_manual_labels(
    manual_label_table,
  )

  translation_lookup = {
    row["plate_name"]: row for _, row in plate_translation_table.iterrows()
  }
  beam_lookup = {
    row["plate_name"]: row for _, row in plate_beam_offset_table.iterrows()
  }
  ref_lookup = {
    int(row["star_id"]): row for _, row in reference_star_catalog.iterrows()
  }

  rows = []
  for _, label_row in manual_label_table.iterrows():
    star_id = int(label_row["star_id"])
    plate_name = str(label_row["plate_name"])

    if plate_name not in stacked_products:
      continue
    if star_id not in ref_lookup:
      continue

    image = _resolve_plate_image(stacked_products[plate_name], exposure_mode)
    e_x = float(label_row["E_x"])
    e_y = float(label_row["E_y"])
    o_x = float(label_row["O_x"])
    o_y = float(label_row["O_y"])

    if not (
      0 <= e_x < image.shape[1]
      and 0 <= o_x < image.shape[1]
      and 0 <= e_y < image.shape[0]
      and 0 <= o_y < image.shape[0]
    ):
      continue

    e_measurement = measure_source_photometry(image, e_x, e_y, photometry_config)
    o_measurement = measure_source_photometry(image, o_x, o_y, photometry_config)

    r_values = compute_r_and_sigma_r(
      e_measurement["net_flux"],
      o_measurement["net_flux"],
      e_measurement["background_counts_in_aperture"],
      o_measurement["background_counts_in_aperture"],
    )

    snr_e = np.nan
    snr_o = np.nan
    if np.isfinite(r_values["sigma_E"]) and r_values["sigma_E"] > 0:
      snr_e = float(r_values["I_E"] / r_values["sigma_E"])
    if np.isfinite(r_values["sigma_O"]) and r_values["sigma_O"] > 0:
      snr_o = float(r_values["I_O"] / r_values["sigma_O"])

    snr_threshold = float(
      getattr(photometry_config, "min_beam_snr", DEFAULT_MIN_BEAM_SNR)
    )
    snr_valid = np.isfinite(snr_e) and np.isfinite(snr_o)
    snr_valid = bool(
      snr_valid and (snr_e >= snr_threshold) and (snr_o >= snr_threshold)
    )
    if not snr_valid:
      r_values["valid_R"] = False
      r_values["R_alpha"] = np.nan
      r_values["sigma_R_alpha"] = np.nan

    midpoint_x = 0.5 * (e_x + o_x)
    midpoint_y = 0.5 * (e_y + o_y)

    reference_row = ref_lookup[star_id]
    translation_row = translation_lookup.get(plate_name, None)
    beam_row = beam_lookup.get(plate_name, None)
    delta_x = np.nan
    delta_y = np.nan
    beam_dx = np.nan
    beam_dy = np.nan
    if translation_row is not None:
      delta_x = float(translation_row["reference_to_target_delta_x"])
      delta_y = float(translation_row["reference_to_target_delta_y"])
    if beam_row is not None:
      beam_dx = float(beam_row["beam_dx"])
      beam_dy = float(beam_row["beam_dy"])

    rows.append(
      {
        "star_id": star_id,
        "plate_name": plate_name,
        "theta_deg": PLATE_THETA_DEGREES[plate_name],
        "reference_plate": reference_plate_name,
        "reference_midpoint_x": float(reference_row["reference_midpoint_x"]),
        "reference_midpoint_y": float(reference_row["reference_midpoint_y"]),
        "reference_to_target_delta_x": delta_x,
        "reference_to_target_delta_y": delta_y,
        "beam_dx": beam_dx,
        "beam_dy": beam_dy,
        "predicted_midpoint_x": midpoint_x,
        "predicted_midpoint_y": midpoint_y,
        "predicted_E_x": e_x,
        "predicted_E_y": e_y,
        "predicted_O_x": o_x,
        "predicted_O_y": o_y,
        "E_centroid_x": e_x,
        "E_centroid_y": e_y,
        "O_centroid_x": o_x,
        "O_centroid_y": o_y,
        "E_centroid_shift": 0.0,
        "O_centroid_shift": 0.0,
        "E_centroid_locked": True,
        "O_centroid_locked": True,
        "centroid_pair_locked": True,
        "snr_E": snr_e,
        "snr_O": snr_o,
        "snr_pair_valid": snr_valid,
        "nearest_component_distance_E": np.nan,
        "nearest_component_distance_O": np.nan,
        "component_match_valid": True,
        "I_B_E": float(e_measurement["background_counts_in_aperture"]),
        "I_B_O": float(o_measurement["background_counts_in_aperture"]),
        "E_aperture_sum": float(e_measurement["aperture_sum"]),
        "O_aperture_sum": float(o_measurement["aperture_sum"]),
        "E_annulus_sum": float(e_measurement["annulus_sum"]),
        "O_annulus_sum": float(o_measurement["annulus_sum"]),
        "E_background_per_pixel": float(e_measurement["background_per_pixel"]),
        "O_background_per_pixel": float(o_measurement["background_per_pixel"]),
        "E_flux": float(e_measurement["net_flux"]),
        "O_flux": float(o_measurement["net_flux"]),
        **r_values,
      }
    )

  forced_photometry_table = pd.DataFrame(rows)
  if len(forced_photometry_table) > 0:
    forced_photometry_table = forced_photometry_table.sort_values(
      ["star_id", "theta_deg"]
    ).reset_index(drop=True)

  return (
    forced_photometry_table,
    reference_star_catalog,
    plate_translation_table,
    plate_beam_offset_table,
  )


def evaluate_mapping(forced_table, mapping):
  """Score a candidate plate_name -> waveplate-angle mapping in degrees.

  For stars measured at all four angles, computes q/u, null q/u significance
  (opposite-angle averages divided by propagated uncertainty), and fit
  chi2/2 against R_alpha = q cos(4 alpha) + u sin(4 alpha). Returns
  `(summary_dict, per_star_table)` or `(None, None)` when no stars qualify.
  """
  mapped = forced_table.copy()
  mapped["alpha_deg_test"] = mapped["plate_name"].map(mapping)

  rows = []

  for star_id, group in mapped.groupby("star_id"):
    alpha_to_row = {float(row["alpha_deg_test"]): row for _, row in group.iterrows()}

    if not all(alpha in alpha_to_row for alpha in ANGLES):
      continue

    r0 = float(alpha_to_row[0.0]["R_alpha"])
    r22 = float(alpha_to_row[22.5]["R_alpha"])
    r45 = float(alpha_to_row[45.0]["R_alpha"])
    r67 = float(alpha_to_row[67.5]["R_alpha"])

    s0 = float(alpha_to_row[0.0]["sigma_R_alpha"])
    s22 = float(alpha_to_row[22.5]["sigma_R_alpha"])
    s45 = float(alpha_to_row[45.0]["sigma_R_alpha"])
    s67 = float(alpha_to_row[67.5]["sigma_R_alpha"])

    if min(s0, s22, s45, s67) <= 0:
      continue

    q = 0.5 * (r0 - r45)
    u = 0.5 * (r22 - r67)

    null_q = 0.5 * (r0 + r45)
    null_u = 0.5 * (r22 + r67)

    sigma_q = 0.5 * np.sqrt(s0**2 + s45**2)
    sigma_u = 0.5 * np.sqrt(s22**2 + s67**2)

    null_q_sigmas = abs(null_q) / sigma_q if sigma_q > 0 else np.nan
    null_u_sigmas = abs(null_u) / sigma_u if sigma_u > 0 else np.nan

    alpha = np.asarray(ANGLES, dtype=float)
    r = np.array([r0, r22, r45, r67], dtype=float)
    sigma = np.array([s0, s22, s45, s67], dtype=float)

    alpha_rad = np.deg2rad(alpha)
    model = q * np.cos(4.0 * alpha_rad) + u * np.sin(4.0 * alpha_rad)
    chi2 = float(np.sum(((r - model) / sigma) ** 2))
    reduced_chi2 = chi2 / 2.0

    rows.append(
      {
        "star_id": int(star_id),
        "q": q,
        "u": u,
        "null_q": null_q,
        "null_u": null_u,
        "null_q_sigmas": null_q_sigmas,
        "null_u_sigmas": null_u_sigmas,
        "reduced_chi2": reduced_chi2,
      }
    )

  if len(rows) == 0:
    return None, None

  per_star = pd.DataFrame(rows)

  summary = {
    "mapping": mapping,
    "n_stars": int(len(per_star)),
    "median_abs_null_q_sigmas": float(per_star["null_q_sigmas"].median()),
    "median_abs_null_u_sigmas": float(per_star["null_u_sigmas"].median()),
    "median_reduced_chi2": float(per_star["reduced_chi2"].median()),
    "mean_reduced_chi2": float(per_star["reduced_chi2"].mean()),
    "score": float(
      per_star["null_q_sigmas"].median()
      + per_star["null_u_sigmas"].median()
      + per_star["reduced_chi2"].median()
    ),
  }

  return summary, per_star


def find_best_plate_angle_mapping(forced_table):
  """Test all 4! plate-to-waveplate-angle permutations and rank by score.

  Returns the `evaluate_mapping` summary table sorted ascending by `score`.
  """
  summaries = []

  for angle_perm in itertools.permutations(ANGLES):
    mapping = dict(zip(PLATES, angle_perm, strict=True))
    summary, _ = evaluate_mapping(forced_table, mapping)
    if summary is not None:
      summaries.append(summary)

  summary_table = pd.DataFrame(summaries).sort_values("score").reset_index(drop=True)
  return summary_table


def estimate_plate_bias_offsets(
  forced_photometry_table,
  reference_plate_name="p1",
):
  """Jointly fit additive plate bias offsets to valid R_alpha measurements.

  The linear design includes per-star constant, cos(4*alpha) and sin(4*alpha)
  terms plus one bias parameter per non-reference plate; the reference plate
  bias is fixed at zero. Returns a per-plate bias table, or zero biases when
  fewer than `MIN_ROWS_FOR_PLATE_BIAS_FIT` valid rows are available.
  """
  if len(forced_photometry_table) == 0:
    return pd.DataFrame()

  valid = forced_photometry_table[
    forced_photometry_table["valid_R"]
    & np.isfinite(forced_photometry_table["R_alpha"])
    & np.isfinite(forced_photometry_table["sigma_R_alpha"])
    & (forced_photometry_table["sigma_R_alpha"] > 0)
  ].copy()

  if len(valid) < MIN_ROWS_FOR_PLATE_BIAS_FIT:
    return (
      pd.DataFrame(
        {
          "plate_name": list(PLATE_THETA_DEGREES.keys()),
          "theta_deg": [PLATE_THETA_DEGREES[p] for p in PLATE_THETA_DEGREES.keys()],
          "b_plate": [0.0] * len(PLATE_THETA_DEGREES),
        }
      )
      .sort_values("theta_deg")
      .reset_index(drop=True)
    )

  stars = sorted(valid["star_id"].astype(int).unique().tolist())
  star_index = {sid: idx for idx, sid in enumerate(stars)}

  bias_plates = [
    p
    for p in sorted(PLATE_THETA_DEGREES.keys(), key=lambda k: PLATE_THETA_DEGREES[k])
    if p != reference_plate_name
  ]
  bias_index = {p: idx for idx, p in enumerate(bias_plates)}

  n_rows = len(valid)
  n_star_params = 3 * len(stars)
  n_bias_params = len(bias_plates)
  n_cols = n_star_params + n_bias_params

  design = np.zeros((n_rows, n_cols), dtype=float)
  y = valid["R_alpha"].to_numpy(dtype=float)
  sigma = valid["sigma_R_alpha"].to_numpy(dtype=float)

  for row_i, (_, row) in enumerate(valid.iterrows()):
    sid = int(row["star_id"])
    plate = str(row["plate_name"])
    alpha = float(row["theta_deg"])
    alpha_rad = np.deg2rad(alpha)

    sidx = star_index[sid]
    base = 3 * sidx
    design[row_i, base + 0] = 1.0
    design[row_i, base + 1] = np.cos(4.0 * alpha_rad)
    design[row_i, base + 2] = np.sin(4.0 * alpha_rad)

    if plate in bias_index:
      bidx = n_star_params + bias_index[plate]
      design[row_i, bidx] = 1.0

  weighted_design = design / sigma[:, None]
  weighted_y = y / sigma

  solution, _, _, _ = np.linalg.lstsq(weighted_design, weighted_y, rcond=None)

  b_lookup = {reference_plate_name: 0.0}
  for plate in bias_plates:
    idx = n_star_params + bias_index[plate]
    b_lookup[plate] = float(solution[idx])

  rows = []
  for plate_name in sorted(
    PLATE_THETA_DEGREES.keys(), key=lambda k: PLATE_THETA_DEGREES[k]
  ):
    rows.append(
      {
        "plate_name": plate_name,
        "theta_deg": PLATE_THETA_DEGREES[plate_name],
        "b_plate": float(b_lookup.get(plate_name, 0.0)),
      }
    )

  return pd.DataFrame(rows).sort_values("theta_deg").reset_index(drop=True)


def apply_plate_bias_correction(
  forced_photometry_table,
  reference_plate_name="p1",
):
  """Subtract fitted plate bias offsets from valid R_alpha values.

  Preserves the uncorrected R_alpha as `R_alpha_raw`, records `plate_bias_b`,
  and returns `(corrected_table, bias_table)`. Leaves R_alpha unchanged for
  invalid rows.
  """
  if len(forced_photometry_table) == 0:
    return forced_photometry_table.copy(), pd.DataFrame()

  bias_table = estimate_plate_bias_offsets(
    forced_photometry_table,
    reference_plate_name=reference_plate_name,
  )
  if len(bias_table) == 0:
    return forced_photometry_table.copy(), bias_table

  corrected = forced_photometry_table.copy()
  b_lookup = {row["plate_name"]: row["b_plate"] for _, row in bias_table.iterrows()}

  corrected["R_alpha_raw"] = corrected["R_alpha"]
  corrected["plate_bias_b"] = corrected["plate_name"].map(b_lookup).astype(float)

  valid_mask = corrected["valid_R"] & np.isfinite(corrected["R_alpha"])
  corrected.loc[valid_mask, "R_alpha"] = (
    corrected.loc[valid_mask, "R_alpha"] - corrected.loc[valid_mask, "plate_bias_b"]
  )

  return corrected, bias_table


def measure_forced_pair_photometry(
  image,
  midpoint_x,
  midpoint_y,
  beam_dx,
  beam_dy,
  photometry_config,
  component_positions=None,
):
  """Measure forced E/O photometry at a predicted midpoint and beam offset.

  The predicted E/O positions are midpoint -/+ half of (beam_dx, beam_dy),
  then refined locally. Optional `component_positions` (N x 2 array of x, y)
  checks nearest detected components against `max_component_match_distance`.
  R_alpha is invalidated if centroid locking, beam SNR, or component matching
  fails. Returns a single-row dict of positions, quality flags, fluxes and
  R/sigma-R values.
  """
  predicted_e_x = float(midpoint_x - 0.5 * beam_dx)
  predicted_e_y = float(midpoint_y - 0.5 * beam_dy)
  predicted_o_x = float(midpoint_x + 0.5 * beam_dx)
  predicted_o_y = float(midpoint_y + 0.5 * beam_dy)

  refined_e = refine_centroid_near_position(
    image,
    predicted_e_x,
    predicted_e_y,
  )
  refined_o = refine_centroid_near_position(
    image,
    predicted_o_x,
    predicted_o_y,
  )

  e_measurement = measure_source_photometry(
    image,
    refined_e["refined_x"],
    refined_e["refined_y"],
    photometry_config,
  )
  o_measurement = measure_source_photometry(
    image,
    refined_o["refined_x"],
    refined_o["refined_y"],
    photometry_config,
  )

  r_values = compute_r_and_sigma_r(
    e_measurement["net_flux"],
    o_measurement["net_flux"],
    e_measurement["background_counts_in_aperture"],
    o_measurement["background_counts_in_aperture"],
  )

  nearest_component_distance_e = np.nan
  nearest_component_distance_o = np.nan
  component_match_valid = True

  if component_positions is not None and len(component_positions) > 0:
    positions = np.asarray(component_positions, dtype=float)
    distances_e = np.sqrt(
      (positions[:, 0] - refined_e["refined_x"]) ** 2
      + (positions[:, 1] - refined_e["refined_y"]) ** 2
    )
    distances_o = np.sqrt(
      (positions[:, 0] - refined_o["refined_x"]) ** 2
      + (positions[:, 1] - refined_o["refined_y"]) ** 2
    )

    nearest_component_distance_e = float(np.min(distances_e))
    nearest_component_distance_o = float(np.min(distances_o))
    max_match_distance = float(
      getattr(
        photometry_config,
        "max_component_match_distance",
        DEFAULT_MAX_COMPONENT_MATCH_DISTANCE_PX,
      )
    )
    component_match_valid = bool(
      (nearest_component_distance_e <= max_match_distance)
      and (nearest_component_distance_o <= max_match_distance)
    )

  centroid_valid = bool(refined_e["centroid_locked"]) and bool(
    refined_o["centroid_locked"]
  )

  snr_e = np.nan
  snr_o = np.nan
  if np.isfinite(r_values["sigma_E"]) and r_values["sigma_E"] > 0:
    snr_e = float(r_values["I_E"] / r_values["sigma_E"])
  if np.isfinite(r_values["sigma_O"]) and r_values["sigma_O"] > 0:
    snr_o = float(r_values["I_O"] / r_values["sigma_O"])

  snr_threshold = float(
    getattr(photometry_config, "min_beam_snr", DEFAULT_MIN_BEAM_SNR)
  )
  snr_valid = np.isfinite(snr_e) and np.isfinite(snr_o)
  snr_valid = bool(snr_valid and (snr_e >= snr_threshold) and (snr_o >= snr_threshold))

  if not centroid_valid:
    r_values["valid_R"] = False
    r_values["R_alpha"] = np.nan
    r_values["sigma_R_alpha"] = np.nan

  if not snr_valid:
    r_values["valid_R"] = False
    r_values["R_alpha"] = np.nan
    r_values["sigma_R_alpha"] = np.nan

  if not component_match_valid:
    r_values["valid_R"] = False
    r_values["R_alpha"] = np.nan
    r_values["sigma_R_alpha"] = np.nan

  return {
    "predicted_midpoint_x": float(midpoint_x),
    "predicted_midpoint_y": float(midpoint_y),
    "predicted_E_x": predicted_e_x,
    "predicted_E_y": predicted_e_y,
    "predicted_O_x": predicted_o_x,
    "predicted_O_y": predicted_o_y,
    "E_centroid_x": refined_e["refined_x"],
    "E_centroid_y": refined_e["refined_y"],
    "O_centroid_x": refined_o["refined_x"],
    "O_centroid_y": refined_o["refined_y"],
    "E_centroid_shift": refined_e["centroid_shift"],
    "O_centroid_shift": refined_o["centroid_shift"],
    "E_centroid_locked": refined_e["centroid_locked"],
    "O_centroid_locked": refined_o["centroid_locked"],
    "centroid_pair_locked": centroid_valid,
    "snr_E": snr_e,
    "snr_O": snr_o,
    "snr_pair_valid": snr_valid,
    "nearest_component_distance_E": nearest_component_distance_e,
    "nearest_component_distance_O": nearest_component_distance_o,
    "component_match_valid": component_match_valid,
    "I_B_E": float(e_measurement["background_counts_in_aperture"]),
    "I_B_O": float(o_measurement["background_counts_in_aperture"]),
    "E_aperture_sum": float(e_measurement["aperture_sum"]),
    "O_aperture_sum": float(o_measurement["aperture_sum"]),
    "E_annulus_sum": float(e_measurement["annulus_sum"]),
    "O_annulus_sum": float(o_measurement["annulus_sum"]),
    "E_background_per_pixel": float(e_measurement["background_per_pixel"]),
    "O_background_per_pixel": float(o_measurement["background_per_pixel"]),
    "E_flux": float(e_measurement["net_flux"]),
    "O_flux": float(o_measurement["net_flux"]),
    **r_values,
  }


def build_forced_photometry_table(
  reference_star_catalog,
  stacked_products,
  plate_pair_products,
  photometry_config,
  upsample_factor,
  exposure_mode="long",
  reference_plate_name="p1",
):
  """Measure forced photometry for all reference stars on every plate.

  Predicts each plate's target positions from the reference catalog plus
  registration translation and median pair beam offsets, then refines and
  measures both beams. Returns `(forced_table, translation_table,
  beam_offset_table)`.
  """
  if len(reference_star_catalog) == 0:
    return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

  plate_translation_table = build_plate_translation_table(
    stacked_products,
    reference_plate_name,
    upsample_factor,
  )
  plate_beam_offset_table = build_plate_beam_offset_table(plate_pair_products)

  translation_lookup = {
    row["plate_name"]: row for _, row in plate_translation_table.iterrows()
  }
  beam_lookup = {
    row["plate_name"]: row for _, row in plate_beam_offset_table.iterrows()
  }

  component_position_lookup = {}
  for plate_name, plate_products in plate_pair_products.items():
    pair_table = plate_products["pair_table"]
    positions = []
    if len(pair_table) > 0:
      e_positions = pair_table[["E_centroid_x", "E_centroid_y"]].to_numpy(dtype=float)
      o_positions = pair_table[["O_centroid_x", "O_centroid_y"]].to_numpy(dtype=float)
      positions = np.vstack([e_positions, o_positions])
    component_position_lookup[plate_name] = positions

  rows = []

  for plate_name, plate_products in stacked_products.items():
    image = _resolve_plate_image(plate_products, exposure_mode)
    translation_row = translation_lookup[plate_name]
    beam_row = beam_lookup[plate_name]
    component_positions = component_position_lookup.get(plate_name, [])

    if not np.isfinite(beam_row["beam_dx"]) or not np.isfinite(beam_row["beam_dy"]):
      continue

    reference_to_target_delta_x = float(translation_row["reference_to_target_delta_x"])
    reference_to_target_delta_y = float(translation_row["reference_to_target_delta_y"])
    beam_dx = float(beam_row["beam_dx"])
    beam_dy = float(beam_row["beam_dy"])

    for _, reference_row in reference_star_catalog.iterrows():
      predicted_midpoint_x = float(
        reference_row["reference_midpoint_x"] + reference_to_target_delta_x
      )
      predicted_midpoint_y = float(
        reference_row["reference_midpoint_y"] + reference_to_target_delta_y
      )

      forced_measurement = measure_forced_pair_photometry(
        image,
        predicted_midpoint_x,
        predicted_midpoint_y,
        beam_dx,
        beam_dy,
        photometry_config,
        component_positions,
      )

      rows.append(
        {
          "star_id": int(reference_row["star_id"]),
          "plate_name": plate_name,
          "theta_deg": PLATE_THETA_DEGREES[plate_name],
          "reference_plate": reference_plate_name,
          "reference_midpoint_x": float(reference_row["reference_midpoint_x"]),
          "reference_midpoint_y": float(reference_row["reference_midpoint_y"]),
          "reference_to_target_delta_x": reference_to_target_delta_x,
          "reference_to_target_delta_y": reference_to_target_delta_y,
          "beam_dx": beam_dx,
          "beam_dy": beam_dy,
          **forced_measurement,
        }
      )

  forced_photometry_table = pd.DataFrame(rows)
  forced_photometry_table = forced_photometry_table.sort_values(
    ["star_id", "theta_deg"]
  ).reset_index(drop=True)
  return forced_photometry_table, plate_translation_table, plate_beam_offset_table


def build_common_star_table(forced_photometry_table):
  """Keep valid-R measurements for stars valid on all four plates.

  Returns rows sorted by star_id and theta_deg.
  """
  if len(forced_photometry_table) == 0:
    return forced_photometry_table.copy()

  required_plates = sorted(PLATE_THETA_DEGREES.keys())

  valid_rows = forced_photometry_table[forced_photometry_table["valid_R"]].copy()

  star_counts = valid_rows.groupby("star_id")["plate_name"].nunique()
  common_star_ids = star_counts[star_counts == len(required_plates)].index

  common_star_table = valid_rows[valid_rows["star_id"].isin(common_star_ids)].copy()

  common_star_table = common_star_table.sort_values(
    ["star_id", "theta_deg"]
  ).reset_index(drop=True)

  return common_star_table


def build_common_r_wide_table(common_star_table):
  """Pivot common-star R_alpha and sigma_R_alpha into wide angle columns."""
  if len(common_star_table) == 0:
    return pd.DataFrame()

  result = common_star_table[
    ["star_id", "theta_deg", "R_alpha", "sigma_R_alpha"]
  ].copy()

  r_wide = result.pivot(
    index="star_id",
    columns="theta_deg",
    values="R_alpha",
  )
  sigma_wide = result.pivot(
    index="star_id",
    columns="theta_deg",
    values="sigma_R_alpha",
  )

  r_wide.columns = [f"R_{theta:g}" for theta in r_wide.columns]
  sigma_wide.columns = [f"sigma_R_{theta:g}" for theta in sigma_wide.columns]

  combined = pd.concat([r_wide, sigma_wide], axis=1).reset_index()

  ordered_columns = [
    "star_id",
    "R_0",
    "sigma_R_0",
    "R_22.5",
    "sigma_R_22.5",
    "R_45",
    "sigma_R_45",
    "R_67.5",
    "sigma_R_67.5",
  ]
  existing_columns = [
    column for column in ordered_columns if column in combined.columns
  ]

  return combined[existing_columns].copy()
