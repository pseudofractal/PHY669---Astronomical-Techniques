"""Automatic E/O component pairing and R(alpha) uncertainty estimates."""

import numpy as np
import pandas as pd

# Squared pixel radius defining the local offset neighborhood.
OFFSET_NEIGHBORHOOD_RADIUS_SQ_PX = 16.0
# Pair-scoring weights for offset error, |dy error|, and width-ratio excess.
OFFSET_ERROR_SCORE_WEIGHT = 6.0
DY_ERROR_SCORE_WEIGHT = 2.0
WIDTH_RATIO_SCORE_WEIGHT = 4.0
# Accepted offset error is the larger of this pixel floor and a fraction of
# the dominant offset magnitude.
MIN_MAX_OFFSET_ERROR_PX = 3.0
MAX_OFFSET_ERROR_FRACTION = 0.2


def score_pair_geometry(source_a, source_b):
  """Compute dx, dy (pixels), separation, angle (deg) and FWHM ratio for a pair.

  The angle is the image-coordinate direction from `source_a` to `source_b`.
  `width_ratio` is infinity if either mean FWHM is non-positive.
  """
  dx = float(source_b["xcentroid"] - source_a["xcentroid"])
  dy = float(source_b["ycentroid"] - source_a["ycentroid"])
  separation = float(np.sqrt(dx * dx + dy * dy))

  if min(source_a["fwhm_mean"], source_b["fwhm_mean"]) <= 0:
    width_ratio = np.inf
  else:
    width_ratio = float(
      max(source_a["fwhm_mean"], source_b["fwhm_mean"])
      / min(source_a["fwhm_mean"], source_b["fwhm_mean"])
    )

  angle_deg = float(np.degrees(np.arctan2(dy, dx)))

  return {
    "pair_dx": dx,
    "pair_dy": dy,
    "pair_separation": separation,
    "pair_angle_deg": angle_deg,
    "width_ratio": width_ratio,
  }


def is_valid_pair_candidate(source_a, source_b, pairing_config):
  """Return True if the two sources satisfy the geometric pairing limits."""
  if not np.isfinite(source_a["fwhm_mean"]) or not np.isfinite(source_b["fwhm_mean"]):
    return False

  geometry = score_pair_geometry(source_a, source_b)

  if geometry["pair_separation"] < pairing_config.min_separation:
    return False

  if geometry["pair_separation"] > pairing_config.max_separation:
    return False

  if abs(geometry["pair_dy"]) > pairing_config.max_vertical_offset:
    return False

  if geometry["width_ratio"] > pairing_config.max_width_ratio:
    return False

  if pairing_config.require_positive_dx and geometry["pair_dx"] <= 0:
    return False

  return True


def assign_e_o_labels(source_a, source_b):
  """Assign the left (smaller xcentroid) source as E and the right one as O."""
  if float(source_a["xcentroid"]) <= float(source_b["xcentroid"]):
    e_source = source_a
    o_source = source_b
  else:
    e_source = source_b
    o_source = source_a

  return e_source, o_source


def build_candidate_pair_table(source_table, pairing_config):
  """Build deduplicated E/O candidate pairs meeting the pairing geometry.

  Returns an empty DataFrame when no source pairs pass the configuration.
  """
  if len(source_table) == 0:
    return pd.DataFrame()

  candidates = []
  rows = list(source_table.to_dict("records"))

  for i in range(len(rows)):
    source_a = rows[i]

    for j in range(len(rows)):
      if i == j:
        continue

      source_b = rows[j]

      if not is_valid_pair_candidate(source_a, source_b, pairing_config):
        continue

      e_source, o_source = assign_e_o_labels(source_a, source_b)
      geometry = score_pair_geometry(e_source, o_source)

      candidates.append(
        {
          "source_id_E": int(e_source["source_id"]),
          "source_id_O": int(o_source["source_id"]),
          "E_centroid_x": float(e_source["xcentroid"]),
          "E_centroid_y": float(e_source["ycentroid"]),
          "O_centroid_x": float(o_source["xcentroid"]),
          "O_centroid_y": float(o_source["ycentroid"]),
          "pair_dx": geometry["pair_dx"],
          "pair_dy": geometry["pair_dy"],
          "pair_separation": geometry["pair_separation"],
          "pair_angle_deg": geometry["pair_angle_deg"],
          "width_ratio": geometry["width_ratio"],
          "E_fwhm_mean": float(e_source["fwhm_mean"]),
          "O_fwhm_mean": float(o_source["fwhm_mean"]),
          "E_flux": float(e_source["net_flux"]),
          "O_flux": float(o_source["net_flux"]),
        }
      )

  if len(candidates) == 0:
    return pd.DataFrame()

  candidate_table = pd.DataFrame(candidates)
  candidate_table = candidate_table.drop_duplicates(
    subset=["source_id_E", "source_id_O"]
  ).reset_index(drop=True)

  return candidate_table


def estimate_dominant_offset(candidate_table):
  """Estimate the typical (dx, dy) pair offset via a local-density mode.

  Each candidate is scored by how many candidate offsets lie within
  `sqrt(OFFSET_NEIGHBORHOOD_RADIUS_SQ_PX)` pixels; ties favor lower local
  variance. Returns median offset {"dx", "dy"} of the winning neighborhood,
  or None if the table is empty.
  """
  if len(candidate_table) == 0:
    return None

  best_index = None
  best_count = -1
  best_spread = None

  dx_values = candidate_table["pair_dx"].to_numpy()
  dy_values = candidate_table["pair_dy"].to_numpy()

  for i in range(len(candidate_table)):
    dx0 = dx_values[i]
    dy0 = dy_values[i]

    distance2 = (dx_values - dx0) ** 2 + (dy_values - dy0) ** 2
    neighborhood_mask = distance2 <= OFFSET_NEIGHBORHOOD_RADIUS_SQ_PX

    count = int(np.sum(neighborhood_mask))

    if count == 0:
      continue

    local_dx = dx_values[neighborhood_mask]
    local_dy = dy_values[neighborhood_mask]
    spread = float(
      np.mean((local_dx - np.mean(local_dx)) ** 2 + (local_dy - np.mean(local_dy)) ** 2)
    )

    if count > best_count:
      best_count = count
      best_spread = spread
      best_index = i
    elif count == best_count and best_spread is not None and spread < best_spread:
      best_spread = spread
      best_index = i

  if best_index is None:
    return None

  dx0 = dx_values[best_index]
  dy0 = dy_values[best_index]

  distance2 = (dx_values - dx0) ** 2 + (dy_values - dy0) ** 2
  neighborhood_mask = distance2 <= OFFSET_NEIGHBORHOOD_RADIUS_SQ_PX

  dominant_dx = float(np.median(dx_values[neighborhood_mask]))
  dominant_dy = float(np.median(dy_values[neighborhood_mask]))

  return {
    "dx": dominant_dx,
    "dy": dominant_dy,
  }


def add_offset_based_scores(candidate_table, dominant_offset):
  """Add `offset_error` (pixels) and weighted `pair_score` columns."""
  if len(candidate_table) == 0:
    return candidate_table.copy()

  result = candidate_table.copy()

  dx_error = result["pair_dx"] - dominant_offset["dx"]
  dy_error = result["pair_dy"] - dominant_offset["dy"]

  result["offset_error"] = np.sqrt(dx_error**2 + dy_error**2)
  result["pair_score"] = (
    OFFSET_ERROR_SCORE_WEIGHT * result["offset_error"]
    + DY_ERROR_SCORE_WEIGHT * np.abs(dy_error)
    + WIDTH_RATIO_SCORE_WEIGHT * (result["width_ratio"] - 1.0)
  )

  return result


def build_pair_row_from_ids(indexed, source_id_e, source_id_o, pair_score):
  """Build a full pair output row from source rows indexed by source_id."""
  e_source = indexed.loc[source_id_e]
  o_source = indexed.loc[source_id_o]
  geometry = score_pair_geometry(e_source, o_source)

  return {
    "source_id_E": int(e_source["source_id"]),
    "source_id_O": int(o_source["source_id"]),
    "E_centroid_x": float(e_source["xcentroid"]),
    "E_centroid_y": float(e_source["ycentroid"]),
    "E_fwhm_x": float(e_source["fwhm_x"]),
    "E_fwhm_y": float(e_source["fwhm_y"]),
    "E_fwhm_mean": float(e_source["fwhm_mean"]),
    "E_aperture_sum": float(e_source["aperture_sum"]),
    "E_annulus_sum": float(e_source["annulus_sum"]),
    "E_background_per_pixel": float(e_source["background_per_pixel"]),
    "I_B_E": float(e_source["background_counts_in_aperture"]),
    "E_flux": float(e_source["net_flux"]),
    "O_centroid_x": float(o_source["xcentroid"]),
    "O_centroid_y": float(o_source["ycentroid"]),
    "O_fwhm_x": float(o_source["fwhm_x"]),
    "O_fwhm_y": float(o_source["fwhm_y"]),
    "O_fwhm_mean": float(o_source["fwhm_mean"]),
    "O_aperture_sum": float(o_source["aperture_sum"]),
    "O_annulus_sum": float(o_source["annulus_sum"]),
    "O_background_per_pixel": float(o_source["background_per_pixel"]),
    "I_B_O": float(o_source["background_counts_in_aperture"]),
    "O_flux": float(o_source["net_flux"]),
    "pair_dx": geometry["pair_dx"],
    "pair_dy": geometry["pair_dy"],
    "pair_separation": geometry["pair_separation"],
    "pair_angle_deg": geometry["pair_angle_deg"],
    "width_ratio": geometry["width_ratio"],
    "pair_score": float(pair_score),
  }


def select_non_overlapping_pairs(candidate_table, indexed):
  """Greedily select the lowest-scoring disjoint source pairs.

  Selected pairs receive 1-based `pair_id` values in selection order.
  """
  if len(candidate_table) == 0:
    return pd.DataFrame()

  ordered = candidate_table.sort_values(
    ["pair_score", "offset_error", "width_ratio", "pair_separation"],
    ascending=[True, True, True, True],
  ).reset_index(drop=True)

  used_ids = set()
  pair_rows = []

  for _, row in ordered.iterrows():
    source_id_e = int(row["source_id_E"])
    source_id_o = int(row["source_id_O"])

    if source_id_e in used_ids or source_id_o in used_ids:
      continue

    pair_rows.append(
      build_pair_row_from_ids(
        indexed,
        source_id_e,
        source_id_o,
        row["pair_score"],
      )
    )

    used_ids.add(source_id_e)
    used_ids.add(source_id_o)

  pair_table = pd.DataFrame(pair_rows).reset_index(drop=True)

  if len(pair_table) > 0:
    pair_table.insert(0, "pair_id", np.arange(1, len(pair_table) + 1))

  return pair_table


def add_pair_quality_columns(pair_table):
  """Add plate-median residuals and E/O flux ratio diagnostics to pairs."""
  if len(pair_table) == 0:
    result = pair_table.copy()
    result["plate_median_dx"] = pd.Series(dtype=float)
    result["plate_median_dy"] = pd.Series(dtype=float)
    result["dx_residual"] = pd.Series(dtype=float)
    result["dy_residual"] = pd.Series(dtype=float)
    result["offset_residual"] = pd.Series(dtype=float)
    result["flux_ratio_O_over_E"] = pd.Series(dtype=float)
    result["flux_sum"] = pd.Series(dtype=float)
    result["flux_difference_fraction"] = pd.Series(dtype=float)
    return result

  result = pair_table.copy()

  plate_median_dx = float(result["pair_dx"].median())
  plate_median_dy = float(result["pair_dy"].median())

  result["plate_median_dx"] = plate_median_dx
  result["plate_median_dy"] = plate_median_dy

  result["dx_residual"] = result["pair_dx"] - plate_median_dx
  result["dy_residual"] = result["pair_dy"] - plate_median_dy
  result["offset_residual"] = np.sqrt(
    result["dx_residual"] ** 2 + result["dy_residual"] ** 2
  )

  safe_e_flux = result["E_flux"].replace(0, np.nan)
  result["flux_ratio_O_over_E"] = result["O_flux"] / safe_e_flux
  result["flux_sum"] = result["E_flux"] + result["O_flux"]

  safe_flux_sum = result["flux_sum"].replace(0, np.nan)
  result["flux_difference_fraction"] = (
    result["O_flux"] - result["E_flux"]
  ).abs() / safe_flux_sum

  return result


def add_r_and_sigma_r(pair_table):
  """Add beam fluxes, R_alpha and propagated sigma_R_alpha columns.

  Beam variances use a Poisson-like model `sigma^2 = I + 2 * I_B`, where
  `I_B_E`/`I_B_O` are background counts inside each aperture. `valid_R` is
  True only when both beam fluxes and their variances are positive, matching
  the manual/forced photometry path; invalid rows get NaN R_alpha and errors.
  """
  result = pair_table.copy()

  if len(result) == 0:
    result["I_E"] = pd.Series(dtype=float)
    result["I_O"] = pd.Series(dtype=float)
    result["I_B"] = pd.Series(dtype=float)
    result["I_sum"] = pd.Series(dtype=float)
    result["valid_R"] = pd.Series(dtype=bool)
    result["R_alpha"] = pd.Series(dtype=float)
    result["sigma_E"] = pd.Series(dtype=float)
    result["sigma_O"] = pd.Series(dtype=float)
    result["sigma_R_alpha"] = pd.Series(dtype=float)
    return result

  result["I_E"] = result["E_flux"]
  result["I_O"] = result["O_flux"]
  result["I_B"] = 0.5 * (result["I_B_E"] + result["I_B_O"])
  result["I_sum"] = result["I_E"] + result["I_O"]

  sigma_E_sq = result["I_E"] + 2.0 * result["I_B_E"]
  sigma_O_sq = result["I_O"] + 2.0 * result["I_B_O"]
  result["valid_R"] = (
    (result["I_E"] > 0)
    & (result["I_O"] > 0)
    & (result["I_sum"] > 0)
    & (sigma_E_sq > 0)
    & (sigma_O_sq > 0)
  )

  safe_sum = result["I_sum"].where(result["valid_R"], np.nan)

  result["R_alpha"] = (result["I_E"] - result["I_O"]) / safe_sum

  sigma_E_sq = sigma_E_sq.where(result["valid_R"], np.nan)
  sigma_O_sq = sigma_O_sq.where(result["valid_R"], np.nan)

  result["sigma_E"] = np.sqrt(sigma_E_sq)
  result["sigma_O"] = np.sqrt(sigma_O_sq)

  result["sigma_R_alpha"] = (
    2.0
    * np.sqrt((result["I_O"] ** 2) * sigma_E_sq + (result["I_E"] ** 2) * sigma_O_sq)
    / (safe_sum**2)
  )

  return result


def find_oe_pairs(source_table, pairing_config):
  """Find non-overlapping E/O pairs on a plate and add photometry diagnostics.

  Combines candidate geometry checks, dominant-offset filtering, greedy
  selection, and R(alpha) columns. Returns an empty DataFrame if no pairs
  survive.
  """
  if len(source_table) == 0:
    return pd.DataFrame()

  indexed = source_table.set_index("source_id", drop=False)

  candidate_table = build_candidate_pair_table(source_table, pairing_config)
  if len(candidate_table) == 0:
    return pd.DataFrame()

  dominant_offset = estimate_dominant_offset(candidate_table)
  if dominant_offset is None:
    return pd.DataFrame()

  scored_candidates = add_offset_based_scores(candidate_table, dominant_offset)

  max_offset_error = max(
    MIN_MAX_OFFSET_ERROR_PX,
    MAX_OFFSET_ERROR_FRACTION
    * float(np.sqrt(dominant_offset["dx"] ** 2 + dominant_offset["dy"] ** 2)),
  )
  scored_candidates = scored_candidates[
    scored_candidates["offset_error"] <= max_offset_error
  ].reset_index(drop=True)

  if len(scored_candidates) == 0:
    return pd.DataFrame()

  pair_table = select_non_overlapping_pairs(scored_candidates, indexed)
  pair_table = add_pair_quality_columns(pair_table)
  pair_table = add_r_and_sigma_r(pair_table)

  return pair_table
