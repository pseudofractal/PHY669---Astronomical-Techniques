from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

MIN_FIT_POINTS_WITH_OFFSET = 4
MIN_FIT_POINTS_NO_OFFSET = 3
MAX_FIT_EVALUATIONS = 10000
POLARIZATION_BOUNDS_WITH_OFFSET = ([0.0, 0.0, -2.0], [2.0, 180.0, 2.0])
POLARIZATION_BOUNDS_NO_OFFSET = ([0.0, 0.0], [2.0, 180.0])
MAX_HWP_ANGLE_DEG = 67.5
FIT_CURVE_GRID_POINTS = 400


def r_model_from_p_theta(alpha_deg, p, theta_deg):
  """Model R(alpha) = P * cos(2*theta - 4*alpha) with angles in degrees."""
  alpha_rad = np.deg2rad(alpha_deg)
  theta_rad = np.deg2rad(theta_deg)
  return p * np.cos(2.0 * theta_rad - 4.0 * alpha_rad)


def r_model_from_p_theta_with_offset(alpha_deg, p, theta_deg, c):
  """Model R(alpha) with an additive constant offset `c`."""
  return r_model_from_p_theta(alpha_deg, p, theta_deg) + c


def estimate_initial_p_theta(alpha_deg, r_values):
  """Estimate initial (P, theta_deg) using linear q/u harmonic projection.

  Returns `(p0, theta0_deg)` with `theta0_deg` wrapped into [0, 180).
  """
  alpha_rad = np.deg2rad(alpha_deg)

  design_matrix = np.column_stack(
    [
      np.cos(4.0 * alpha_rad),
      np.sin(4.0 * alpha_rad),
    ]
  )

  solution, _, _, _ = np.linalg.lstsq(design_matrix, r_values, rcond=None)
  q = float(solution[0])
  u = float(solution[1])

  p0 = float(np.sqrt(q * q + u * u))
  theta0_deg = float(0.5 * np.rad2deg(np.arctan2(u, q)))

  if theta0_deg < 0:
    theta0_deg += 180.0

  return p0, theta0_deg


def estimate_initial_p_theta_with_offset(alpha_deg, r_values):
  """Estimate initial (P, theta_deg, c) including a constant offset.

  Returns `(p0, theta0_deg, c0)` with `theta0_deg` wrapped into [0, 180).
  """
  alpha_rad = np.deg2rad(alpha_deg)

  design_matrix = np.column_stack(
    [
      np.ones_like(alpha_rad),
      np.cos(4.0 * alpha_rad),
      np.sin(4.0 * alpha_rad),
    ]
  )

  solution, _, _, _ = np.linalg.lstsq(design_matrix, r_values, rcond=None)
  c0 = float(solution[0])
  q = float(solution[1])
  u = float(solution[2])

  p0 = float(np.sqrt(q * q + u * u))
  theta0_deg = float(0.5 * np.rad2deg(np.arctan2(u, q)))

  if theta0_deg < 0:
    theta0_deg += 180.0

  return p0, theta0_deg, c0


def fit_p_theta_from_r(alpha_deg, r_values, sigma_r_values, fit_with_offset=True):
  """Fit P and theta (optionally with constant offset) to R(alpha) data.

  Angles `alpha_deg` and `theta_deg` are in degrees; `sigma_r_values` are 1-sigma
  uncertainties and rows with non-finite values or non-positive sigma are
  dropped. Requires at least 3 points (2 parameters) or 4 points (3
  parameters with offset). Returns a dict of best-fit parameters,
  uncertainties, chi2/dof, or None if there are too few points or the fit
  fails to converge.
  """
  alpha_deg = np.asarray(alpha_deg, dtype=float)
  r_values = np.asarray(r_values, dtype=float)
  sigma_r_values = np.asarray(sigma_r_values, dtype=float)

  valid_mask = (
    np.isfinite(alpha_deg)
    & np.isfinite(r_values)
    & np.isfinite(sigma_r_values)
    & (sigma_r_values > 0)
  )

  alpha_deg = alpha_deg[valid_mask]
  r_values = r_values[valid_mask]
  sigma_r_values = sigma_r_values[valid_mask]

  min_points = (
    MIN_FIT_POINTS_WITH_OFFSET if fit_with_offset else MIN_FIT_POINTS_NO_OFFSET
  )
  if len(alpha_deg) < min_points:
    return None

  c0 = 0.0
  if fit_with_offset:
    p0, theta0_deg, c0 = estimate_initial_p_theta_with_offset(alpha_deg, r_values)
  else:
    p0, theta0_deg = estimate_initial_p_theta(alpha_deg, r_values)

  try:
    if fit_with_offset:
      parameters, covariance_matrix = curve_fit(
        r_model_from_p_theta_with_offset,
        alpha_deg,
        r_values,
        p0=[max(p0, 1e-6), theta0_deg, c0],
        sigma=sigma_r_values,
        absolute_sigma=True,
        bounds=POLARIZATION_BOUNDS_WITH_OFFSET,
        maxfev=MAX_FIT_EVALUATIONS,
      )
    else:
      parameters, covariance_matrix = curve_fit(
        r_model_from_p_theta,
        alpha_deg,
        r_values,
        p0=[max(p0, 1e-6), theta0_deg],
        sigma=sigma_r_values,
        absolute_sigma=True,
        bounds=POLARIZATION_BOUNDS_NO_OFFSET,
        maxfev=MAX_FIT_EVALUATIONS,
      )
  except RuntimeError:
    return None

  p_fit = float(parameters[0])
  theta_fit_deg = float(parameters[1])

  if theta_fit_deg < 0:
    theta_fit_deg += 180.0
  if theta_fit_deg >= 180.0:
    theta_fit_deg -= 180.0

  if fit_with_offset:
    c_fit = float(parameters[2])
    sigma_c = (
      float(np.sqrt(covariance_matrix[2, 2]))
      if np.isfinite(covariance_matrix[2, 2])
      else np.nan
    )
  else:
    c_fit = 0.0
    sigma_c = np.nan

  sigma_p = (
    float(np.sqrt(covariance_matrix[0, 0]))
    if np.isfinite(covariance_matrix[0, 0])
    else np.nan
  )
  sigma_theta_deg = (
    float(np.sqrt(covariance_matrix[1, 1]))
    if np.isfinite(covariance_matrix[1, 1])
    else np.nan
  )
  covariance_p_theta = (
    float(covariance_matrix[0, 1]) if np.isfinite(covariance_matrix[0, 1]) else np.nan
  )

  if fit_with_offset:
    fitted_r = r_model_from_p_theta_with_offset(alpha_deg, p_fit, theta_fit_deg, c_fit)
  else:
    fitted_r = r_model_from_p_theta(alpha_deg, p_fit, theta_fit_deg)
  residuals = r_values - fitted_r

  chi2 = float(np.sum((residuals / sigma_r_values) ** 2))
  dof = int(len(r_values) - (3 if fit_with_offset else 2))
  reduced_chi2 = float(chi2 / dof) if dof > 0 else np.nan

  return {
    "P": p_fit,
    "sigma_P": sigma_p,
    "theta_deg": theta_fit_deg,
    "sigma_theta_deg": sigma_theta_deg,
    "covariance_P_theta": covariance_p_theta,
    "chi2": chi2,
    "dof": dof,
    "reduced_chi2": reduced_chi2,
    "n_points": int(len(alpha_deg)),
    "C": c_fit,
    "sigma_C": sigma_c,
    "fit_with_offset": bool(fit_with_offset),
  }


def fit_star_polarization(star_table):
  """Fit the polarization model with offset for one star's measurements."""
  fit_result = fit_p_theta_from_r(
    star_table["theta_deg"].to_numpy(),
    star_table["R_alpha"].to_numpy(),
    star_table["sigma_R_alpha"].to_numpy(),
    fit_with_offset=True,
  )

  if fit_result is None:
    return None

  star_id = int(star_table["star_id"].iloc[0])

  return {
    "star_id": star_id,
    **fit_result,
  }


def build_polarization_fit_table(common_star_table):
  """Fit every star present in `common_star_table`; returns empty if none fit."""
  if len(common_star_table) == 0:
    return pd.DataFrame()

  fit_rows = []

  for _, star_group in common_star_table.groupby("star_id"):
    ordered_group = star_group.sort_values("theta_deg").reset_index(drop=True)
    fit_row = fit_star_polarization(ordered_group)
    if fit_row is not None:
      fit_rows.append(fit_row)

  if len(fit_rows) == 0:
    return pd.DataFrame()

  fit_table = pd.DataFrame(fit_rows).sort_values("star_id").reset_index(drop=True)
  return fit_table


def save_star_polarization_fit_plot(star_table, fit_row, output_path: Path):
  """Plot R(alpha) measurements with error bars and the fitted model curve."""
  output_path.parent.mkdir(parents=True, exist_ok=True)

  alpha_data = star_table["theta_deg"].to_numpy(dtype=float)
  r_data = star_table["R_alpha"].to_numpy(dtype=float)
  sigma_data = star_table["sigma_R_alpha"].to_numpy(dtype=float)

  alpha_grid = np.linspace(0.0, MAX_HWP_ANGLE_DEG, FIT_CURVE_GRID_POINTS)
  if bool(fit_row.get("fit_with_offset", False)):
    r_fit_grid = r_model_from_p_theta_with_offset(
      alpha_grid,
      fit_row["P"],
      fit_row["theta_deg"],
      fit_row["C"],
    )
  else:
    r_fit_grid = r_model_from_p_theta(alpha_grid, fit_row["P"], fit_row["theta_deg"])

  plt.figure(figsize=(7, 5))
  plt.errorbar(alpha_data, r_data, yerr=sigma_data, fmt="o", capsize=4)
  plt.plot(alpha_grid, r_fit_grid)
  plt.xlabel("HWP angle alpha (deg)")
  plt.ylabel("R(alpha)")
  plt.title(
    f"Star {int(fit_row['star_id'])}   "
    f"P={fit_row['P']:.4f}±{fit_row['sigma_P']:.4f}, "
    f"theta={fit_row['theta_deg']:.2f}±{fit_row['sigma_theta_deg']:.2f} deg, "
    f"C={fit_row['C']:.4f}"
  )
  plt.grid(alpha=0.3)
  plt.tight_layout()
  plt.savefig(output_path, dpi=200, bbox_inches="tight")
  plt.close()


def save_all_polarization_fit_plots(
  common_star_table,
  fit_table,
  visualization_directory: Path,
  filename_prefix: str = "",
):
  """Save one R(alpha) fit plot per star present in both input tables."""
  if len(common_star_table) == 0 or len(fit_table) == 0:
    return

  fit_lookup = {int(row["star_id"]): row for _, row in fit_table.iterrows()}

  for star_id, star_group in common_star_table.groupby("star_id"):
    if int(star_id) not in fit_lookup:
      continue

    ordered_group = star_group.sort_values("theta_deg").reset_index(drop=True)
    fit_row = fit_lookup[int(star_id)]

    output_path = (
      visualization_directory / f"{filename_prefix}star_{int(star_id)}_r_fit.png"
    )
    save_star_polarization_fit_plot(
      ordered_group,
      fit_row,
      output_path,
    )
