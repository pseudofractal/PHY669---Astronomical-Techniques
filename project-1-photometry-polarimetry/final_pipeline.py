from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from polarimetry_pipeline.config import (
  AlignmentConfig,
  DetectionConfig,
  PairingConfig,
  PathConfig,
  PhotometryConfig,
  PlotConfig,
)
from polarimetry_pipeline.pipeline import run_pipeline
from polarimetry_pipeline.visualization import make_image_normalization

# Quality-classification limits for reduced chi-square and null-test sigmas.
GOOD_MAX_REDUCED_CHI2 = 50.0
GOOD_MAX_NULL_SIGMA = 20.0
CAUTION_MAX_REDUCED_CHI2 = 500.0
CAUTION_MAX_NULL_SIGMA = 60.0

# Polarization half-wave plate angles (degrees) present in a complete star set.
HWP_ANGLES_DEG = (0.0, 22.5, 45.0, 67.5)
# Vector length in pixels per unit polarization fraction P for the p1 overlay.
VECTOR_SCALE_PX_PER_UNIT_P = 120.0
RECIPROCAL_DENOMINATOR_TOL = 1e-9
LOG_CHI2_FLOOR = 1e-9


def build_diagnostics(
  forced_table: pd.DataFrame, fit_table: pd.DataFrame
) -> pd.DataFrame:
  """Build per-star diagnostics from forced photometry and polarization fits.

  Requires R_alpha and sigma_R_alpha at all four half-wave plate angles
  `HWP_ANGLES_DEG` in `forced_table`; stars missing an angle are skipped.
  Null q/u terms combine opposite plate angles, and reciprocal mismatch
  measures consistency of rho(22.5 deg) and rho(67.5 deg) in log space.
  Returns a table sorted by quality_score (lower is better).
  """
  rows = []
  for star_id, group in forced_table.groupby("star_id"):
    by_angle = group.set_index("theta_deg")
    required = HWP_ANGLES_DEG
    if not all(angle in by_angle.index for angle in required):
      continue

    r0 = float(by_angle.loc[0.0, "R_alpha"])
    r22 = float(by_angle.loc[22.5, "R_alpha"])
    r45 = float(by_angle.loc[45.0, "R_alpha"])
    r67 = float(by_angle.loc[67.5, "R_alpha"])
    s0 = float(by_angle.loc[0.0, "sigma_R_alpha"])
    s22 = float(by_angle.loc[22.5, "sigma_R_alpha"])
    s45 = float(by_angle.loc[45.0, "sigma_R_alpha"])
    s67 = float(by_angle.loc[67.5, "sigma_R_alpha"])

    null_q = 0.5 * (r0 + r45)
    null_u = 0.5 * (r22 + r67)
    sigma_q = 0.5 * np.sqrt(s0**2 + s45**2)
    sigma_u = 0.5 * np.sqrt(s22**2 + s67**2)
    null_q_sigma = abs(null_q) / sigma_q if sigma_q > 0 else np.nan
    null_u_sigma = abs(null_u) / sigma_u if sigma_u > 0 else np.nan

    rho22 = (
      (1.0 + r22) / (1.0 - r22)
      if abs(1.0 - r22) > RECIPROCAL_DENOMINATOR_TOL
      else np.nan
    )
    rho67 = (
      (1.0 + r67) / (1.0 - r67)
      if abs(1.0 - r67) > RECIPROCAL_DENOMINATOR_TOL
      else np.nan
    )
    reciprocal_mismatch = np.nan
    if np.isfinite(rho22) and np.isfinite(rho67) and rho22 > 0 and rho67 > 0:
      reciprocal_mismatch = abs(np.log(rho22 * rho67))

    row = {
      "star_id": int(star_id),
      "R_0": r0,
      "R_22.5": r22,
      "R_45": r45,
      "R_67.5": r67,
      "null_q": null_q,
      "null_u": null_u,
      "null_q_sigma": null_q_sigma,
      "null_u_sigma": null_u_sigma,
      "rho22_IE_over_IO": rho22,
      "rho67_IE_over_IO": rho67,
      "reciprocal_mismatch_logabs": reciprocal_mismatch,
      "I_E_22.5": float(by_angle.loc[22.5, "I_E"]),
      "I_O_22.5": float(by_angle.loc[22.5, "I_O"]),
      "I_E_67.5": float(by_angle.loc[67.5, "I_E"]),
      "I_O_67.5": float(by_angle.loc[67.5, "I_O"]),
    }

    match = fit_table[fit_table["star_id"].astype(int) == int(star_id)]
    if len(match) > 0:
      fr = match.iloc[0]
      row["P"] = float(fr["P"])
      row["sigma_P"] = float(fr["sigma_P"])
      row["theta_deg"] = float(fr["theta_deg"])
      row["sigma_theta_deg"] = float(fr["sigma_theta_deg"])
      row["reduced_chi2"] = float(fr["reduced_chi2"])
      row["C"] = float(fr["C"]) if "C" in fr.index else np.nan
    else:
      row["P"] = np.nan
      row["sigma_P"] = np.nan
      row["theta_deg"] = np.nan
      row["sigma_theta_deg"] = np.nan
      row["reduced_chi2"] = np.nan
      row["C"] = np.nan

    rows.append(row)

  diagnostics = pd.DataFrame(rows)
  if len(diagnostics) == 0:
    return diagnostics

  diagnostics["quality_score"] = (
    diagnostics["null_q_sigma"].fillna(np.inf)
    + diagnostics["null_u_sigma"].fillna(np.inf)
    + np.log10(diagnostics["reduced_chi2"].clip(lower=LOG_CHI2_FLOOR).fillna(np.inf))
  )
  diagnostics = diagnostics.sort_values("quality_score").reset_index(drop=True)
  return diagnostics


def add_quality_flags(table: pd.DataFrame) -> pd.DataFrame:
  """Add quality_flag and quality_note columns from chi2 and null-test values."""

  def classify(row):
    chi2 = float(row.get("reduced_chi2", np.inf))
    null_q_sigma = float(row.get("null_q_sigma", np.inf))
    null_u_sigma = float(row.get("null_u_sigma", np.inf))
    if (
      chi2 < GOOD_MAX_REDUCED_CHI2
      and null_q_sigma < GOOD_MAX_NULL_SIGMA
      and null_u_sigma < GOOD_MAX_NULL_SIGMA
    ):
      return "good"
    if (
      chi2 < CAUTION_MAX_REDUCED_CHI2
      and null_q_sigma < CAUTION_MAX_NULL_SIGMA
      and null_u_sigma < CAUTION_MAX_NULL_SIGMA
    ):
      return "caution"
    return "poor"

  out = table.copy()
  out["quality_flag"] = out.apply(classify, axis=1)
  out["quality_note"] = out["quality_flag"].map(
    {
      "good": "Fit and null tests acceptable",
      "caution": "Usable with caution; moderate inconsistency",
      "poor": "Strong inconsistency; report but do not over-interpret",
    }
  )
  return out


def add_p1_positions(
  final_table: pd.DataFrame, forced_table: pd.DataFrame
) -> pd.DataFrame:
  """Add mean p1 E/O midpoint pixel positions (x, y) to `final_table`."""
  p1 = forced_table[forced_table["plate_name"] == "p1"].copy()
  p1["x"] = 0.5 * (p1["E_centroid_x"] + p1["O_centroid_x"])
  p1["y"] = 0.5 * (p1["E_centroid_y"] + p1["O_centroid_y"])
  return final_table.merge(p1[["star_id", "x", "y"]], on="star_id", how="left")


def save_vector_overlay_p1(
  final_xy: pd.DataFrame, p1_image: np.ndarray, output_path: Path
):
  """Draw P-scaled polarization vectors on the p1 image and save the figure."""
  output_path.parent.mkdir(parents=True, exist_ok=True)
  fig, ax = plt.subplots(figsize=(9, 9))
  ax.imshow(
    p1_image, origin="lower", cmap="gray", norm=make_image_normalization(p1_image)
  )

  color_map = {"good": "lime", "caution": "gold", "poor": "red"}
  for _, row in final_xy.iterrows():
    if not np.isfinite(row.get("x", np.nan)) or not np.isfinite(row.get("y", np.nan)):
      continue
    p = float(row["P"])
    theta = np.deg2rad(float(row["theta_deg"]))
    length_px = VECTOR_SCALE_PX_PER_UNIT_P * p
    dx = 0.5 * length_px * np.cos(theta)
    dy = 0.5 * length_px * np.sin(theta)
    x0 = float(row["x"])
    y0 = float(row["y"])
    color = color_map.get(str(row.get("quality_flag", "")), "cyan")
    ax.plot([x0 - dx, x0 + dx], [y0 - dy, y0 + dy], color=color, lw=2.2)
    ax.scatter([x0], [y0], c=color, s=24)
    ax.text(x0 + 4, y0 + 4, str(int(row["star_id"])), color=color, fontsize=9)

  ax.set_title("Polarization vectors on p1 stacked image")
  ax.set_xticks([])
  ax.set_yticks([])
  fig.tight_layout()
  fig.savefig(output_path, dpi=220, bbox_inches="tight")
  plt.close(fig)


def main():
  """Run the end-to-end manual-label pipeline and write final products."""
  parser = ArgumentParser(
    description="Final end-to-end manual-label polarimetry pipeline"
  )
  parser.add_argument(
    "--manual-labels",
    type=Path,
    default=Path("tables/manual_pair_labels.csv"),
    help="Manual E/O coordinate labels CSV",
  )
  parser.add_argument(
    "--exposure-mode",
    choices=["long", "short"],
    default="long",
    help="Analyze long-stacked or single short exposures",
  )
  parser.add_argument(
    "--table-dir",
    type=Path,
    default=Path("tables"),
    help="Output table directory",
  )
  parser.add_argument(
    "--visualization-dir",
    type=Path,
    default=Path("visualizations"),
    help="Output visualization directory",
  )
  parser.add_argument(
    "--n-stars", type=int, default=5, help="Number of stars in final ranked output"
  )
  parser.add_argument(
    "--use-local-plane-bg",
    action="store_true",
    help="Use local 2D background plane in aperture photometry",
  )
  args = parser.parse_args()

  path_config = PathConfig(
    table_directory=args.table_dir,
    visualization_directory=args.visualization_dir,
  )
  results = run_pipeline(
    path_config,
    DetectionConfig(),
    PhotometryConfig(use_local_background_plane=bool(args.use_local_plane_bg)),
    PairingConfig(),
    AlignmentConfig(),
    PlotConfig(),
    manual_labels_path=args.manual_labels,
    apply_plate_bias=False,
    exposure_mode=args.exposure_mode,
  )

  forced_table = results["forced_photometry_table"].copy()
  fit_table = results["polarization_fit_table"].copy()

  diagnostics = build_diagnostics(forced_table, fit_table)
  exposure_tag = "" if args.exposure_mode == "long" else f"_{args.exposure_mode}"
  diagnostics_path = (
    path_config.table_directory / f"polarization_star_diagnostics{exposure_tag}.csv"
  )
  diagnostics.to_csv(diagnostics_path, index=False)

  n = int(min(max(args.n_stars, 1), len(diagnostics))) if len(diagnostics) > 0 else 0
  final = diagnostics.head(n).copy()
  final = add_quality_flags(final)

  final_path = (
    path_config.table_directory
    / f"polarization_final_{n}stars_flagged{exposure_tag}.csv"
  )
  final.to_csv(final_path, index=False)

  final_xy = add_p1_positions(final, forced_table)
  final_xy_path = (
    path_config.table_directory
    / f"polarization_final_{n}stars_flagged_with_xy{exposure_tag}.csv"
  )
  final_xy.to_csv(final_xy_path, index=False)

  if args.exposure_mode == "long":
    p1_image = results["stacked_products"]["p1"]["long_stacked"]
  else:
    p1_image = results["stacked_products"]["p1"].get("short_image", None)
    if p1_image is None:
      raise ValueError("Short p1 image is not available")
  overlay_path = (
    path_config.visualization_directory
    / f"polarization_vectors_p1_top{n}{exposure_tag}.png"
  )
  save_vector_overlay_p1(final_xy, p1_image, overlay_path)

  print(f"Final pipeline complete ({args.exposure_mode})")
  print(f"Saved: {diagnostics_path}")
  print(f"Saved: {final_path}")
  print(f"Saved: {final_xy_path}")
  print(f"Saved: {overlay_path}")
  if len(final) > 0:
    print("\nFinal selected stars:")
    print(
      final[
        [
          "star_id",
          "P",
          "sigma_P",
          "theta_deg",
          "sigma_theta_deg",
          "reduced_chi2",
          "quality_flag",
        ]
      ].to_string(index=False)
    )


if __name__ == "__main__":
  main()
