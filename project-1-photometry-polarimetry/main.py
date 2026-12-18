from polarimetry_pipeline.config import (
  AlignmentConfig,
  DetectionConfig,
  PairingConfig,
  PathConfig,
  PhotometryConfig,
  PlotConfig,
)
from polarimetry_pipeline.forced_photometry import find_best_plate_angle_mapping
from polarimetry_pipeline.pipeline import run_pipeline


def main():
  """Run the manual-label pipeline and print summary diagnostics."""
  path_config = PathConfig()
  detection_config = DetectionConfig()
  photometry_config = PhotometryConfig(use_local_background_plane=True)
  pairing_config = PairingConfig()
  alignment_config = AlignmentConfig()
  plot_config = PlotConfig()

  manual_labels_path = path_config.table_directory / "manual_pair_labels.csv"

  results = run_pipeline(
    path_config,
    detection_config,
    photometry_config,
    pairing_config,
    alignment_config,
    plot_config,
    manual_labels_path=manual_labels_path,
    apply_plate_bias=False,
  )

  print("Pipeline finished")
  if manual_labels_path.exists():
    print(f"Manual label overrides: {manual_labels_path}")
  print("Tables saved to:", path_config.table_directory)
  print("Visualizations saved to:", path_config.visualization_directory)
  print()

  reference_star_catalog = results["reference_star_catalog"]
  common_star_table = results["common_star_table"]
  polarization_fit_table = results["polarization_fit_table"]
  plate_bias_table = results["plate_bias_table"]

  print("Reference plate: p1")
  print("Number of reference stars from p1:", len(reference_star_catalog))
  print(
    "Number of stars measured on all 4 plates:",
    common_star_table["star_id"].nunique() if len(common_star_table) > 0 else 0,
  )
  print()

  if len(plate_bias_table) > 0:
    print("Plate bias correction b_plate:")
    print(plate_bias_table[["plate_name", "b_plate"]].to_string(index=False))
    print()

  for plate_name, products in results["plate_source_products"].items():
    source_table = products["source_table"]
    pair_table = results["plate_pair_products"][plate_name]["pair_table"]

    print(
      f"{plate_name}: long-stacked sources={len(source_table)}, long-stacked pairs={len(pair_table)}"
    )

  print()

  if len(polarization_fit_table) > 0:
    columns_to_show = [
      "star_id",
      "P",
      "sigma_P",
      "theta_deg",
      "sigma_theta_deg",
      "chi2",
      "dof",
      "reduced_chi2",
    ]
    print("Polarization fit table:")
    print(polarization_fit_table[columns_to_show].to_string(index=False))
    print()
    print("Saved plots:")
    for star_id in polarization_fit_table["star_id"]:
      print(path_config.visualization_directory / f"star_{int(star_id)}_r_fit.png")

  forced_table = results["forced_photometry_table"]
  mapping_table = find_best_plate_angle_mapping(forced_table)
  print(
    mapping_table[
      [
        "mapping",
        "n_stars",
        "median_abs_null_q_sigmas",
        "median_abs_null_u_sigmas",
        "median_reduced_chi2",
        "score",
      ]
    ].to_string(index=False)
  )


if __name__ == "__main__":
  main()
