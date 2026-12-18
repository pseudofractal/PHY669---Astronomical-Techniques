import pandas as pd
import numpy as np

from polarimetry_pipeline.calibration import build_master_bias, calibrate_science_frames
from polarimetry_pipeline.forced_photometry import (
  PLATE_THETA_DEGREES,
  apply_plate_bias_correction,
  build_common_r_wide_table,
  build_common_star_table,
  build_forced_photometry_table,
  build_forced_photometry_table_from_manual_labels,
  build_reference_star_catalog,
  load_manual_label_table,
)
from polarimetry_pipeline.io_utils import (
  ensure_output_directories,
  list_fits_files,
  read_fits_image,
)
from polarimetry_pipeline.pairing import find_oe_pairs
from polarimetry_pipeline.polarimetry_fit import (
  build_polarization_fit_table,
  save_all_polarization_fit_plots,
)
from polarimetry_pipeline.reporting import save_plate_products, save_table
from polarimetry_pipeline.sources import characterize_sources
from polarimetry_pipeline.stacking import stack_long_exposures
from polarimetry_pipeline.visualization import (
  plot_all_pairs,
  plot_detected_sources,
  plot_pair_cutout,
  plot_star_overlay,
  show_and_save_image,
)


def run_pipeline(
  path_config,
  detection_config,
  photometry_config,
  pairing_config,
  alignment_config,
  plot_config,
  manual_labels_path=None,
  apply_plate_bias=False,
  exposure_mode="long",
):
  """Run the full polarimetry pipeline and write tables/plots.

  `exposure_mode` selects "long" stacked frames or single "short" exposures.
  Bias frames and science frames are read from `path_config.directory` paths;
  if `manual_labels_path` supplies E/O labels they override automatic source
  pairing for forced photometry. `apply_plate_bias` subtracts fitted plate
  offsets from R_alpha when True.

  Returns a dict containing calibration products, stacked images, per-plate
  source/pair products, and the forced-photometry, common-star, and fit tables.
  Raises ValueError when no FITS inputs are found, the exposure mode is
  unsupported, or a requested short-exposure image is missing.
  """
  exposure_mode = str(exposure_mode).lower()
  if exposure_mode not in {"long", "short"}:
    raise ValueError(f"Unsupported exposure_mode: {exposure_mode}")

  mode_suffix = "" if exposure_mode == "long" else f"_{exposure_mode}"
  plate_image_name = "long_stacked" if exposure_mode == "long" else "short"

  def plate_image(products):
    if exposure_mode == "long":
      return products["long_stacked"]
    image = products.get("short_image", None)
    if image is None:
      raise ValueError("Short exposure image is not available for one or more plates")
    return image

  ensure_output_directories(
    path_config.visualization_directory,
    path_config.table_directory,
  )

  bias_files = list_fits_files(path_config.bias_directory)
  fits_files = list_fits_files(path_config.data_directory)

  if len(bias_files) == 0:
    raise ValueError(f"No bias FITS files found in {path_config.bias_directory}")

  if len(fits_files) == 0:
    raise ValueError(f"No science FITS files found in {path_config.data_directory}")

  bias_products = build_master_bias(bias_files, read_fits_image)
  master_bias = bias_products["master_bias"]

  calibrated_frames, science_manifest = calibrate_science_frames(
    fits_files,
    master_bias,
    read_fits_image,
  )

  stacked_products = stack_long_exposures(
    calibrated_frames,
    alignment_config,
    exposure_mode=exposure_mode,
  )

  plate_source_products = {}
  for plate_name, products in stacked_products.items():
    image = plate_image(products)
    source_table, background = characterize_sources(
      image,
      detection_config,
      photometry_config,
    )
    plate_source_products[plate_name] = {
      "source_table": source_table,
      "background": background,
    }

  plate_pair_products = {}
  for plate_name, products in plate_source_products.items():
    pair_table = find_oe_pairs(
      products["source_table"],
      pairing_config,
    )
    plate_pair_products[plate_name] = {
      "pair_table": pair_table,
    }

  save_plate_products(
    path_config.table_directory,
    science_manifest,
    bias_products,
    stacked_products,
    plate_source_products,
    plate_pair_products,
    suffix=mode_suffix,
  )

  manual_label_table = load_manual_label_table(
    manual_labels_path,
    exposure_mode=exposure_mode,
  )
  if len(manual_label_table) > 0:
    (
      forced_photometry_table,
      reference_star_catalog,
      plate_translation_table,
      plate_beam_offset_table,
    ) = build_forced_photometry_table_from_manual_labels(
      manual_label_table,
      stacked_products,
      photometry_config,
      exposure_mode=exposure_mode,
      reference_plate_name="p1",
    )
  else:
    reference_pair_table = plate_pair_products["p1"]["pair_table"]
    reference_star_catalog = build_reference_star_catalog(reference_pair_table)

    forced_photometry_table, plate_translation_table, plate_beam_offset_table = (
      build_forced_photometry_table(
        reference_star_catalog,
        stacked_products,
        plate_pair_products,
        photometry_config,
        alignment_config.upsample_factor,
        exposure_mode=exposure_mode,
        reference_plate_name="p1",
      )
    )

  if apply_plate_bias:
    forced_photometry_table, plate_bias_table = apply_plate_bias_correction(
      forced_photometry_table,
      reference_plate_name="p1",
    )
  else:
    plate_bias_table = pd.DataFrame(
      {
        "plate_name": sorted(
          PLATE_THETA_DEGREES.keys(), key=lambda p: PLATE_THETA_DEGREES[p]
        ),
        "theta_deg": [
          PLATE_THETA_DEGREES[p]
          for p in sorted(
            PLATE_THETA_DEGREES.keys(), key=lambda p: PLATE_THETA_DEGREES[p]
          )
        ],
        "b_plate": [0.0] * len(PLATE_THETA_DEGREES),
      }
    )

  common_star_table = build_common_star_table(forced_photometry_table)
  common_r_wide_table = build_common_r_wide_table(common_star_table)
  polarization_fit_table = build_polarization_fit_table(common_star_table)

  save_table(
    reference_star_catalog,
    path_config.table_directory / f"reference_star_catalog{mode_suffix}.csv",
  )
  save_table(
    plate_translation_table,
    path_config.table_directory / f"plate_translation_table{mode_suffix}.csv",
  )
  save_table(
    plate_beam_offset_table,
    path_config.table_directory / f"plate_beam_offset_table{mode_suffix}.csv",
  )
  save_table(
    plate_bias_table,
    path_config.table_directory / f"plate_bias_table{mode_suffix}.csv",
  )
  save_table(
    forced_photometry_table,
    path_config.table_directory / f"forced_photometry_all{mode_suffix}.csv",
  )
  save_table(
    common_star_table,
    path_config.table_directory / f"forced_photometry_common{mode_suffix}.csv",
  )
  save_table(
    common_r_wide_table,
    path_config.table_directory / f"forced_r_values_wide{mode_suffix}.csv",
  )
  save_table(
    polarization_fit_table,
    path_config.table_directory / f"polarization_fit_table{mode_suffix}.csv",
  )

  manual_plot_lookup = {}
  if len(manual_label_table) > 0:
    manual_for_mode = manual_label_table.copy()
    for plate_name in sorted(stacked_products.keys()):
      pr = manual_for_mode[manual_for_mode["plate_name"] == plate_name].copy()
      if len(pr) == 0:
        manual_plot_lookup[plate_name] = pr
        continue
      pr = pr.rename(
        columns={
          "E_x": "E_centroid_x",
          "E_y": "E_centroid_y",
          "O_x": "O_centroid_x",
          "O_y": "O_centroid_y",
        }
      )
      if "pair_id" not in pr.columns:
        pr["pair_id"] = np.arange(len(pr)) + 1
      manual_plot_lookup[plate_name] = pr

  show_and_save_image(
    master_bias,
    "Master Bias",
    path_config.visualization_directory / f"master_bias{mode_suffix}.png",
  )

  for plate_name, products in stacked_products.items():
    image = plate_image(products)
    source_table = plate_source_products[plate_name]["source_table"]
    pair_table = plate_pair_products[plate_name]["pair_table"]

    show_and_save_image(
      image,
      f"{plate_name.upper()} {'Long stacked' if exposure_mode == 'long' else 'Short exposure'}",
      path_config.visualization_directory
      / f"{plate_name}_{plate_image_name}{mode_suffix if exposure_mode == 'long' else ''}.png",
    )

    plot_detected_sources(
      image,
      source_table,
      path_config.visualization_directory
      / f"{plate_name}_detected_sources{mode_suffix}.png",
    )

    pair_plot_table = pair_table
    if plate_name in manual_plot_lookup and len(manual_plot_lookup[plate_name]) > 0:
      pair_plot_table = manual_plot_lookup[plate_name]

    plot_all_pairs(
      image,
      pair_plot_table,
      path_config.visualization_directory / f"{plate_name}_all_pairs{mode_suffix}.png",
      photometry_config,
    )

    if len(pair_table) > 0:
      plot_pair_cutout(
        image,
        pair_table,
        path_config.visualization_directory / f"{plate_name}_pair_1{mode_suffix}.png",
        photometry_config,
        plot_config.crop_half_size,
        row_index=0,
      )

    if (
      exposure_mode == "long"
      and len(products["aligned_images"]) >= 3
      and len(source_table) > 0
    ):
      plot_star_overlay(
        products["aligned_images"],
        source_table,
        path_config.visualization_directory / f"{plate_name}_overlay{mode_suffix}.png",
        plot_config.overlay_crop_size,
      )

  save_all_polarization_fit_plots(
    common_star_table,
    polarization_fit_table,
    path_config.visualization_directory,
    filename_prefix=("" if exposure_mode == "long" else f"{exposure_mode}_"),
  )

  return {
    "bias_products": bias_products,
    "science_manifest": science_manifest,
    "calibrated_frames": calibrated_frames,
    "stacked_products": stacked_products,
    "plate_source_products": plate_source_products,
    "plate_pair_products": plate_pair_products,
    "reference_star_catalog": reference_star_catalog,
    "plate_translation_table": plate_translation_table,
    "plate_beam_offset_table": plate_beam_offset_table,
    "plate_bias_table": plate_bias_table,
    "forced_photometry_table": forced_photometry_table,
    "polarization_fit_table": polarization_fit_table,
    "common_star_table": common_star_table,
    "common_r_wide_table": common_r_wide_table,
  }
