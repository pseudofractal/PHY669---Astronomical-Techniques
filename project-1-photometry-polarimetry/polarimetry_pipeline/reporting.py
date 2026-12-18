"""Summary tables and per-plate output writers."""

from pathlib import Path

import pandas as pd


def save_table(dataframe: pd.DataFrame, output_path: Path):
  """Write `dataframe` to CSV at `output_path`, creating parent directories."""
  output_path.parent.mkdir(parents=True, exist_ok=True)
  dataframe.to_csv(output_path, index=False)


def summarize_plate_results(plate_name, source_table, pair_table, background):
  """Return a one-row DataFrame with counts and background stats for a plate.

  `background` is the dict from source characterization with mean, median and
  std counts. Negative net-flux source and pair counts are included when the
  corresponding columns are present.
  """
  if len(source_table) > 0 and "net_flux" in source_table.columns:
    n_negative_source_flux = int((source_table["net_flux"] < 0).sum())
  else:
    n_negative_source_flux = 0

  if (
    len(pair_table) > 0
    and "E_flux" in pair_table.columns
    and "O_flux" in pair_table.columns
  ):
    n_negative_pair_flux = int(
      ((pair_table["E_flux"] < 0) | (pair_table["O_flux"] < 0)).sum()
    )
  else:
    n_negative_pair_flux = 0

  summary_row = {
    "plate": plate_name,
    "n_sources": int(len(source_table)),
    "n_pairs": int(len(pair_table)),
    "background_mean": float(background["mean"]),
    "background_median": float(background["median"]),
    "background_std": float(background["std"]),
    "n_negative_source_flux": n_negative_source_flux,
    "n_negative_pair_flux": n_negative_pair_flux,
  }

  return pd.DataFrame([summary_row])


def get_negative_flux_pairs(pair_table):
  """Return pair rows with negative E_flux or O_flux (preferred columns only)."""
  if len(pair_table) == 0:
    return pair_table.copy()

  required_columns = {"E_flux", "O_flux"}
  if not required_columns.issubset(pair_table.columns):
    return pair_table.iloc[0:0].copy()

  negative_rows = pair_table[
    (pair_table["E_flux"] < 0) | (pair_table["O_flux"] < 0)
  ].copy()

  preferred_columns = [
    "pair_id",
    "source_id_E",
    "source_id_O",
    "E_flux",
    "O_flux",
    "I_B_E",
    "I_B_O",
    "pair_dx",
    "pair_dy",
    "pair_separation",
    "pair_angle_deg",
    "width_ratio",
    "pair_score",
  ]

  available_columns = [
    column for column in preferred_columns if column in negative_rows.columns
  ]
  return negative_rows[available_columns].reset_index(drop=True)


def build_all_plate_summaries(plate_source_products, plate_pair_products):
  """Concatenate `summarize_plate_results` for all sorted plates."""
  summary_tables = []

  for plate_name in sorted(plate_source_products.keys()):
    source_table = plate_source_products[plate_name]["source_table"]
    background = plate_source_products[plate_name]["background"]
    pair_table = plate_pair_products[plate_name]["pair_table"]

    summary_table = summarize_plate_results(
      plate_name,
      source_table,
      pair_table,
      background,
    )
    summary_tables.append(summary_table)

  if len(summary_tables) == 0:
    return pd.DataFrame(
      columns=[
        "plate",
        "n_sources",
        "n_pairs",
        "background_mean",
        "background_median",
        "background_std",
        "n_negative_source_flux",
        "n_negative_pair_flux",
      ]
    )

  return pd.concat(summary_tables, ignore_index=True)


def save_plate_products(
  table_directory: Path,
  science_manifest,
  bias_products,
  stacked_products,
  plate_source_products,
  plate_pair_products,
  suffix="",
):
  """Write all per-plate, calibration, and summary CSVs with optional suffix."""
  save_table(science_manifest, table_directory / f"science_manifest{suffix}.csv")

  for plate_name in sorted(stacked_products.keys()):
    alignment_table = stacked_products[plate_name]["alignment_table"]
    save_table(alignment_table, table_directory / f"{plate_name}_alignment{suffix}.csv")

  for plate_name in sorted(plate_source_products.keys()):
    source_table = plate_source_products[plate_name]["source_table"]
    save_table(source_table, table_directory / f"{plate_name}_sources{suffix}.csv")

  for plate_name in sorted(plate_pair_products.keys()):
    pair_table = plate_pair_products[plate_name]["pair_table"]
    save_table(pair_table, table_directory / f"{plate_name}_pairs{suffix}.csv")

    negative_flux_pairs = get_negative_flux_pairs(pair_table)
    save_table(
      negative_flux_pairs,
      table_directory / f"{plate_name}_negative_flux_pairs{suffix}.csv",
    )

  summary_table = build_all_plate_summaries(plate_source_products, plate_pair_products)
  save_table(summary_table, table_directory / f"plate_summary{suffix}.csv")

  bias_summary = pd.DataFrame(
    [
      {
        "bias_n_frames": int(bias_products["bias_stack"].shape[0]),
        "bias_shape_y": int(bias_products["bias_stack"].shape[1]),
        "bias_shape_x": int(bias_products["bias_stack"].shape[2]),
        "master_bias_mean": float(bias_products["master_bias"].mean()),
        "master_bias_std": float(bias_products["master_bias"].std()),
        "master_bias_min": float(bias_products["master_bias"].min()),
        "master_bias_max": float(bias_products["master_bias"].max()),
      }
    ]
  )
  save_table(bias_summary, table_directory / f"bias_summary{suffix}.csv")
