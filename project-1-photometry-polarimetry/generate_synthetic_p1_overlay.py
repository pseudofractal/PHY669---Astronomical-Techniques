"""Render synthetic p1 stars and optionally overlay polarization vectors on sky."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from polarimetry_pipeline.synthetic_overlay import (
  compute_cutout_frame,
  fetch_sky_cutout,
  prepare_p1_star_table,
  render_synthetic_image,
  save_sky_overlay_with_vectors,
  save_synthetic_plot,
  validate_columns,
)


def _build_parser():
  parser = ArgumentParser(
    description="Generate synthetic p1 stars and optional sky vector overlay"
  )
  parser.add_argument(
    "--manual-labels",
    type=Path,
    default=Path("tables/manual_pair_labels.csv"),
    help="Manual O/E coordinate labels CSV",
  )
  parser.add_argument(
    "--forced-phot",
    type=Path,
    default=Path("tables/modes/manual_long/forced_photometry_common.csv"),
    help="Forced photometry CSV used for p1 flux averaging",
  )
  parser.add_argument(
    "--polarization-final",
    type=Path,
    default=Path(
      "tables/modes/manual_long/polarization_final_allstars_flagged_with_xy.csv"
    ),
    help="Polarization final table containing R_0 and theta_deg",
  )
  parser.add_argument(
    "--radec-csv",
    type=Path,
    default=None,
    help="Optional star_id + RA/Dec table for sky fetch and vector overlay",
  )
  parser.add_argument(
    "--ra-col",
    type=str,
    default="ra_deg",
    help="RA column name in --radec-csv",
  )
  parser.add_argument(
    "--dec-col",
    type=str,
    default="dec_deg",
    help="Dec column name in --radec-csv",
  )
  parser.add_argument(
    "--survey",
    type=str,
    default="DSS2 Red",
    help="SkyView survey name",
  )
  parser.add_argument(
    "--padding-arcmin",
    type=float,
    default=5.0,
    help="Padding around coordinate bounds for sky cutout",
  )
  parser.add_argument(
    "--vector-scale-arcsec",
    type=float,
    default=30.0,
    help="Vector length scale in arcsec per |R_0|",
  )
  parser.add_argument(
    "--legend-r-value",
    type=float,
    default=0.10,
    help="Reference R value shown in the vector scale legend",
  )
  parser.add_argument(
    "--sky-pixels",
    type=int,
    default=1800,
    help="Sky cutout resolution in pixels (higher is sharper)",
  )
  parser.add_argument(
    "--save-dpi",
    type=int,
    default=420,
    help="Saved image DPI",
  )
  parser.add_argument(
    "--flux-mode",
    choices=["auto", "I", "flux"],
    default="auto",
    help="Choose flux columns from forced photometry",
  )
  parser.add_argument(
    "--no-sky-fetch",
    action="store_true",
    help="Skip astroquery sky fetch even if --radec-csv is set",
  )
  parser.add_argument(
    "--output-table",
    type=Path,
    default=Path("tables/modes/manual_long/p1_synthetic_star_table.csv"),
    help="Output merged p1 synthetic star table",
  )
  parser.add_argument(
    "--diagnostics-output",
    type=Path,
    default=Path("tables/modes/manual_long/p1_overlay_diagnostics.csv"),
    help="Output diagnostics table",
  )
  parser.add_argument(
    "--synthetic-output",
    type=Path,
    default=Path("visualizations/p1_synthetic_stars.png"),
    help="Output synthetic grayscale image",
  )
  parser.add_argument(
    "--sky-output",
    type=Path,
    default=Path("visualizations/p1_sky_cutout_with_vectors.png"),
    help="Output sky cutout with vector overlays",
  )
  return parser


def _load_csv(path: Path, table_name: str):
  """Read a CSV file or raise FileNotFoundError naming the missing table."""
  if not path.exists():
    raise FileNotFoundError(f"{table_name} not found: {path}")
  return pd.read_csv(path)


def _build_base_diagnostics(star_table: pd.DataFrame):
  """Select star inclusion flags into a diagnostics table with sky columns."""
  diagnostics = star_table[
    [
      "star_id",
      "has_flux",
      "has_pol",
      "included_in_synthetic",
      "included_in_vector_overlay",
      "diagnostic_note",
    ]
  ].copy()
  diagnostics["has_radec"] = False
  diagnostics["included_in_sky_overlay"] = False
  return diagnostics


def _append_meta_row(diagnostics: pd.DataFrame, note: str):
  """Append a NaN-star metadata row carrying a diagnostic `note`."""
  row = {
    "star_id": np.nan,
    "has_flux": np.nan,
    "has_pol": np.nan,
    "included_in_synthetic": np.nan,
    "included_in_vector_overlay": np.nan,
    "diagnostic_note": note,
    "has_radec": np.nan,
    "included_in_sky_overlay": np.nan,
  }
  return pd.concat([diagnostics, pd.DataFrame([row])], ignore_index=True)


def _write_diagnostics(diagnostics: pd.DataFrame, output_path: Path):
  """Write the diagnostics table to CSV, creating parent directories."""
  output_path.parent.mkdir(parents=True, exist_ok=True)
  diagnostics.to_csv(output_path, index=False)


def _print_saved_outputs(args, include_sky_overlay: bool = False):
  """Print the output paths written by the script."""
  print(f"Saved synthetic table: {args.output_table}")
  print(f"Saved synthetic image: {args.synthetic_output}")
  print(f"Saved diagnostics: {args.diagnostics_output}")
  if include_sky_overlay:
    print(f"Saved sky overlay image: {args.sky_output}")


def main():
  """Render synthetic p1 image, optional sky overlay, and diagnostics tables."""
  parser = _build_parser()
  args = parser.parse_args()

  manual = _load_csv(args.manual_labels, "Manual labels CSV")
  forced = _load_csv(args.forced_phot, "Forced photometry CSV")
  pol = _load_csv(args.polarization_final, "Polarization final CSV")

  star_table = prepare_p1_star_table(
    manual_labels=manual,
    forced_photometry=forced,
    polarization_final=pol,
    flux_mode=args.flux_mode,
  )

  args.output_table.parent.mkdir(parents=True, exist_ok=True)
  star_table.to_csv(args.output_table, index=False)

  synthetic_image, stars_for_plot = render_synthetic_image(star_table)
  save_synthetic_plot(
    synthetic_image,
    stars_for_plot,
    args.synthetic_output,
    dpi=int(args.save_dpi),
  )

  diagnostics = _build_base_diagnostics(star_table)
  diagnostics = _append_meta_row(
    diagnostics,
    f"synthetic stars rendered: {int(np.sum(star_table['included_in_synthetic']))}",
  )

  if args.no_sky_fetch or args.radec_csv is None:
    if args.no_sky_fetch:
      diagnostics = _append_meta_row(diagnostics, "sky fetch skipped by --no-sky-fetch")
    else:
      diagnostics = _append_meta_row(diagnostics, "sky fetch skipped (no --radec-csv)")
    _write_diagnostics(diagnostics, args.diagnostics_output)
    _print_saved_outputs(args)
    return

  radec = _load_csv(args.radec_csv, "RA/Dec CSV")
  validate_columns(radec, ["star_id", args.ra_col, args.dec_col], "RA/Dec CSV")

  radec_table = radec[["star_id", args.ra_col, args.dec_col]].copy()
  radec_table[args.ra_col] = pd.to_numeric(radec_table[args.ra_col], errors="coerce")
  radec_table[args.dec_col] = pd.to_numeric(radec_table[args.dec_col], errors="coerce")
  radec_table = radec_table.dropna(subset=[args.ra_col, args.dec_col]).copy()

  diagnostics = diagnostics.merge(
    radec_table[["star_id"]].drop_duplicates().assign(has_radec=True),
    on="star_id",
    how="left",
    suffixes=("", "_from_merge"),
  )
  if "has_radec_from_merge" in diagnostics.columns:
    diagnostics["has_radec"] = diagnostics["has_radec_from_merge"].fillna(False)
    diagnostics = diagnostics.drop(columns=["has_radec_from_merge"])

  overlay = star_table.merge(radec_table, on="star_id", how="inner")
  overlay = overlay[
    overlay["included_in_vector_overlay"]
    & np.isfinite(overlay[args.ra_col])
    & np.isfinite(overlay[args.dec_col])
  ].copy()

  if len(overlay) == 0:
    diagnostics = _append_meta_row(
      diagnostics,
      "sky overlay skipped (no stars with both RA/Dec and valid R/theta)",
    )
    _write_diagnostics(diagnostics, args.diagnostics_output)
    _print_saved_outputs(args)
    return

  center, width, height = compute_cutout_frame(
    radec_table=overlay,
    ra_col=args.ra_col,
    dec_col=args.dec_col,
    padding_arcmin=float(args.padding_arcmin),
  )

  fetch_status = "success"
  used_survey = args.survey
  try:
    sky_image, sky_wcs, _ = fetch_sky_cutout(
      center,
      width,
      height,
      survey=used_survey,
      pixels=int(args.sky_pixels),
    )
  except Exception as first_error:
    try:
      used_survey = "DSS"
      sky_image, sky_wcs, _ = fetch_sky_cutout(
        center,
        width,
        height,
        survey=used_survey,
        pixels=int(args.sky_pixels),
      )
      fetch_status = f"fallback survey used after failure: {first_error}"
    except Exception as second_error:
      fetch_status = f"failed sky fetch: {second_error}"
      diagnostics = _append_meta_row(diagnostics, fetch_status)
      _write_diagnostics(diagnostics, args.diagnostics_output)
      _print_saved_outputs(args)
      return

  vectors_drawn = save_sky_overlay_with_vectors(
    sky_image=sky_image,
    wcs=sky_wcs,
    overlay_table=overlay,
    ra_col=args.ra_col,
    dec_col=args.dec_col,
    vector_scale_arcsec=float(args.vector_scale_arcsec),
    output_path=args.sky_output,
    dpi=int(args.save_dpi),
    legend_r_value=float(args.legend_r_value),
  )

  diagnostics = diagnostics.merge(
    overlay[["star_id"]].drop_duplicates().assign(included_in_sky_overlay=True),
    on="star_id",
    how="left",
    suffixes=("", "_from_merge"),
  )
  if "included_in_sky_overlay_from_merge" in diagnostics.columns:
    diagnostics["included_in_sky_overlay"] = diagnostics[
      "included_in_sky_overlay_from_merge"
    ].fillna(False)
    diagnostics = diagnostics.drop(columns=["included_in_sky_overlay_from_merge"])

  diagnostics = _append_meta_row(
    diagnostics,
    f"sky fetch status: {fetch_status}; survey: {used_survey}; vectors drawn: {vectors_drawn}",
  )

  _write_diagnostics(diagnostics, args.diagnostics_output)
  _print_saved_outputs(args, include_sky_overlay=True)


if __name__ == "__main__":
  main()
