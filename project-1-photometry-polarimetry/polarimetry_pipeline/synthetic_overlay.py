"""Synthetic p1 star-map rendering and optional sky-survey overlays."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

from polarimetry_pipeline.visualization import make_image_normalization

DEFAULT_CANVAS_MARGIN_PX = 40
FLUX_PERCENTILE_LOW = 5.0
FLUX_PERCENTILE_HIGH = 95.0
MIN_SYNTHETIC_AMPLITUDE = 0.2
SYNTHETIC_AMPLITUDE_SPAN = 0.8
MIN_VECTOR_LENGTH_ARCSEC = 0.5
MIN_LEGEND_VECTOR_LENGTH_PX = 8.0


def validate_columns(table: pd.DataFrame, required_columns, table_name: str):
  """Raise ValueError if any required column is missing from `table`."""
  missing = [column for column in required_columns if column not in table.columns]
  if missing:
    raise ValueError(f"{table_name} is missing required columns: {', '.join(missing)}")


def _pick_flux_columns(forced_table: pd.DataFrame, flux_mode: str):
  """Select (E, O) flux column names for `flux_mode` in {auto, i, flux}.

  `auto` prefers integrated intensity columns I_E/I_O and falls back to
  E_flux/O_flux. Raises ValueError if the requested or available columns are
  missing.
  """
  mode = str(flux_mode).lower()
  if mode not in {"auto", "i", "flux"}:
    raise ValueError("--flux-mode must be one of: auto, I, flux")

  have_i = "I_E" in forced_table.columns and "I_O" in forced_table.columns
  have_flux = "E_flux" in forced_table.columns and "O_flux" in forced_table.columns

  if mode in {"auto", "i"} and have_i:
    return "I_E", "I_O"
  if mode in {"auto", "flux"} and have_flux:
    return "E_flux", "O_flux"

  if mode == "i":
    raise ValueError("Requested flux mode I but I_E/I_O columns were not found")
  if mode == "flux":
    raise ValueError(
      "Requested flux mode flux but E_flux/O_flux columns were not found"
    )

  raise ValueError(
    "Could not determine flux columns. Need either I_E/I_O or E_flux/O_flux."
  )


def prepare_p1_star_table(
  manual_labels: pd.DataFrame,
  forced_photometry: pd.DataFrame,
  polarization_final: pd.DataFrame,
  flux_mode: str = "auto",
) -> pd.DataFrame:
  """Merge p1 positions, mean fluxes, and R_0/theta polarization per star.

  Averages manual label E/O positions and forced-photometry E/O intensities
  (columns selected by `flux_mode`) over repeated plate rows per `star_id`,
  then merges with the mean polarization final row. Adds boolean inclusion
  flags and a diagnostic note for missing flux or missing polarization.
  Raises ValueError for missing columns or when no p1 manual label rows exist.
  """
  validate_columns(
    manual_labels,
    ["star_id", "plate_name", "E_x", "E_y", "O_x", "O_y"],
    "manual labels",
  )
  validate_columns(forced_photometry, ["star_id", "plate_name"], "forced photometry")
  validate_columns(
    polarization_final, ["star_id", "R_0", "theta_deg"], "polarization final"
  )

  manual_p1 = manual_labels[manual_labels["plate_name"] == "p1"].copy()
  if len(manual_p1) == 0:
    raise ValueError("No rows with plate_name == 'p1' were found in manual labels")

  manual_p1["x_avg"] = 0.5 * (
    manual_p1["E_x"].astype(float) + manual_p1["O_x"].astype(float)
  )
  manual_p1["y_avg"] = 0.5 * (
    manual_p1["E_y"].astype(float) + manual_p1["O_y"].astype(float)
  )
  manual_star = (
    manual_p1.groupby("star_id", as_index=False)[["x_avg", "y_avg"]]
    .mean(numeric_only=True)
    .copy()
  )

  forced_p1 = forced_photometry[forced_photometry["plate_name"] == "p1"].copy()
  flux_e_col, flux_o_col = _pick_flux_columns(forced_p1, flux_mode)
  forced_subset = forced_p1[["star_id", flux_e_col, flux_o_col]].copy()
  forced_subset[flux_e_col] = pd.to_numeric(forced_subset[flux_e_col], errors="coerce")
  forced_subset[flux_o_col] = pd.to_numeric(forced_subset[flux_o_col], errors="coerce")
  forced_subset["flux_avg"] = 0.5 * (
    forced_subset[flux_e_col].astype(float) + forced_subset[flux_o_col].astype(float)
  )
  forced_star = (
    forced_subset.groupby("star_id", as_index=False)[["flux_avg"]]
    .mean(numeric_only=True)
    .copy()
  )

  pol_subset = polarization_final[["star_id", "R_0", "theta_deg"]].copy()
  pol_subset["R_0"] = pd.to_numeric(pol_subset["R_0"], errors="coerce")
  pol_subset["theta_deg"] = pd.to_numeric(pol_subset["theta_deg"], errors="coerce")
  pol_star = (
    pol_subset.groupby("star_id", as_index=False)[["R_0", "theta_deg"]]
    .mean(numeric_only=True)
    .copy()
  )

  merged = manual_star.merge(forced_star, on="star_id", how="left")
  merged = merged.merge(pol_star, on="star_id", how="left")

  merged["has_flux"] = np.isfinite(merged["flux_avg"]) & (merged["flux_avg"] > 0)
  merged["has_pol"] = np.isfinite(merged["R_0"]) & np.isfinite(merged["theta_deg"])
  merged["included_in_synthetic"] = merged["has_flux"]
  merged["included_in_vector_overlay"] = merged["has_pol"]
  merged["diagnostic_note"] = ""
  merged.loc[~merged["has_flux"], "diagnostic_note"] = "missing flux"
  merged.loc[merged["has_flux"] & ~merged["has_pol"], "diagnostic_note"] = (
    "missing R/theta"
  )

  merged["star_id"] = merged["star_id"].astype(int)
  merged = merged.sort_values("star_id").reset_index(drop=True)
  return merged


def build_synthetic_canvas(
  star_table: pd.DataFrame, margin_px: int = DEFAULT_CANVAS_MARGIN_PX
):
  """Allocate a blank (height, width) canvas covering all valid star positions.

  Coordinates are average x/y pixel positions; `margin_px` pixels are added
  on every side. Returns `(canvas, offsets)` with `x_offset`/`y_offset` to map
  star positions into canvas coordinates. Raises ValueError if no valid
  positions exist.
  """
  valid = star_table[
    np.isfinite(star_table["x_avg"]) & np.isfinite(star_table["y_avg"])
  ].copy()
  if len(valid) == 0:
    raise ValueError("No valid x_avg/y_avg positions available for synthetic canvas")

  x_min = float(valid["x_avg"].min())
  x_max = float(valid["x_avg"].max())
  y_min = float(valid["y_avg"].min())
  y_max = float(valid["y_avg"].max())

  width = int(np.ceil(x_max - x_min + 2 * margin_px + 1))
  height = int(np.ceil(y_max - y_min + 2 * margin_px + 1))

  x_offset = margin_px - x_min
  y_offset = margin_px - y_min

  canvas = np.zeros((height, width), dtype=float)
  return canvas, {"x_offset": x_offset, "y_offset": y_offset}


def _normalize_flux_to_amplitude(flux_values: np.ndarray):
  """Map fluxes to amplitudes in [0.2, 1.0] by linear 5th-95th percentiles.

  Non-finite fluxes yield zeros; constant finite fluxes yield ones.
  """
  finite = flux_values[np.isfinite(flux_values)]
  if finite.size == 0:
    return np.zeros_like(flux_values, dtype=float)

  lo = float(np.percentile(finite, FLUX_PERCENTILE_LOW))
  hi = float(np.percentile(finite, FLUX_PERCENTILE_HIGH))
  if hi <= lo:
    return np.ones_like(flux_values, dtype=float)

  scaled = (flux_values - lo) / (hi - lo)
  scaled = np.clip(scaled, 0.0, 1.0)
  return MIN_SYNTHETIC_AMPLITUDE + SYNTHETIC_AMPLITUDE_SPAN * scaled


def render_star_profile(
  image: np.ndarray,
  x: float,
  y: float,
  amplitude: float,
  sigma_px: float = 1.6,
  annulus_radius_px: float = 4.2,
  annulus_sigma_px: float = 0.9,
  annulus_fraction: float = 0.30,
):
  """Add a Gaussian core plus faint concentric Gaussian annulus into `image`.

  Position `(x, y)` and widths are in pixels; `image` is indexed (y, x) and
  modified in place. `amplitude` scales the core peak; `annulus_fraction` is
  the annulus peak relative to the core. Out-of-bounds cutouts are skipped.
  """
  radius = int(np.ceil(max(4.0 * sigma_px, annulus_radius_px + 3.0 * annulus_sigma_px)))

  x0 = int(round(x))
  y0 = int(round(y))
  x_min = max(0, x0 - radius)
  x_max = min(image.shape[1], x0 + radius + 1)
  y_min = max(0, y0 - radius)
  y_max = min(image.shape[0], y0 + radius + 1)

  if x_min >= x_max or y_min >= y_max:
    return

  yy, xx = np.indices((y_max - y_min, x_max - x_min))
  xx = xx + x_min
  yy = yy + y_min
  rr = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)

  core = np.exp(-0.5 * (rr / sigma_px) ** 2)
  annulus = np.exp(-0.5 * ((rr - annulus_radius_px) / annulus_sigma_px) ** 2)
  profile = amplitude * (core + annulus_fraction * annulus)

  image[y_min:y_max, x_min:x_max] += profile


def render_synthetic_image(
  star_table: pd.DataFrame, margin_px: int = DEFAULT_CANVAS_MARGIN_PX
):
  """Render included stars' flux-scaled profiles onto a normalized image.

  Returns `(image, stars)` where `stars` includes canvas pixel columns
  `x_img`/`y_img` and the image is divided by its peak when positive.
  Raises ValueError if no stars have valid flux.
  """
  stars = star_table[star_table["included_in_synthetic"]].copy()
  if len(stars) == 0:
    raise ValueError("No stars with valid flux are available for synthetic rendering")

  image, offsets = build_synthetic_canvas(stars, margin_px=margin_px)
  stars["x_img"] = stars["x_avg"] + offsets["x_offset"]
  stars["y_img"] = stars["y_avg"] + offsets["y_offset"]

  flux_values = stars["flux_avg"].to_numpy(dtype=float)
  amplitudes = _normalize_flux_to_amplitude(flux_values)

  for row, amplitude in zip(stars.itertuples(index=False), amplitudes, strict=True):
    render_star_profile(
      image=image,
      x=float(row.x_img),
      y=float(row.y_img),
      amplitude=float(amplitude),
    )

  if np.nanmax(image) > 0:
    image = image / float(np.nanmax(image))

  return image, stars


def save_synthetic_plot(
  image: np.ndarray,
  stars_for_plot: pd.DataFrame,
  output_path: Path,
  dpi: int = 220,
):
  """Save a grayscale synthetic star map annotated with star IDs."""
  output_path.parent.mkdir(parents=True, exist_ok=True)
  fig, ax = plt.subplots(figsize=(9, 9))
  ax.imshow(image, origin="lower", cmap="gray", vmin=0, vmax=1)

  for _, row in stars_for_plot.iterrows():
    ax.text(
      float(row["x_img"]) + 3,
      float(row["y_img"]) + 3,
      str(int(row["star_id"])),
      color="white",
      fontsize=8,
    )

  ax.set_title("Synthetic p1 star map (avg O/E position, avg flux)")
  ax.set_xticks([])
  ax.set_yticks([])
  fig.tight_layout()
  fig.savefig(output_path, dpi=int(dpi), bbox_inches="tight")
  plt.close(fig)


def compute_cutout_frame(
  radec_table: pd.DataFrame,
  ra_col: str,
  dec_col: str,
  padding_arcmin: float,
):
  """Compute an ICRS sky frame covering all finite RA/Dec rows.

  RA/Dec are in degrees; `padding_arcmin` is added on all sides. Returns
  `(center_coord, width, height)` with angular sizes as Astropy Quantities.
  Raises ValueError if no valid coordinates are present.
  """
  validate_columns(radec_table, ["star_id", ra_col, dec_col], "RA/Dec table")

  ra = pd.to_numeric(radec_table[ra_col], errors="coerce").to_numpy(dtype=float)
  dec = pd.to_numeric(radec_table[dec_col], errors="coerce").to_numpy(dtype=float)
  good = np.isfinite(ra) & np.isfinite(dec)
  if not np.any(good):
    raise ValueError("RA/Dec table has no valid finite coordinates")

  ra_valid = ra[good]
  dec_valid = dec[good]
  center_coord = SkyCoord(
    ra=float(np.mean(ra_valid)) * u.deg,
    dec=float(np.mean(dec_valid)) * u.deg,
    frame="icrs",
  )

  coords = SkyCoord(ra=ra_valid * u.deg, dec=dec_valid * u.deg, frame="icrs")
  lon_off, lat_off = center_coord.spherical_offsets_to(coords)
  half_width = np.max(np.abs(lon_off.to(u.arcmin).value)) + float(padding_arcmin)
  half_height = np.max(np.abs(lat_off.to(u.arcmin).value)) + float(padding_arcmin)

  width = max(2.0 * half_width, 1.0) * u.arcmin
  height = max(2.0 * half_height, 1.0) * u.arcmin
  return center_coord, width, height


def fetch_sky_cutout(
  center_coord,
  width,
  height,
  survey: str,
  pixels: int | None = None,
):
  """Fetch a survey image and WCS from SkyView around `center_coord`.

  `width` and `height` are angular sizes (Quantities); optional `pixels` sets
  the output resolution. Imports astroquery.skyview lazily and raises
  RuntimeError if astroquery is unavailable or SkyView returns no image.
  Returns `(image, wcs, header)`.
  """
  try:
    from astroquery.skyview import SkyView
  except ImportError as error:
    raise RuntimeError(
      "astroquery is required for sky fetch. Install it before using --radec-csv."
    ) from error

  kwargs = {
    "position": center_coord,
    "survey": [survey],
    "width": width,
    "height": height,
    "coordinates": "J2000",
  }
  if pixels is not None and int(pixels) > 0:
    kwargs["pixels"] = int(pixels)

  images = SkyView.get_images(
    **kwargs,
  )
  if not images:
    raise RuntimeError(f"No image returned by SkyView for survey '{survey}'")

  hdu = images[0][0]
  image = np.asarray(hdu.data, dtype=float)
  wcs = WCS(hdu.header)
  return image, wcs, hdu.header


def save_sky_overlay_with_vectors(
  sky_image: np.ndarray,
  wcs: WCS,
  overlay_table: pd.DataFrame,
  ra_col: str,
  dec_col: str,
  vector_scale_arcsec: float,
  output_path: Path,
  dpi: int = 220,
  legend_r_value: float = 0.1,
):
  """Overlay R_0/theta graduation vectors on a sky cutout using its WCS.

  Vector length is `abs(R_0) * vector_scale_arcsec` arcsec (minimum 0.5
  arcsec); offset position angle is (90 - theta_deg) degrees east of north.
  Draws a reference vector for `legend_r_value` and returns the number of
  finite vectors drawn.
  """
  output_path.parent.mkdir(parents=True, exist_ok=True)
  fig = plt.figure(figsize=(10, 10))
  ax = fig.add_subplot(111, projection=wcs)
  ax.imshow(
    sky_image,
    origin="lower",
    cmap="gray",
    norm=make_image_normalization(sky_image),
  )

  color_map = {"good": "lime", "caution": "gold", "poor": "red"}
  vectors_drawn = 0

  for _, row in overlay_table.iterrows():
    ra = float(row[ra_col])
    dec = float(row[dec_col])
    r_value = float(row["R_0"])
    theta_deg = float(row["theta_deg"])
    if not (
      np.isfinite(ra)
      and np.isfinite(dec)
      and np.isfinite(r_value)
      and np.isfinite(theta_deg)
    ):
      continue

    center = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")

    length_arcsec = max(
      abs(r_value) * float(vector_scale_arcsec), MIN_VECTOR_LENGTH_ARCSEC
    )
    half_length = 0.5 * length_arcsec * u.arcsec

    position_angle = (90.0 - theta_deg) * u.deg
    plus = center.directional_offset_by(position_angle, half_length)
    minus = center.directional_offset_by(position_angle + 180.0 * u.deg, half_length)

    x_plus, y_plus = wcs.world_to_pixel(plus)
    x_minus, y_minus = wcs.world_to_pixel(minus)
    x_center, y_center = wcs.world_to_pixel(center)

    color = color_map.get(str(row.get("quality_flag", "")), "cyan")
    ax.plot([x_minus, x_plus], [y_minus, y_plus], color=color, lw=1.9, alpha=0.95)
    ax.scatter([x_center], [y_center], c=color, s=18)
    ax.text(
      x_center + 5,
      y_center + 5,
      str(int(row["star_id"])),
      color=color,
      fontsize=13,
      fontweight="bold",
    )
    vectors_drawn += 1

  pixel_scales_deg = proj_plane_pixel_scales(wcs)
  arcsec_per_pixel = float(np.mean(pixel_scales_deg) * 3600.0)
  if arcsec_per_pixel > 0 and np.isfinite(arcsec_per_pixel):
    legend_arcsec = abs(float(legend_r_value)) * float(vector_scale_arcsec)
    legend_pixel_length = legend_arcsec / arcsec_per_pixel
    legend_pixel_length = max(legend_pixel_length, MIN_LEGEND_VECTOR_LENGTH_PX)

    x_size = sky_image.shape[1]
    y_size = sky_image.shape[0]
    y_anchor = 0.12 * y_size
    x_right = 0.93 * x_size
    x_left = x_right - legend_pixel_length

    legend_color = "cyan"
    ax.plot([x_left, x_right], [y_anchor, y_anchor], color=legend_color, lw=3.0)
    ax.scatter([0.5 * (x_left + x_right)], [y_anchor], c=legend_color, s=20)
    ax.text(
      x_left,
      y_anchor + 0.03 * y_size,
      f"Vector scale: R={float(legend_r_value):.2f}",
      color=legend_color,
      fontsize=9,
      ha="left",
      va="bottom",
    )

  ax.set_title("Sky cutout with R/theta vectors")
  ax.set_xlabel("RA")
  ax.set_ylabel("Dec")
  fig.tight_layout()
  fig.savefig(output_path, dpi=int(dpi), bbox_inches="tight")
  plt.close(fig)
  return vectors_drawn
