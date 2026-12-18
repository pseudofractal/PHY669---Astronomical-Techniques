"""Differential photometry pipeline for the PHY 669 Project 4 BL Lac data.

The pipeline calibrates nightly science frames with bias, dark, and flat
masters, measures aperture photometry for the target and reference stars,
combines the reference stars into an ensemble, and writes CSV, PNG, and JSON
products. Photometry values are in detector counts, exposures are in seconds,
observation times are in Julian Date or Modified Julian Date (days), and
aperture radii and annulus bounds are in arcseconds.
"""

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.time import Time
from astropy.visualization import simple_norm
from astropy.wcs import WCS
from matplotlib.ticker import ScalarFormatter
from photutils.aperture import (
  SkyCircularAnnulus,
  SkyCircularAperture,
  aperture_photometry,
)

PROJECT_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_REGION_FILE_NAME = "RefStar_BLLac.reg"
JULIAN_DATE_MJD_OFFSET_DAYS = 2400000.5
MAGNITUDE_FACTOR_PER_NATURAL_LOG_FLUX = 2.5 / math.log(10.0)
SIGMA_CLIP_SIGMA = 3.0
SIGMA_CLIP_MAX_ITERATIONS = 5
HOURS_PER_DAY = 24.0
FRAME_NOISE_FALLBACK_COUNTS = 1.0
FRAME_NOISE_FLOOR_COUNTS = 1e-6
DIFFERENTIAL_MAG_ERR_RATIO_FLOOR = 1e-12

PHOTOMETRY_TABLE_COLUMNS = [
  "date",
  "jd",
  "mjd",
  "frame_path",
  "source_id",
  "net_flux_counts",
  "net_flux_error_counts",
  "instrumental_mag",
  "instrumental_mag_err",
  "quality_flag",
  "flat_origin_date",
  "preview_path",
]
LIGHT_CURVE_TABLE_COLUMNS = [
  "date",
  "jd",
  "mjd",
  "frame_path",
  "target_inst_mag",
  "ensemble_ref_mag",
  "differential_mag",
  "differential_mag_err",
  "flat_origin_date",
  "used_flat_fallback",
  "preview_path",
]
REFERENCE_STABILITY_TABLE_COLUMNS = [
  "date",
  "source_id",
  "n_points",
  "mean_inst_mag",
  "std_inst_mag",
  "peak_to_peak_mag",
  "mean_inst_mag_err",
]
NIGHTLY_VARIABILITY_TABLE_COLUMNS = [
  "date",
  "n_points",
  "jd_start",
  "jd_end",
  "mjd_start",
  "mjd_end",
  "duration_hours",
  "differential_mag_min",
  "differential_mag_max",
  "peak_to_peak_mag",
  "mean_differential_mag_err",
  "median_differential_mag_err",
  "peak_to_peak_over_mean_err",
]


@dataclass
class PipelineConfig:
  """Configuration and filesystem paths for one pipeline run.

  Paths are filesystem locations; ``valid_image_shape`` is the expected
  ``(height, width)`` frame shape in pixels, and ``flat_floor_value`` is the
  minimum valid normalized flat response (dimensionless).
  """

  data_root: Path
  output_root: Path
  region_file: Path
  target_id: str
  reference_ids: list[str]
  valid_image_shape: tuple[int, int]
  flat_floor_value: float


@dataclass
class NightRawFiles:
  """Raw FITS file groups for one observing night.

  ``date`` is the night directory name in ``yyyymmdd`` form; each file list
  holds paths found in the matching bias, dark, flat, or science directory.
  """

  date: str
  bias_files: list[Path]
  dark_files: list[Path]
  flat_files: list[Path]
  science_files: list[Path]


@dataclass
class FitsFrame:
  """Loaded FITS frame with sanitized header and observation timing metadata.

  ``data`` is in detector counts, ``exposure_seconds`` is in seconds, and
  ``julian_date`` and ``mjd`` are in days. Missing or unparseable timing
  values are ``None``.
  """

  path: Path
  data: np.ndarray
  header: fits.Header
  exposure_seconds: float
  julian_date: float | None
  mjd: float | None


@dataclass
class ApertureDefinition:
  """Sky aperture geometry for one source.

  Coordinates are ICRS; the aperture radius and annulus bounds are in
  arcseconds.
  """

  source_id: str
  sky_coordinate: SkyCoord
  aperture_radius_arcsec: float
  annulus_inner_arcsec: float
  annulus_outer_arcsec: float


@dataclass
class PhotometryMeasurement:
  """Aperture-photometry result for one source in one frame.

  Net fluxes and uncertainties are in counts, while instrumental magnitudes
  and their uncertainties are in magnitudes. ``quality_flag`` is ``"OK"`` or a
  pipe-separated set of diagnostic flags.
  """

  source_id: str
  net_flux_counts: float
  net_flux_error_counts: float
  instrumental_magnitude: float
  instrumental_magnitude_error: float
  quality_flag: str


def format_reported_path(path: Path) -> str:
  """Format a path for persisted CSV/JSON output and console reporting.

  Paths inside the project directory are reported relative to it so anchored
  defaults keep the established ``outputs/...`` path style regardless of the
  working directory. Relative paths and paths outside the project are returned
  unchanged as strings.
  """
  if path.is_absolute():
    try:
      return path.relative_to(PROJECT_DIRECTORY).as_posix()
    except ValueError:
      pass
  return str(path)


def build_pipeline_config() -> PipelineConfig:
  """Return the default configuration with paths anchored to this script.

  Anchoring avoids depending on the current working directory while retaining
  the tracked ``RefStar_BLLac.reg`` region file as the default.
  """
  return PipelineConfig(
    data_root=PROJECT_DIRECTORY / "data",
    output_root=PROJECT_DIRECTORY / "outputs",
    region_file=PROJECT_DIRECTORY / DEFAULT_REGION_FILE_NAME,
    target_id="BL-Lac",
    reference_ids=["ref-A", "ref-B", "ref-C"],
    valid_image_shape=(2048, 2048),
    flat_floor_value=1e-6,
  )


def parse_cli_arguments(default_config: PipelineConfig) -> PipelineConfig:
  """Apply command-line path and target overrides to the default config."""
  parser = argparse.ArgumentParser()
  parser.add_argument("--data-root", type=Path, default=default_config.data_root)
  parser.add_argument("--output-root", type=Path, default=default_config.output_root)
  parser.add_argument("--region-file", type=Path, default=default_config.region_file)
  parser.add_argument("--target-id", type=str, default=default_config.target_id)
  args = parser.parse_args()
  return PipelineConfig(
    data_root=args.data_root,
    output_root=args.output_root,
    region_file=args.region_file,
    target_id=args.target_id,
    reference_ids=default_config.reference_ids,
    valid_image_shape=default_config.valid_image_shape,
    flat_floor_value=default_config.flat_floor_value,
  )


def discover_night_directories(data_root: Path) -> list[Path]:
  """Return sorted ``yyyymmdd`` night directories under ``data_root``.

  Raises ``FileNotFoundError`` or ``NotADirectoryError`` for invalid roots and
  ``RuntimeError`` when no dated night directories exist.
  """
  if not data_root.exists():
    raise FileNotFoundError(f"Data root does not exist: {data_root}")
  if not data_root.is_dir():
    raise NotADirectoryError(f"Data root is not a directory: {data_root}")
  date_pattern = re.compile(r"^\d{8}$")
  night_directories = [
    entry
    for entry in data_root.iterdir()
    if entry.is_dir() and date_pattern.match(entry.name)
  ]
  night_directories.sort(key=lambda entry: entry.name)
  if not night_directories:
    raise RuntimeError(f"No yyyymmdd directories found under {data_root}")
  return night_directories


def list_fits_files(directory_path: Path) -> list[Path]:
  """Return sorted FITS files (``.fits``/``.fit``/``.fts``) in a directory."""
  if not directory_path.exists() or not directory_path.is_dir():
    return []
  fits_extensions = {".fits", ".fit", ".fts"}
  fits_files = [
    file_path
    for file_path in directory_path.iterdir()
    if file_path.is_file() and file_path.suffix.lower() in fits_extensions
  ]
  fits_files.sort()
  return fits_files


def choose_subdirectory(
  night_directory: Path, candidate_names: list[str]
) -> Path | None:
  """Return the first child directory matching a candidate name, ignoring case."""
  lowercase_names = {candidate_name.lower() for candidate_name in candidate_names}
  for child_directory in sorted(
    [entry for entry in night_directory.iterdir() if entry.is_dir()]
  ):
    if child_directory.name.lower() in lowercase_names:
      return child_directory
  return None


def collect_night_raw_files(night_directory: Path) -> NightRawFiles:
  """Collect raw bias, dark, flat, and science FITS paths for one night."""
  bias_directory = choose_subdirectory(night_directory, ["bias"])
  dark_directory = choose_subdirectory(night_directory, ["dark"])
  flat_directory = choose_subdirectory(night_directory, ["flat"])
  science_directory = choose_subdirectory(night_directory, ["light", "science", "sci"])
  return NightRawFiles(
    date=night_directory.name,
    bias_files=list_fits_files(bias_directory) if bias_directory else [],
    dark_files=list_fits_files(dark_directory) if dark_directory else [],
    flat_files=list_fits_files(flat_directory) if flat_directory else [],
    science_files=list_fits_files(science_directory) if science_directory else [],
  )


def sanitize_fits_header(header: fits.Header) -> fits.Header:
  """Return a header copy with standardized WCS and observation-time keys.

  Legacy ``RADECSYS`` is migrated to the standard ``RADESYS`` keyword when
  ``RADESYS`` is absent. If ``DATE-OBS`` is present without ``MJD-OBS``, the
  ISO timestamp is converted to MJD (days); malformed dates leave ``MJD-OBS``
  absent so the frame can still be loaded.
  """
  sanitized_header = header.copy()
  if "RADECSYS" in sanitized_header and "RADESYS" not in sanitized_header:
    sanitized_header["RADESYS"] = sanitized_header["RADECSYS"]
    del sanitized_header["RADECSYS"]
  if "DATE-OBS" in sanitized_header and "MJD-OBS" not in sanitized_header:
    try:
      observation_time = Time(
        str(sanitized_header["DATE-OBS"]), format="isot", scale="utc"
      )
      sanitized_header["MJD-OBS"] = float(observation_time.mjd)
    except (TypeError, ValueError):
      # Malformed DATE-OBS cannot be converted; keep loading with MJD absent.
      pass
  return sanitized_header


def parse_optional_float(value: Any) -> float | None:
  """Convert a FITS header value to float, or return ``None`` if invalid."""
  if value is None:
    return None
  try:
    return float(value)
  except (TypeError, ValueError):
    return None


def load_fits_frame(file_path: Path) -> FitsFrame:
  """Load a FITS primary image and its timing metadata.

  Image data are converted to float detector counts, the header is sanitized,
  exposure time is in seconds, and JD/MJD values are in days. Missing JD or
  MJD is derived from the other using the JD-MJD offset when available.
  """
  with fits.open(file_path) as hdul:
    header = sanitize_fits_header(hdul[0].header)
    image_data = np.asarray(hdul[0].data, dtype=float)
  exposure_value = parse_optional_float(header.get("EXPTIME"))
  exposure_seconds = exposure_value if exposure_value is not None else 0.0
  julian_date = parse_optional_float(header.get("JD"))
  mjd = parse_optional_float(header.get("MJD-OBS"))
  if julian_date is None and mjd is not None:
    julian_date = mjd + JULIAN_DATE_MJD_OFFSET_DAYS
  if mjd is None and julian_date is not None:
    mjd = julian_date - JULIAN_DATE_MJD_OFFSET_DAYS
  return FitsFrame(
    path=file_path,
    data=image_data,
    header=header,
    exposure_seconds=exposure_seconds,
    julian_date=julian_date,
    mjd=mjd,
  )


def row_mjd(row: dict[str, Any]) -> float:
  """Return a result row's MJD (days), deriving it from JD when needed."""
  mjd_value = row.get("mjd")
  if mjd_value is not None:
    return float(mjd_value)
  return float(row["jd"]) - JULIAN_DATE_MJD_OFFSET_DAYS


def configure_mjd_axis(axis: Any) -> None:
  """Format a plot x-axis with plain MJD tick labels."""
  formatter = ScalarFormatter(useOffset=False)
  formatter.set_scientific(False)
  axis.xaxis.set_major_formatter(formatter)


def ensure_same_shape(
  image_stack: list[np.ndarray], expected_shape: tuple[int, int]
) -> list[np.ndarray]:
  """Return images whose ``(height, width)`` shape matches ``expected_shape``."""
  valid_images = []
  for image_data in image_stack:
    if image_data.shape == expected_shape:
      valid_images.append(image_data)
  return valid_images


def stack_master_bias(
  bias_files: list[Path], expected_shape: tuple[int, int]
) -> np.ndarray:
  """Median-combine valid bias frames into a master bias frame in counts."""
  bias_images = [load_fits_frame(path).data for path in bias_files]
  valid_bias_images = ensure_same_shape(bias_images, expected_shape)
  if not valid_bias_images:
    raise RuntimeError("No valid bias frames available for master bias")
  return np.median(np.stack(valid_bias_images, axis=0), axis=0)


def stack_master_dark_counts_per_second(
  dark_files: list[Path],
  master_bias: np.ndarray,
  expected_shape: tuple[int, int],
) -> np.ndarray:
  """Build a master dark in counts per second from valid dark frames.

  Each dark frame is bias-subtracted, divided by its exposure time in seconds,
  and median-combined. Mismatched-shape frames and non-positive exposures are
  skipped.
  """
  dark_rate_images = []
  for dark_file in dark_files:
    dark_frame = load_fits_frame(dark_file)
    if dark_frame.data.shape != expected_shape:
      continue
    if dark_frame.exposure_seconds <= 0.0:
      continue
    dark_minus_bias = dark_frame.data - master_bias
    dark_rate_images.append(dark_minus_bias / dark_frame.exposure_seconds)
  if not dark_rate_images:
    raise RuntimeError("No valid dark frames available for master dark")
  return np.median(np.stack(dark_rate_images, axis=0), axis=0)


def stack_master_flat(
  flat_files: list[Path],
  master_bias: np.ndarray,
  master_dark_counts_per_second: np.ndarray,
  expected_shape: tuple[int, int],
  flat_floor_value: float,
) -> np.ndarray:
  """Build a dimensionless normalized master flat from valid flat frames.

  Flat frames are bias- and dark-corrected using their exposure time in
  seconds, median-combined, and divided by the median positive finite pixel
  value. Values below ``flat_floor_value`` or non-finite are replaced with 1.
  """
  corrected_flat_images = []
  for flat_file in flat_files:
    flat_frame = load_fits_frame(flat_file)
    if flat_frame.data.shape != expected_shape:
      continue
    if flat_frame.exposure_seconds <= 0.0:
      continue
    corrected_flat = (
      flat_frame.data
      - master_bias
      - master_dark_counts_per_second * flat_frame.exposure_seconds
    )
    corrected_flat_images.append(corrected_flat)
  if not corrected_flat_images:
    raise RuntimeError("No valid flat frames available for master flat")
  combined_flat = np.median(np.stack(corrected_flat_images, axis=0), axis=0)
  valid_pixels = combined_flat[
    np.isfinite(combined_flat) & (combined_flat > flat_floor_value)
  ]
  if valid_pixels.size == 0:
    raise RuntimeError("Master flat contains no valid normalization pixels")
  normalization_value = float(np.median(valid_pixels))
  normalized_flat = combined_flat / normalization_value
  safe_flat = np.where(np.abs(normalized_flat) < flat_floor_value, 1.0, normalized_flat)
  safe_flat = np.where(np.isfinite(safe_flat), safe_flat, 1.0)
  return safe_flat


def save_master_products(
  output_root: Path,
  night_date: str,
  master_bias: np.ndarray,
  master_dark_counts_per_second: np.ndarray,
  master_flat: np.ndarray | None,
) -> dict[str, str]:
  """Write master FITS products for ``night_date`` and return reported paths."""
  master_directory = output_root / "masters" / night_date
  master_directory.mkdir(parents=True, exist_ok=True)
  bias_path = master_directory / "master_bias.fits"
  dark_path = master_directory / "master_dark_counts_per_second.fits"
  fits.writeto(bias_path, data=master_bias, overwrite=True)
  fits.writeto(dark_path, data=master_dark_counts_per_second, overwrite=True)
  output_paths: dict[str, str] = {
    "master_bias": format_reported_path(bias_path),
    "master_dark_counts_per_second": format_reported_path(dark_path),
  }
  if master_flat is not None:
    flat_path = master_directory / "master_flat.fits"
    fits.writeto(flat_path, data=master_flat, overwrite=True)
    output_paths["master_flat"] = format_reported_path(flat_path)
  return output_paths


def calibrate_science_frame(
  science_frame: FitsFrame,
  master_bias: np.ndarray,
  master_dark_counts_per_second: np.ndarray,
  master_flat: np.ndarray,
) -> np.ndarray:
  """Calibrate a science frame in counts.

  Applies ``(raw - bias - dark_rate * exposure) / flat`` using exposure in
  seconds, dark rate in counts/second, and dimensionless normalized flat.
  """
  calibrated_image = (
    science_frame.data
    - master_bias
    - master_dark_counts_per_second * science_frame.exposure_seconds
  ) / master_flat
  return calibrated_image


def save_calibrated_frame(
  output_root: Path,
  night_date: str,
  science_frame: FitsFrame,
  calibrated_image: np.ndarray,
  flat_origin_date: str,
  used_flat_fallback: bool,
) -> Path:
  """Write a calibrated science FITS frame with flat-origin provenance headers."""
  calibrated_directory = output_root / "calibrated" / night_date
  calibrated_directory.mkdir(parents=True, exist_ok=True)
  output_path = calibrated_directory / f"{science_frame.path.stem}_calibrated.fits"
  output_header = science_frame.header.copy()
  output_header["FLATDATE"] = (flat_origin_date, "Flat origin date")
  output_header["FLATFALL"] = (
    int(used_flat_fallback),
    "Flat from first-night fallback",
  )
  fits.writeto(output_path, data=calibrated_image, header=output_header, overwrite=True)
  return output_path


def save_calibrated_frame_preview(
  output_root: Path,
  night_date: str,
  science_frame: FitsFrame,
  calibrated_image: np.ndarray,
) -> Path:
  """Write a square-root-stretched PNG preview of a calibrated frame."""
  preview_directory = output_root / "calibrated_png" / night_date
  preview_directory.mkdir(parents=True, exist_ok=True)
  output_path = preview_directory / f"{science_frame.path.stem}_calibrated.png"
  finite_image = np.nan_to_num(calibrated_image, nan=0.0, posinf=0.0, neginf=0.0)
  plt.figure(figsize=(6, 6))
  plt.imshow(
    finite_image,
    cmap="gray",
    origin="lower",
    norm=simple_norm(finite_image, "sqrt", percent=99.0),
  )
  plt.axis("off")
  plt.tight_layout(pad=0)
  plt.savefig(output_path, dpi=200, bbox_inches="tight", pad_inches=0)
  plt.close()
  return output_path


def parse_region_line(line_text: str) -> tuple[str, str, str, list[float]] | None:
  """Parse one labeled DS9 circle or annulus region line.

  Returns ``(source_id, shape_name, "ra,dec", radii_arcsec)`` or ``None`` for
  unsupported or unlabeled lines. Coordinates remain text for later parsing;
  radii are in arcseconds.
  """
  text_match = re.search(r"text=\{([^}]+)\}", line_text)
  if text_match is None:
    return None
  source_id = text_match.group(1).strip()
  shape_match = re.match(r"(circle|annulus)\(([^)]+)\)", line_text)
  if shape_match is None:
    return None
  shape_name, raw_values = shape_match.groups()
  values = [part.strip() for part in raw_values.split(",")]
  coordinate_text = f"{values[0]},{values[1]}"
  if shape_name == "circle":
    radius_arcsec = float(values[2].replace('"', ""))
    return source_id, shape_name, coordinate_text, [radius_arcsec]
  inner_arcsec = float(values[2].replace('"', ""))
  outer_arcsec = float(values[3].replace('"', ""))
  return source_id, shape_name, coordinate_text, [inner_arcsec, outer_arcsec]


def parse_region_file(
  region_file: Path, required_ids: list[str]
) -> list[ApertureDefinition]:
  """Parse aperture definitions for ``required_ids`` from a DS9 region file.

  Coordinates are interpreted in the frame declared by the DS9 region
  keyword (``fk5`` or ``icrs``; defaults to ICRS) as right ascension
  (hourangle) and declination (degrees); radii are in arcseconds.
  Definitions are returned in the order of ``required_ids`` and missing
  entries raise an error.
  """
  if not region_file.exists():
    raise FileNotFoundError(f"Region file not found: {region_file}")
  source_coordinate_map: dict[str, str] = {}
  aperture_radius_map: dict[str, float] = {}
  annulus_radii_map: dict[str, tuple[float, float]] = {}
  region_frame = "icrs"
  for raw_line in region_file.read_text().splitlines():
    line_text = raw_line.strip()
    if not line_text or line_text.startswith("#"):
      continue
    normalized_line = line_text.lower()
    if normalized_line in {"fk5", "icrs"}:
      region_frame = normalized_line
      continue
    parsed_line = parse_region_line(line_text)
    if parsed_line is None:
      continue
    source_id, shape_name, coordinate_text, values = parsed_line
    if source_id not in required_ids:
      continue
    source_coordinate_map[source_id] = coordinate_text
    if shape_name == "circle":
      aperture_radius_map[source_id] = values[0]
    if shape_name == "annulus":
      annulus_radii_map[source_id] = (values[0], values[1])
  aperture_definitions = []
  for required_id in required_ids:
    if required_id not in source_coordinate_map:
      raise RuntimeError(f"Missing coordinates in region file for {required_id}")
    if required_id not in aperture_radius_map:
      raise RuntimeError(f"Missing circle radius in region file for {required_id}")
    if required_id not in annulus_radii_map:
      raise RuntimeError(f"Missing annulus radii in region file for {required_id}")
    coordinate_parts = source_coordinate_map[required_id].split(",")
    source_coordinate = SkyCoord(
      coordinate_parts[0],
      coordinate_parts[1],
      frame=region_frame,
      unit=(u.hourangle, u.deg),
    )
    annulus_inner_arcsec, annulus_outer_arcsec = annulus_radii_map[required_id]
    aperture_definitions.append(
      ApertureDefinition(
        source_id=required_id,
        sky_coordinate=source_coordinate,
        aperture_radius_arcsec=aperture_radius_map[required_id],
        annulus_inner_arcsec=annulus_inner_arcsec,
        annulus_outer_arcsec=annulus_outer_arcsec,
      )
    )
  return aperture_definitions


def calculate_magnitude_from_flux(
  net_flux_counts: float, net_flux_error_counts: float
) -> tuple[float, float]:
  """Convert net flux and error in counts to instrumental magnitude and error.

  Uses ``m = -2.5 log10(flux)`` and propagates
  ``sigma_m = (2.5 / ln(10)) * (sigma_flux / flux)``. Non-positive or
  non-finite inputs yield NaN magnitudes or errors as appropriate.
  """
  if not np.isfinite(net_flux_counts) or net_flux_counts <= 0.0:
    return float("nan"), float("nan")
  instrumental_magnitude = -2.5 * math.log10(net_flux_counts)
  if not np.isfinite(net_flux_error_counts) or net_flux_error_counts <= 0.0:
    return instrumental_magnitude, float("nan")
  instrumental_magnitude_error = MAGNITUDE_FACTOR_PER_NATURAL_LOG_FLUX * (
    net_flux_error_counts / net_flux_counts
  )
  return instrumental_magnitude, instrumental_magnitude_error


def normalize_target_name(target_name: str) -> str:
  """Lowercase a target name and strip characters other than a-z and 0-9."""
  return re.sub(r"[^a-z0-9]", "", target_name.lower())


def is_target_frame(header: fits.Header, target_id: str) -> bool:
  """Return whether the FITS ``OBJECT`` matches ``target_id`` after normalization."""
  object_name = str(header.get("OBJECT", ""))
  normalized_object_name = normalize_target_name(object_name)
  normalized_target_name = normalize_target_name(target_id)
  return (
    normalized_target_name in normalized_object_name
    or normalized_object_name in normalized_target_name
  )


def extract_float_column(rows: list[dict[str, Any]], field_name: str) -> np.ndarray:
  """Extract one numeric field from result rows as a float array."""
  return np.array([float(row[field_name]) for row in rows], dtype=float)


def extract_mjd_values(rows: list[dict[str, Any]]) -> np.ndarray:
  """Extract MJD values (days) from result rows, deriving them from JD if needed."""
  return np.array([row_mjd(row) for row in rows], dtype=float)


def measure_single_source(
  calibrated_image: np.ndarray,
  image_wcs: WCS,
  aperture_definition: ApertureDefinition,
  frame_noise_sigma: float,
) -> PhotometryMeasurement:
  """Measure aperture photometry for one source on a WCS-calibrated image.

  ``calibrated_image`` is in counts and ``frame_noise_sigma`` is the per-pixel
  noise scale in counts. Local background comes from sigma-clipped annulus
  pixels (median and standard deviation). Returns net flux/error in counts,
  instrumental magnitude/error in magnitudes, and quality flags.
  """
  quality_flags: list[str] = []
  source_aperture = SkyCircularAperture(
    aperture_definition.sky_coordinate,
    r=aperture_definition.aperture_radius_arcsec * u.arcsec,
  )
  source_annulus = SkyCircularAnnulus(
    aperture_definition.sky_coordinate,
    r_in=aperture_definition.annulus_inner_arcsec * u.arcsec,
    r_out=aperture_definition.annulus_outer_arcsec * u.arcsec,
  )
  source_aperture_pixel = source_aperture.to_pixel(image_wcs)
  source_annulus_pixel = source_annulus.to_pixel(image_wcs)
  source_x_pixel, source_y_pixel = image_wcs.world_to_pixel(
    aperture_definition.sky_coordinate
  )
  image_height, image_width = calibrated_image.shape
  radius_limit = float(source_annulus_pixel.r_out)
  if (
    source_x_pixel - radius_limit < 0
    or source_x_pixel + radius_limit >= image_width
    or source_y_pixel - radius_limit < 0
    or source_y_pixel + radius_limit >= image_height
  ):
    quality_flags.append("OFF_FRAME")
  error_image = np.full(calibrated_image.shape, frame_noise_sigma, dtype=float)
  photometry_table = aperture_photometry(
    calibrated_image,
    [source_aperture_pixel, source_annulus_pixel],
    error=error_image,
  )
  aperture_sum_counts = float(photometry_table["aperture_sum_0"][0])
  aperture_sum_error = float(photometry_table["aperture_sum_err_0"][0])
  annulus_sum_error = float(photometry_table["aperture_sum_err_1"][0])
  annulus_mask = source_annulus_pixel.to_mask(method="center")
  annulus_data = annulus_mask.multiply(calibrated_image)
  annulus_select_mask = annulus_mask.data > 0
  annulus_values = annulus_data[annulus_select_mask]
  if annulus_values.size == 0:
    quality_flags.append("ANNULUS_EMPTY")
    background_median_per_pixel = 0.0
    background_standard_deviation = 0.0
  else:
    _, background_median_per_pixel, background_standard_deviation = sigma_clipped_stats(
      annulus_values,
      sigma=SIGMA_CLIP_SIGMA,
      maxiters=SIGMA_CLIP_MAX_ITERATIONS,
    )
    background_median_per_pixel = float(background_median_per_pixel)
    background_standard_deviation = float(background_standard_deviation)
  aperture_area_pixels = float(source_aperture_pixel.area)
  net_flux_counts = (
    aperture_sum_counts - background_median_per_pixel * aperture_area_pixels
  )
  background_error = background_standard_deviation * math.sqrt(
    max(aperture_area_pixels, 1.0)
  )
  net_flux_error_counts = math.sqrt(
    max(aperture_sum_error, 0.0) ** 2
    + max(annulus_sum_error, 0.0) ** 2
    + max(background_error, 0.0) ** 2
  )
  if not np.isfinite(net_flux_counts):
    quality_flags.append("NON_FINITE_FLUX")
  if net_flux_counts <= 0:
    quality_flags.append("NON_POSITIVE_FLUX")
  instrumental_magnitude, instrumental_magnitude_error = calculate_magnitude_from_flux(
    net_flux_counts,
    net_flux_error_counts,
  )
  quality_flag_text = (
    "OK" if not quality_flags else "|".join(sorted(set(quality_flags)))
  )
  return PhotometryMeasurement(
    source_id=aperture_definition.source_id,
    net_flux_counts=float(net_flux_counts),
    net_flux_error_counts=float(net_flux_error_counts),
    instrumental_magnitude=float(instrumental_magnitude),
    instrumental_magnitude_error=float(instrumental_magnitude_error),
    quality_flag=quality_flag_text,
  )


def write_csv_rows(
  output_path: Path, fieldnames: list[str], row_values: list[dict[str, Any]]
) -> None:
  """Write rows with the given column order to a CSV file, creating parents."""
  output_path.parent.mkdir(parents=True, exist_ok=True)
  with output_path.open("w", newline="") as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(row_values)


def configure_magnitude_axis(axis: Any, y_label: str) -> None:
  """Apply shared magnitude-axis styling and MJD formatting to an axis."""
  axis.set_ylabel(y_label)
  axis.invert_yaxis()
  axis.grid(alpha=0.2)
  configure_mjd_axis(axis)


def create_nightly_axes(available_dates: list[str]) -> tuple[Any, Any]:
  """Create one stacked plot axis per night for a nightly diagnostic figure."""
  figure, axes = plt.subplots(
    len(available_dates),
    1,
    figsize=(8, 3.6 * len(available_dates)),
    squeeze=False,
  )
  return figure, axes


def save_nightly_figure(figure: Any, axes: Any, output_path: Path) -> None:
  """Add the shared MJD label, then save and close a stacked nightly figure."""
  axes[-1, 0].set_xlabel("Modified Julian Date (MJD)")
  figure.tight_layout()
  figure.savefig(output_path, dpi=200)
  plt.close(figure)


def write_light_curve_plot(
  light_curve_rows: list[dict[str, Any]], output_path: Path
) -> None:
  """Write a differential-magnitude (mag) versus MJD (days) errorbar plot."""
  output_path.parent.mkdir(parents=True, exist_ok=True)
  mjd_values = extract_mjd_values(light_curve_rows)
  differential_magnitudes = extract_float_column(light_curve_rows, "differential_mag")
  differential_errors = extract_float_column(light_curve_rows, "differential_mag_err")
  plt.figure(figsize=(8, 5))
  plt.errorbar(
    mjd_values,
    differential_magnitudes,
    yerr=differential_errors,
    fmt="o",
    markersize=4,
    linewidth=1,
    capsize=2,
  )
  axis = plt.gca()
  axis.set_xlabel("Modified Julian Date (MJD)")
  configure_magnitude_axis(axis, "Differential Magnitude")
  plt.tight_layout()
  plt.savefig(output_path, dpi=200)
  plt.close()


def group_light_curve_rows_by_date(
  light_curve_rows: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
  """Group light-curve rows by date string and sort each group by MJD."""
  grouped_rows: dict[str, list[dict[str, Any]]] = {}
  for row in light_curve_rows:
    grouped_rows.setdefault(str(row["date"]), []).append(row)
  for grouped_date in grouped_rows:
    grouped_rows[grouped_date].sort(key=row_mjd)
  return grouped_rows


def group_photometry_rows_by_date_and_source(
  photometry_rows: list[dict[str, Any]],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
  """Group photometry rows by date then source ID, sorting each by MJD."""
  grouped_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
  for row in photometry_rows:
    grouped_rows.setdefault(str(row["date"]), {}).setdefault(
      str(row["source_id"]), []
    ).append(row)
  for grouped_date in grouped_rows.values():
    for source_rows in grouped_date.values():
      source_rows.sort(key=row_mjd)
  return grouped_rows


def build_reference_star_stability_rows(
  photometry_rows: list[dict[str, Any]], reference_ids: list[str]
) -> list[dict[str, Any]]:
  """Summarize nightly reference-star instrumental magnitude stability.

  Returns one row per night and reference source with point count and
  instrumental magnitude statistics (magnitudes), plus mean magnitude error
  (magnitudes) over finite errors among rows with finite magnitudes. Rows with
  non-finite instrumental magnitudes are excluded from all statistics.
  """
  grouped_rows = group_photometry_rows_by_date_and_source(photometry_rows)
  stability_rows: list[dict[str, Any]] = []
  for night_date in sorted(grouped_rows):
    for source_id in reference_ids:
      source_rows = grouped_rows[night_date].get(source_id, [])
      if not source_rows:
        continue
      instrumental_magnitudes = extract_float_column(source_rows, "instrumental_mag")
      instrumental_magnitude_errors = extract_float_column(
        source_rows, "instrumental_mag_err"
      )
      finite_magnitude_mask = np.isfinite(instrumental_magnitudes)
      if not np.any(finite_magnitude_mask):
        continue
      valid_magnitudes = instrumental_magnitudes[finite_magnitude_mask]
      valid_magnitude_errors = instrumental_magnitude_errors[
        finite_magnitude_mask & np.isfinite(instrumental_magnitude_errors)
      ]
      stability_rows.append(
        {
          "date": night_date,
          "source_id": source_id,
          "n_points": int(valid_magnitudes.size),
          "mean_inst_mag": float(np.mean(valid_magnitudes)),
          "std_inst_mag": float(np.std(valid_magnitudes)),
          "peak_to_peak_mag": float(
            np.max(valid_magnitudes) - np.min(valid_magnitudes)
          ),
          "mean_inst_mag_err": float(
            np.mean(valid_magnitude_errors)
            if valid_magnitude_errors.size > 0
            else float("nan")
          ),
        }
      )
  return stability_rows


def write_reference_star_stability_plot(
  photometry_rows: list[dict[str, Any]],
  reference_ids: list[str],
  output_path: Path,
) -> None:
  """Write stacked nightly reference-star instrumental magnitude plots (mag)."""
  grouped_rows = group_photometry_rows_by_date_and_source(photometry_rows)
  available_dates = [
    night_date
    for night_date in sorted(grouped_rows)
    if any(reference_id in grouped_rows[night_date] for reference_id in reference_ids)
  ]
  if not available_dates:
    return
  output_path.parent.mkdir(parents=True, exist_ok=True)
  figure, axes = create_nightly_axes(available_dates)
  source_colors = {
    "ref-A": "tab:orange",
    "ref-B": "tab:green",
    "ref-C": "tab:blue",
  }
  for axis, night_date in zip(axes[:, 0], available_dates, strict=True):
    for source_id in reference_ids:
      source_rows = grouped_rows[night_date].get(source_id, [])
      if not source_rows:
        continue
      mjd_values = extract_mjd_values(source_rows)
      instrumental_magnitudes = extract_float_column(source_rows, "instrumental_mag")
      instrumental_magnitude_errors = extract_float_column(
        source_rows, "instrumental_mag_err"
      )
      axis.errorbar(
        mjd_values,
        instrumental_magnitudes,
        yerr=instrumental_magnitude_errors,
        fmt="o-",
        markersize=3,
        linewidth=1,
        capsize=2,
        label=source_id,
        color=source_colors.get(source_id),
      )
    axis.set_title(f"Reference-star stability: {night_date}")
    configure_magnitude_axis(axis, "Instrumental Magnitude")
    axis.legend(fontsize=8, ncol=min(max(len(reference_ids), 1), 3))
  save_nightly_figure(figure, axes, output_path)


def build_nightly_variability_summary_rows(
  light_curve_rows_by_date: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
  """Summarize per-night differential light-curve variability.

  Returns rows with dates, point counts, JD/MJD start and end (days), duration
  in hours, differential magnitude statistics (mag), and magnitude-error
  statistics (mag).
  """
  summary_rows: list[dict[str, Any]] = []
  for night_date in sorted(light_curve_rows_by_date):
    night_rows = light_curve_rows_by_date[night_date]
    if not night_rows:
      continue
    mjd_values = extract_mjd_values(night_rows)
    differential_magnitudes = extract_float_column(night_rows, "differential_mag")
    differential_magnitude_errors = extract_float_column(
      night_rows, "differential_mag_err"
    )
    differential_peak_to_peak = float(
      np.max(differential_magnitudes) - np.min(differential_magnitudes)
    )
    mean_differential_error = float(np.mean(differential_magnitude_errors))
    summary_rows.append(
      {
        "date": night_date,
        "n_points": len(night_rows),
        "jd_start": float(np.min(mjd_values) + JULIAN_DATE_MJD_OFFSET_DAYS),
        "jd_end": float(np.max(mjd_values) + JULIAN_DATE_MJD_OFFSET_DAYS),
        "mjd_start": float(np.min(mjd_values)),
        "mjd_end": float(np.max(mjd_values)),
        "duration_hours": float(
          (np.max(mjd_values) - np.min(mjd_values)) * HOURS_PER_DAY
        ),
        "differential_mag_min": float(np.min(differential_magnitudes)),
        "differential_mag_max": float(np.max(differential_magnitudes)),
        "peak_to_peak_mag": differential_peak_to_peak,
        "mean_differential_mag_err": mean_differential_error,
        "median_differential_mag_err": float(np.median(differential_magnitude_errors)),
        "peak_to_peak_over_mean_err": float(
          differential_peak_to_peak
          / max(mean_differential_error, DIFFERENTIAL_MAG_ERR_RATIO_FLOOR)
        ),
      }
    )
  return summary_rows


def write_target_vs_ensemble_trends_plot(
  light_curve_rows_by_date: dict[str, list[dict[str, Any]]], output_path: Path
) -> None:
  """Write stacked nightly target and ensemble instrumental magnitude plots (mag)."""
  available_dates = [
    night_date
    for night_date in sorted(light_curve_rows_by_date)
    if light_curve_rows_by_date[night_date]
  ]
  if not available_dates:
    return
  output_path.parent.mkdir(parents=True, exist_ok=True)
  figure, axes = create_nightly_axes(available_dates)
  for axis, night_date in zip(axes[:, 0], available_dates, strict=True):
    night_rows = light_curve_rows_by_date[night_date]
    mjd_values = extract_mjd_values(night_rows)
    target_magnitudes = extract_float_column(night_rows, "target_inst_mag")
    ensemble_magnitudes = extract_float_column(night_rows, "ensemble_ref_mag")
    axis.plot(
      mjd_values,
      target_magnitudes,
      "o-",
      markersize=4,
      linewidth=1,
      label="Target instrumental magnitude",
      color="tab:red",
    )
    axis.plot(
      mjd_values,
      ensemble_magnitudes,
      "s-",
      markersize=4,
      linewidth=1,
      label="Ensemble reference magnitude",
      color="tab:purple",
    )
    axis.set_title(f"Target and ensemble trends: {night_date}")
    configure_magnitude_axis(axis, "Instrumental Magnitude")
    axis.legend(fontsize=8)
  save_nightly_figure(figure, axes, output_path)


def run_pipeline(config: PipelineConfig) -> None:
  """Run calibration, photometry, analysis, and output writing for ``config``."""
  night_directories = discover_night_directories(config.data_root)
  first_night_date = night_directories[0].name
  night_files_by_date = {
    directory.name: collect_night_raw_files(directory)
    for directory in night_directories
  }
  first_night_flat_files = night_files_by_date[first_night_date].flat_files
  if not first_night_flat_files:
    raise RuntimeError("First night does not contain flat files for fallback")
  aperture_definitions = parse_region_file(
    config.region_file,
    [config.target_id] + config.reference_ids,
  )
  photometry_rows: list[dict[str, Any]] = []
  light_curve_rows: list[dict[str, Any]] = []
  skipped_nights: list[dict[str, Any]] = []
  skipped_frames: list[dict[str, Any]] = []
  flat_fallback_usage: dict[str, dict[str, Any]] = {}
  output_map: dict[str, Any] = {}
  calibrated_preview_directories: dict[str, str] = {}
  summary_payload: dict[str, Any] = {
    "night_dates": [directory.name for directory in night_directories],
    "first_flat_source_date": first_night_date,
    "flat_fallback_usage": flat_fallback_usage,
    "skipped_nights": skipped_nights,
    "skipped_frames": skipped_frames,
    "outputs": output_map,
  }
  master_products_by_night: dict[str, dict[str, np.ndarray]] = {}
  for night_directory in night_directories:
    night_files = night_files_by_date[night_directory.name]
    if not night_files.bias_files or not night_files.dark_files:
      skipped_nights.append(
        {
          "date": night_files.date,
          "reason": "missing bias or dark files",
        }
      )
      continue
    master_bias = stack_master_bias(night_files.bias_files, config.valid_image_shape)
    master_dark_counts_per_second = stack_master_dark_counts_per_second(
      night_files.dark_files,
      master_bias,
      config.valid_image_shape,
    )
    master_flat = None
    if night_files.flat_files:
      master_flat = stack_master_flat(
        night_files.flat_files,
        master_bias,
        master_dark_counts_per_second,
        config.valid_image_shape,
        config.flat_floor_value,
      )
    save_paths = save_master_products(
      config.output_root,
      night_files.date,
      master_bias,
      master_dark_counts_per_second,
      master_flat,
    )
    output_map[f"masters_{night_files.date}"] = save_paths
    master_products_by_night[night_files.date] = {
      "master_bias": master_bias,
      "master_dark_counts_per_second": master_dark_counts_per_second,
    }
    if master_flat is not None:
      master_products_by_night[night_files.date]["master_flat"] = master_flat

  for night_directory in night_directories:
    night_files = night_files_by_date[night_directory.name]
    if night_files.date not in master_products_by_night:
      continue
    selected_master_bias = master_products_by_night[night_files.date]["master_bias"]
    selected_master_dark = master_products_by_night[night_files.date][
      "master_dark_counts_per_second"
    ]
    if "master_flat" in master_products_by_night[night_files.date]:
      selected_master_flat = master_products_by_night[night_files.date]["master_flat"]
      used_flat_fallback = False
    else:
      selected_master_flat = stack_master_flat(
        first_night_flat_files,
        selected_master_bias,
        selected_master_dark,
        config.valid_image_shape,
        config.flat_floor_value,
      )
      used_flat_fallback = True
    flat_origin_date = first_night_date if used_flat_fallback else night_files.date
    flat_fallback_usage[night_files.date] = {
      "used_fallback": used_flat_fallback,
      "flat_origin_date": flat_origin_date,
    }
    for science_file in night_files.science_files:
      science_frame = load_fits_frame(science_file)
      if not is_target_frame(science_frame.header, config.target_id):
        skipped_frames.append(
          {
            "file": format_reported_path(science_file),
            "reason": "object does not match target",
          }
        )
        continue
      if science_frame.data.shape != config.valid_image_shape:
        skipped_frames.append(
          {
            "file": format_reported_path(science_file),
            "reason": "unexpected image shape",
          }
        )
        continue
      calibrated_image = calibrate_science_frame(
        science_frame,
        selected_master_bias,
        selected_master_dark,
        selected_master_flat,
      )
      calibrated_path = save_calibrated_frame(
        config.output_root,
        night_files.date,
        science_frame,
        calibrated_image,
        flat_origin_date,
        used_flat_fallback,
      )
      preview_path = save_calibrated_frame_preview(
        config.output_root,
        night_files.date,
        science_frame,
        calibrated_image,
      )
      calibrated_preview_directories[night_files.date] = format_reported_path(
        preview_path.parent
      )
      if science_frame.julian_date is None:
        skipped_frames.append(
          {
            "file": format_reported_path(science_file),
            "reason": "missing JD header",
          }
        )
        continue
      try:
        image_wcs = WCS(science_frame.header)
        _ = image_wcs.pixel_shape
      except Exception:
        skipped_frames.append(
          {
            "file": format_reported_path(science_file),
            "reason": "invalid WCS",
          }
        )
        continue
      _, _, frame_noise_sigma = sigma_clipped_stats(
        calibrated_image,
        sigma=SIGMA_CLIP_SIGMA,
        maxiters=SIGMA_CLIP_MAX_ITERATIONS,
      )
      frame_noise_sigma = (
        float(frame_noise_sigma)
        if np.isfinite(frame_noise_sigma)
        else FRAME_NOISE_FALLBACK_COUNTS
      )
      frame_noise_sigma = max(frame_noise_sigma, FRAME_NOISE_FLOOR_COUNTS)
      measurements_by_source: dict[str, PhotometryMeasurement] = {}
      calibrated_path_text = format_reported_path(calibrated_path)
      preview_path_text = format_reported_path(preview_path)
      for aperture_definition in aperture_definitions:
        measurement = measure_single_source(
          calibrated_image,
          image_wcs,
          aperture_definition,
          frame_noise_sigma,
        )
        measurements_by_source[measurement.source_id] = measurement
        photometry_rows.append(
          {
            "date": night_files.date,
            "jd": science_frame.julian_date,
            "mjd": science_frame.mjd,
            "frame_path": calibrated_path_text,
            "source_id": measurement.source_id,
            "net_flux_counts": measurement.net_flux_counts,
            "net_flux_error_counts": measurement.net_flux_error_counts,
            "instrumental_mag": measurement.instrumental_magnitude,
            "instrumental_mag_err": measurement.instrumental_magnitude_error,
            "quality_flag": measurement.quality_flag,
            "flat_origin_date": flat_origin_date,
            "preview_path": preview_path_text,
          }
        )
      target_measurement = measurements_by_source.get(config.target_id)
      reference_measurements = [
        measurements_by_source.get(reference_id)
        for reference_id in config.reference_ids
      ]
      valid_reference_measurements = [
        measurement
        for measurement in reference_measurements
        if measurement is not None
        and np.isfinite(measurement.instrumental_magnitude)
        and np.isfinite(measurement.instrumental_magnitude_error)
      ]
      if (
        target_measurement is None
        or not np.isfinite(target_measurement.instrumental_magnitude)
        or not np.isfinite(target_measurement.instrumental_magnitude_error)
        or not valid_reference_measurements
      ):
        skipped_frames.append(
          {
            "file": format_reported_path(science_file),
            "reason": "insufficient valid target/reference photometry",
          }
        )
        continue
      reference_magnitudes = np.array(
        [
          measurement.instrumental_magnitude
          for measurement in valid_reference_measurements
        ],
        dtype=float,
      )
      reference_magnitude_errors = np.array(
        [
          measurement.instrumental_magnitude_error
          for measurement in valid_reference_measurements
        ],
        dtype=float,
      )
      ensemble_reference_magnitude = float(np.mean(reference_magnitudes))
      ensemble_reference_error = float(
        np.sqrt(np.sum(reference_magnitude_errors**2)) / len(reference_magnitude_errors)
      )
      differential_magnitude = (
        target_measurement.instrumental_magnitude - ensemble_reference_magnitude
      )
      differential_magnitude_error = float(
        np.sqrt(
          target_measurement.instrumental_magnitude_error**2
          + ensemble_reference_error**2
        )
      )
      light_curve_rows.append(
        {
          "date": night_files.date,
          "jd": science_frame.julian_date,
          "mjd": science_frame.mjd,
          "frame_path": calibrated_path_text,
          "target_inst_mag": target_measurement.instrumental_magnitude,
          "ensemble_ref_mag": ensemble_reference_magnitude,
          "differential_mag": differential_magnitude,
          "differential_mag_err": differential_magnitude_error,
          "flat_origin_date": flat_origin_date,
          "used_flat_fallback": int(used_flat_fallback),
          "preview_path": preview_path_text,
        }
      )
  photometry_rows.sort(
    key=lambda row: (str(row["date"]), row_mjd(row), str(row["source_id"]))
  )
  light_curve_rows.sort(key=row_mjd)
  light_curve_rows_by_date = group_light_curve_rows_by_date(light_curve_rows)
  reference_star_stability_rows = build_reference_star_stability_rows(
    photometry_rows, config.reference_ids
  )
  nightly_variability_summary_rows = build_nightly_variability_summary_rows(
    light_curve_rows_by_date
  )
  photometry_output_path = config.output_root / "tables" / "frame_photometry.csv"
  light_curve_output_path = (
    config.output_root / "tables" / "differential_light_curve.csv"
  )
  reference_star_stability_output_path = (
    config.output_root / "tables" / "reference_star_stability_by_night.csv"
  )
  nightly_variability_summary_output_path = (
    config.output_root / "tables" / "nightly_variability_summary.csv"
  )
  combined_dates_label = "_".join(sorted(light_curve_rows_by_date)) or "combined"
  combined_light_curve_output_path = (
    config.output_root
    / "tables"
    / f"differential_light_curve_{combined_dates_label}.csv"
  )
  summary_output_path = config.output_root / "reports" / "pipeline_summary.json"
  plot_output_path = config.output_root / "plots" / "differential_light_curve.png"
  reference_star_stability_plot_path = (
    config.output_root / "plots" / "reference_star_stability_by_night.png"
  )
  target_vs_ensemble_plot_path = (
    config.output_root / "plots" / "target_vs_ensemble_trends_by_night.png"
  )
  combined_plot_output_path = (
    config.output_root
    / "plots"
    / f"differential_light_curve_{combined_dates_label}.png"
  )
  write_csv_rows(
    photometry_output_path,
    PHOTOMETRY_TABLE_COLUMNS,
    photometry_rows,
  )
  write_csv_rows(
    light_curve_output_path,
    LIGHT_CURVE_TABLE_COLUMNS,
    light_curve_rows,
  )
  write_csv_rows(
    combined_light_curve_output_path,
    LIGHT_CURVE_TABLE_COLUMNS,
    light_curve_rows,
  )
  write_csv_rows(
    reference_star_stability_output_path,
    REFERENCE_STABILITY_TABLE_COLUMNS,
    reference_star_stability_rows,
  )
  write_csv_rows(
    nightly_variability_summary_output_path,
    NIGHTLY_VARIABILITY_TABLE_COLUMNS,
    nightly_variability_summary_rows,
  )
  if light_curve_rows:
    write_light_curve_plot(light_curve_rows, plot_output_path)
    write_light_curve_plot(light_curve_rows, combined_plot_output_path)
    write_target_vs_ensemble_trends_plot(
      light_curve_rows_by_date,
      target_vs_ensemble_plot_path,
    )
    output_map["light_curve_plot"] = format_reported_path(plot_output_path)
    output_map["combined_light_curve_plot"] = format_reported_path(
      combined_plot_output_path
    )
    output_map["target_vs_ensemble_trends_plot"] = format_reported_path(
      target_vs_ensemble_plot_path
    )
  if reference_star_stability_rows:
    write_reference_star_stability_plot(
      photometry_rows,
      config.reference_ids,
      reference_star_stability_plot_path,
    )
  nightly_output_map: dict[str, dict[str, Any]] = {}
  for night_date, night_rows in light_curve_rows_by_date.items():
    nightly_table_path = (
      config.output_root / "tables" / f"differential_light_curve_{night_date}.csv"
    )
    nightly_plot_path = (
      config.output_root / "plots" / f"differential_light_curve_{night_date}.png"
    )
    write_csv_rows(
      nightly_table_path,
      LIGHT_CURVE_TABLE_COLUMNS,
      night_rows,
    )
    write_light_curve_plot(night_rows, nightly_plot_path)
    nightly_output_map[night_date] = {
      "table": format_reported_path(nightly_table_path),
      "plot": format_reported_path(nightly_plot_path),
      "points": len(night_rows),
    }
  output_map["frame_photometry_table"] = format_reported_path(photometry_output_path)
  output_map["differential_light_curve_table"] = format_reported_path(
    light_curve_output_path
  )
  output_map["combined_light_curve_table"] = format_reported_path(
    combined_light_curve_output_path
  )
  output_map["diagnostic_tables"] = {
    "reference_star_stability_by_night": format_reported_path(
      reference_star_stability_output_path
    ),
    "nightly_variability_summary": format_reported_path(
      nightly_variability_summary_output_path
    ),
  }
  output_map["diagnostic_plots"] = {
    "reference_star_stability_by_night": format_reported_path(
      reference_star_stability_plot_path
    ),
    "target_vs_ensemble_trends_by_night": format_reported_path(
      target_vs_ensemble_plot_path
    ),
  }
  output_map["nightly_light_curves"] = nightly_output_map
  output_map["calibrated_preview_directories"] = calibrated_preview_directories
  output_map["summary_report"] = format_reported_path(summary_output_path)
  summary_payload["counts"] = {
    "nights_discovered": len(night_directories),
    "photometry_rows": len(photometry_rows),
    "light_curve_points": len(light_curve_rows),
  }
  summary_payload["nightly_light_curve_counts"] = {
    night_date: len(night_rows)
    for night_date, night_rows in light_curve_rows_by_date.items()
  }
  summary_payload["nightly_variability_summary"] = nightly_variability_summary_rows
  summary_output_path.parent.mkdir(parents=True, exist_ok=True)
  summary_output_path.write_text(json.dumps(summary_payload, indent=2))
  print(f"Nights discovered: {len(night_directories)}")
  print(f"Photometry rows written: {len(photometry_rows)}")
  print(f"Light curve points written: {len(light_curve_rows)}")
  print(f"Summary report: {format_reported_path(summary_output_path)}")


def main() -> None:
  """Run the pipeline with default configuration and CLI overrides."""
  default_config = build_pipeline_config()
  pipeline_config = parse_cli_arguments(default_config)
  run_pipeline(pipeline_config)


if __name__ == "__main__":
  main()
