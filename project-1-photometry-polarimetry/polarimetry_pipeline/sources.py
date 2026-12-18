"""Source detection, shape measurement, and aperture photometry."""

import numpy as np
import pandas as pd
from astropy.stats import sigma_clipped_stats
from photutils.aperture import CircularAnnulus, CircularAperture, aperture_photometry
from photutils.detection import DAOStarFinder

# Gaussian FWHM = 2*sqrt(2 ln 2) * sigma (rounded to the pipeline convention).
FWHM_PER_SIGMA = 2.355
# Conversion factor from median absolute deviation to Gaussian sigma.
MAD_TO_SIGMA = 1.4826
# Half-size in pixels of the cutout used to estimate source widths.
DEFAULT_WIDTH_CUTOUT_HALF_SIZE_PX = 8
MIN_PLANE_FIT_PIXELS = 6
DEFAULT_PLANE_FIT_ITERATIONS = 3
DEFAULT_BACKGROUND_PLANE_CLIP_SIGMA = 3.0


def compute_background_stats(image, sigma_clip):
  """Estimate sigma-clipped global background mean, median, and std (counts)."""
  mean_background, median_background, std_background = sigma_clipped_stats(
    image,
    sigma=sigma_clip,
  )

  return {
    "mean": float(mean_background),
    "median": float(median_background),
    "std": float(std_background),
  }


def detect_sources(image, detection_config):
  """Detect sources with DAOStarFinder and assign 1-based IDs sorted by flux.

  Detection threshold is `detection_config.threshold_sigma` times the clipped
  background standard deviation. Sources within `edge_margin` pixels of any
  image edge are discarded. Returns `(source_table, background_stats)`.
  """
  background = compute_background_stats(image, detection_config.sigma_clip)

  finder = DAOStarFinder(
    fwhm=detection_config.fwhm,
    threshold=detection_config.threshold_sigma * background["std"],
  )

  detected = finder(image - background["median"])

  if detected is None or len(detected) == 0:
    columns = ["source_id", "xcentroid", "ycentroid", "flux", "peak"]
    return pd.DataFrame(columns=columns), background

  source_table = detected.to_pandas().copy()
  source_table = source_table.sort_values("flux", ascending=False).reset_index(
    drop=True
  )

  image_height, image_width = image.shape

  mask = (
    (source_table["xcentroid"] > detection_config.edge_margin)
    & (source_table["xcentroid"] < image_width - detection_config.edge_margin)
    & (source_table["ycentroid"] > detection_config.edge_margin)
    & (source_table["ycentroid"] < image_height - detection_config.edge_margin)
  )

  source_table = source_table.loc[mask].reset_index(drop=True)
  source_table.insert(0, "source_id", np.arange(1, len(source_table) + 1))

  return source_table, background


def estimate_source_width(
  image, x, y, cutout_half_size=DEFAULT_WIDTH_CUTOUT_HALF_SIZE_PX
):
  """Estimate Gaussian FWHM_x/y/mean in pixels from local second moments.

  Background is the cutout median; negative weights are clipped to zero.
  Returns NaN widths if the cutout has no positive total weight.
  """
  x0 = int(round(x))
  y0 = int(round(y))

  x_min = max(0, x0 - cutout_half_size)
  x_max = min(image.shape[1], x0 + cutout_half_size + 1)
  y_min = max(0, y0 - cutout_half_size)
  y_max = min(image.shape[0], y0 + cutout_half_size + 1)

  cutout = image[y_min:y_max, x_min:x_max].astype(float)

  yy, xx = np.indices(cutout.shape)
  xx = xx + x_min
  yy = yy + y_min

  local_background = np.median(cutout)
  weights = cutout - local_background
  weights[weights < 0] = 0

  total_weight = np.sum(weights)
  if total_weight <= 0:
    return {
      "fwhm_x": np.nan,
      "fwhm_y": np.nan,
      "fwhm_mean": np.nan,
    }

  x_centroid = np.sum(weights * xx) / total_weight
  y_centroid = np.sum(weights * yy) / total_weight

  sigma_x = np.sqrt(np.sum(weights * (xx - x_centroid) ** 2) / total_weight)
  sigma_y = np.sqrt(np.sum(weights * (yy - y_centroid) ** 2) / total_weight)

  fwhm_x = FWHM_PER_SIGMA * sigma_x
  fwhm_y = FWHM_PER_SIGMA * sigma_y
  fwhm_mean = 0.5 * (fwhm_x + fwhm_y)

  return {
    "fwhm_x": float(fwhm_x),
    "fwhm_y": float(fwhm_y),
    "fwhm_mean": float(fwhm_mean),
  }


def add_source_widths(image, source_table):
  """Add fwhm_x, fwhm_y and fwhm_mean columns for every detected source."""
  result = source_table.copy()

  if len(result) == 0:
    result["fwhm_x"] = pd.Series(dtype=float)
    result["fwhm_y"] = pd.Series(dtype=float)
    result["fwhm_mean"] = pd.Series(dtype=float)
    return result

  width_rows = []

  for _, row in result.iterrows():
    width_info = estimate_source_width(
      image,
      float(row["xcentroid"]),
      float(row["ycentroid"]),
    )
    width_rows.append(width_info)

  width_table = pd.DataFrame(width_rows)
  result = pd.concat([result.reset_index(drop=True), width_table], axis=1)

  return result


def measure_source_photometry(image, x, y, photometry_config):
  """Measure aperture and local-annulus photometry at pixel position (x, y).

  Uses a circular aperture and sky annulus from `photometry_config` (radii in
  pixels). If `use_local_background_plane` is enabled, a clipped plane fit to
  the annulus replaces the scalar annulus background when finite. Returns
  aperture/annulus sums, background per pixel, background counts in the
  aperture, and net flux (all in image counts).
  """
  position = [(x, y)]

  aperture = CircularAperture(position, r=photometry_config.aperture_radius)
  annulus = CircularAnnulus(
    position,
    r_in=photometry_config.annulus_r_in,
    r_out=photometry_config.annulus_r_out,
  )

  aperture_table = aperture_photometry(image, aperture)
  annulus_table = aperture_photometry(image, annulus)

  aperture_sum = float(aperture_table["aperture_sum"][0])
  annulus_sum = float(annulus_table["aperture_sum"][0])

  aperture_area = float(aperture.area)
  annulus_area = float(annulus.area)

  background_per_pixel = annulus_sum / annulus_area
  background_counts_in_aperture = background_per_pixel * aperture_area

  if bool(getattr(photometry_config, "use_local_background_plane", False)):
    clip_sigma = float(
      getattr(
        photometry_config,
        "background_plane_clip_sigma",
        DEFAULT_BACKGROUND_PLANE_CLIP_SIGMA,
      )
    )
    plane_fit = fit_local_background_plane(
      image,
      annulus,
      clip_sigma=clip_sigma,
    )
    if plane_fit is not None:
      plane_background_counts = estimate_aperture_background_from_plane(
        aperture,
        plane_fit,
      )
      if np.isfinite(plane_background_counts):
        background_counts_in_aperture = float(plane_background_counts)
        background_per_pixel = background_counts_in_aperture / aperture_area

  net_flux = aperture_sum - background_counts_in_aperture

  return {
    "aperture_sum": aperture_sum,
    "annulus_sum": annulus_sum,
    "background_per_pixel": background_per_pixel,
    "background_counts_in_aperture": background_counts_in_aperture,
    "net_flux": net_flux,
  }


def _mask_pixel_samples(aperture_mask, image):
  """Extract (x, y) pixel coordinates and image values with positive weights."""
  weighted_data = aperture_mask.multiply(image)
  if weighted_data is None:
    return None, None, None

  weights = aperture_mask.data
  valid = np.isfinite(weights) & (weights > 0) & np.isfinite(weighted_data)
  if not np.any(valid):
    return None, None, None

  y_local, x_local = np.indices(weights.shape)
  x_global = x_local + aperture_mask.bbox.ixmin
  y_global = y_local + aperture_mask.bbox.iymin

  pixel_values = weighted_data[valid] / weights[valid]
  return x_global[valid].astype(float), y_global[valid].astype(float), pixel_values


def fit_local_background_plane(
  image,
  annulus,
  clip_sigma=DEFAULT_BACKGROUND_PLANE_CLIP_SIGMA,
  iterations=DEFAULT_PLANE_FIT_ITERATIONS,
):
  """Fit a clipped linear plane `a*x + b*y + c` to annulus pixels.

  Performs up to `iterations` sigma-clipped least-squares refits using
  `clip_sigma` times the MAD-derived residual sigma. Returns coefficient dict
  {"a", "b", "c"} or None if fewer than 6 valid pixels remain.
  """
  annulus_mask = annulus.to_mask(method="exact")[0]
  x, y, z = _mask_pixel_samples(annulus_mask, image)

  if x is None or len(x) < MIN_PLANE_FIT_PIXELS:
    return None

  keep = np.ones(len(z), dtype=bool)
  for _ in range(iterations):
    design = np.column_stack([x[keep], y[keep], np.ones(np.sum(keep))])
    target = z[keep]

    if len(target) < MIN_PLANE_FIT_PIXELS:
      break

    coeffs, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    model_all = coeffs[0] * x + coeffs[1] * y + coeffs[2]
    residuals = z - model_all

    med = float(np.median(residuals[keep]))
    mad = float(np.median(np.abs(residuals[keep] - med)))
    sigma = MAD_TO_SIGMA * mad
    if sigma <= 0 or not np.isfinite(sigma):
      break

    new_keep = np.abs(residuals - med) <= clip_sigma * sigma
    if np.array_equal(new_keep, keep):
      keep = new_keep
      break
    keep = new_keep

  design = np.column_stack([x[keep], y[keep], np.ones(np.sum(keep))])
  target = z[keep]
  if len(target) < MIN_PLANE_FIT_PIXELS:
    return None

  coeffs, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
  return {
    "a": float(coeffs[0]),
    "b": float(coeffs[1]),
    "c": float(coeffs[2]),
  }


def estimate_aperture_background_from_plane(aperture, plane_fit):
  """Integrate a fitted background plane over an aperture's fractional weights."""
  aperture_mask = aperture.to_mask(method="exact")[0]
  weights = aperture_mask.data
  valid = np.isfinite(weights) & (weights > 0)
  if not np.any(valid):
    return np.nan

  y_local, x_local = np.indices(weights.shape)
  x_global = x_local + aperture_mask.bbox.ixmin
  y_global = y_local + aperture_mask.bbox.iymin

  plane_values = (
    plane_fit["a"] * x_global[valid] + plane_fit["b"] * y_global[valid] + plane_fit["c"]
  )
  return float(np.sum(plane_values * weights[valid]))


def add_source_photometry(image, source_table, photometry_config):
  """Add aperture-photometry columns for every source in `source_table`."""
  result = source_table.copy()

  if len(result) == 0:
    result["aperture_sum"] = pd.Series(dtype=float)
    result["annulus_sum"] = pd.Series(dtype=float)
    result["background_per_pixel"] = pd.Series(dtype=float)
    result["background_counts_in_aperture"] = pd.Series(dtype=float)
    result["net_flux"] = pd.Series(dtype=float)
    return result

  photometry_rows = []

  for _, row in result.iterrows():
    photometry_info = measure_source_photometry(
      image,
      float(row["xcentroid"]),
      float(row["ycentroid"]),
      photometry_config,
    )
    photometry_rows.append(photometry_info)

  photometry_table = pd.DataFrame(photometry_rows)
  result = pd.concat([result.reset_index(drop=True), photometry_table], axis=1)

  return result


def characterize_sources(image, detection_config, photometry_config):
  """Detect sources then add width and aperture-photometry columns.

  Returns `(characterized_source_table, background_stats)`.
  """
  detected_sources, background = detect_sources(image, detection_config)
  sources_with_widths = add_source_widths(image, detected_sources)
  fully_characterized_sources = add_source_photometry(
    image,
    sources_with_widths,
    photometry_config,
  )

  return fully_characterized_sources, background
