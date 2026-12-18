"""Spectroscopic redshift estimation and Hubble constant inference.

Loads reduced galaxy spectra from FITS files, subtracts sky and continuum
baselines, filters significant emission-line segments, matches observed peaks
against a rest-frame line catalog, and estimates H0 from galaxy distances.
Wavelengths are in Angstrom, distances in Mpc, and velocities in km/s.
"""

from dataclasses import dataclass
from pathlib import Path

import astropy.io.fits as fits
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
VIS_DIR = PROJECT_DIR / "visualizations"
INITIAL_VIS_DIR = VIS_DIR / "initial"
BASELINE_CORRECTED_VIS_DIR = VIS_DIR / "baseline_corrected"
LINE_FILTERED_VIS_DIR = VIS_DIR / "line_filtered"

SPEED_OF_LIGHT_KM_S = 299792.458
BASELINE_POLY_DEGREE = 4
BASELINE_OUTLIER_PERCENTILE = 80.0

DEFAULT_SNR_THRESHOLD = 2.5
DEFAULT_PEAK_SNR_THRESHOLD = 5.0
DEFAULT_MIN_LINE_WIDTH_PIXELS = 3

DEFAULT_VOTE_BIN_WIDTH = 0.01
DEFAULT_MIN_UNIQUE_PEAKS = 2
DEFAULT_MIN_UNIQUE_LINES = 2
DEFAULT_TOP_N_GROUPS = 5

DEFAULT_BEST_REDSHIFT_BIN_WIDTH = 0.005
DEFAULT_WAVELENGTH_TOLERANCE_ANGSTROM = 12.0

MATCHED_PREDICTED_LINE_SCORE_WEIGHT = 5.0
UNIQUE_MATCHED_LINE_SCORE_WEIGHT = 3.0
UNMATCHED_PREDICTED_LINE_SCORE_PENALTY = 2.5
UNMATCHED_OBSERVED_PEAK_SCORE_PENALTY = 0.5
MEAN_RESIDUAL_SCORE_PENALTY = 0.25

H0_OUTLIER_LOWER_FACTOR = 0.8
H0_OUTLIER_UPPER_FACTOR = 1.2
HUBBLE_FIT_CURVE_SAMPLES = 500

# Object names match sorted FITS filename stems; distances are in Mpc.
GALAXY_DISTANCES_MPC: dict[str, float] = {
  "spec-0555-52266-0558": 13.35,
  "spec-1603-53119-0205": 164.54,
  "spec-1617-53112-0467": 7668.09,
  "spec-1818-54539-0147": 6656.11,
  "spec-2241-54169-0185": 75.39,
  "spec-2618-54506-0310": 59.32,
  "spec-5193-56066-0534": 8021.11,
}

# Rest-frame catalog wavelengths are in Angstrom.
LINE_CATALOG = [
  {"name": "CIII", "wavelengths": [1908.7]},
  {"name": "CIV", "wavelengths": [1548.2]},
  {"name": "MgII", "wavelengths": [2802.7]},
  {"name": "Halpha", "wavelengths": [6562.7]},
  {"name": "Hbeta", "wavelengths": [4861.3]},
  {"name": "Hgamma", "wavelengths": [4340.4]},
  {"name": "Hdelta", "wavelengths": [4101.7]},
  {"name": "OIII", "wavelengths": [4958.9, 5006.8]},
  {"name": "NII", "wavelengths": [6544.2, 6583.5]},
  {"name": "SII", "wavelengths": [6715.8, 6732.8]},
  {"name": "OII", "wavelengths": [3727.3]},
]


@dataclass
class Spectrum:
  """Galaxy spectrum arrays with wavelengths in Angstrom.

  Attributes:
    name: Object identifier derived from the FITS filename stem.
    wavelength: Observed wavelengths in Angstrom.
    flux: Sky-subtracted, baseline-corrected flux per pixel (FITS units).
    error: Flux uncertainty per pixel from the inverse variance array.
    model: Model flux values per pixel (FITS units).
  """

  name: str
  wavelength: np.ndarray
  flux: np.ndarray
  error: np.ndarray
  model: np.ndarray


@dataclass
class RedshiftCandidate:
  """Candidate redshift from matching an observed peak to a catalog line.

  Attributes:
    line_name: Rest-frame catalog line identifier.
    rest_wavelength: Rest-frame line wavelength in Angstrom.
    observed_wavelength: Observed peak wavelength in Angstrom.
    redshift: Dimensionless redshift z = observed / rest - 1.
  """

  line_name: str
  rest_wavelength: float
  observed_wavelength: float
  redshift: float


def load_fits_file(directory_path: Path = DATA_DIR) -> list[Spectrum]:
  """Load FITS spectra from a directory in sorted filename order.

  Extracts pixels with positive inverse variance, converts log10 wavelengths
  to Angstrom, subtracts sky from flux and model, and keeps positive-flux
  pixels. Saves an initial observed/model spectrum figure for each input file.

  Args:
    directory_path: Directory containing input FITS spectra.

  Returns:
    Spectra ordered by filename.
  """
  spectra: list[Spectrum] = []
  INITIAL_VIS_DIR.mkdir(parents=True, exist_ok=True)

  for fits_path in sorted(directory_path.glob("*.fits")):
    with fits.open(fits_path) as hdul:
      data = hdul["COADD"].data

      valid_ivar_mask = data["ivar"] > 0
      wavelength_angstrom = 10 ** data["loglam"][valid_ivar_mask]
      flux = data["flux"][valid_ivar_mask]
      inverse_variance = data["ivar"][valid_ivar_mask]
      model = data["model"][valid_ivar_mask]
      sky = data["sky"][valid_ivar_mask]

      flux -= sky
      model -= sky
      positive_flux_mask = flux > 0
      wavelength_angstrom = wavelength_angstrom[positive_flux_mask]
      flux = flux[positive_flux_mask]
      inverse_variance = inverse_variance[positive_flux_mask]
      model = model[positive_flux_mask]

      flux_error = 1.0 / np.sqrt(inverse_variance)
      spectrum_name = fits_path.stem
      spectra.append(
        Spectrum(
          name=spectrum_name,
          wavelength=wavelength_angstrom,
          flux=flux,
          error=flux_error,
          model=model,
        )
      )

      plt.figure()
      plt.plot(wavelength_angstrom, flux, label="Observed")
      plt.plot(wavelength_angstrom, model, label="Model")
      plt.legend()
      plt.title(spectrum_name)
      plt.savefig(INITIAL_VIS_DIR / f"{spectrum_name}.png")
      plt.close()

  print("Processed Initial Data")
  return spectra


def baseline_correction(spectrum: Spectrum) -> None:
  """Remove a polynomial continuum baseline from a spectrum in place.

  Fits an initial polynomial baseline, masks high-residual pixels to avoid
  emission-line bias, refits the continuum, and retains only positive
  corrected flux samples. Wavelengths are in Angstrom. Saves a comparison
  figure.

  Args:
    spectrum: Spectrum to correct in place.
  """
  original_wavelength = spectrum.wavelength.copy()
  original_flux = spectrum.flux.copy()

  initial_poly_coefficients = np.polyfit(
    spectrum.wavelength, spectrum.flux, deg=BASELINE_POLY_DEGREE
  )
  initial_baseline = np.polyval(initial_poly_coefficients, spectrum.wavelength)

  residual = spectrum.flux - initial_baseline
  residual_threshold = np.percentile(np.abs(residual), BASELINE_OUTLIER_PERCENTILE)
  inlier_mask = np.abs(residual) < residual_threshold

  inlier_wavelength = spectrum.wavelength[inlier_mask]
  inlier_flux = spectrum.flux[inlier_mask]

  corrected_poly_coefficients = np.polyfit(
    inlier_wavelength, inlier_flux, deg=BASELINE_POLY_DEGREE
  )
  corrected_baseline = np.polyval(corrected_poly_coefficients, spectrum.wavelength)
  corrected_flux = spectrum.flux - corrected_baseline

  positive_flux_mask = corrected_flux > 0

  spectrum.wavelength = spectrum.wavelength[positive_flux_mask]
  spectrum.flux = corrected_flux[positive_flux_mask]
  spectrum.error = spectrum.error[positive_flux_mask]
  spectrum.model = spectrum.model[positive_flux_mask]

  plt.figure(figsize=(12, 6))
  plt.plot(original_wavelength, original_flux, label="Original Flux", alpha=0.7)
  plt.plot(
    spectrum.wavelength, spectrum.flux, label="Baseline Corrected Flux", alpha=0.9
  )
  plt.xlabel("Wavelength")
  plt.ylabel("Flux")
  plt.legend()
  plt.title(spectrum.name)
  BASELINE_CORRECTED_VIS_DIR.mkdir(parents=True, exist_ok=True)
  plt.savefig(BASELINE_CORRECTED_VIS_DIR / f"{spectrum.name}.png")
  plt.close()

  print(f"Baseline Correction Completed for {spectrum.name}")


def line_filter(
  spectrum: Spectrum,
  snr_threshold: float = DEFAULT_SNR_THRESHOLD,
  peak_snr_threshold: float = DEFAULT_PEAK_SNR_THRESHOLD,
  min_width: int = DEFAULT_MIN_LINE_WIDTH_PIXELS,
) -> None:
  """Zero flux outside significant contiguous emission-line segments.

  Computes per-pixel SNR from flux and uncertainty, groups contiguous pixels
  above ``snr_threshold`` into segments, and retains segments at least
  ``min_width`` pixels wide whose peak SNR reaches ``peak_snr_threshold`` and
  whose maximum-flux plateau includes at least one interior pixel. Modifies
  ``spectrum.flux`` in place and saves a before/after figure.

  Args:
    spectrum: Spectrum to filter in place (wavelengths in Angstrom).
    snr_threshold: Minimum per-pixel signal-to-noise ratio for candidates.
    peak_snr_threshold: Minimum peak signal-to-noise ratio per segment.
    min_width: Minimum segment width in pixels.
  """
  original_flux = spectrum.flux.copy()

  valid_error_mask = np.isfinite(spectrum.error) & (spectrum.error > 0)
  snr = np.zeros_like(spectrum.flux, dtype=float)
  snr[valid_error_mask] = (
    spectrum.flux[valid_error_mask] / spectrum.error[valid_error_mask]
  )

  candidate_mask = (spectrum.flux > 0) & (snr >= snr_threshold)
  candidate_indices = np.flatnonzero(candidate_mask)
  keep_segment_mask = np.zeros_like(candidate_mask, dtype=bool)

  if candidate_indices.size > 0:
    split_indices = np.where(np.diff(candidate_indices) > 1)[0] + 1
    segments = np.split(candidate_indices, split_indices)

    for segment in segments:
      if segment.size < min_width:
        continue

      segment_snr = snr[segment]
      if np.max(segment_snr) < peak_snr_threshold:
        continue

      segment_flux = spectrum.flux[segment]
      peak_flux = np.max(segment_flux)
      peak_positions = np.flatnonzero(segment_flux == peak_flux)
      has_interior_peak = any(
        0 < int(position) < segment.size - 1 for position in peak_positions
      )
      if not has_interior_peak:
        continue

      keep_segment_mask[segment] = True

  spectrum.flux[~keep_segment_mask] = 0.0

  plt.figure(figsize=(12, 6))
  plt.plot(spectrum.wavelength, original_flux, label="Before Filtering", alpha=0.7)
  plt.plot(spectrum.wavelength, spectrum.flux, label="After Filtering", alpha=0.9)
  plt.xlabel("Wavelength")
  plt.ylabel("Flux")
  plt.title(spectrum.name)
  plt.legend()
  LINE_FILTERED_VIS_DIR.mkdir(parents=True, exist_ok=True)
  plt.savefig(LINE_FILTERED_VIS_DIR / f"{spectrum.name}.png")
  plt.close()

  print(f"Line Filtering Completed for {spectrum.name}")


def find_segment_peak_wavelengths(spectrum: Spectrum) -> np.ndarray:
  """Find one peak wavelength per contiguous positive-flux segment.

  Each segment is a run of adjacent pixels with positive flux; its peak is the
  pixel with maximum flux within that run.

  Args:
    spectrum: Spectrum whose flux and wavelength arrays are inspected.

  Returns:
    Peak wavelengths in Angstrom, preserving the input wavelength dtype.
    Returns an empty array when no positive-flux pixels exist.
  """
  wavelength_dtype = spectrum.wavelength.dtype
  nonzero_mask = spectrum.flux > 0
  nonzero_indices = np.flatnonzero(nonzero_mask)
  if nonzero_indices.size == 0:
    return np.array([], dtype=wavelength_dtype)

  split_indices = np.where(np.diff(nonzero_indices) > 1)[0] + 1
  segments = np.split(nonzero_indices, split_indices)

  peak_wavelengths = []
  for segment in segments:
    segment_flux = spectrum.flux[segment]
    peak_local_index = int(np.argmax(segment_flux))
    peak_index = segment[peak_local_index]
    peak_wavelengths.append(spectrum.wavelength[peak_index])
  return np.array(peak_wavelengths, dtype=wavelength_dtype)


def candidate_redshifts(spectrum: Spectrum) -> list[RedshiftCandidate]:
  """Generate redshift candidates from observed peaks and rest-frame lines.

  For each observed peak wavelength and catalog line, computes
  z = observed / rest - 1 and keeps non-negative redshifts.

  Args:
    spectrum: Baseline-corrected, line-filtered spectrum (wavelengths in
      Angstrom).

  Returns:
    Candidate redshift hypotheses for all observed peak/line pairings.
  """
  observed_peaks_angstrom = find_segment_peak_wavelengths(spectrum)
  candidates: list[RedshiftCandidate] = []

  for observed_wavelength_angstrom in observed_peaks_angstrom:
    for line in LINE_CATALOG:
      for rest_wavelength_angstrom in line["wavelengths"]:
        redshift = (observed_wavelength_angstrom / rest_wavelength_angstrom) - 1
        if redshift >= 0:
          candidates.append(
            RedshiftCandidate(
              line_name=line["name"],
              rest_wavelength=rest_wavelength_angstrom,
              observed_wavelength=observed_wavelength_angstrom,
              redshift=redshift,
            )
          )

  return candidates


def vote_redshifts(
  candidates: list[RedshiftCandidate],
  bin_width: float = DEFAULT_VOTE_BIN_WIDTH,
  min_unique_peaks: int = DEFAULT_MIN_UNIQUE_PEAKS,
  min_unique_lines: int = DEFAULT_MIN_UNIQUE_LINES,
  top_n: int = DEFAULT_TOP_N_GROUPS,
) -> list[list[RedshiftCandidate]]:
  """Group candidate redshifts into bins and select best-supported groups.

  Candidates are assigned to bins of width ``bin_width`` in redshift, adjacent
  occupied bins are merged without duplicating candidates, and groups are
  filtered by minimum numbers of unique observed peaks and unique spectral
  lines. Groups are ranked by unique peaks, unique lines, and total candidate
  count.

  Args:
    candidates: Redshift candidates from observed peak/line pairings.
    bin_width: Redshift bin width (dimensionless).
    min_unique_peaks: Minimum unique observed wavelengths required.
    min_unique_lines: Minimum unique catalog line names required.
    top_n: Maximum number of groups to return.

  Returns:
    Up to ``top_n`` candidate groups sorted from strongest to weakest support.
  """
  if not candidates:
    return []

  bins: dict[int, list[RedshiftCandidate]] = {}

  for candidate in candidates:
    bin_index = int(round(candidate.redshift / bin_width))
    bins.setdefault(bin_index, []).append(candidate)

  merged_bins: list[list[RedshiftCandidate]] = []
  used_bins: set[int] = set()

  for index in sorted(bins):
    if index in used_bins:
      continue

    current_group: list[RedshiftCandidate] = []
    for neighbor in (index - 1, index, index + 1):
      if neighbor in bins and neighbor not in used_bins:
        current_group.extend(bins[neighbor])
        used_bins.add(neighbor)

    merged_bins.append(current_group)

  scored_bins: list[tuple[int, int, int, float, list[RedshiftCandidate]]] = []

  for group in merged_bins:
    unique_peaks = {round(candidate.observed_wavelength, 3) for candidate in group}
    unique_lines = {candidate.line_name for candidate in group}

    if len(unique_peaks) < min_unique_peaks:
      continue
    if len(unique_lines) < min_unique_lines:
      continue

    median_redshift = float(np.median([candidate.redshift for candidate in group]))
    scored_bins.append(
      (
        len(unique_peaks),
        len(unique_lines),
        len(group),
        median_redshift,
        group,
      )
    )

  scored_bins.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)

  return [item[-1] for item in scored_bins[:top_n]]


def best_redshift(
  spectrum: Spectrum,
  bin_width: float = DEFAULT_BEST_REDSHIFT_BIN_WIDTH,
  wavelength_tolerance: float = DEFAULT_WAVELENGTH_TOLERANCE_ANGSTROM,
  min_unique_peaks: int = DEFAULT_MIN_UNIQUE_PEAKS,
  min_unique_lines: int = DEFAULT_MIN_UNIQUE_LINES,
  top_n: int = DEFAULT_TOP_N_GROUPS,
) -> tuple[
  float | None, float, list[tuple[str, float, float, float]], list[RedshiftCandidate]
]:
  """Select the best redshift via forward validation of candidate groups.

  For each voted redshift group, predicts catalog line wavelengths at the
  group's median redshift, matches them one-to-one to observed peaks within
  ``wavelength_tolerance`` Angstrom by greedily pairing smallest residuals,
  and scores the hypothesis by matched/unmatched lines and mean residual.

  Args:
    spectrum: Baseline-corrected, line-filtered spectrum (wavelengths in
      Angstrom).
    bin_width: Redshift bin width used for voting (dimensionless).
    wavelength_tolerance: Maximum absolute wavelength match error in Angstrom.
    min_unique_peaks: Minimum unique peaks per candidate group.
    min_unique_lines: Minimum unique lines per candidate group.
    top_n: Number of voting groups to validate.

  Returns:
    Tuple of (best redshift or None, best score, one-to-one matches as
    (line_name, rest_wavelength, predicted_wavelength, observed_wavelength),
    and the candidate group supporting the best score).
  """
  candidates = candidate_redshifts(spectrum)

  if not candidates:
    return None, float("-inf"), [], []

  groups = vote_redshifts(
    candidates,
    bin_width=bin_width,
    min_unique_peaks=min_unique_peaks,
    min_unique_lines=min_unique_lines,
    top_n=top_n,
  )

  if not groups:
    return None, float("-inf"), [], []

  observed_peaks = find_segment_peak_wavelengths(spectrum)
  if observed_peaks.size == 0:
    return None, float("-inf"), [], []
  observed_peaks = observed_peaks.astype(float)

  min_wavelength_angstrom = float(np.min(spectrum.wavelength))
  max_wavelength_angstrom = float(np.max(spectrum.wavelength))

  best_z: float | None = None
  best_score = float("-inf")
  best_matches: list[tuple[str, float, float, float]] = []
  best_group: list[RedshiftCandidate] = []

  for group in groups:
    z = float(np.median([candidate.redshift for candidate in group]))

    predicted_lines = []
    for line in LINE_CATALOG:
      line_name = line["name"]
      for rest_wavelength_angstrom in line["wavelengths"]:
        predicted_wavelength_angstrom = rest_wavelength_angstrom * (1 + z)
        if (
          min_wavelength_angstrom
          <= predicted_wavelength_angstrom
          <= max_wavelength_angstrom
        ):
          predicted_lines.append(
            (
              line_name,
              float(rest_wavelength_angstrom),
              float(predicted_wavelength_angstrom),
            )
          )

    if not predicted_lines:
      continue

    candidate_pairs = []
    for predicted_index, (
      line_name,
      rest_wavelength_angstrom,
      predicted_wavelength_angstrom,
    ) in enumerate(predicted_lines):
      for observed_index, observed_wavelength_angstrom in enumerate(observed_peaks):
        residual_angstrom = abs(
          observed_wavelength_angstrom - predicted_wavelength_angstrom
        )
        if residual_angstrom <= wavelength_tolerance:
          candidate_pairs.append(
            (
              residual_angstrom,
              predicted_index,
              observed_index,
              line_name,
              rest_wavelength_angstrom,
              predicted_wavelength_angstrom,
              observed_wavelength_angstrom,
            )
          )

    candidate_pairs.sort(key=lambda item: item[0])

    used_predicted = set()
    used_observed = set()
    matches = []

    for (
      _,
      predicted_index,
      observed_index,
      line_name,
      rest_wavelength_angstrom,
      predicted_wavelength_angstrom,
      observed_wavelength_angstrom,
    ) in candidate_pairs:
      if predicted_index in used_predicted:
        continue
      if observed_index in used_observed:
        continue

      used_predicted.add(predicted_index)
      used_observed.add(observed_index)
      matches.append(
        (
          line_name,
          rest_wavelength_angstrom,
          predicted_wavelength_angstrom,
          observed_wavelength_angstrom,
        )
      )

    matched_predicted_count = len(used_predicted)
    unmatched_predicted_count = len(predicted_lines) - matched_predicted_count
    unmatched_observed_count = len(observed_peaks) - len(used_observed)

    unique_matched_line_count = len({match[0] for match in matches})
    residuals = [abs(match[3] - match[2]) for match in matches]
    mean_residual = float(np.mean(residuals)) if residuals else wavelength_tolerance

    score = (
      MATCHED_PREDICTED_LINE_SCORE_WEIGHT * matched_predicted_count
      + UNIQUE_MATCHED_LINE_SCORE_WEIGHT * unique_matched_line_count
      - UNMATCHED_PREDICTED_LINE_SCORE_PENALTY * unmatched_predicted_count
      - UNMATCHED_OBSERVED_PEAK_SCORE_PENALTY * unmatched_observed_count
      - MEAN_RESIDUAL_SCORE_PENALTY * mean_residual
    )

    if score > best_score:
      best_score = score
      best_z = z
      best_matches = matches
      best_group = group

  return best_z, best_score, best_matches, best_group


def calculate_h0(
  distances: list[float],
  redshifts: list[float],
  names: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
  """Compute individual H0 estimates and an outlier-filtered origin fit.

  Converts redshifts to velocities with the low-redshift approximation
  v = c z, computes H0 = v / d for each galaxy, rejects points outside
  0.8-1.2 times the median H0, and fits v = H0 d through the origin to the
  remaining inliers. Saves a Hubble diagram and an H0 comparison bar chart.

  Args:
    distances: Galaxy distances in Mpc.
    redshifts: Dimensionless galaxy redshifts.
    names: Optional object labels matching ``distances``.

  Returns:
    Tuple of (per-galaxy H0 values in km/s/Mpc, inlier mask, fitted H0 slope
    in km/s/Mpc).

  Raises:
    ValueError: If input sequence lengths do not match, inputs are non-finite
      or unphysical, or no measurements remain after outlier rejection.
  """
  distances_mpc = np.asarray(distances, dtype=float)
  redshifts_array = np.asarray(redshifts, dtype=float)

  if distances_mpc.size != redshifts_array.size:
    raise ValueError("distances and redshifts must have the same length")

  if names is not None and len(names) != distances_mpc.size:
    raise ValueError("names must have the same length as distances")

  if not np.all(np.isfinite(distances_mpc)) or np.any(distances_mpc <= 0.0):
    raise ValueError("distances must be finite and positive")
  if not np.all(np.isfinite(redshifts_array)) or np.any(redshifts_array < 0.0):
    raise ValueError("redshifts must be finite and non-negative")
  if distances_mpc.size == 0:
    raise ValueError("At least one galaxy measurement is required")

  velocities_km_s = SPEED_OF_LIGHT_KM_S * redshifts_array
  h0_values_km_s_mpc = velocities_km_s / distances_mpc

  median_h0 = float(np.median(h0_values_km_s_mpc))
  inlier_mask = (h0_values_km_s_mpc > H0_OUTLIER_LOWER_FACTOR * median_h0) & (
    h0_values_km_s_mpc < H0_OUTLIER_UPPER_FACTOR * median_h0
  )

  inlier_distances_mpc = distances_mpc[inlier_mask]
  inlier_velocities_km_s = velocities_km_s[inlier_mask]
  if inlier_distances_mpc.size == 0:
    raise ValueError("No inliers remain after H0 outlier rejection")

  fitted_h0_km_s_mpc = np.sum(inlier_distances_mpc * inlier_velocities_km_s) / np.sum(
    inlier_distances_mpc**2
  )

  plt.figure(figsize=(10, 6))
  plt.scatter(
    distances_mpc[inlier_mask],
    velocities_km_s[inlier_mask],
    label="Used in fit",
  )
  plt.scatter(
    distances_mpc[~inlier_mask],
    velocities_km_s[~inlier_mask],
    label="Rejected outliers",
    marker="x",
    s=100,
  )

  fit_distances_mpc = np.linspace(
    0.0, inlier_distances_mpc.max(), HUBBLE_FIT_CURVE_SAMPLES
  )
  fit_velocities_km_s = fitted_h0_km_s_mpc * fit_distances_mpc
  plt.plot(
    fit_distances_mpc,
    fit_velocities_km_s,
    label=f"Fit: v = {fitted_h0_km_s_mpc:.2f} d",
  )

  if names is not None:
    for distance_mpc, velocity_km_s, name in zip(
      distances_mpc, velocities_km_s, names, strict=True
    ):
      plt.annotate(name, (distance_mpc, velocity_km_s), fontsize=8, alpha=0.8)

  plt.xlabel("Distance (Mpc)")
  plt.ylabel("Velocity (km/s)")
  plt.title("Hubble Diagram")
  plt.legend()
  plt.grid(True, alpha=0.3)
  plt.tight_layout()
  VIS_DIR.mkdir(parents=True, exist_ok=True)
  plt.savefig(VIS_DIR / "h0_fit.png")
  plt.close()

  plt.figure(figsize=(10, 6))
  bar_positions = np.arange(len(h0_values_km_s_mpc))
  labels = (
    names
    if names is not None
    else [f"Object {index + 1}" for index in range(len(h0_values_km_s_mpc))]
  )

  bar_colors = ["tab:blue" if is_inlier else "tab:red" for is_inlier in inlier_mask]
  plt.bar(bar_positions, h0_values_km_s_mpc, color=bar_colors)
  plt.axhline(
    median_h0,
    linestyle="--",
    label=f"Median H₀ = {median_h0:.2f}",
  )
  plt.xticks(bar_positions, labels, rotation=45, ha="right")
  plt.ylabel("H₀ (km/s/Mpc)")
  plt.title("Calculated H₀ Values")
  plt.legend()
  plt.grid(True, axis="y", alpha=0.3)
  plt.tight_layout()
  plt.savefig(VIS_DIR / "h0_values.png")
  plt.close()

  return h0_values_km_s_mpc, inlier_mask, fitted_h0_km_s_mpc


def resolve_galaxy_distances_mpc(spectra: list[Spectrum]) -> list[float]:
  """Return configured galaxy distances in Mpc aligned with loaded spectra.

  Validates that the number of spectra matches the configured distance table
  and that every spectrum has a configured distance.

  Args:
    spectra: Loaded spectra in deterministic sorted order.

  Returns:
    Distances in Mpc for each spectrum in the same order.

  Raises:
    ValueError: If spectrum count or names do not match GALAXY_DISTANCES_MPC.
  """
  configured_count = len(GALAXY_DISTANCES_MPC)
  if len(spectra) != configured_count:
    raise ValueError(
      f"Loaded {len(spectra)} spectra, but {configured_count} distances are "
      "configured in GALAXY_DISTANCES_MPC"
    )

  distances_mpc: list[float] = []
  for spectrum in spectra:
    if spectrum.name not in GALAXY_DISTANCES_MPC:
      raise ValueError(
        f"Spectrum {spectrum.name!r} has no configured distance in GALAXY_DISTANCES_MPC"
      )
    distances_mpc.append(GALAXY_DISTANCES_MPC[spectrum.name])
  return distances_mpc


def main() -> None:
  """Run the spectroscopy and Hubble constant analysis pipeline."""
  spectra = load_fits_file(DATA_DIR)
  distances_mpc = resolve_galaxy_distances_mpc(spectra)

  measured_distances_mpc: list[float] = []
  measured_redshifts: list[float] = []
  measured_names: list[str] = []

  for spectrum, distance_mpc in zip(spectra, distances_mpc, strict=True):
    baseline_correction(spectrum)
    line_filter(spectrum)

    redshift, _, _, _ = best_redshift(
      spectrum,
      bin_width=DEFAULT_BEST_REDSHIFT_BIN_WIDTH,
      wavelength_tolerance=DEFAULT_WAVELENGTH_TOLERANCE_ANGSTROM,
      min_unique_peaks=DEFAULT_MIN_UNIQUE_PEAKS,
      min_unique_lines=DEFAULT_MIN_UNIQUE_LINES,
      top_n=DEFAULT_TOP_N_GROUPS,
    )

    print(f"\n{spectrum.name}")
    if redshift is None:
      print("No redshift found; excluded from H0 calculation.")
      continue
    print(f"Best z = {redshift:.4f}")

    measured_distances_mpc.append(distance_mpc)
    measured_redshifts.append(redshift)
    measured_names.append(spectrum.name)

  if not measured_names:
    raise RuntimeError("No valid redshifts were found for any spectrum")

  h0_values, inlier_mask, fitted_h0 = calculate_h0(
    measured_distances_mpc, measured_redshifts, measured_names
  )

  print("\nCalculated H0 values:")
  for name, h0_value, is_inlier in zip(
    measured_names, h0_values, inlier_mask, strict=True
  ):
    status = "USED" if is_inlier else "REJECTED"
    print(f"{name}: {h0_value:.2f} km/s/Mpc [{status}]")

  print(f"\nBest-fit H0 (through origin, inliers only) = {fitted_h0:.2f} km/s/Mpc")


if __name__ == "__main__":
  main()
