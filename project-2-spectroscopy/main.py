import warnings
from dataclasses import dataclass
from os import listdir

import astropy.io.fits as fits
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")


@dataclass
class Spectrum:
  name: str
  wavelength: np.ndarray
  flux: np.ndarray
  error: np.ndarray
  model: np.ndarray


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


def load_fits_file(DIRECTORY_PATH: str) -> list[Spectrum]:
  file_names = listdir(DIRECTORY_PATH)
  return_data = []
  for name in file_names:
    path = f"{DIRECTORY_PATH}/{name}"
    with fits.open(path) as hdul:
      data = hdul["COADD"].data

      mask = data["ivar"] > 0
      wavelength = 10 ** data["loglam"][mask]
      flux = data["flux"][mask]
      ivar = data["ivar"][mask]
      model = data["model"][mask]
      sky = data["sky"][mask]

      flux -= sky
      valid = flux > 0
      wavelength = wavelength[valid]
      flux = flux[valid]
      ivar = ivar[valid]
      model = model[valid]

      error = 1 / np.sqrt(ivar)

      return_data.append(
        Spectrum(
          name=name.split(".")[0],
          wavelength=wavelength,
          flux=flux,
          error=error,
          model=model,
        )
      )

      plt.figure()
      plt.plot(wavelength, flux, label="Observed")
      plt.plot(wavelength, model, label="Model")
      plt.legend()
      plt.title(f"{name.split('.')[0]}")
      plt.savefig(f"visualizations/initial/{name.split('.')[0]}.png")
      plt.close()

  print("Processed Intial Data")
  return return_data


def baseline_correction(spectrum: Spectrum) -> None:
  original_wavelength = spectrum.wavelength.copy()
  original_flux = spectrum.flux.copy()

  initial_poly_degrees = np.polyfit(spectrum.wavelength, spectrum.flux, deg=4)
  initial_baseline = np.polyval(initial_poly_degrees, spectrum.wavelength)

  residual = spectrum.flux - initial_baseline
  threshold = np.percentile(np.abs(residual), 80)
  residual_mask = np.abs(residual) < threshold

  wavelength = spectrum.wavelength[residual_mask]
  flux = spectrum.flux[residual_mask]

  corrected_poly_degrees = np.polyfit(wavelength, flux, deg=4)
  corrected_baseline = np.polyval(corrected_poly_degrees, spectrum.wavelength)
  corrected_spectrum = spectrum.flux - corrected_baseline

  positive_mask = corrected_spectrum > 0

  spectrum.wavelength = spectrum.wavelength[positive_mask]
  spectrum.flux = corrected_spectrum[positive_mask]
  spectrum.error = spectrum.error[positive_mask]
  spectrum.model = spectrum.model[positive_mask]

  plt.figure(figsize=(12, 6))
  plt.plot(original_wavelength, original_flux, label="Original Flux", alpha=0.7)
  plt.plot(
    spectrum.wavelength, spectrum.flux, label="Baseline Corrected Flux", alpha=0.9
  )
  plt.xlabel("Wavelength")
  plt.ylabel("Flux")
  plt.legend()
  plt.title(f"{spectrum.name}")
  plt.savefig(f"visualizations/baseline_corrected/{spectrum.name}.png")
  plt.close()

  print(f"Baseline Correction Completed for {spectrum.name}")


def line_filter(
  spectrum: Spectrum,
  snr_threshold: float = 2.5,
  peak_snr_threshold: float = 5.0,
  min_width: int = 3,
) -> None:
  original_flux = spectrum.flux.copy()

  valid_error = np.isfinite(spectrum.error) & (spectrum.error > 0)
  snr = np.zeros_like(spectrum.flux, dtype=float)
  snr[valid_error] = spectrum.flux[valid_error] / spectrum.error[valid_error]

  candidate_mask = (spectrum.flux > 0) & (snr >= snr_threshold)

  candidate_idx = np.where(candidate_mask)[0]
  final_mask = np.zeros_like(candidate_mask, dtype=bool)

  if len(candidate_idx) > 0:
    splits = np.where(np.diff(candidate_idx) > 1)[0] + 1
    segments = np.split(candidate_idx, splits)

    for seg in segments:
      if len(seg) < min_width:
        continue

      seg_flux = spectrum.flux[seg]
      seg_snr = snr[seg]

      if np.max(seg_snr) < peak_snr_threshold:
        continue

      peak_local_idx = np.argmax(seg_flux)
      if peak_local_idx == 0 or peak_local_idx == len(seg) - 1:
        continue

      final_mask[seg] = True

  spectrum.flux[~final_mask] = 0.0

  plt.figure(figsize=(12, 6))
  plt.plot(spectrum.wavelength, original_flux, label="Before Filtering", alpha=0.7)
  plt.plot(spectrum.wavelength, spectrum.flux, label="After Filtering", alpha=0.9)
  plt.xlabel("Wavelength")
  plt.ylabel("Flux")
  plt.title(f"{spectrum.name}")
  plt.legend()
  plt.savefig(f"visualizations/line_filtered/{spectrum.name}.png")
  plt.close()

  print(f"Line Filtering Completed for {spectrum.name}")


@dataclass
class RedshiftCandidate:
  line_name: str
  rest_wavelength: float
  observed_wavelength: float
  redshift: float


def candidate_redshifts(spectrum: Spectrum) -> list[RedshiftCandidate]:
  nonzero_mask = spectrum.flux > 0
  peak_idx = np.where(nonzero_mask)[0]

  if len(peak_idx) == 0:
    return []

  splits = np.where(np.diff(peak_idx) > 1)[0] + 1
  segments = np.split(peak_idx, splits)

  observed_peaks = []
  for seg in segments:
    seg_flux = spectrum.flux[seg]
    peak_local_idx = np.argmax(seg_flux)
    peak_global_idx = seg[peak_local_idx]
    observed_peaks.append(spectrum.wavelength[peak_global_idx])

  candidates = []

  for observed_lambda in observed_peaks:
    for line in LINE_CATALOG:
      for rest_lambda in line["wavelengths"]:
        z = (observed_lambda / rest_lambda) - 1
        if z >= 0:
          candidates.append(
            RedshiftCandidate(
              line_name=line["name"],
              rest_wavelength=rest_lambda,
              observed_wavelength=observed_lambda,
              redshift=z,
            )
          )

  return candidates


def vote_redshifts(
  candidates: list[RedshiftCandidate],
  bin_width: float = 0.01,
  min_unique_peaks: int = 2,
  min_unique_lines: int = 2,
  top_n: int = 5,
) -> list[list[RedshiftCandidate]]:
  if not candidates:
    return []

  bins: dict[int, list[RedshiftCandidate]] = {}

  for candidate in candidates:
    bin_index = int(round(candidate.redshift / bin_width))
    bins.setdefault(bin_index, []).append(candidate)

  merged_bins: list[list[RedshiftCandidate]] = []
  used = set()

  sorted_indices = sorted(bins.keys())
  for index in sorted_indices:
    if index in used:
      continue

    current = []
    for neighbor in (index - 1, index, index + 1):
      if neighbor in bins:
        current.extend(bins[neighbor])
        used.add(neighbor)

    merged_bins.append(current)

  scored_bins = []

  for group in merged_bins:
    unique_peaks = {round(candidate.observed_wavelength, 3) for candidate in group}
    unique_lines = {candidate.line_name for candidate in group}

    if len(unique_peaks) < min_unique_peaks:
      continue
    if len(unique_lines) < min_unique_lines:
      continue

    scored_bins.append(
      (
        len(unique_peaks),
        len(unique_lines),
        len(group),
        np.median([candidate.redshift for candidate in group]),
        group,
      )
    )

  scored_bins.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)

  return [item[-1] for item in scored_bins[:top_n]]


def validate_redshift(
  spectrum: Spectrum,
  group: list[RedshiftCandidate],
  wavelength_tolerance: float = 20.0,
) -> tuple[float, dict[str, list[tuple[float, float, float]]], list[float]]:
  z = np.median([candidate.redshift for candidate in group])

  nonzero_mask = spectrum.flux > 0
  peak_idx = np.where(nonzero_mask)[0]

  if len(peak_idx) == 0:
    return -np.inf, {}, []

  splits = np.where(np.diff(peak_idx) > 1)[0] + 1
  segments = np.split(peak_idx, splits)

  observed_peaks = []
  for seg in segments:
    seg_flux = spectrum.flux[seg]
    peak_local_idx = np.argmax(seg_flux)
    peak_global_idx = seg[peak_local_idx]
    observed_peaks.append(spectrum.wavelength[peak_global_idx])

  observed_peaks = np.array(observed_peaks)
  min_wave = spectrum.wavelength.min()
  max_wave = spectrum.wavelength.max()

  matches: dict[str, list[tuple[float, float, float]]] = {}
  used_peak_indices = set()
  residuals = []

  for line in LINE_CATALOG:
    line_name = line["name"]
    for rest_wavelength in line["wavelengths"]:
      predicted = rest_wavelength * (1 + z)

      if not (min_wave <= predicted <= max_wave):
        continue

      if len(observed_peaks) == 0:
        continue

      distances = np.abs(observed_peaks - predicted)
      nearest_index = int(np.argmin(distances))
      nearest_distance = float(distances[nearest_index])

      if nearest_distance <= wavelength_tolerance:
        used_peak_indices.add(nearest_index)
        residuals.append(nearest_distance)
        matches.setdefault(line_name, []).append(
          (rest_wavelength, predicted, float(observed_peaks[nearest_index]))
        )

  matched_line_count = sum(len(value) for value in matches.values())
  unique_line_count = len(matches)
  unique_peak_count = len(used_peak_indices)
  mean_residual = np.mean(residuals) if residuals else wavelength_tolerance

  score = (
    4.0 * unique_line_count
    + 3.0 * unique_peak_count
    + 1.0 * matched_line_count
    - 0.15 * mean_residual
  )

  return score, matches, residuals


def best_redshift(
  spectrum: Spectrum,
  bin_width: float = 0.005,
  wavelength_tolerance: float = 12.0,
  min_unique_peaks: int = 2,
  min_unique_lines: int = 2,
  top_n: int = 5,
) -> tuple[
  float | None, float, list[tuple[str, float, float, float]], list[RedshiftCandidate]
]:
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

  nonzero_mask = spectrum.flux > 0
  peak_idx = np.where(nonzero_mask)[0]

  if len(peak_idx) == 0:
    return None, float("-inf"), [], []

  splits = np.where(np.diff(peak_idx) > 1)[0] + 1
  segments = np.split(peak_idx, splits)

  observed_peaks = []
  for seg in segments:
    seg_flux = spectrum.flux[seg]
    peak_local_idx = np.argmax(seg_flux)
    peak_global_idx = seg[peak_local_idx]
    observed_peaks.append(float(spectrum.wavelength[peak_global_idx]))

  observed_peaks = np.array(observed_peaks, dtype=float)

  min_wave = float(np.min(spectrum.wavelength))
  max_wave = float(np.max(spectrum.wavelength))

  best_z = None
  best_score = float("-inf")
  best_matches = []
  best_group = []

  for group in groups:
    z = float(np.median([candidate.redshift for candidate in group]))

    predicted_lines = []
    for line in LINE_CATALOG:
      line_name = line["name"]
      for rest_wavelength in line["wavelengths"]:
        predicted = rest_wavelength * (1 + z)
        if min_wave <= predicted <= max_wave:
          predicted_lines.append((line_name, float(rest_wavelength), float(predicted)))

    if not predicted_lines:
      continue

    all_pairs = []
    for predicted_index, (line_name, rest_wavelength, predicted) in enumerate(
      predicted_lines
    ):
      for observed_index, observed in enumerate(observed_peaks):
        delta = abs(observed - predicted)
        if delta <= wavelength_tolerance:
          all_pairs.append(
            (
              delta,
              predicted_index,
              observed_index,
              line_name,
              rest_wavelength,
              predicted,
              observed,
            )
          )

    all_pairs.sort(key=lambda item: item[0])

    used_predicted = set()
    used_observed = set()
    matches = []

    for (
      delta,
      predicted_index,
      observed_index,
      line_name,
      rest_wavelength,
      predicted,
      observed,
    ) in all_pairs:
      if predicted_index in used_predicted:
        continue
      if observed_index in used_observed:
        continue

      used_predicted.add(predicted_index)
      used_observed.add(observed_index)
      matches.append((line_name, rest_wavelength, predicted, observed))

    matched_predicted = len(used_predicted)
    unmatched_predicted = len(predicted_lines) - matched_predicted
    unmatched_observed = len(observed_peaks) - len(used_observed)

    unique_lines_matched = len({match[0] for match in matches})
    residuals = [abs(match[3] - match[2]) for match in matches]
    mean_residual = float(np.mean(residuals)) if residuals else wavelength_tolerance

    score = (
      5.0 * matched_predicted
      + 3.0 * unique_lines_matched
      - 2.5 * unmatched_predicted
      - 0.5 * unmatched_observed
      - 0.25 * mean_residual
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
  c = 299792.458

  distances = np.asarray(distances, dtype=float)
  redshifts = np.asarray(redshifts, dtype=float)

  if len(distances) != len(redshifts):
    raise ValueError("distances and redshifts must have the same length")

  if names is not None and len(names) != len(distances):
    raise ValueError("names must have the same length as distances")

  velocities = c * redshifts
  h0_values = velocities / distances

  median_h0 = np.median(h0_values)
  keep_mask = (h0_values > 0.8 * median_h0) & (h0_values < 1.2 * median_h0)

  fit_distances = distances[keep_mask]
  fit_velocities = velocities[keep_mask]

  slope = np.sum(fit_distances * fit_velocities) / np.sum(fit_distances**2)

  plt.figure(figsize=(10, 6))
  plt.scatter(distances[keep_mask], velocities[keep_mask], label="Used in fit")
  plt.scatter(
    distances[~keep_mask],
    velocities[~keep_mask],
    label="Rejected outliers",
    marker="x",
    s=100,
  )

  x_fit = np.linspace(0, distances.max(), 500)
  y_fit = slope * x_fit
  plt.plot(x_fit, y_fit, label=f"Fit: v = {slope:.2f} d")

  if names is not None:
    for distance, velocity, name in zip(distances, velocities, names):
      plt.annotate(name, (distance, velocity), fontsize=8, alpha=0.8)

  plt.xlabel("Distance (Mpc)")
  plt.ylabel("Velocity (km/s)")
  plt.title("Hubble Diagram")
  plt.legend()
  plt.grid(True, alpha=0.3)
  plt.tight_layout()
  plt.savefig("visualizations/h0_fit.png")
  plt.close()

  plt.figure(figsize=(10, 6))
  x_positions = np.arange(len(h0_values))
  labels = (
    names
    if names is not None
    else [f"Object {index + 1}" for index in range(len(h0_values))]
  )

  bar_colors = ["tab:blue" if keep else "tab:red" for keep in keep_mask]
  plt.bar(x_positions, h0_values, color=bar_colors)
  plt.axhline(median_h0, linestyle="--", label=f"Median H₀ = {median_h0:.2f}")
  plt.xticks(x_positions, labels, rotation=45, ha="right")
  plt.ylabel("H₀ (km/s/Mpc)")
  plt.title("Calculated H₀ Values")
  plt.legend()
  plt.grid(True, axis="y", alpha=0.3)
  plt.tight_layout()
  plt.savefig("visualizations/h0_values.png")
  plt.close()

  return h0_values, keep_mask, slope


def main():
  data = load_fits_file("data")

  distances = [
    13.35,
    164.54,
    7668.09,
    6656.11,
    75.39,
    59.32,
    8021.11,
  ]

  final_redshifts = []
  names = []

  for spectra in data:
    baseline_correction(spectra)
    line_filter(spectra)

    z, score, matches, group = best_redshift(
      spectra,
      bin_width=0.005,
      wavelength_tolerance=12.0,
      min_unique_peaks=2,
      min_unique_lines=2,
      top_n=5,
    )

    print(f"\n{spectra.name}")
    print(f"Best z = {z:.4f}" if z is not None else "No redshift found.")

    final_redshifts.append(0.0 if z is None else z)
    names.append(spectra.name)

  h0_values, keep_mask, slope = calculate_h0(distances, final_redshifts, names)

  print("\nCalculated H0 values:")
  for name, h0, keep in zip(names, h0_values, keep_mask):
    status = "USED" if keep else "REJECTED"
    print(f"{name}: {h0:.2f} km/s/Mpc [{status}]")

  print(f"\nBest-fit H0 (through origin, inliers only) = {slope:.2f} km/s/Mpc")


if __name__ == "__main__":
  main()
