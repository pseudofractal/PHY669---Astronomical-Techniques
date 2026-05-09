from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.convolution import convolve_fft
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.wcs import WCS
import astropy.units as u
from scipy.optimize import curve_fit


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
ORIGINAL_DIR = DATA_DIR / "original"
KERNEL_DIR = DATA_DIR / "kernels"
OUTPUT_DIR = PROJECT_DIR / "outputs"

TARGET_RA_DEG = 304.4188516
TARGET_DEC_DEG = 36.7695700
TARGET_RADIUS_ARCMIN = 8.5
EXAMPLE_PIXEL = (23, 45)
REFERENCE_PIXELS = {
    (23, 45): {"temperature_k": 27.81, "column_density_cm2": 1.79e21},
    (20, 49): {"temperature_k": 22.25, "column_density_cm2": 1.63e21},
    (35, 35): {"temperature_k": 33.54, "column_density_cm2": 3.01e20},
}

CALIBRATION_FRACTIONS = {
    160: 0.10,
    250: 0.07,
    350: 0.07,
    500: 0.07,
}

MONTE_CARLO_SAMPLES = 12

FIT_STATUS_LOW_SIGNAL = 0
FIT_STATUS_SUCCESS = 1
FIT_STATUS_INSUFFICIENT_BANDS = 2
FIT_STATUS_OPTIMIZER_FAILURE = 3
FIT_STATUS_BAD_COVARIANCE = 4

H = 6.626e-34
K_B = 1.381e-23
C = 3.0e8
BETA = 1.8
KAPPA_0 = 0.01
M_H = 1.673e-27
MU = 2.8
NU_0 = 1000e9


@dataclass(frozen=True)
class BandConfig:
    name: str
    wavelength_micron: int
    input_path: Path
    beam_area_arcsec2: float | None
    kernel_path: Path | None
    converted_name: str
    convolved_name: str | None
    reprojected_name: str | None
    cropped_name: str


@dataclass(frozen=True)
class FitResult:
    status: int
    status_label: str
    valid_band_count: int
    threshold_passed: bool
    column_density_m2: float | None
    temperature_k: float | None
    column_density_error_m2: float | None
    temperature_error_k: float | None
    reduced_chi2: float | None
    residual_rms_jysr: float | None
    observed_fluxes_jysr: tuple[float, ...]
    sigma_jysr: tuple[float, ...]
    model_fluxes_jysr: tuple[float, ...]
    residuals_jysr: tuple[float, ...]
    valid_band_mask: tuple[bool, ...]

    @property
    def accepted(self) -> bool:
        return self.status in {FIT_STATUS_SUCCESS, FIT_STATUS_BAD_COVARIANCE}

    @property
    def column_density_cm2(self) -> float | None:
        if self.column_density_m2 is None:
            return None
        return self.column_density_m2 * 1e-4

    @property
    def column_density_error_cm2(self) -> float | None:
        if self.column_density_error_m2 is None:
            return None
        return self.column_density_error_m2 * 1e-4


BANDS = (
    BandConfig(
        name="pacs160",
        wavelength_micron=160,
        input_path=ORIGINAL_DIR / "2017p3645_1342185575_PacsPhoto_L25_HPPJSMAPR_SPG14.0.fits",
        beam_area_arcsec2=None,
        kernel_path=KERNEL_DIR / "Kernel_LoRes_PACS_160_to_SPIRE_500_regrided_to_PACS_160.fits",
        converted_name="Sh2-104_PACS_160_Jy_sr.fits",
        convolved_name="pacs160_conv500.fits",
        reprojected_name="pacs160_conv500_regridded.fits",
        cropped_name="pacs160_conv500_regridded_cropped.fits",
    ),
    BandConfig(
        name="spire250",
        wavelength_micron=250,
        input_path=ORIGINAL_DIR / "2017p3645_1342185535_SpirePhoto_L20_PMP250_SPG14.0.fits",
        beam_area_arcsec2=469.35,
        kernel_path=KERNEL_DIR / "Kernel_LoRes_SPIRE_250_to_SPIRE_500.fits",
        converted_name="Sh2-104_spire_250_Jy_sr.fits",
        convolved_name="spire250_conv500.fits",
        reprojected_name="spire250_conv500_regridded.fits",
        cropped_name="spire250_conv500_regridded_cropped.fits",
    ),
    BandConfig(
        name="spire350",
        wavelength_micron=350,
        input_path=ORIGINAL_DIR / "2017p3645_1342185535_SpirePhoto_L20_PMP350_SPG14.0.fits",
        beam_area_arcsec2=831.27,
        kernel_path=KERNEL_DIR / "Kernel_LoRes_SPIRE_350_to_SPIRE_500.fits",
        converted_name="Sh2-104_spire_350_Jy_sr.fits",
        convolved_name="spire350_conv500.fits",
        reprojected_name="spire350_conv500_regridded.fits",
        cropped_name="spire350_conv500_regridded_cropped.fits",
    ),
    BandConfig(
        name="spire500",
        wavelength_micron=500,
        input_path=ORIGINAL_DIR / "2017p3645_1342185535_SpirePhoto_L20_PMP500_SPG14.0.fits",
        beam_area_arcsec2=1804.31,
        kernel_path=None,
        converted_name="Sh2-104_spire_500_Jy_sr.fits",
        convolved_name=None,
        reprojected_name=None,
        cropped_name="spire500_no_convolution_cropped.fits",
    ),
)


def load_fits(path: Path) -> tuple[np.ndarray, fits.Header]:
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.data is not None:
                return np.asarray(hdu.data, dtype=np.float64), hdu.header.copy()
    raise ValueError(f"No image data found in {path}")


def write_fits(path: Path, data: np.ndarray, header: fits.Header) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(data=data, header=header).writeto(path, overwrite=True)


def beam_area_sr_from_arcsec2(area_arcsec2: float) -> float:
    return area_arcsec2 * (np.deg2rad(1.0 / 3600.0) ** 2)


def pixel_area_sr(header: fits.Header) -> float:
    return abs(header["CDELT1"] * header["CDELT2"]) * (np.pi / 180.0) ** 2


def convert_to_jysr(config: BandConfig, output_dir: Path) -> dict[str, object]:
    data, header = load_fits(config.input_path)
    original_bunit = header.get("BUNIT", "")
    bunit = original_bunit.strip().lower()
    if bunit == "jy/pixel":
        solid_angle_sr = pixel_area_sr(header)
        converted = data / solid_angle_sr
        conversion_type = "Jy/pixel -> Jy/sr"
    elif bunit == "jy/beam":
        if config.beam_area_arcsec2 is None:
            raise ValueError(f"Missing beam area for {config.name}")
        solid_angle_sr = beam_area_sr_from_arcsec2(config.beam_area_arcsec2)
        converted = data / solid_angle_sr
        conversion_type = "Jy/beam -> Jy/sr"
    elif bunit == "mjy/beam":
        if config.beam_area_arcsec2 is None:
            raise ValueError(f"Missing beam area for {config.name}")
        solid_angle_sr = beam_area_sr_from_arcsec2(config.beam_area_arcsec2)
        converted = (data * 1e-3) / solid_angle_sr
        conversion_type = "mJy/beam -> Jy/sr"
    else:
        raise ValueError(f"Unsupported BUNIT {header.get('BUNIT')} for {config.input_path}")

    header["BUNIT"] = "Jy/sr"
    header.add_history(f"Converted from {original_bunit or 'unknown'} using pipeline.py")
    header.add_history(f"Solid angle used: {solid_angle_sr:.8e} sr")
    output_path = output_dir / config.converted_name
    write_fits(output_path, converted, header)

    return {
        "band": config.name,
        "input_path": str(config.input_path.relative_to(PROJECT_DIR)),
        "output_path": str(output_path.relative_to(PROJECT_DIR)),
        "original_bunit": original_bunit,
        "output_bunit": header.get("BUNIT"),
        "conversion_type": conversion_type,
        "solid_angle_sr": solid_angle_sr,
        "shape": list(converted.shape),
        "pixel_scale_deg": [header.get("CDELT1"), header.get("CDELT2")],
        "finite_pixels": int(np.isfinite(converted).sum()),
        "nan_pixels": int(np.isnan(converted).sum()),
    }


def convolve_to_500(config: BandConfig, converted_dir: Path, convolved_dir: Path) -> dict[str, object]:
    if config.kernel_path is None or config.convolved_name is None:
        raise ValueError(f"No kernel configured for {config.name}")

    data, header = load_fits(converted_dir / config.converted_name)
    kernel, _ = load_fits(config.kernel_path)
    kernel_sum_before = float(np.nansum(kernel))
    kernel = kernel / kernel_sum_before
    convolved = convolve_fft(
        data,
        kernel,
        nan_treatment="interpolate",
        normalize_kernel=False,
        preserve_nan=True,
        boundary="fill",
        fill_value=np.nan,
        allow_huge=True,
    )
    output_path = convolved_dir / config.convolved_name
    write_fits(output_path, convolved, header)

    total_before = float(np.nansum(data))
    total_after = float(np.nansum(convolved))
    return {
        "band": config.name,
        "kernel_path": str(config.kernel_path.relative_to(PROJECT_DIR)),
        "kernel_sum_before_normalization": kernel_sum_before,
        "total_before": total_before,
        "total_after": total_after,
        "flux_ratio": total_after / total_before if total_before else math.nan,
        "output_path": str(output_path.relative_to(PROJECT_DIR)),
    }


def reproject_to_target(input_path: Path, target_path: Path, output_path: Path) -> None:
    try:
        from reproject import reproject_interp
    except ImportError as exc:
        raise RuntimeError(
            "The 'reproject' package is required. Install it with 'pip install reproject'."
        ) from exc

    target_data, target_header = load_fits(target_path)
    data, header = load_fits(input_path)
    reprojected, _ = reproject_interp((data, WCS(header)), target_header, shape_out=target_data.shape)
    write_fits(output_path, reprojected, target_header)


def crop_fits(input_path: Path, output_path: Path) -> None:
    data, header = load_fits(input_path)
    wcs = WCS(header)
    cutout = Cutout2D(
        data,
        position=SkyCoord(ra=TARGET_RA_DEG * u.deg, dec=TARGET_DEC_DEG * u.deg, frame="icrs"),
        size=(2 * TARGET_RADIUS_ARCMIN * u.arcmin, 2 * TARGET_RADIUS_ARCMIN * u.arcmin),
        wcs=wcs,
        mode="partial",
        fill_value=np.nan,
    )
    write_fits(output_path, cutout.data, cutout.wcs.to_header())


def planck_jysr(nu_hz: np.ndarray, temperature_k: float) -> np.ndarray:
    exponent = np.clip((H * nu_hz) / (K_B * temperature_k), a_min=None, a_max=700)
    return (2 * H * nu_hz ** 3 / C ** 2) / (np.exp(exponent) - 1.0) * 1e26


def modified_blackbody(wavelength_micron: np.ndarray, column_density_m2: float, temperature_k: float) -> np.ndarray:
    wavelength_m = wavelength_micron * 1e-6
    nu_hz = C / wavelength_m
    return MU * M_H * KAPPA_0 * column_density_m2 * (nu_hz / NU_0) ** BETA * planck_jysr(nu_hz, temperature_k)


def status_label(code: int) -> str:
    return {
        FIT_STATUS_LOW_SIGNAL: "low_500_signal",
        FIT_STATUS_SUCCESS: "success",
        FIT_STATUS_INSUFFICIENT_BANDS: "insufficient_valid_bands",
        FIT_STATUS_OPTIMIZER_FAILURE: "optimizer_failure",
        FIT_STATUS_BAD_COVARIANCE: "bad_covariance",
    }[code]


def estimate_noise_floor(data: np.ndarray) -> float:
    finite = data[np.isfinite(data)]
    finite = finite[finite > 0]
    if finite.size < 10:
        return 0.0
    cutoff = np.nanpercentile(finite, 40.0)
    subset = finite[finite <= cutoff]
    if subset.size < 10:
        subset = finite
    median = np.nanmedian(subset)
    mad = np.nanmedian(np.abs(subset - median))
    if not np.isfinite(mad):
        return 0.0
    return float(max(1.4826 * mad, 0.0))


def format_scientific_tex(value: float, precision: int = 2) -> str:
    if value == 0:
        return "0"
    exponent = int(math.floor(math.log10(abs(value))))
    mantissa = value / (10 ** exponent)
    return rf"{mantissa:.{precision}f} \times 10^{{{exponent}}}"


def compute_sigma(values: np.ndarray, wavelengths: np.ndarray, noise_floor_by_band: dict[int, float]) -> np.ndarray:
    sigma = np.empty_like(values, dtype=np.float64)
    for index, wave in enumerate(wavelengths.astype(int)):
        calibration = CALIBRATION_FRACTIONS[int(wave)] * abs(values[index])
        sigma[index] = np.hypot(calibration, noise_floor_by_band[int(wave)])
        if not np.isfinite(sigma[index]) or sigma[index] <= 0:
            sigma[index] = max(noise_floor_by_band[int(wave)], 1.0)
    return sigma


def solve_fit(wavelengths: np.ndarray, values: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        popt, pcov = curve_fit(
            modified_blackbody,
            wavelengths[valid],
            values[valid],
            p0=[1e21, 20.0],
            bounds=([1e15, 5.0], [1e27, 70.0]),
            maxfev=10000,
        )
    except (RuntimeError, ValueError):
        return None
    return popt, pcov


def estimate_parameter_uncertainties(
    wavelengths: np.ndarray,
    values: np.ndarray,
    sigma: np.ndarray,
    valid: np.ndarray,
    rng: np.random.Generator,
) -> tuple[float | None, float | None]:
    temperature_samples: list[float] = []
    column_samples: list[float] = []
    for _ in range(MONTE_CARLO_SAMPLES):
        perturbed = values.copy()
        perturbed[valid] = values[valid] + rng.normal(0.0, sigma[valid])
        positive = perturbed > 1e-10
        sample_valid = valid & positive & np.isfinite(perturbed)
        if sample_valid.sum() < 3:
            continue
        solved = solve_fit(wavelengths, perturbed, sample_valid)
        if solved is None:
            continue
        popt, _ = solved
        column_samples.append(float(popt[0]))
        temperature_samples.append(float(popt[1]))
    if len(temperature_samples) < 3 or len(column_samples) < 3:
        return None, None
    return float(np.std(column_samples, ddof=1)), float(np.std(temperature_samples, ddof=1))


def fit_pixel(
    wavelengths: np.ndarray,
    values: np.ndarray,
    noise_floor_by_band: dict[int, float],
    min_500_intensity: float,
    enforce_threshold: bool = True,
) -> FitResult:
    valid = np.isfinite(values) & (values > 1e-10)
    valid_tuple = tuple(bool(x) for x in valid)
    threshold_passed = bool(np.isfinite(values[-1]) and values[-1] >= min_500_intensity)
    sigma = compute_sigma(values, wavelengths, noise_floor_by_band)

    if enforce_threshold and not threshold_passed:
        return FitResult(
            status=FIT_STATUS_LOW_SIGNAL,
            status_label=status_label(FIT_STATUS_LOW_SIGNAL),
            valid_band_count=int(valid.sum()),
            threshold_passed=False,
            column_density_m2=None,
            temperature_k=None,
            column_density_error_m2=None,
            temperature_error_k=None,
            reduced_chi2=None,
            residual_rms_jysr=None,
            observed_fluxes_jysr=tuple(float(x) for x in values),
            sigma_jysr=tuple(float(x) for x in sigma),
            model_fluxes_jysr=tuple(float("nan") for _ in values),
            residuals_jysr=tuple(float("nan") for _ in values),
            valid_band_mask=valid_tuple,
        )

    if valid.sum() < 3:
        return FitResult(
            status=FIT_STATUS_INSUFFICIENT_BANDS,
            status_label=status_label(FIT_STATUS_INSUFFICIENT_BANDS),
            valid_band_count=int(valid.sum()),
            threshold_passed=threshold_passed,
            column_density_m2=None,
            temperature_k=None,
            column_density_error_m2=None,
            temperature_error_k=None,
            reduced_chi2=None,
            residual_rms_jysr=None,
            observed_fluxes_jysr=tuple(float(x) for x in values),
            sigma_jysr=tuple(float(x) for x in sigma),
            model_fluxes_jysr=tuple(float("nan") for _ in values),
            residuals_jysr=tuple(float("nan") for _ in values),
            valid_band_mask=valid_tuple,
        )

    solved = solve_fit(wavelengths, values, valid)
    if solved is None:
        return FitResult(
            status=FIT_STATUS_OPTIMIZER_FAILURE,
            status_label=status_label(FIT_STATUS_OPTIMIZER_FAILURE),
            valid_band_count=int(valid.sum()),
            threshold_passed=threshold_passed,
            column_density_m2=None,
            temperature_k=None,
            column_density_error_m2=None,
            temperature_error_k=None,
            reduced_chi2=None,
            residual_rms_jysr=None,
            observed_fluxes_jysr=tuple(float(x) for x in values),
            sigma_jysr=tuple(float(x) for x in sigma),
            model_fluxes_jysr=tuple(float("nan") for _ in values),
            residuals_jysr=tuple(float("nan") for _ in values),
            valid_band_mask=valid_tuple,
        )

    popt, pcov = solved
    col_fit, temp_fit = [float(x) for x in popt]
    model_fluxes = np.full_like(values, np.nan, dtype=np.float64)
    model_fluxes[valid] = modified_blackbody(wavelengths[valid], col_fit, temp_fit)
    residuals = values - model_fluxes
    dof = max(int(valid.sum()) - 2, 1)
    chi2 = float(np.nansum((residuals[valid] / sigma[valid]) ** 2))
    reduced_chi2 = chi2 / dof
    residual_rms = float(np.sqrt(np.nanmean(residuals[valid] ** 2)))

    return FitResult(
        status=FIT_STATUS_SUCCESS,
        status_label=status_label(FIT_STATUS_SUCCESS),
        valid_band_count=int(valid.sum()),
        threshold_passed=threshold_passed,
        column_density_m2=col_fit,
        temperature_k=temp_fit,
        column_density_error_m2=None,
        temperature_error_k=None,
        reduced_chi2=reduced_chi2,
        residual_rms_jysr=residual_rms,
        observed_fluxes_jysr=tuple(float(x) for x in values),
        sigma_jysr=tuple(float(x) for x in sigma),
        model_fluxes_jysr=tuple(float(x) for x in model_fluxes),
        residuals_jysr=tuple(float(x) for x in residuals),
        valid_band_mask=valid_tuple,
    )


def summarize_array(data: np.ndarray) -> dict[str, float | None]:
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return {"min": None, "p5": None, "median": None, "p95": None, "max": None}
    return {
        "min": float(np.nanmin(finite)),
        "p5": float(np.nanpercentile(finite, 5)),
        "median": float(np.nanmedian(finite)),
        "p95": float(np.nanpercentile(finite, 95)),
        "max": float(np.nanmax(finite)),
    }


def image_limits(data: np.ndarray) -> tuple[float | None, float | None]:
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return None, None
    return float(np.nanpercentile(finite, 5)), float(np.nanpercentile(finite, 95))


def compare_reference_fit(result: FitResult, expected: dict[str, float] | None) -> dict[str, object]:
    comparison = {
        "status": result.status_label,
        "valid_band_count": result.valid_band_count,
        "threshold_passed": result.threshold_passed,
        "temperature_k": result.temperature_k,
        "temperature_error_k": result.temperature_error_k,
        "column_density_cm2": result.column_density_cm2,
        "column_density_error_cm2": result.column_density_error_cm2,
        "reduced_chi2": result.reduced_chi2,
        "residual_rms_jysr": result.residual_rms_jysr,
        "observed_fluxes_jysr": list(result.observed_fluxes_jysr),
        "sigma_jysr": list(result.sigma_jysr),
        "model_fluxes_jysr": list(result.model_fluxes_jysr),
        "residuals_jysr": list(result.residuals_jysr),
    }
    if expected is not None and result.temperature_k is not None and result.column_density_cm2 is not None:
        comparison["expected_temperature_k"] = expected["temperature_k"]
        comparison["expected_column_density_cm2"] = expected["column_density_cm2"]
        comparison["temperature_difference_k"] = result.temperature_k - expected["temperature_k"]
        comparison["temperature_relative_percent"] = (
            (result.temperature_k - expected["temperature_k"]) / expected["temperature_k"] * 100.0
        )
        comparison["column_density_difference_cm2"] = result.column_density_cm2 - expected["column_density_cm2"]
        comparison["column_density_relative_percent"] = (
            (result.column_density_cm2 - expected["column_density_cm2"]) / expected["column_density_cm2"] * 100.0
        )
    return comparison


def add_mc_uncertainty_to_summary(
    summary: dict[str, object],
    wavelengths: np.ndarray,
    values: np.ndarray,
    result: FitResult,
) -> dict[str, object]:
    sigma = np.array(result.sigma_jysr, dtype=np.float64)
    valid = np.array(result.valid_band_mask, dtype=bool)
    col_err_m2, temp_err = estimate_parameter_uncertainties(
        wavelengths,
        values,
        sigma,
        valid,
        np.random.default_rng(42),
    )
    summary["temperature_error_k"] = temp_err
    summary["column_density_error_cm2"] = None if col_err_m2 is None else col_err_m2 * 1e-4
    return summary


def save_example_fit_plot(
    arrays: dict[int, np.ndarray],
    wavelengths: np.ndarray,
    noise_floor_by_band: dict[int, float],
    min_500_intensity: float,
    output_path: Path,
) -> dict[str, object]:
    i, j = EXAMPLE_PIXEL
    values = np.array([arrays[wave][i, j] for wave in wavelengths.astype(int)], dtype=np.float64)
    result = fit_pixel(wavelengths, values, noise_floor_by_band, min_500_intensity=min_500_intensity, enforce_threshold=False)
    if result.column_density_m2 is None or result.temperature_k is None:
        raise RuntimeError(f"Example pixel {EXAMPLE_PIXEL} could not be fitted")

    x_fit = np.linspace(20.0, 10000.0, 5000)
    y_fit = modified_blackbody(x_fit, result.column_density_m2, result.temperature_k)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fit_label = "\n".join(
        [
            rf"$T_d = {result.temperature_k:.2f}\,\mathrm{{K}}$",
            rf"$N(\mathrm{{H}}_2) = {format_scientific_tex(result.column_density_cm2)}\,\mathrm{{cm}}^{{-2}}$",
        ]
    )

    plt.figure(figsize=(6, 5))
    plt.scatter(wavelengths, values, color="blue", s=40, label=r"Observed $I_\nu$")
    plt.plot(
        x_fit,
        y_fit,
        color="red",
        label=fit_label,
    )
    plt.xscale("log")
    plt.yscale("log")
    plt.xlim(10, 10000)
    plt.xlabel(r"Wavelength ($\mu\mathrm{m}$)")
    plt.ylabel(r"Intensity ($\mathrm{Jy\,sr^{-1}}$)")
    plt.title(rf"Pixel $({i},\,{j})$")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

    summary = compare_reference_fit(result, REFERENCE_PIXELS.get(EXAMPLE_PIXEL))
    summary = add_mc_uncertainty_to_summary(summary, wavelengths, values, result)
    summary["pixel"] = [i, j]
    summary["example_plot_path"] = str(output_path.relative_to(PROJECT_DIR))
    return summary


def build_reference_pixel_summary(
    arrays: dict[int, np.ndarray],
    wavelengths: np.ndarray,
    noise_floor_by_band: dict[int, float],
    min_500_intensity: float,
) -> dict[str, dict[str, object]]:
    summary: dict[str, dict[str, object]] = {}
    for pixel, expected in REFERENCE_PIXELS.items():
        i, j = pixel
        values = np.array([arrays[wave][i, j] for wave in wavelengths.astype(int)], dtype=np.float64)
        result = fit_pixel(wavelengths, values, noise_floor_by_band, min_500_intensity=min_500_intensity, enforce_threshold=False)
        pixel_summary = compare_reference_fit(result, expected)
        summary[f"{i},{j}"] = add_mc_uncertainty_to_summary(pixel_summary, wavelengths, values, result)
    return summary


def make_header(reference_header: fits.Header, unit: str, comment: str) -> fits.Header:
    header = reference_header.copy()
    header["BUNIT"] = unit
    header["COMMENT"] = comment
    return header


def write_fit_products(output_dir: Path, reference_header: fits.Header, products: dict[str, tuple[np.ndarray, str, str]]) -> None:
    for filename, (data, unit, comment) in products.items():
        write_fits(output_dir / filename, data, make_header(reference_header, unit, comment))


def run_map_fit(
    arrays: dict[int, np.ndarray],
    reference_header: fits.Header,
    wavelengths: np.ndarray,
    noise_floor_by_band: dict[int, float],
    min_500_intensity: float,
    output_dir: Path | None,
    estimate_uncertainties: bool,
) -> dict[str, object]:
    ny, nx = arrays[160].shape
    temp_map = np.full((ny, nx), np.nan, dtype=np.float64)
    col_map_cm2 = np.full((ny, nx), np.nan, dtype=np.float64)
    temp_unc_map = np.full((ny, nx), np.nan, dtype=np.float64)
    col_unc_map_cm2 = np.full((ny, nx), np.nan, dtype=np.float64)
    temp_frac_unc_map = np.full((ny, nx), np.nan, dtype=np.float64)
    col_frac_unc_map = np.full((ny, nx), np.nan, dtype=np.float64)
    reduced_chi2_map = np.full((ny, nx), np.nan, dtype=np.float64)
    residual_rms_map = np.full((ny, nx), np.nan, dtype=np.float64)
    valid_band_count_map = np.zeros((ny, nx), dtype=np.uint8)
    fit_status_map = np.full((ny, nx), FIT_STATUS_LOW_SIGNAL, dtype=np.uint8)
    fit_mask = np.zeros((ny, nx), dtype=np.uint8)
    rng = np.random.default_rng(42)
    status_counts = {label: 0 for label in [
        status_label(FIT_STATUS_LOW_SIGNAL),
        status_label(FIT_STATUS_SUCCESS),
        status_label(FIT_STATUS_INSUFFICIENT_BANDS),
        status_label(FIT_STATUS_OPTIMIZER_FAILURE),
        status_label(FIT_STATUS_BAD_COVARIANCE),
    ]}

    for i in range(ny):
        for j in range(nx):
            values = np.array([arrays[wave][i, j] for wave in wavelengths.astype(int)], dtype=np.float64)
            result = fit_pixel(wavelengths, values, noise_floor_by_band, min_500_intensity=min_500_intensity)
            fit_status_map[i, j] = result.status
            valid_band_count_map[i, j] = result.valid_band_count
            status_counts[result.status_label] += 1
            if not result.accepted:
                continue
            temp_map[i, j] = result.temperature_k
            col_map_cm2[i, j] = result.column_density_cm2
            reduced_chi2_map[i, j] = result.reduced_chi2
            residual_rms_map[i, j] = result.residual_rms_jysr
            fit_mask[i, j] = 1
            if estimate_uncertainties:
                sigma = np.array(result.sigma_jysr, dtype=np.float64)
                valid = np.array(result.valid_band_mask, dtype=bool)
                col_err_m2, temp_err = estimate_parameter_uncertainties(wavelengths, values, sigma, valid, rng)
                if temp_err is not None:
                    temp_unc_map[i, j] = temp_err
                    temp_frac_unc_map[i, j] = temp_err / result.temperature_k if result.temperature_k else np.nan
                if col_err_m2 is not None and result.column_density_cm2 is not None:
                    col_err_cm2 = col_err_m2 * 1e-4
                    col_unc_map_cm2[i, j] = col_err_cm2
                    col_frac_unc_map[i, j] = col_err_cm2 / result.column_density_cm2 if result.column_density_cm2 else np.nan

    fit_count = int(fit_mask.sum())
    if fit_count == 0:
        raise RuntimeError("No pixels passed the modified blackbody fit criteria")

    map_summary = {
        "fit_count": fit_count,
        "status_counts": status_counts,
        "temperature_range_k": [float(np.nanmin(temp_map)), float(np.nanmax(temp_map))],
        "column_density_range_cm2": [float(np.nanmin(col_map_cm2)), float(np.nanmax(col_map_cm2))],
        "temperature_summary_k": summarize_array(temp_map),
        "column_density_summary_cm2": summarize_array(col_map_cm2),
        "temperature_uncertainty_summary_k": summarize_array(temp_unc_map) if estimate_uncertainties else {"min": None, "p5": None, "median": None, "p95": None, "max": None},
        "column_density_uncertainty_summary_cm2": summarize_array(col_unc_map_cm2) if estimate_uncertainties else {"min": None, "p5": None, "median": None, "p95": None, "max": None},
        "reduced_chi2_summary": summarize_array(reduced_chi2_map),
        "residual_rms_summary_jysr": summarize_array(residual_rms_map),
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_fit_products(
            output_dir,
            reference_header,
            {
                "temperature_map.fits": (temp_map, "K", "Dust temperature map"),
                "column_density_map.fits": (col_map_cm2, "cm^-2", "Column density map N(H2)"),
                "temperature_uncertainty_map.fits": (temp_unc_map, "K", "1-sigma temperature uncertainty map"),
                "column_density_uncertainty_map.fits": (col_unc_map_cm2, "cm^-2", "1-sigma column density uncertainty map"),
                "temperature_fractional_uncertainty_map.fits": (temp_frac_unc_map, "fraction", "Fractional temperature uncertainty map"),
                "column_density_fractional_uncertainty_map.fits": (col_frac_unc_map, "fraction", "Fractional column density uncertainty map"),
                "reduced_chi2_map.fits": (reduced_chi2_map, "dimensionless", "Reduced chi-square map"),
                "residual_rms_map.fits": (residual_rms_map, "Jy/sr", "Residual RMS map"),
                "valid_band_count_map.fits": (valid_band_count_map, "count", "Number of valid bands used in each fit"),
                "fit_status_map.fits": (fit_status_map, "code", "Fit status code map"),
                "fit_mask.fits": (fit_mask, "bool", "1 where modified blackbody fit returned science values"),
            },
        )

        science_plot_path = output_dir / "td_nh2_maps.png"
        plot_path = output_dir / "td_nh2_qc_maps.png"
        wcs = WCS(reference_header)
        panels = [
            (temp_map, "viridis", r"$T_d$", r"$T_d$ ($\mathrm{K}$)"),
            (col_map_cm2, "magma", r"$N(\mathrm{H}_2)$", r"$N(\mathrm{H}_2)$ ($\mathrm{cm}^{-2}$)"),
            (temp_unc_map, "plasma", r"$\sigma(T_d)$", r"$\sigma(T_d)$ ($\mathrm{K}$)"),
            (col_unc_map_cm2, "cividis", r"$\sigma(N(\mathrm{H}_2))$", r"$\sigma(N(\mathrm{H}_2))$ ($\mathrm{cm}^{-2}$)"),
            (reduced_chi2_map, "inferno", r"Reduced $\chi_\nu^2$", r"$\chi_\nu^2$"),
            (residual_rms_map, "Greys", "Residual RMS", r"Residual RMS ($\mathrm{Jy\,sr^{-1}}$)"),
        ]

        fig = plt.figure(figsize=(12, 5.8))
        for index, (data, cmap, title, label) in enumerate(panels[:2], start=1):
            ax = fig.add_subplot(1, 2, index, projection=wcs)
            vmin, vmax = image_limits(data)
            ax.imshow(data, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
            ax.coords[0].set_axislabel("RA")
            ax.coords[1].set_axislabel("Dec")
            ax.set_title(title)
            plt.colorbar(ax.images[0], ax=ax, label=label, shrink=0.85)
        plt.tight_layout()
        plt.savefig(science_plot_path, dpi=200)
        plt.close(fig)

        fig = plt.figure(figsize=(18, 12))
        for index, (data, cmap, title, label) in enumerate(panels, start=1):
            ax = fig.add_subplot(2, 3, index, projection=wcs)
            vmin, vmax = image_limits(data)
            ax.imshow(data, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
            ax.coords[0].set_axislabel("RA")
            ax.coords[1].set_axislabel("Dec")
            ax.set_title(title)
            plt.colorbar(ax.images[0], ax=ax, label=label, shrink=0.85)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=200)
        plt.close(fig)

        map_summary.update(
            {
                "temperature_map": str((output_dir / "temperature_map.fits").relative_to(PROJECT_DIR)),
                "column_density_map": str((output_dir / "column_density_map.fits").relative_to(PROJECT_DIR)),
                "science_maps_plot_path": str(science_plot_path.relative_to(PROJECT_DIR)),
                "temperature_uncertainty_map": str((output_dir / "temperature_uncertainty_map.fits").relative_to(PROJECT_DIR)),
                "column_density_uncertainty_map": str((output_dir / "column_density_uncertainty_map.fits").relative_to(PROJECT_DIR)),
                "temperature_fractional_uncertainty_map": str((output_dir / "temperature_fractional_uncertainty_map.fits").relative_to(PROJECT_DIR)),
                "column_density_fractional_uncertainty_map": str((output_dir / "column_density_fractional_uncertainty_map.fits").relative_to(PROJECT_DIR)),
                "reduced_chi2_map": str((output_dir / "reduced_chi2_map.fits").relative_to(PROJECT_DIR)),
                "residual_rms_map": str((output_dir / "residual_rms_map.fits").relative_to(PROJECT_DIR)),
                "valid_band_count_map": str((output_dir / "valid_band_count_map.fits").relative_to(PROJECT_DIR)),
                "fit_status_map": str((output_dir / "fit_status_map.fits").relative_to(PROJECT_DIR)),
                "fit_mask": str((output_dir / "fit_mask.fits").relative_to(PROJECT_DIR)),
                "maps_plot_path": str(plot_path.relative_to(PROJECT_DIR)),
                "fit_status_codes": {
                    "0": status_label(FIT_STATUS_LOW_SIGNAL),
                    "1": status_label(FIT_STATUS_SUCCESS),
                    "2": status_label(FIT_STATUS_INSUFFICIENT_BANDS),
                    "3": status_label(FIT_STATUS_OPTIMIZER_FAILURE),
                    "4": status_label(FIT_STATUS_BAD_COVARIANCE),
                },
            }
        )

    return map_summary


def generate_maps(
    cropped_paths: dict[int, Path],
    output_dir: Path,
    min_500_intensity: float,
) -> dict[str, object]:
    wavelengths = np.array(sorted(cropped_paths.keys()), dtype=np.float64)
    arrays = {wave: load_fits(path)[0] for wave, path in cropped_paths.items()}
    reference_header = load_fits(cropped_paths[500])[1]
    noise_floor_by_band = {wave: estimate_noise_floor(arrays[wave]) for wave in arrays}
    example_summary = save_example_fit_plot(
        arrays,
        wavelengths,
        noise_floor_by_band,
        min_500_intensity,
        output_dir.parent / "plots" / "example_pixel_fit.png",
    )
    reference_summary = build_reference_pixel_summary(arrays, wavelengths, noise_floor_by_band, min_500_intensity)
    map_summary = run_map_fit(arrays, reference_header, wavelengths, noise_floor_by_band, min_500_intensity, output_dir, estimate_uncertainties=True)

    sensitivity = []
    for factor in (0.8, 1.0, 1.2):
        threshold = min_500_intensity * factor
        sensitivity_map = run_map_fit(arrays, reference_header, wavelengths, noise_floor_by_band, threshold, None, estimate_uncertainties=False)
        reference_at_threshold = build_reference_pixel_summary(arrays, wavelengths, noise_floor_by_band, threshold)
        sensitivity.append(
            {
                "threshold_factor": factor,
                "min_500_intensity_jy_sr": threshold,
                "fit_count": sensitivity_map["fit_count"],
                "temperature_median_k": sensitivity_map["temperature_summary_k"]["median"],
                "column_density_median_cm2": sensitivity_map["column_density_summary_cm2"]["median"],
                "temperature_range_k": sensitivity_map["temperature_range_k"],
                "column_density_range_cm2": sensitivity_map["column_density_range_cm2"],
                "reference_pixels": reference_at_threshold,
            }
        )

    return {
        "uncertainty_model": {
            "method": f"Monte Carlo around baseline fit ({MONTE_CARLO_SAMPLES} perturbations per accepted pixel)",
            "calibration_fraction_by_band": {str(key): value for key, value in CALIBRATION_FRACTIONS.items()},
            "noise_floor_jysr_by_band": {str(key): value for key, value in noise_floor_by_band.items()},
        },
        "example_fit": example_summary,
        "reference_pixels": reference_summary,
        "sensitivity": sensitivity,
        **map_summary,
    }


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def write_flux_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["band", "kernel_path", "kernel_sum_before_normalization", "total_before", "total_after", "flux_ratio", "output_path"],
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_threshold_sensitivity(sensitivity: list[dict[str, object]], output_path: Path) -> str:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    factors = [entry["threshold_factor"] for entry in sensitivity]
    fit_counts = [entry["fit_count"] for entry in sensitivity]
    median_temperatures = [entry["temperature_median_k"] for entry in sensitivity]
    median_columns = [entry["column_density_median_cm2"] for entry in sensitivity]

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 9.0), sharex=True)
    axes[0].plot(factors, fit_counts, marker="o", color="tab:blue")
    axes[0].set_ylabel("Fit Count")
    axes[0].grid(alpha=0.3)

    axes[1].plot(factors, median_temperatures, marker="o", color="tab:red")
    axes[1].set_ylabel(r"Median $T_d$ ($\mathrm{K}$)")
    axes[1].grid(alpha=0.3)

    axes[2].plot(factors, median_columns, marker="o", color="tab:purple")
    axes[2].set_ylabel(r"Median $N(\mathrm{H}_2)$ ($\mathrm{cm}^{-2}$)")
    axes[2].set_xlabel(r"Threshold Factor Relative to Baseline $500\,\mu\mathrm{m}$ Cutoff")
    axes[2].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[2].grid(alpha=0.3)

    fig.suptitle("Threshold Sensitivity of Accepted Dust Fits")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return str(output_path.relative_to(PROJECT_DIR))


def plot_fit_coverage(reference_header: fits.Header, fit_mask_path: Path, output_path: Path) -> str:
    fit_mask, _ = load_fits(fit_mask_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(6.5, 5.8))
    ax = fig.add_subplot(1, 1, 1, projection=WCS(reference_header))
    ax.imshow(fit_mask, origin="lower", cmap="Greys")
    ax.coords[0].set_axislabel("RA")
    ax.coords[1].set_axislabel("DEC")
    ax.set_title("Accepted Fit Coverage Mask")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return str(output_path.relative_to(PROJECT_DIR))


def run_pipeline(min_500_intensity: float) -> dict[str, object]:
    converted_dir = OUTPUT_DIR / "converted"
    convolved_dir = OUTPUT_DIR / "convolved"
    reprojected_dir = OUTPUT_DIR / "reprojected"
    cropped_dir = OUTPUT_DIR / "cropped"
    qc_dir = OUTPUT_DIR / "qc"
    plots_dir = OUTPUT_DIR / "plots"
    maps_dir = OUTPUT_DIR / "maps"

    metadata_rows = [convert_to_jysr(config, converted_dir) for config in BANDS]

    flux_rows = []
    for config in BANDS:
        if config.kernel_path is not None:
            flux_rows.append(convolve_to_500(config, converted_dir, convolved_dir))

    target_path = converted_dir / next(config.converted_name for config in BANDS if config.name == "spire500")
    for config in BANDS:
        if config.name == "spire500":
            crop_fits(target_path, cropped_dir / config.cropped_name)
            continue
        reproject_to_target(convolved_dir / config.convolved_name, target_path, reprojected_dir / config.reprojected_name)
        crop_fits(reprojected_dir / config.reprojected_name, cropped_dir / config.cropped_name)

    cropped_paths = {config.wavelength_micron: cropped_dir / config.cropped_name for config in BANDS}
    map_summary = generate_maps(cropped_paths, maps_dir, min_500_intensity=min_500_intensity)

    write_json(qc_dir / "metadata_summary.json", {"bands": metadata_rows})
    write_flux_csv(qc_dir / "flux_summary.csv", flux_rows)
    coverage_plot_path = plot_fit_coverage(
        load_fits(cropped_paths[500])[1],
        maps_dir / "fit_mask.fits",
        plots_dir / "fit_coverage.png",
    )
    threshold_plot_path = plot_threshold_sensitivity(
        map_summary["sensitivity"],
        plots_dir / "threshold_sensitivity.png",
    )
    run_summary = {
        "crop_center_ra_deg": TARGET_RA_DEG,
        "crop_center_dec_deg": TARGET_DEC_DEG,
        "crop_radius_arcmin": TARGET_RADIUS_ARCMIN,
        "min_500_intensity_jy_sr": min_500_intensity,
        "report_diagnostics": {
            "fit_coverage_plot": coverage_plot_path,
            "threshold_sensitivity_plot": threshold_plot_path,
        },
        "uncertainty_model": map_summary["uncertainty_model"],
        "example_fit": map_summary["example_fit"],
        "reference_pixels": map_summary["reference_pixels"],
        "sensitivity": map_summary["sensitivity"],
        "maps": {key: value for key, value in map_summary.items() if key not in {"uncertainty_model", "example_fit", "reference_pixels", "sensitivity"}},
    }
    write_json(qc_dir / "run_summary.json", run_summary)

    return {
        "metadata_summary": str((qc_dir / "metadata_summary.json").relative_to(PROJECT_DIR)),
        "flux_summary": str((qc_dir / "flux_summary.csv").relative_to(PROJECT_DIR)),
        "run_summary": str((qc_dir / "run_summary.json").relative_to(PROJECT_DIR)),
        **map_summary["example_fit"],
        **{key: value for key, value in map_summary.items() if key not in {"uncertainty_model", "example_fit", "reference_pixels", "sensitivity"}},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Sh2-104 dust temperature / column density pipeline.")
    parser.add_argument(
        "--min-500-intensity",
        type=float,
        default=3.1e7,
        help="Minimum 500 micron intensity in Jy/sr required before attempting the pixel fit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_pipeline(min_500_intensity=args.min_500_intensity)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
