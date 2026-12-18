from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from polarimetry_pipeline.config import (
  AlignmentConfig,
  DetectionConfig,
  PairingConfig,
  PathConfig,
  PhotometryConfig,
  PlotConfig,
)
from polarimetry_pipeline.pipeline import run_pipeline
from polarimetry_pipeline.sources import measure_source_photometry
from polarimetry_pipeline.visualization import make_image_normalization


OUT_TABLE = Path("tables/manual_long_extras")
OUT_VIS = Path("visualizations/manual_long_extras")

# Provisional plate scale: assume the 385 px frame spans about 10 arcmin.
P1_FRAME_WIDTH_ARCMIN = 10.0
P1_FRAME_WIDTH_PX = 385.0
ARCSEC_PER_ARCMIN = 60.0
ARCSEC_PER_DEGREE = 3600.0
DIFFRACTION_WAVELENGTH_M = 550e-9
TELESCOPE_DIAMETER_M = 1.0
DIFFRACTION_CONSTANT = 1.22


def robust_stats(values: np.ndarray) -> tuple[float, float]:
  """Return (median, 1.4826*MAD) over finite values, or NaNs if none."""
  vals = np.asarray(values, dtype=float)
  vals = vals[np.isfinite(vals)]
  if len(vals) == 0:
    return np.nan, np.nan
  med = float(np.median(vals))
  mad = float(np.median(np.abs(vals - med)))
  return med, 1.4826 * mad


def compute_ellipticity(fwhm_x: np.ndarray, fwhm_y: np.ndarray) -> np.ndarray:
  """Return ellipticity 1 - minor/major from x/y FWHM arrays."""
  minor = np.minimum(fwhm_x, fwhm_y)
  major = np.maximum(fwhm_x, fwhm_y)
  with np.errstate(divide="ignore", invalid="ignore"):
    e = 1.0 - (minor / major)
  return e


def nearest_source_row(source_table: pd.DataFrame, x: float, y: float):
  """Return the row whose (xcentroid, ycentroid) is nearest to (x, y)."""
  if len(source_table) == 0:
    return None
  dx = source_table["xcentroid"].to_numpy(dtype=float) - float(x)
  dy = source_table["ycentroid"].to_numpy(dtype=float) - float(y)
  idx = int(np.argmin(dx * dx + dy * dy))
  return source_table.iloc[idx]


def radial_profile(image: np.ndarray, x0: float, y0: float, rmax: float = 12.0):
  """Compute radial profile values at 0-`rmax` pixels in 0.5-pixel annuli.

  Each sample is the median of image pixels whose radial distance falls in
  [r0, r0 + 0.5). Returns `(radii, values)` arrays.
  """
  h, w = image.shape
  xg, yg = np.meshgrid(np.arange(w), np.arange(h))
  rr = np.sqrt((xg - x0) ** 2 + (yg - y0) ** 2)
  radii = np.arange(0.0, rmax + 0.5, 0.5)
  vals = []
  for r0 in radii:
    m = (rr >= r0) & (rr < r0 + 0.5)
    vals.append(float(np.median(image[m])) if np.any(m) else np.nan)
  return radii, np.asarray(vals)


def cutout(image: np.ndarray, x: float, y: float, half: int = 12):
  """Return a (2*half+1)-pixel square image cutout centered near (x, y)."""
  xi = int(round(x))
  yi = int(round(y))
  y1 = max(0, yi - half)
  y2 = min(image.shape[0], yi + half + 1)
  x1 = max(0, xi - half)
  x2 = min(image.shape[1], xi + half + 1)
  return image[y1:y2, x1:x2]


def main():
  """Run the manual-long pipeline and generate PSF/profile summary outputs."""
  OUT_TABLE.mkdir(parents=True, exist_ok=True)
  OUT_VIS.mkdir(parents=True, exist_ok=True)

  results = run_pipeline(
    PathConfig(
      table_directory=Path("tables/_manual_long_cache"),
      visualization_directory=Path("visualizations/_manual_long_cache"),
    ),
    DetectionConfig(),
    PhotometryConfig(
      aperture_radius=4.0,
      annulus_r_in=6.0,
      annulus_r_out=8.0,
      use_local_background_plane=True,
    ),
    PairingConfig(),
    AlignmentConfig(),
    PlotConfig(),
    manual_labels_path=Path("tables/manual_pair_labels.csv"),
    apply_plate_bias=False,
    exposure_mode="long",
  )

  labels = pd.read_csv("tables/manual_pair_labels.csv").copy()
  labels = labels.sort_values(["star_id", "plate_name"]).reset_index(drop=True)
  labels["star_id"] = labels["star_id"].astype(int)

  p1_image = results["stacked_products"]["p1"]["long_stacked"]

  # Plate-level PSF summaries
  plate_rows = []
  fwhm_by_plate = {}
  for plate in ["p1", "p2", "p3", "p4"]:
    src = results["plate_source_products"][plate]["source_table"].copy()
    src = src[src["net_flux"].astype(float) > 0].copy()
    src = src[
      (src["fwhm_mean"].astype(float) > 1.0) & (src["fwhm_mean"].astype(float) < 8.0)
    ].copy()
    src["ellipticity"] = compute_ellipticity(
      src["fwhm_x"].to_numpy(dtype=float),
      src["fwhm_y"].to_numpy(dtype=float),
    )
    f_med, f_sig = robust_stats(src["fwhm_mean"].to_numpy(dtype=float))
    e_med, e_sig = robust_stats(src["ellipticity"].to_numpy(dtype=float))
    plate_rows.append(
      {
        "plate": plate,
        "n_sources": int(len(src)),
        "fwhm_median_px": f_med,
        "fwhm_sigma_px": f_sig,
        "ellipticity_median": e_med,
        "ellipticity_sigma": e_sig,
      }
    )
    fwhm_by_plate[plate] = src["fwhm_mean"].to_numpy(dtype=float)

  plate_psf = pd.DataFrame(plate_rows)
  arcsec_per_px = (P1_FRAME_WIDTH_ARCMIN * ARCSEC_PER_ARCMIN) / P1_FRAME_WIDTH_PX
  plate_psf["fwhm_median_arcsec"] = plate_psf["fwhm_median_px"] * arcsec_per_px
  plate_psf.to_csv(OUT_TABLE / "plate_psf_summary.csv", index=False)

  # Per-star PSF metrics from nearest source around manual E/O points
  star_rows = []
  for _, row in labels.iterrows():
    plate = row["plate_name"]
    src = results["plate_source_products"][plate]["source_table"]
    e = nearest_source_row(src, float(row["E_x"]), float(row["E_y"]))
    o = nearest_source_row(src, float(row["O_x"]), float(row["O_y"]))
    ef = float(e["fwhm_mean"]) if e is not None else np.nan
    of = float(o["fwhm_mean"]) if o is not None else np.nan
    ee = (
      float(
        compute_ellipticity(
          np.array([float(e["fwhm_x"])]), np.array([float(e["fwhm_y"])])
        )[0]
      )
      if e is not None
      else np.nan
    )
    oe = (
      float(
        compute_ellipticity(
          np.array([float(o["fwhm_x"])]), np.array([float(o["fwhm_y"])])
        )[0]
      )
      if o is not None
      else np.nan
    )
    star_rows.append(
      {
        "star_id": int(row["star_id"]),
        "plate_name": plate,
        "fwhm_E_px": ef,
        "fwhm_O_px": of,
        "ellipticity_E": ee,
        "ellipticity_O": oe,
      }
    )

  star_psf = pd.DataFrame(star_rows)
  star_psf.to_csv(OUT_TABLE / "star_psf_metrics_by_plate.csv", index=False)

  star_summary = (
    star_psf.assign(
      fwhm_pair_px=lambda d: 0.5 * (d["fwhm_E_px"] + d["fwhm_O_px"]),
      ellipticity_pair=lambda d: 0.5 * (d["ellipticity_E"] + d["ellipticity_O"]),
    )
    .groupby("star_id", as_index=False)
    .agg(
      fwhm_median_px=("fwhm_pair_px", "median"),
      fwhm_std_px=("fwhm_pair_px", "std"),
      ellipticity_median=("ellipticity_pair", "median"),
      ellipticity_std=("ellipticity_pair", "std"),
    )
  )
  star_summary.to_csv(OUT_TABLE / "star_psf_summary.csv", index=False)

  # Radial profiles and 2D profiles (all manual long stars on p1)
  p1_labels = labels[labels["plate_name"] == "p1"].copy().sort_values("star_id")
  stars = p1_labels["star_id"].astype(int).tolist()

  n = len(p1_labels)
  fig, axs = plt.subplots(2, n, figsize=(2.7 * n, 5.8), constrained_layout=True)
  if n == 1:
    axs = np.array(axs).reshape(2, 1)
  for i, (_, row) in enumerate(p1_labels.iterrows()):
    ecut = cutout(p1_image, float(row["E_x"]), float(row["E_y"]))
    ocut = cutout(p1_image, float(row["O_x"]), float(row["O_y"]))
    axs[0, i].imshow(
      ecut, origin="lower", cmap="magma", norm=make_image_normalization(ecut)
    )
    axs[1, i].imshow(
      ocut, origin="lower", cmap="magma", norm=make_image_normalization(ocut)
    )
    axs[0, i].set_title(f"S{int(row['star_id'])} E")
    axs[1, i].set_title(f"S{int(row['star_id'])} O")
    axs[0, i].set_xticks([])
    axs[0, i].set_yticks([])
    axs[1, i].set_xticks([])
    axs[1, i].set_yticks([])
  fig.suptitle("2D stellar profiles (manual-long stars, p1)")
  fig.savefig(OUT_VIS / "manual_long_2d_profiles.png", dpi=220)
  plt.close(fig)

  radial_rows = []
  fig, ax = plt.subplots(figsize=(8.6, 4.8))
  for _, row in p1_labels.iterrows():
    sid = int(row["star_id"])
    rr, vv = radial_profile(p1_image, float(row["E_x"]), float(row["E_y"]))
    bg = np.nanmedian(vv[-6:])
    peak = np.nanmax(vv)
    prof = (vv - bg) / max(peak - bg, 1e-9)
    ax.plot(rr, prof, lw=1.6, label=f"Star {sid}")
    for r0, p0 in zip(rr, prof, strict=True):
      radial_rows.append({"star_id": sid, "radius_px": r0, "norm_profile": p0})
  ax.set_xlabel("Radius (pixels)")
  ax.set_ylabel("Normalized intensity")
  ax.set_title("Radial profiles (E-beam centers, p1)")
  ax.grid(alpha=0.2)
  ax.legend(ncol=4, fontsize=8)
  fig.tight_layout()
  fig.savefig(OUT_VIS / "manual_long_radial_profiles.png", dpi=220)
  plt.close(fig)
  pd.DataFrame(radial_rows).to_csv(
    OUT_TABLE / "manual_long_radial_profiles.csv", index=False
  )

  # Aperture sweep photometry for all manual-long stars
  aperture_radii = [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5]
  ap_rows = []
  for plate in ["p1", "p2", "p3", "p4"]:
    image = results["stacked_products"][plate]["long_stacked"]
    plate_rows = labels[labels["plate_name"] == plate]
    for _, row in plate_rows.iterrows():
      for ar in aperture_radii:
        phot_cfg = PhotometryConfig(
          aperture_radius=float(ar),
          annulus_r_in=max(6.0, float(ar) + 1.5),
          annulus_r_out=max(8.0, float(ar) + 3.0),
          use_local_background_plane=True,
        )
        em = measure_source_photometry(
          image, float(row["E_x"]), float(row["E_y"]), phot_cfg
        )
        om = measure_source_photometry(
          image, float(row["O_x"]), float(row["O_y"]), phot_cfg
        )
        ap_rows.append(
          {
            "star_id": int(row["star_id"]),
            "plate_name": plate,
            "aperture_radius": float(ar),
            "E_flux": float(em["net_flux"]),
            "O_flux": float(om["net_flux"]),
          }
        )

  ap = pd.DataFrame(ap_rows)
  ap.to_csv(OUT_TABLE / "manual_long_aperture_flux_by_star_plate.csv", index=False)

  ap_summary = ap.groupby(["star_id", "aperture_radius"], as_index=False).agg(
    E_flux_mean=("E_flux", "mean"),
    E_flux_std=("E_flux", "std"),
    O_flux_mean=("O_flux", "mean"),
    O_flux_std=("O_flux", "std"),
  )
  ap_summary.to_csv(OUT_TABLE / "manual_long_aperture_flux_summary.csv", index=False)

  cols = 4
  rows_n = int(np.ceil(len(stars) / cols))
  fig, axs = plt.subplots(
    rows_n, cols, figsize=(4.2 * cols, 3.2 * rows_n), squeeze=False
  )
  for ax in axs.ravel():
    ax.axis("off")
  for i, sid in enumerate(stars):
    ax = axs.ravel()[i]
    ax.axis("on")
    d = ap_summary[ap_summary["star_id"] == sid].sort_values("aperture_radius")
    x = d["aperture_radius"].to_numpy(dtype=float)
    ax.errorbar(
      x,
      d["E_flux_mean"],
      yerr=d["E_flux_std"],
      marker="o",
      capsize=2,
      lw=1.2,
      label="E",
    )
    ax.errorbar(
      x,
      d["O_flux_mean"],
      yerr=d["O_flux_std"],
      marker="s",
      capsize=2,
      lw=1.2,
      label="O",
    )
    ax.set_title(f"Star {sid}")
    ax.set_xlabel("Aperture radius (px)")
    ax.set_ylabel("Net flux")
    ax.grid(alpha=0.2)
    if i == 0:
      ax.legend(frameon=False)
  fig.suptitle("Aperture photometry curves (manual-long stars, averaged over plates)")
  fig.tight_layout(rect=(0, 0, 1, 0.96))
  fig.savefig(OUT_VIS / "manual_long_aperture_flux_curves.png", dpi=220)
  plt.close(fig)

  # Plate-level PSF figures
  fig, ax = plt.subplots(figsize=(7.4, 4.6))
  data = [fwhm_by_plate[p] for p in ["p1", "p2", "p3", "p4"]]
  ax.boxplot(data, tick_labels=["p1", "p2", "p3", "p4"], showfliers=False)
  ax.set_ylabel("FWHM (pixels)")
  ax.set_title("Manual-long: FWHM distribution by plate")
  ax.grid(alpha=0.2)
  fig.tight_layout()
  fig.savefig(OUT_VIS / "manual_long_fwhm_boxplot.png", dpi=220)
  plt.close(fig)

  fig, ax = plt.subplots(figsize=(7.4, 4.6))
  ax.bar(
    plate_psf["plate"],
    plate_psf["ellipticity_median"],
    yerr=plate_psf["ellipticity_sigma"],
    color=["#4575b4", "#74add1", "#fdae61", "#d73027"],
    capsize=4,
  )
  ax.set_ylabel("Ellipticity = 1 - b/a")
  ax.set_title("Manual-long: median ellipticity by plate")
  ax.grid(axis="y", alpha=0.2)
  fig.tight_layout()
  fig.savefig(OUT_VIS / "manual_long_ellipticity_summary.png", dpi=220)
  plt.close(fig)

  diffraction_arcsec = (
    DIFFRACTION_CONSTANT
    * DIFFRACTION_WAVELENGTH_M
    / TELESCOPE_DIAMETER_M
    * (180.0 / np.pi)
    * ARCSEC_PER_DEGREE
  )
  fig, ax = plt.subplots(figsize=(8.0, 4.6))
  y = np.arange(len(plate_psf))
  ax.barh(y, plate_psf["fwhm_median_arcsec"], color="#2a9d8f", alpha=0.85)
  ax.errorbar(
    plate_psf["fwhm_median_arcsec"],
    y,
    xerr=plate_psf["fwhm_sigma_px"] * arcsec_per_px,
    fmt="none",
    ecolor="black",
    capsize=3,
  )
  ax.axvline(
    diffraction_arcsec, color="#d62828", lw=2, ls="--", label="1m diffraction limit"
  )
  ax.set_yticks(y, labels=plate_psf["plate"].tolist())
  ax.set_xlabel("FWHM (arcsec, provisional 10-arcmin scale)")
  ax.set_title("Manual-long: seeing vs diffraction limit")
  ax.grid(axis="x", alpha=0.2)
  ax.legend(frameon=False)
  fig.tight_layout()
  fig.savefig(OUT_VIS / "manual_long_seeing_vs_diffraction.png", dpi=220)
  plt.close(fig)

  print(f"Saved tables in {OUT_TABLE}")
  print(f"Saved figures in {OUT_VIS}")


if __name__ == "__main__":
  main()
