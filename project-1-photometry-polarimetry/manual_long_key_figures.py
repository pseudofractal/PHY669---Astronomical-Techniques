from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from polarimetry_pipeline.polarimetry_fit import r_model_from_p_theta_with_offset


OUT_DIR = Path("visualizations/manual_long_extras")


def quality_summary_plot(diag: pd.DataFrame):
  """Plot combined null significance and reduced chi-square by star ID."""
  table = diag.copy().sort_values("star_id")
  table["null_combined_sigma"] = np.sqrt(
    table["null_q_sigma"].astype(float) ** 2 + table["null_u_sigma"].astype(float) ** 2
  )

  colors = (
    table["quality_flag"]
    .map({"good": "#2a9d8f", "caution": "#e9c46a", "poor": "#e76f51"})
    .fillna("#6c757d")
  )
  x = np.arange(len(table))
  labels = [str(int(s)) for s in table["star_id"].tolist()]

  fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.6))

  axs[0].bar(x, table["null_combined_sigma"], color=colors)
  axs[0].axhline(3.0, ls="--", lw=1.2, color="gray", label="3-sigma reference")
  axs[0].set_xticks(x, labels)
  axs[0].set_xlabel("Star ID")
  axs[0].set_ylabel("Combined null significance (sigma)")
  axs[0].set_title("Null-test diagnostic by star")
  axs[0].grid(axis="y", alpha=0.2)
  axs[0].legend(frameon=False)

  chi = np.maximum(table["reduced_chi2"].astype(float).to_numpy(), 1e-4)
  axs[1].bar(x, chi, color=colors)
  axs[1].set_yscale("log")
  axs[1].axhline(1.0, ls="--", lw=1.2, color="gray", label="chi2_red = 1")
  axs[1].set_xticks(x, labels)
  axs[1].set_xlabel("Star ID")
  axs[1].set_ylabel("Reduced chi-square (log scale)")
  axs[1].set_title("Fit-quality diagnostic by star")
  axs[1].grid(axis="y", alpha=0.2)
  axs[1].legend(frameon=False)

  fig.tight_layout()
  fig.savefig(OUT_DIR / "manual_long_quality_diagnostics.png", dpi=220)
  plt.close(fig)


def residuals_plot(common: pd.DataFrame, fit: pd.DataFrame):
  """Plot normalized fit residuals by star/angle and their pooled histogram."""
  fit_lookup = {int(r["star_id"]): r for _, r in fit.iterrows()}
  rows = []
  for sid, g in common.groupby("star_id"):
    sid = int(sid)
    if sid not in fit_lookup:
      continue
    fr = fit_lookup[sid]
    alpha = g["theta_deg"].to_numpy(dtype=float)
    obs = g["R_alpha"].to_numpy(dtype=float)
    sig = g["sigma_R_alpha"].to_numpy(dtype=float)
    pred = r_model_from_p_theta_with_offset(
      alpha,
      float(fr["P"]),
      float(fr["theta_deg"]),
      float(fr["C"]),
    )
    nres = (obs - pred) / sig
    for a, r in zip(alpha, nres, strict=True):
      rows.append({"star_id": sid, "theta_deg": float(a), "nres": float(r)})

  nrt = pd.DataFrame(rows)

  fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.6))
  for sid, g in nrt.groupby("star_id"):
    axs[0].plot(g["theta_deg"], g["nres"], marker="o", lw=1.1, label=f"S{int(sid)}")
  axs[0].axhline(0.0, color="black", lw=1.0)
  axs[0].axhline(1.0, color="gray", ls=":", lw=1.0)
  axs[0].axhline(-1.0, color="gray", ls=":", lw=1.0)
  axs[0].set_xlabel("HWP angle (deg)")
  axs[0].set_ylabel("Normalized residual")
  axs[0].set_title("Residuals by star and angle")
  axs[0].grid(alpha=0.2)
  axs[0].legend(ncol=2, fontsize=8, frameon=False)

  vals = nrt["nres"].to_numpy(dtype=float)
  vals = vals[np.isfinite(vals)]
  axs[1].hist(vals, bins=12, color="#577590", alpha=0.75, density=True)
  x = np.linspace(-4, 4, 400)
  y = (1.0 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x * x)
  axs[1].plot(x, y, color="#d62828", lw=1.8)
  axs[1].set_xlabel("Normalized residual")
  axs[1].set_ylabel("Density")
  axs[1].set_title("Global residual distribution")
  axs[1].grid(alpha=0.2)

  fig.tight_layout()
  fig.savefig(OUT_DIR / "manual_long_residual_diagnostics.png", dpi=220)
  plt.close(fig)


def manual_vs_auto_plot(manual_fit: pd.DataFrame, auto_fit: pd.DataFrame):
  """Compare manual-long and auto-long P/theta fits per star (P in %)."""
  m = manual_fit[["star_id", "P", "theta_deg"]].rename(
    columns={"P": "P_manual", "theta_deg": "theta_manual"}
  )
  a = auto_fit[["star_id", "P", "theta_deg"]].rename(
    columns={"P": "P_auto", "theta_deg": "theta_auto"}
  )
  cmp = m.merge(a, on="star_id", how="inner")
  if len(cmp) == 0:
    return

  fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.6))

  axs[0].scatter(100.0 * cmp["P_manual"], 100.0 * cmp["P_auto"], s=55, color="#2a9d8f")
  lo = min((100.0 * cmp["P_manual"]).min(), (100.0 * cmp["P_auto"]).min())
  hi = max((100.0 * cmp["P_manual"]).max(), (100.0 * cmp["P_auto"]).max())
  axs[0].plot([lo, hi], [lo, hi], ls="--", color="gray")
  axs[0].set_xlabel("Manual long P (%)")
  axs[0].set_ylabel("Auto long P (%)")
  axs[0].set_title("Manual vs auto: polarization fraction")
  axs[0].grid(alpha=0.2)
  for _, r in cmp.iterrows():
    axs[0].text(
      100.0 * r["P_manual"], 100.0 * r["P_auto"], str(int(r["star_id"])), fontsize=8
    )

  axs[1].scatter(cmp["theta_manual"], cmp["theta_auto"], s=55, color="#457b9d")
  lo = min(cmp["theta_manual"].min(), cmp["theta_auto"].min())
  hi = max(cmp["theta_manual"].max(), cmp["theta_auto"].max())
  axs[1].plot([lo, hi], [lo, hi], ls="--", color="gray")
  axs[1].set_xlabel("Manual long theta (deg)")
  axs[1].set_ylabel("Auto long theta (deg)")
  axs[1].set_title("Manual vs auto: polarization angle")
  axs[1].grid(alpha=0.2)
  for _, r in cmp.iterrows():
    axs[1].text(r["theta_manual"], r["theta_auto"], str(int(r["star_id"])), fontsize=8)

  fig.tight_layout()
  fig.savefig(OUT_DIR / "manual_vs_auto_long_comparison.png", dpi=220)
  plt.close(fig)


def main():
  """Load saved manual-long/auto-long tables and write diagnostic figures."""
  OUT_DIR.mkdir(parents=True, exist_ok=True)

  diag = pd.read_csv("tables/modes/manual_long/polarization_star_diagnostics.csv")
  fit = pd.read_csv("tables/modes/manual_long/polarization_fit_table.csv")
  common = pd.read_csv("tables/modes/manual_long/forced_photometry_common.csv")
  auto_fit = pd.read_csv("tables/modes/auto_long/polarization_fit_table.csv")

  quality_summary_plot(diag)
  residuals_plot(common, fit)
  manual_vs_auto_plot(fit, auto_fit)

  print(f"Saved: {OUT_DIR / 'manual_long_quality_diagnostics.png'}")
  print(f"Saved: {OUT_DIR / 'manual_long_residual_diagnostics.png'}")
  print(f"Saved: {OUT_DIR / 'manual_vs_auto_long_comparison.png'}")


if __name__ == "__main__":
  main()
