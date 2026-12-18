from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from final_pipeline import (
  add_p1_positions,
  add_quality_flags,
  build_diagnostics,
  save_vector_overlay_p1,
)
from polarimetry_pipeline.config import (
  AlignmentConfig,
  DetectionConfig,
  PairingConfig,
  PathConfig,
  PhotometryConfig,
  PlotConfig,
)
from polarimetry_pipeline.pipeline import run_pipeline


MODE_SPECS = [
  {
    "mode_key": "manual_long",
    "title": "Manual Long",
    "exposure_mode": "long",
    "manual_labels": Path("tables/manual_pair_labels.csv"),
  },
  {
    "mode_key": "auto_long",
    "title": "Auto Long",
    "exposure_mode": "long",
    "manual_labels": None,
  },
  {
    "mode_key": "auto_short",
    "title": "Auto Short",
    "exposure_mode": "short",
    "manual_labels": None,
  },
  {
    "mode_key": "manual_short",
    "title": "Manual Short",
    "exposure_mode": "short",
    "manual_labels": Path("tables/manual_pair_labels_short.csv"),
  },
]


def resolve_labels_path(path: Path | None) -> Path | None:
  """Return `path` when it exists, otherwise None (auto mode)."""
  if path is None:
    return None
  if not path.exists():
    return None
  return path


def run_mode(spec: dict):
  """Run the pipeline for one mode spec and write diagnostics/overlay files.

  Returns `(diagnostics, final_xy, out_table_dir, out_vis_dir)`.
  """
  mode_key = spec["mode_key"]
  out_table_dir = Path("tables/modes") / mode_key
  out_vis_dir = Path("visualizations/modes") / mode_key
  out_table_dir.mkdir(parents=True, exist_ok=True)
  out_vis_dir.mkdir(parents=True, exist_ok=True)

  labels_path = resolve_labels_path(spec["manual_labels"])

  results = run_pipeline(
    PathConfig(table_directory=out_table_dir, visualization_directory=out_vis_dir),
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
    manual_labels_path=labels_path,
    apply_plate_bias=False,
    exposure_mode=spec["exposure_mode"],
  )

  forced = results["forced_photometry_table"].copy()
  fit = results["polarization_fit_table"].copy()
  diagnostics = add_quality_flags(build_diagnostics(forced, fit))

  diagnostics.to_csv(out_table_dir / "polarization_star_diagnostics.csv", index=False)

  final_xy = add_p1_positions(diagnostics.copy(), forced)
  final_xy.to_csv(
    out_table_dir / "polarization_final_allstars_flagged_with_xy.csv", index=False
  )

  if spec["exposure_mode"] == "long":
    p1_image = results["stacked_products"]["p1"]["long_stacked"]
  else:
    p1_image = results["stacked_products"]["p1"]["short_image"]

  save_vector_overlay_p1(
    final_xy, p1_image, out_vis_dir / "polarization_vectors_p1_allstars.png"
  )

  return diagnostics, final_xy, out_table_dir, out_vis_dir


def summarize_mode(
  mode_key: str, title: str, diagnostics: pd.DataFrame, manual_labels_path: Path | None
):
  """Summarize quality counts and median metric values for one mode."""
  if len(diagnostics) == 0:
    return {
      "mode_key": mode_key,
      "title": title,
      "status": "no_valid_stars",
      "n_stars": 0,
      "n_good": 0,
      "n_caution": 0,
      "n_poor": 0,
      "median_sigma_P": np.nan,
      "median_sigma_theta_deg": np.nan,
      "median_reduced_chi2": np.nan,
      "manual_labels_path": ""
      if manual_labels_path is None
      else str(manual_labels_path),
    }

  quality_counts = diagnostics["quality_flag"].value_counts().to_dict()
  return {
    "mode_key": mode_key,
    "title": title,
    "status": "ok",
    "n_stars": int(len(diagnostics)),
    "n_good": int(quality_counts.get("good", 0)),
    "n_caution": int(quality_counts.get("caution", 0)),
    "n_poor": int(quality_counts.get("poor", 0)),
    "median_sigma_P": float(diagnostics["sigma_P"].median())
    if "sigma_P" in diagnostics
    else np.nan,
    "median_sigma_theta_deg": float(diagnostics["sigma_theta_deg"].median())
    if "sigma_theta_deg" in diagnostics
    else np.nan,
    "median_reduced_chi2": float(diagnostics["reduced_chi2"].median())
    if "reduced_chi2" in diagnostics
    else np.nan,
    "manual_labels_path": "" if manual_labels_path is None else str(manual_labels_path),
  }


def make_comparison_figures(summary: pd.DataFrame):
  """Save bar/line comparison of quality flags and metrics across ok modes."""
  vis_out = Path("visualizations/modes")
  vis_out.mkdir(parents=True, exist_ok=True)

  ok = summary[summary["status"] == "ok"].copy()
  if len(ok) == 0:
    return

  fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.6))
  x = np.arange(len(ok))
  labels = ok["title"].tolist()

  axs[0].bar(x - 0.25, ok["n_good"], width=0.25, label="good", color="#2a9d8f")
  axs[0].bar(x, ok["n_caution"], width=0.25, label="caution", color="#e9c46a")
  axs[0].bar(x + 0.25, ok["n_poor"], width=0.25, label="poor", color="#e76f51")
  axs[0].set_xticks(x, labels, rotation=20)
  axs[0].set_ylabel("Star count")
  axs[0].set_title("Quality-flag counts by analysis mode")
  axs[0].legend(frameon=False)
  axs[0].grid(axis="y", alpha=0.2)

  axs[1].plot(x, 100.0 * ok["median_sigma_P"], "o-", label="median sigma_P (%)")
  axs[1].plot(x, ok["median_reduced_chi2"], "s-", label="median chi2_red")
  axs[1].set_xticks(x, labels, rotation=20)
  axs[1].set_title("Precision and fit quality by mode")
  axs[1].grid(alpha=0.2)
  axs[1].legend(frameon=False)

  fig.tight_layout()
  fig.savefig(vis_out / "mode_comparison_metrics.png", dpi=220)
  plt.close(fig)


def write_report_section(summary: pd.DataFrame):
  """Write the Typst multi-mode summary table and figure section."""
  rows = []
  for _, r in summary.iterrows():
    rows.extend(
      [
        f"[{r['title']}]",
        f"[{r['status']}]",
        f"[{int(r['n_stars']) if np.isfinite(r['n_stars']) else 0}]",
        f"[{int(r['n_good']) if np.isfinite(r['n_good']) else 0}]",
        f"[{int(r['n_caution']) if np.isfinite(r['n_caution']) else 0}]",
        f"[{int(r['n_poor']) if np.isfinite(r['n_poor']) else 0}]",
        f"[{(100.0 * float(r['median_sigma_P'])):.2f}]"
        if np.isfinite(r["median_sigma_P"])
        else "[N/A]",
        f"[{float(r['median_reduced_chi2']):.2f}]"
        if np.isfinite(r["median_reduced_chi2"])
        else "[N/A]",
      ]
    )

  section = "\n".join(
    [
      "= Multi-Mode Analysis (Long/Short, Auto/Manual)",
      "",
      "To make the final conclusions robust, the same polarimetric workflow is run in four configurations: manual-long, auto-long, auto-short, and manual-short. Manual-short is included as soon as short-exposure labels are finalized.",
      "",
      "#table(",
      "  columns: 8,",
      "  align: center,",
      "  inset: 5pt,",
      "  stroke: 0.4pt,",
      "  [Mode], [Status], [N stars], [good], [caution], [poor], [median sigma_P (%)], [median chi2_red],",
      f"  {', '.join(rows)}",
      ")",
      "",
      "#figure(",
      '  image("../../visualizations/modes/mode_comparison_metrics.png", width: 88%),',
      "  caption: [Comparison of quality-flag yield and uncertainty/fit metrics across long/short and auto/manual workflows.]",
      ")",
      "",
      "This section ensures that the reported polarization behavior is not an artifact of a single processing choice. Agreement across modes strengthens confidence; disagreement isolates where manual validation is scientifically necessary.",
    ]
  )

  out_path = Path("reports/generated/multi_mode_section.typ")
  out_path.parent.mkdir(parents=True, exist_ok=True)
  out_path.write_text(section)


def main():
  """Run all four manual/auto long/short modes and write comparison outputs."""
  summary_rows = []

  for spec in MODE_SPECS:
    mode_key = spec["mode_key"]
    labels_path = resolve_labels_path(spec["manual_labels"])

    if mode_key == "manual_short" and labels_path is None:
      summary_rows.append(
        {
          "mode_key": mode_key,
          "title": spec["title"],
          "status": "pending_manual_labels",
          "n_stars": np.nan,
          "n_good": np.nan,
          "n_caution": np.nan,
          "n_poor": np.nan,
          "median_sigma_P": np.nan,
          "median_sigma_theta_deg": np.nan,
          "median_reduced_chi2": np.nan,
          "manual_labels_path": "tables/manual_pair_labels_short.csv",
        }
      )
      continue

    diagnostics, _, out_table_dir, out_vis_dir = run_mode(spec)
    summary_rows.append(
      summarize_mode(mode_key, spec["title"], diagnostics, labels_path)
    )
    print(f"Completed {mode_key}: tables={out_table_dir}, visualizations={out_vis_dir}")

  summary = pd.DataFrame(summary_rows)
  Path("tables").mkdir(parents=True, exist_ok=True)
  summary.to_csv("tables/multi_mode_summary.csv", index=False)

  make_comparison_figures(summary)
  write_report_section(summary)

  print("Saved: tables/multi_mode_summary.csv")
  print("Saved: visualizations/modes/mode_comparison_metrics.png")
  print("Saved: reports/generated/multi_mode_section.typ")


if __name__ == "__main__":
  main()
