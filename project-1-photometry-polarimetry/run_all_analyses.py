from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys


def run_cmd(cmd: list[str]):
  """Print and run a subprocess command, raising on non-zero exit."""
  print("$", " ".join(cmd))
  subprocess.run(cmd, check=True)


def ensure_manual_inputs(strict: bool):
  """Raise FileNotFoundError for missing label CSVs when `strict` is True."""
  required = [
    Path("tables/manual_pair_labels.csv"),
    Path("tables/manual_pair_labels_short.csv"),
  ]
  missing = [p for p in required if not p.exists()]
  if strict and missing:
    joined = ", ".join(str(p) for p in missing)
    raise FileNotFoundError(
      f"Missing manual label file(s): {joined}. Run the labeler first."
    )


def main():
  """Run all analysis modes and optionally compile the Typst report."""
  parser = ArgumentParser(
    description="Run all 4 polarimetry analyses (manual/auto x long/short) and rebuild report"
  )
  parser.add_argument(
    "--strict-manual",
    action="store_true",
    help="Fail if manual long/short label files are missing",
  )
  parser.add_argument(
    "--skip-report",
    action="store_true",
    help="Run analyses only, do not compile Typst report",
  )
  args = parser.parse_args()

  ensure_manual_inputs(strict=bool(args.strict_manual))

  run_cmd([sys.executable, "multi_mode_analysis.py"])

  if not args.skip_report:
    run_cmd(
      ["typst", "compile", "--root", ".", "reports/report.typ", "reports/report.pdf"]
    )

  print("\nAll analyses complete.")
  print("Summary table: tables/multi_mode_summary.csv")
  print("Mode visuals: visualizations/modes/")
  if not args.skip_report:
    print("Report: reports/report.pdf")


if __name__ == "__main__":
  main()
