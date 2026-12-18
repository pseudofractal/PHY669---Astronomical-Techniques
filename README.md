# PHY 669 — Astronomical Techniques

Projects, reports, and analysis code for **PHY 669: Astronomical Techniques** (Spring 2026, IISER Mohali).

Each project directory contains the analysis scripts, a Typst report, figures, and summary tables. The repository is managed with [Nix](https://nixos.org/) for the toolchain and [uv](https://docs.astral.sh/uv/) for Python dependencies.

## Projects

| Project | Topic | Report |
| --- | --- | --- |
| [project-1-photometry-polarimetry](project-1-photometry-polarimetry) | Imaging polarimetry of CepA6 with manual and automatic E/O beam pairing | [report.pdf](project-1-photometry-polarimetry/report.pdf) |
| [project-2-spectroscopy](project-2-spectroscopy) | Galaxy spectroscopy, redshift estimation, and the Hubble constant | [report.pdf](project-2-spectroscopy/report.pdf) |
| [project-3-distances-to-clusters](project-3-distances-to-clusters) | Distance ladder for IC 4725 (M25) using Gaia astrometry, isochrones, Hyades, and U Sgr | [report.pdf](project-3-distances-to-clusters/report.pdf) |
| [project-4-differential-photometry](project-4-differential-photometry) | Calibration and differential photometry of BL Lacertae | [report.pdf](project-4-differential-photometry/report.pdf) |
| [project-5-extraction-of-column-density](project-5-extraction-of-column-density) | Dust temperature and column density of Sh2-104 from Herschel data | [report.pdf](project-5-extraction-of-column-density/report.pdf) |
| [presentation](presentation) | Seminar presentation: *Gas-Lighting the Universe!* | [script.pdf](presentation/script.pdf) |

## Environment

The development environment provides Python 3.13, `uv`, `ruff`, `typst`, and the Libertinus font:

```bash
nix develop
uv sync --locked
```

`uv` builds `.venv` against Nix's Python and installs all dependencies from `uv.lock`. Run tools inside the venv with `uv run ...`.

Without Nix, any Python ≥ 3.13 with `uv` works:

```bash
uv sync --locked
```

## Running

Run a pipeline from its project directory so relative data/output paths resolve as expected:

```bash
cd project-2-spectroscopy
uv run python main.py
```

| Project | Command |
| --- | --- |
| 1 | `cd project-1-photometry-polarimetry && uv run python main.py` (or `uv run python run_all_analyses.py`) |
| 2 | `cd project-2-spectroscopy && uv run python main.py` |
| 3 | `cd project-3-distances-to-clusters && uv run python analysis/ic4725_m25_distance_analysis.py` |
| 4 | `cd project-4-differential-photometry && uv run python main.py` |
| 5 | `cd project-5-extraction-of-column-density && uv run python pipeline.py` |

Reports are Typst documents and can be rebuilt from their project directory:

```bash
typst compile report.typ
```

For project 1, compile with the project root so relative figure paths resolve: `cd project-1-photometry-polarimetry && typst compile --root . reports/report.typ`.

## Data

Raw and intermediate data are kept out of Git when they are large or third-party course material (see `.gitignore`). Small inputs required to reproduce projects 2, 3, and 5 are tracked. Project 4 expects its raw nightly FITS data under `project-4-differential-photometry/data/<yyyymmdd>/{bias,dark,flat,light}/`, and project 1 expects bias and science frames under `project-1-photometry-polarimetry/data/`. Project-1 scripts use `tables/manual_pair_labels.csv` and `tables/manual_pair_labels_short.csv` for manual beam labels; the derived cache directories are generated locally and ignored.

## Formatting

Python formatting and linting use Ruff with the configuration in `pyproject.toml`:

```bash
ruff format .
ruff check .
```

Nix code can be formatted with `nix fmt`.
