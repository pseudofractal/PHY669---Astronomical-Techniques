"""Configuration dataclasses for the polarimetry pipeline.

All pixel-valued parameters are in image pixels; angles are in degrees.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DetectionConfig:
  """Source-detection parameters for DAOStarFinder on stacked images.

  `fwhm` is the expected stellar FWHM in pixels, `threshold_sigma` is the
  detection threshold in background standard deviations, `sigma_clip` is the
  clipping threshold for background statistics, and `edge_margin` excludes
  sources within that many pixels of the image border.
  """

  fwhm: float = 1.0
  threshold_sigma: float = 2.0
  sigma_clip: float = 3.0
  edge_margin: float = 20.0


@dataclass(frozen=True)
class PhotometryConfig:
  """Aperture-photometry and quality-selection parameters.

  `aperture_radius`, `annulus_r_in`, `annulus_r_out` and
  `max_component_match_distance` are in pixels. `min_beam_snr` is the minimum
  per-beam signal-to-noise ratio, and `background_plane_clip_sigma` is the
  sigma-clipping threshold used when fitting a local background plane.
  """

  aperture_radius: float = 4.5
  annulus_r_in: float = 6.0
  annulus_r_out: float = 8.0
  min_beam_snr: float = 3.0
  max_component_match_distance: float = 4.0
  use_local_background_plane: bool = False
  background_plane_clip_sigma: float = 3.0


@dataclass(frozen=True)
class PairingConfig:
  """Geometric acceptance limits for candidate E/O pair formation.

  Separations and vertical offsets are in pixels; `max_width_ratio` limits the
  FWHM ratio between the two components, and `require_positive_dx` requires O
  to lie to the right of E in image x coordinates.
  """

  min_separation: float = 6.0
  max_separation: float = 40.0
  max_vertical_offset: float = 15.0
  max_width_ratio: float = 1.5
  require_positive_dx: bool = True


@dataclass(frozen=True)
class AlignmentConfig:
  """Frame-to-frame registration and alias-unwrapping parameters.

  `upsample_factor` is the phase-correlation subpixel upsampling factor;
  `beam_window_fraction` sets the left/right beam window width as a fraction
  of image width. Alias-unwrapping assumes shifts repeat with offsets
  `alias_dx`/`alias_dy` in pixels for integer orders up to `alias_kmax`.
  """

  upsample_factor: int = 20
  beam_window_fraction: float = 0.48
  use_beamwise_consensus: bool = True
  shift_gain: float = 1.0
  alias_unwrap_enabled: bool = True
  alias_dx: float = 30.3
  alias_dy: float = 5.6
  alias_kmax: int = 6


@dataclass(frozen=True)
class PlotConfig:
  """Crop sizes (pixels) for pair cutouts and star overlay plots."""

  crop_half_size: int = 40
  overlay_crop_size: int = 30


@dataclass(frozen=True)
class PathConfig:
  """Input/output directory layout relative to the working directory."""

  project_root: Path = Path(".")
  data_directory: Path = Path("data/primary")
  bias_directory: Path = Path("data/bias")
  visualization_directory: Path = Path("visualizations")
  table_directory: Path = Path("tables")
