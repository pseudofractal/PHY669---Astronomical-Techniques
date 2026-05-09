from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DetectionConfig:
  fwhm: float = 1.0
  threshold_sigma: float = 2.0
  sigma_clip: float = 3.0
  edge_margin: float = 20.0


@dataclass(frozen=True)
class PhotometryConfig:
  aperture_radius: float = 4.5
  annulus_r_in: float = 6.0
  annulus_r_out: float = 8.0
  min_beam_snr: float = 3.0
  max_component_match_distance: float = 4.0
  use_local_background_plane: bool = False
  background_plane_clip_sigma: float = 3.0


@dataclass(frozen=True)
class PairingConfig:
  min_separation: float = 6.0
  max_separation: float = 40.0
  max_vertical_offset: float = 15.0
  max_width_ratio: float = 1.5
  require_positive_dx: bool = True


@dataclass(frozen=True)
class AlignmentConfig:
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
  crop_half_size: int = 40
  overlay_crop_size: int = 30


@dataclass(frozen=True)
class PathConfig:
  project_root: Path = Path(".")
  data_directory: Path = Path("data/primary")
  bias_directory: Path = Path("data/bias")
  visualization_directory: Path = Path("visualizations")
  table_directory: Path = Path("tables")
