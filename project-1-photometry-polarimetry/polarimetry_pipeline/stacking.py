"""Long-exposure registration, alias unwrapping, and stacking."""

import numpy as np
import pandas as pd
from scipy.ndimage import shift
from skimage.registration import phase_cross_correlation

DEFAULT_BEAM_WINDOW_FRACTION = 0.48
DEFAULT_USE_BEAMWISE_CONSENSUS = True
DEFAULT_SHIFT_GAIN = 1.0
DEFAULT_ALIAS_UNWRAP_ENABLED = True
DEFAULT_ALIAS_DX_PX = 30.3
DEFAULT_ALIAS_DY_PX = 5.6
DEFAULT_ALIAS_KMAX = 6
MIN_BEAM_WINDOW_WIDTH_PX = 8
ALIGNMENT_TABLE_COLUMNS = (
  "plate",
  "frame_index",
  "shift_y",
  "shift_x",
  "error",
  "diffphase",
  "shift_full_y",
  "shift_full_x",
  "shift_left_y",
  "shift_left_x",
  "shift_right_y",
  "shift_right_x",
  "shift_full_unwrapped_y",
  "shift_full_unwrapped_x",
  "shift_left_unwrapped_y",
  "shift_left_unwrapped_x",
  "shift_right_unwrapped_y",
  "shift_right_unwrapped_x",
  "shift_full_alias_k",
  "shift_left_alias_k",
  "shift_right_alias_k",
  "shift_expected_y",
  "shift_expected_x",
  "shift_consensus_y",
  "shift_consensus_x",
  "shift_gain",
  "n_shift_candidates",
)


def _compute_phase_shift(reference_image, moving_image, upsample_factor):
  """Measure the (y, x) pixel shift between reference and moving images.

  Returns a dict with `shift_y`, `shift_x`, subpixel registration `error`
  and `diffphase` from phase cross-correlation.
  """
  measured_shift, error, diffphase = phase_cross_correlation(
    reference_image,
    moving_image,
    upsample_factor=upsample_factor,
  )
  return {
    "shift_y": float(measured_shift[0]),
    "shift_x": float(measured_shift[1]),
    "error": float(error),
    "diffphase": float(diffphase),
  }


def _beam_window(image, side, fraction):
  """Return the left or right beam strip of `image` spanning `fraction` width.

  Window width is clamped to at least 8 pixels and at most the image width.
  """
  width = image.shape[1]
  window_width = int(round(width * float(fraction)))
  window_width = max(MIN_BEAM_WINDOW_WIDTH_PX, min(window_width, width))

  if side == "left":
    return image[:, :window_width]

  if side == "right":
    return image[:, width - window_width :]

  raise ValueError(f"Unknown beam window side: {side}")


def _resolve_alignment_settings(alignment_config_or_upsample):
  """Normalize an AlignmentConfig-like object or int upsample factor to a dict."""
  if hasattr(alignment_config_or_upsample, "upsample_factor"):
    return {
      "upsample_factor": int(alignment_config_or_upsample.upsample_factor),
      "beam_window_fraction": float(
        getattr(
          alignment_config_or_upsample,
          "beam_window_fraction",
          DEFAULT_BEAM_WINDOW_FRACTION,
        )
      ),
      "use_beamwise_consensus": bool(
        getattr(
          alignment_config_or_upsample,
          "use_beamwise_consensus",
          DEFAULT_USE_BEAMWISE_CONSENSUS,
        )
      ),
      "shift_gain": float(
        getattr(alignment_config_or_upsample, "shift_gain", DEFAULT_SHIFT_GAIN)
      ),
      "alias_unwrap_enabled": bool(
        getattr(
          alignment_config_or_upsample,
          "alias_unwrap_enabled",
          DEFAULT_ALIAS_UNWRAP_ENABLED,
        )
      ),
      "alias_dx": float(
        getattr(alignment_config_or_upsample, "alias_dx", DEFAULT_ALIAS_DX_PX)
      ),
      "alias_dy": float(
        getattr(alignment_config_or_upsample, "alias_dy", DEFAULT_ALIAS_DY_PX)
      ),
      "alias_kmax": int(
        getattr(alignment_config_or_upsample, "alias_kmax", DEFAULT_ALIAS_KMAX)
      ),
    }

  return {
    "upsample_factor": int(alignment_config_or_upsample),
    "beam_window_fraction": DEFAULT_BEAM_WINDOW_FRACTION,
    "use_beamwise_consensus": DEFAULT_USE_BEAMWISE_CONSENSUS,
    "shift_gain": DEFAULT_SHIFT_GAIN,
    "alias_unwrap_enabled": DEFAULT_ALIAS_UNWRAP_ENABLED,
    "alias_dx": DEFAULT_ALIAS_DX_PX,
    "alias_dy": DEFAULT_ALIAS_DY_PX,
    "alias_kmax": DEFAULT_ALIAS_KMAX,
  }


def _unwrap_alias_shift(
  shift_y,
  shift_x,
  expected_shift,
  alias_unwrap_enabled,
  alias_dx,
  alias_dy,
  alias_kmax,
):
  """Choose the alias order k that brings a shift closest to `expected_shift`.

  Candidate shifts are (shift_y - k*alias_dy, shift_x - k*alias_dx) for
  integer k in [-alias_kmax, alias_kmax]. Returns `(shift_y, shift_x, k)`;
  when unwrapping is disabled the input shift is returned with k=0.
  """
  if not alias_unwrap_enabled:
    return float(shift_y), float(shift_x), 0

  expected_y, expected_x = expected_shift
  best_k = 0
  best_y = float(shift_y)
  best_x = float(shift_x)
  best_dist = np.hypot(best_y - expected_y, best_x - expected_x)

  for k in range(-int(alias_kmax), int(alias_kmax) + 1):
    candidate_y = float(shift_y) - float(k) * float(alias_dy)
    candidate_x = float(shift_x) - float(k) * float(alias_dx)
    dist = np.hypot(candidate_y - expected_y, candidate_x - expected_x)
    if dist < best_dist:
      best_dist = dist
      best_k = int(k)
      best_y = candidate_y
      best_x = candidate_x

  return best_y, best_x, best_k


def align_image_to_reference(
  reference_image,
  moving_image,
  upsample_factor,
  expected_shift=(0.0, 0.0),
  beam_window_fraction=DEFAULT_BEAM_WINDOW_FRACTION,
  use_beamwise_consensus=DEFAULT_USE_BEAMWISE_CONSENSUS,
  shift_gain=DEFAULT_SHIFT_GAIN,
  alias_unwrap_enabled=DEFAULT_ALIAS_UNWRAP_ENABLED,
  alias_dx=DEFAULT_ALIAS_DX_PX,
  alias_dy=DEFAULT_ALIAS_DY_PX,
  alias_kmax=DEFAULT_ALIAS_KMAX,
):
  """Align `moving_image` to `reference_image` using phase correlation.

  Full-frame and (optionally) left/right beam-window shifts are unwrapped
  around `expected_shift` (pixels, (y, x)), combined by a per-axis median of
  finite candidates, scaled by `shift_gain`, and applied with cubic spline
  interpolation. Returns the aligned image plus shift diagnostics.
  """
  full_shift = _compute_phase_shift(reference_image, moving_image, upsample_factor)

  left_shift = {"shift_y": np.nan, "shift_x": np.nan}
  right_shift = {"shift_y": np.nan, "shift_x": np.nan}

  full_unwrapped = _unwrap_alias_shift(
    full_shift["shift_y"],
    full_shift["shift_x"],
    expected_shift,
    alias_unwrap_enabled,
    alias_dx,
    alias_dy,
    alias_kmax,
  )
  candidates = [[full_unwrapped[0], full_unwrapped[1]]]

  if use_beamwise_consensus:
    ref_left = _beam_window(reference_image, "left", beam_window_fraction)
    mov_left = _beam_window(moving_image, "left", beam_window_fraction)
    ref_right = _beam_window(reference_image, "right", beam_window_fraction)
    mov_right = _beam_window(moving_image, "right", beam_window_fraction)

    left_shift = _compute_phase_shift(ref_left, mov_left, upsample_factor)
    right_shift = _compute_phase_shift(ref_right, mov_right, upsample_factor)

    left_unwrapped = _unwrap_alias_shift(
      left_shift["shift_y"],
      left_shift["shift_x"],
      expected_shift,
      alias_unwrap_enabled,
      alias_dx,
      alias_dy,
      alias_kmax,
    )
    right_unwrapped = _unwrap_alias_shift(
      right_shift["shift_y"],
      right_shift["shift_x"],
      expected_shift,
      alias_unwrap_enabled,
      alias_dx,
      alias_dy,
      alias_kmax,
    )

    candidates.append([left_unwrapped[0], left_unwrapped[1]])
    candidates.append([right_unwrapped[0], right_unwrapped[1]])
  else:
    left_unwrapped = (np.nan, np.nan, 0)
    right_unwrapped = (np.nan, np.nan, 0)

  candidate_array = np.asarray(candidates, dtype=float)
  finite_rows = np.all(np.isfinite(candidate_array), axis=1)

  if np.any(finite_rows):
    consensus_shift = np.median(candidate_array[finite_rows], axis=0)
  else:
    consensus_shift = np.array([full_shift["shift_y"], full_shift["shift_x"]])

  applied_shift = float(shift_gain) * consensus_shift

  aligned_image = shift(
    moving_image,
    shift=applied_shift,
    order=3,
    mode="constant",
    cval=0.0,
  )

  return {
    "aligned_image": aligned_image,
    "shift_y": float(applied_shift[0]),
    "shift_x": float(applied_shift[1]),
    "error": float(full_shift["error"]),
    "diffphase": float(full_shift["diffphase"]),
    "shift_full_y": float(full_shift["shift_y"]),
    "shift_full_x": float(full_shift["shift_x"]),
    "shift_left_y": float(left_shift["shift_y"]),
    "shift_left_x": float(left_shift["shift_x"]),
    "shift_right_y": float(right_shift["shift_y"]),
    "shift_right_x": float(right_shift["shift_x"]),
    "shift_full_unwrapped_y": float(full_unwrapped[0]),
    "shift_full_unwrapped_x": float(full_unwrapped[1]),
    "shift_left_unwrapped_y": float(left_unwrapped[0]),
    "shift_left_unwrapped_x": float(left_unwrapped[1]),
    "shift_right_unwrapped_y": float(right_unwrapped[0]),
    "shift_right_unwrapped_x": float(right_unwrapped[1]),
    "shift_full_alias_k": int(full_unwrapped[2]),
    "shift_left_alias_k": int(left_unwrapped[2]),
    "shift_right_alias_k": int(right_unwrapped[2]),
    "shift_expected_y": float(expected_shift[0]),
    "shift_expected_x": float(expected_shift[1]),
    "shift_consensus_y": float(consensus_shift[0]),
    "shift_consensus_x": float(consensus_shift[1]),
    "shift_gain": float(shift_gain),
    "n_shift_candidates": int(np.sum(finite_rows)),
  }


def stack_long_exposures(
  calibrated_frames, alignment_config_or_upsample, exposure_mode="long"
):
  """Register and sum long exposures per plate.

  The first long frame of each plate is the reference. Each subsequent frame
  is aligned to it using the previous frame's applied shift as the expected
  shift for alias unwrapping. Returns per-plate dicts with reference image,
  aligned images, summed `long_stacked` image, `short_image` and the
  alignment table. In ``short`` mode, plates without long frames fall back to
  their short image for registration with an empty alignment table. Raises
  ValueError if a plate has no usable frames for the requested mode.
  """
  exposure_mode = str(exposure_mode).lower()
  if exposure_mode not in {"long", "short"}:
    raise ValueError(f"Unsupported exposure_mode: {exposure_mode}")

  settings = _resolve_alignment_settings(alignment_config_or_upsample)
  upsample_factor = settings["upsample_factor"]
  beam_window_fraction = settings["beam_window_fraction"]
  use_beamwise_consensus = settings["use_beamwise_consensus"]
  shift_gain = settings["shift_gain"]
  alias_unwrap_enabled = settings["alias_unwrap_enabled"]
  alias_dx = settings["alias_dx"]
  alias_dy = settings["alias_dy"]
  alias_kmax = settings["alias_kmax"]

  stacked_products = {}

  for plate_name, plate_frames in calibrated_frames.items():
    long_frames = plate_frames["long"]

    if len(long_frames) == 0:
      short_image = plate_frames.get("short")
      if exposure_mode == "short" and short_image is not None:
        stacked_products[plate_name] = {
          "reference_image": None,
          "aligned_images": [],
          "long_stacked": None,
          "short_image": short_image,
          "alignment_table": pd.DataFrame(columns=ALIGNMENT_TABLE_COLUMNS),
        }
        continue
      raise ValueError(f"No long exposures found for {plate_name}")

    reference_image = long_frames[0]
    aligned_images = [reference_image]

    alignment_rows = [
      {
        "plate": plate_name,
        "frame_index": 0,
        "shift_y": 0.0,
        "shift_x": 0.0,
        "error": 0.0,
        "diffphase": 0.0,
        "shift_full_y": 0.0,
        "shift_full_x": 0.0,
        "shift_left_y": np.nan,
        "shift_left_x": np.nan,
        "shift_right_y": np.nan,
        "shift_right_x": np.nan,
        "shift_full_unwrapped_y": 0.0,
        "shift_full_unwrapped_x": 0.0,
        "shift_left_unwrapped_y": np.nan,
        "shift_left_unwrapped_x": np.nan,
        "shift_right_unwrapped_y": np.nan,
        "shift_right_unwrapped_x": np.nan,
        "shift_full_alias_k": 0,
        "shift_left_alias_k": 0,
        "shift_right_alias_k": 0,
        "shift_expected_y": 0.0,
        "shift_expected_x": 0.0,
        "shift_consensus_y": 0.0,
        "shift_consensus_x": 0.0,
        "shift_gain": float(shift_gain),
        "n_shift_candidates": 1,
      }
    ]

    expected_shift = np.array([0.0, 0.0], dtype=float)

    for frame_index in range(1, len(long_frames)):
      alignment = align_image_to_reference(
        reference_image,
        long_frames[frame_index],
        upsample_factor,
        expected_shift=expected_shift,
        beam_window_fraction=beam_window_fraction,
        use_beamwise_consensus=use_beamwise_consensus,
        shift_gain=shift_gain,
        alias_unwrap_enabled=alias_unwrap_enabled,
        alias_dx=alias_dx,
        alias_dy=alias_dy,
        alias_kmax=alias_kmax,
      )

      aligned_images.append(alignment["aligned_image"])
      alignment_rows.append(
        {
          "plate": plate_name,
          "frame_index": frame_index,
          "shift_y": alignment["shift_y"],
          "shift_x": alignment["shift_x"],
          "error": alignment["error"],
          "diffphase": alignment["diffphase"],
          "shift_full_y": alignment["shift_full_y"],
          "shift_full_x": alignment["shift_full_x"],
          "shift_left_y": alignment["shift_left_y"],
          "shift_left_x": alignment["shift_left_x"],
          "shift_right_y": alignment["shift_right_y"],
          "shift_right_x": alignment["shift_right_x"],
          "shift_full_unwrapped_y": alignment["shift_full_unwrapped_y"],
          "shift_full_unwrapped_x": alignment["shift_full_unwrapped_x"],
          "shift_left_unwrapped_y": alignment["shift_left_unwrapped_y"],
          "shift_left_unwrapped_x": alignment["shift_left_unwrapped_x"],
          "shift_right_unwrapped_y": alignment["shift_right_unwrapped_y"],
          "shift_right_unwrapped_x": alignment["shift_right_unwrapped_x"],
          "shift_full_alias_k": alignment["shift_full_alias_k"],
          "shift_left_alias_k": alignment["shift_left_alias_k"],
          "shift_right_alias_k": alignment["shift_right_alias_k"],
          "shift_expected_y": alignment["shift_expected_y"],
          "shift_expected_x": alignment["shift_expected_x"],
          "shift_consensus_y": alignment["shift_consensus_y"],
          "shift_consensus_x": alignment["shift_consensus_x"],
          "shift_gain": alignment["shift_gain"],
          "n_shift_candidates": alignment["n_shift_candidates"],
        }
      )

      expected_shift = np.array(
        [alignment["shift_y"], alignment["shift_x"]], dtype=float
      )

    stacked_products[plate_name] = {
      "reference_image": reference_image,
      "aligned_images": aligned_images,
      "long_stacked": np.sum(np.stack(aligned_images, axis=0), axis=0),
      "short_image": plate_frames["short"],
      "alignment_table": pd.DataFrame(alignment_rows),
    }

  return stacked_products
