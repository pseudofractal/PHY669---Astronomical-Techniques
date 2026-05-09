import numpy as np
import pandas as pd
from scipy.ndimage import shift
from skimage.registration import phase_cross_correlation


def _compute_phase_shift(reference_image, moving_image, upsample_factor):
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
  width = image.shape[1]
  window_width = int(round(width * float(fraction)))
  window_width = max(8, min(window_width, width))

  if side == "left":
    return image[:, :window_width]

  if side == "right":
    return image[:, width - window_width :]

  raise ValueError(f"Unknown beam window side: {side}")


def _resolve_alignment_settings(alignment_config_or_upsample):
  if hasattr(alignment_config_or_upsample, "upsample_factor"):
    return {
      "upsample_factor": int(alignment_config_or_upsample.upsample_factor),
      "beam_window_fraction": float(
        getattr(alignment_config_or_upsample, "beam_window_fraction", 0.48)
      ),
      "use_beamwise_consensus": bool(
        getattr(alignment_config_or_upsample, "use_beamwise_consensus", True)
      ),
      "shift_gain": float(getattr(alignment_config_or_upsample, "shift_gain", 1.0)),
      "alias_unwrap_enabled": bool(
        getattr(alignment_config_or_upsample, "alias_unwrap_enabled", True)
      ),
      "alias_dx": float(getattr(alignment_config_or_upsample, "alias_dx", 30.3)),
      "alias_dy": float(getattr(alignment_config_or_upsample, "alias_dy", 5.6)),
      "alias_kmax": int(getattr(alignment_config_or_upsample, "alias_kmax", 6)),
    }

  return {
    "upsample_factor": int(alignment_config_or_upsample),
    "beam_window_fraction": 0.48,
    "use_beamwise_consensus": True,
    "shift_gain": 1.0,
    "alias_unwrap_enabled": True,
    "alias_dx": 30.3,
    "alias_dy": 5.6,
    "alias_kmax": 6,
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
  beam_window_fraction=0.48,
  use_beamwise_consensus=True,
  shift_gain=1.0,
  alias_unwrap_enabled=True,
  alias_dx=30.3,
  alias_dy=5.6,
  alias_kmax=6,
):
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


def stack_long_exposures(calibrated_frames, alignment_config_or_upsample):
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
