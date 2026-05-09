from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.visualization import ImageNormalize, LinearStretch, ZScaleInterval
from photutils.aperture import CircularAnnulus, CircularAperture


def save_current_figure(path: Path):
  path.parent.mkdir(parents=True, exist_ok=True)
  plt.tight_layout()
  plt.savefig(path, dpi=200, bbox_inches="tight")
  plt.close()


def make_image_normalization(image):
  return ImageNormalize(
    image,
    interval=ZScaleInterval(),
    stretch=LinearStretch(),
  )


def show_and_save_image(image, title, output_path: Path, figsize=(6, 6)):
  norm = make_image_normalization(image)

  plt.figure(figsize=figsize)
  plt.imshow(image, origin="lower", cmap="gray", norm=norm)
  plt.title(title)
  plt.xticks([])
  plt.yticks([])

  save_current_figure(output_path)


def crop_image_around_points(image, points, crop_half_size):
  x_values = [point[0] for point in points]
  y_values = [point[1] for point in points]

  center_x = int(round(np.mean(x_values)))
  center_y = int(round(np.mean(y_values)))

  x_min = max(0, center_x - crop_half_size)
  x_max = min(image.shape[1], center_x + crop_half_size + 1)
  y_min = max(0, center_y - crop_half_size)
  y_max = min(image.shape[0], center_y + crop_half_size + 1)

  crop = image[y_min:y_max, x_min:x_max]

  return {
    "crop": crop,
    "x_min": x_min,
    "x_max": x_max,
    "y_min": y_min,
    "y_max": y_max,
  }


def plot_detected_sources(image, source_table, output_path: Path, max_sources=100):
  norm = make_image_normalization(image)

  plt.figure(figsize=(8, 8))
  plt.imshow(image, origin="lower", cmap="gray", norm=norm)

  table_to_plot = source_table.head(max_sources)

  if len(table_to_plot) > 0:
    plt.scatter(
      table_to_plot["xcentroid"],
      table_to_plot["ycentroid"],
      s=50,
      facecolors="none",
      edgecolors="cyan",
    )

    for _, row in table_to_plot.iterrows():
      plt.text(
        row["xcentroid"] + 4,
        row["ycentroid"] + 4,
        str(int(row["source_id"])),
        color="yellow",
        fontsize=8,
      )

  plt.title("Detected Sources")
  plt.xticks([])
  plt.yticks([])

  save_current_figure(output_path)


def plot_all_pairs(image, pair_table, output_path: Path, photometry_config=None):
  norm = make_image_normalization(image)

  plt.figure(figsize=(10, 10))
  plt.imshow(image, origin="lower", cmap="gray", norm=norm)

  if len(pair_table) > 0:
    for _, row in pair_table.iterrows():
      e_x = float(row["E_centroid_x"])
      e_y = float(row["E_centroid_y"])
      o_x = float(row["O_centroid_x"])
      o_y = float(row["O_centroid_y"])
      pair_id = int(row["pair_id"])

      plt.plot([e_x, o_x], [e_y, o_y], color="yellow", lw=1.0, alpha=0.9)

      plt.scatter([e_x], [e_y], c="cyan", s=35)
      plt.scatter([o_x], [o_y], c="red", s=35)

      plt.text(
        0.5 * (e_x + o_x) + 4,
        0.5 * (e_y + o_y) + 4,
        str(pair_id),
        color="yellow",
        fontsize=8,
      )

      if photometry_config is not None:
        e_aperture = CircularAperture([(e_x, e_y)], r=photometry_config.aperture_radius)
        e_annulus = CircularAnnulus(
          [(e_x, e_y)],
          r_in=photometry_config.annulus_r_in,
          r_out=photometry_config.annulus_r_out,
        )

        o_aperture = CircularAperture([(o_x, o_y)], r=photometry_config.aperture_radius)
        o_annulus = CircularAnnulus(
          [(o_x, o_y)],
          r_in=photometry_config.annulus_r_in,
          r_out=photometry_config.annulus_r_out,
        )

        e_aperture.plot(color="cyan", lw=1.0)
        e_annulus.plot(color="cyan", lw=0.8)

        o_aperture.plot(color="red", lw=1.0)
        o_annulus.plot(color="red", lw=0.8)

  plt.title("All O/E Star Pairs")
  plt.xticks([])
  plt.yticks([])

  save_current_figure(output_path)


def plot_pair_cutout(
  image,
  pair_table,
  output_path: Path,
  photometry_config,
  crop_half_size,
  pair_id=None,
  row_index=None,
):
  if len(pair_table) == 0:
    return

  if row_index is not None:
    row = pair_table.iloc[row_index]
  elif pair_id is not None:
    selected = pair_table[pair_table["pair_id"] == pair_id]
    if len(selected) == 0:
      return
    row = selected.iloc[0]
  else:
    row = pair_table.iloc[0]

  e_position = (float(row["E_centroid_x"]), float(row["E_centroid_y"]))
  o_position = (float(row["O_centroid_x"]), float(row["O_centroid_y"]))

  crop_info = crop_image_around_points(
    image,
    [e_position, o_position],
    crop_half_size,
  )

  crop = crop_info["crop"]
  x_min = crop_info["x_min"]
  y_min = crop_info["y_min"]

  e_crop = (e_position[0] - x_min, e_position[1] - y_min)
  o_crop = (o_position[0] - x_min, o_position[1] - y_min)

  norm = make_image_normalization(crop)

  plt.figure(figsize=(7, 7))
  plt.imshow(crop, origin="lower", cmap="gray", norm=norm)

  e_aperture = CircularAperture([e_crop], r=photometry_config.aperture_radius)
  e_annulus = CircularAnnulus(
    [e_crop],
    r_in=photometry_config.annulus_r_in,
    r_out=photometry_config.annulus_r_out,
  )

  o_aperture = CircularAperture([o_crop], r=photometry_config.aperture_radius)
  o_annulus = CircularAnnulus(
    [o_crop],
    r_in=photometry_config.annulus_r_in,
    r_out=photometry_config.annulus_r_out,
  )

  e_aperture.plot(color="cyan", lw=1.5)
  e_annulus.plot(color="cyan", lw=1.0)

  o_aperture.plot(color="red", lw=1.5)
  o_annulus.plot(color="red", lw=1.0)

  plt.scatter([e_crop[0]], [e_crop[1]], c="cyan", s=40)
  plt.scatter([o_crop[0]], [o_crop[1]], c="red", s=40)

  plt.title(f"Pair {int(row['pair_id'])}   E: cyan   O: red")
  plt.xticks([])
  plt.yticks([])

  save_current_figure(output_path)


def plot_star_overlay(
  long_exposure_images, source_table, output_path: Path, crop_size, source_id=None
):
  if len(long_exposure_images) < 3:
    return

  if len(source_table) == 0:
    return

  if source_id is None:
    row = source_table.iloc[0]
  else:
    selected = source_table[source_table["source_id"] == source_id]
    if len(selected) == 0:
      return
    row = selected.iloc[0]

  center_x = int(round(float(row["xcentroid"])))
  center_y = int(round(float(row["ycentroid"])))

  x_min = max(0, center_x - crop_size)
  x_max = min(long_exposure_images[0].shape[1], center_x + crop_size)
  y_min = max(0, center_y - crop_size)
  y_max = min(long_exposure_images[0].shape[0], center_y + crop_size)

  cropped_regions = [image[y_min:y_max, x_min:x_max] for image in long_exposure_images]

  def normalize_region(region):
    low = np.percentile(region, 5)
    high = np.percentile(region, 99.7)
    clipped = np.clip(region, low, high)
    return (clipped - low) / (high - low + 1e-12)

  normalized = [normalize_region(region) for region in cropped_regions]

  rgb = np.zeros((normalized[0].shape[0], normalized[0].shape[1], 3), dtype=float)

  rgb[:, :, 0] = np.clip(
    normalized[0] + (normalized[3] if len(normalized) > 3 else 0), 0, 1
  )
  rgb[:, :, 1] = np.clip(
    normalized[1] + (normalized[4] if len(normalized) > 4 else 0), 0, 1
  )
  rgb[:, :, 2] = np.clip(normalized[2], 0, 1)

  color_names = ["red", "lime", "blue", "yellow", "magenta"]

  plt.figure(figsize=(6, 6))
  plt.imshow(rgb, origin="lower")

  for index_region in range(min(len(normalized), len(color_names))):
    plt.contour(
      normalized[index_region],
      levels=[0.55, 0.7, 0.85],
      colors=color_names[index_region],
      linewidths=1,
    )

  plt.title(f"Overlay around source {int(row['source_id'])}")
  plt.xticks([])
  plt.yticks([])

  save_current_figure(output_path)


def save_current_figure(path: Path):
  path.parent.mkdir(parents=True, exist_ok=True)
  plt.tight_layout()
  plt.savefig(path, dpi=200, bbox_inches="tight")
  plt.close()


def make_image_normalization(image):
  return ImageNormalize(
    image,
    interval=ZScaleInterval(),
    stretch=LinearStretch(),
  )


def show_and_save_image(image, title, output_path: Path, figsize=(6, 6)):
  norm = make_image_normalization(image)

  plt.figure(figsize=figsize)
  plt.imshow(image, origin="lower", cmap="gray", norm=norm)
  plt.title(title)
  plt.xticks([])
  plt.yticks([])

  save_current_figure(output_path)


def crop_image_around_points(image, points, crop_half_size):
  x_values = [point[0] for point in points]
  y_values = [point[1] for point in points]

  center_x = int(round(np.mean(x_values)))
  center_y = int(round(np.mean(y_values)))

  x_min = max(0, center_x - crop_half_size)
  x_max = min(image.shape[1], center_x + crop_half_size + 1)
  y_min = max(0, center_y - crop_half_size)
  y_max = min(image.shape[0], center_y + crop_half_size + 1)

  crop = image[y_min:y_max, x_min:x_max]

  return {
    "crop": crop,
    "x_min": x_min,
    "x_max": x_max,
    "y_min": y_min,
    "y_max": y_max,
  }


def plot_detected_sources(image, source_table, output_path: Path, max_sources=100):
  norm = make_image_normalization(image)

  plt.figure(figsize=(8, 8))
  plt.imshow(image, origin="lower", cmap="gray", norm=norm)

  table_to_plot = source_table.head(max_sources)

  if len(table_to_plot) > 0:
    plt.scatter(
      table_to_plot["xcentroid"],
      table_to_plot["ycentroid"],
      s=50,
      facecolors="none",
      edgecolors="cyan",
    )

    for _, row in table_to_plot.iterrows():
      plt.text(
        row["xcentroid"] + 4,
        row["ycentroid"] + 4,
        str(int(row["source_id"])),
        color="yellow",
        fontsize=8,
      )

  plt.title("Detected Sources")
  plt.xticks([])
  plt.yticks([])

  save_current_figure(output_path)


def plot_pair_cutout(
  image,
  pair_table,
  output_path: Path,
  photometry_config,
  crop_half_size,
  pair_id=None,
  row_index=None,
):
  if len(pair_table) == 0:
    return

  if row_index is not None:
    row = pair_table.iloc[row_index]
  elif pair_id is not None:
    selected = pair_table[pair_table["pair_id"] == pair_id]
    if len(selected) == 0:
      return
    row = selected.iloc[0]
  else:
    row = pair_table.iloc[0]

  e_position = (float(row["E_centroid_x"]), float(row["E_centroid_y"]))
  o_position = (float(row["O_centroid_x"]), float(row["O_centroid_y"]))

  crop_info = crop_image_around_points(
    image,
    [e_position, o_position],
    crop_half_size,
  )

  crop = crop_info["crop"]
  x_min = crop_info["x_min"]
  y_min = crop_info["y_min"]

  e_crop = (e_position[0] - x_min, e_position[1] - y_min)
  o_crop = (o_position[0] - x_min, o_position[1] - y_min)

  norm = make_image_normalization(crop)

  plt.figure(figsize=(7, 7))
  plt.imshow(crop, origin="lower", cmap="gray", norm=norm)

  e_aperture = CircularAperture([e_crop], r=photometry_config.aperture_radius)
  e_annulus = CircularAnnulus(
    [e_crop],
    r_in=photometry_config.annulus_r_in,
    r_out=photometry_config.annulus_r_out,
  )

  o_aperture = CircularAperture([o_crop], r=photometry_config.aperture_radius)
  o_annulus = CircularAnnulus(
    [o_crop],
    r_in=photometry_config.annulus_r_in,
    r_out=photometry_config.annulus_r_out,
  )

  e_aperture.plot(color="cyan", lw=1.5)
  e_annulus.plot(color="cyan", lw=1.0)

  o_aperture.plot(color="red", lw=1.5)
  o_annulus.plot(color="red", lw=1.0)

  plt.scatter([e_crop[0]], [e_crop[1]], c="cyan", s=40)
  plt.scatter([o_crop[0]], [o_crop[1]], c="red", s=40)

  plt.title(f"Pair {int(row['pair_id'])}   E: cyan   O: red")
  plt.xticks([])
  plt.yticks([])

  save_current_figure(output_path)


def plot_star_overlay(
  long_exposure_images, source_table, output_path: Path, crop_size, source_id=None
):
  if len(long_exposure_images) < 3:
    return

  if len(source_table) == 0:
    return

  if source_id is None:
    row = source_table.iloc[0]
  else:
    selected = source_table[source_table["source_id"] == source_id]
    if len(selected) == 0:
      return
    row = selected.iloc[0]

  center_x = int(round(float(row["xcentroid"])))
  center_y = int(round(float(row["ycentroid"])))

  x_min = max(0, center_x - crop_size)
  x_max = min(long_exposure_images[0].shape[1], center_x + crop_size)
  y_min = max(0, center_y - crop_size)
  y_max = min(long_exposure_images[0].shape[0], center_y + crop_size)

  cropped_regions = [image[y_min:y_max, x_min:x_max] for image in long_exposure_images]

  def normalize_region(region):
    low = np.percentile(region, 5)
    high = np.percentile(region, 99.7)
    clipped = np.clip(region, low, high)
    return (clipped - low) / (high - low + 1e-12)

  normalized = [normalize_region(region) for region in cropped_regions]

  rgb = np.zeros((normalized[0].shape[0], normalized[0].shape[1], 3), dtype=float)

  rgb[:, :, 0] = np.clip(
    normalized[0] + (normalized[3] if len(normalized) > 3 else 0), 0, 1
  )
  rgb[:, :, 1] = np.clip(
    normalized[1] + (normalized[4] if len(normalized) > 4 else 0), 0, 1
  )
  rgb[:, :, 2] = np.clip(normalized[2], 0, 1)

  color_names = ["red", "lime", "blue", "yellow", "magenta"]

  plt.figure(figsize=(6, 6))
  plt.imshow(rgb, origin="lower")

  for index_region in range(min(len(normalized), len(color_names))):
    plt.contour(
      normalized[index_region],
      levels=[0.55, 0.7, 0.85],
      colors=color_names[index_region],
      linewidths=1,
    )

  plt.title(f"Overlay around source {int(row['source_id'])}")
  plt.xticks([])
  plt.yticks([])

  save_current_figure(output_path)
