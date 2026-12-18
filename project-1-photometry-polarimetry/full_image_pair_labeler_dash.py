"""Interactive Dash labeler for manual E/O component positions."""

from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
import shutil

import dash
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from astropy.visualization import ZScaleInterval
from dash import Input, Output, State, dcc, html

from polarimetry_pipeline.config import (
  AlignmentConfig,
  DetectionConfig,
  PairingConfig,
  PathConfig,
  PhotometryConfig,
  PlotConfig,
)
from polarimetry_pipeline.forced_photometry import (
  PLATE_THETA_DEGREES,
  compute_r_and_sigma_r,
)
from polarimetry_pipeline.pipeline import run_pipeline
from polarimetry_pipeline.sources import measure_source_photometry


CSV_COLUMNS = [
  "exposure_mode",
  "star_id",
  "plate_name",
  "alpha_deg",
  "E_source_id",
  "O_source_id",
  "E_x",
  "E_y",
  "O_x",
  "O_y",
]


def empty_labels():
  """Return an empty label table with the canonical CSV columns."""
  return pd.DataFrame(columns=CSV_COLUMNS)


def load_labels(path: Path):
  """Load a label CSV, adding missing schema columns and defaulting exposure."""
  if not path.exists():
    return empty_labels()
  table = pd.read_csv(path)
  for column in CSV_COLUMNS:
    if column not in table.columns:
      table[column] = "long" if column == "exposure_mode" else np.nan

  if "exposure_mode" in table.columns:
    missing_mode = table["exposure_mode"].isna() | (
      table["exposure_mode"].astype(str).str.strip() == ""
    )
    table.loc[missing_mode, "exposure_mode"] = "long"
  return table[CSV_COLUMNS].copy()


def ensure_label_columns(table):
  """Coerce a label table to the canonical CSV columns and numeric dtypes."""
  out = table.copy()
  for column in CSV_COLUMNS:
    if column not in out.columns:
      out[column] = np.nan

  numeric_columns = ["star_id", "alpha_deg", "E_x", "E_y", "O_x", "O_y"]
  for column in numeric_columns:
    out[column] = pd.to_numeric(out[column], errors="coerce")

  out["plate_name"] = out["plate_name"].astype(str)
  out.loc[out["plate_name"].isin(["nan", "None"]), "plate_name"] = np.nan

  mode_raw = out["exposure_mode"].copy()
  mode_missing = mode_raw.isna() | mode_raw.astype(str).str.strip().isin(
    ["", "nan", "None"]
  )
  out.loc[mode_missing, "exposure_mode"] = "long"
  out["exposure_mode"] = out["exposure_mode"].astype(str)

  return out[CSV_COLUMNS].copy()


def refine_centroid(image, x, y, half_size=4):
  """Refine (x, y) to the positive-weight centroid in a local cutout.

  Returns the original coordinates when the cutout is empty or has no
  positive background-subtracted weight.
  """
  x0 = max(0, int(round(x)) - half_size)
  x1 = min(image.shape[1], int(round(x)) + half_size + 1)
  y0 = max(0, int(round(y)) - half_size)
  y1 = min(image.shape[0], int(round(y)) + half_size + 1)
  cutout = image[y0:y1, x0:x1].astype(float)
  if cutout.size == 0:
    return float(x), float(y)

  background = float(np.median(cutout))
  weights = cutout - background
  weights = np.where(weights > 0, weights, 0)
  total = float(np.sum(weights))
  if total <= 0:
    return float(x), float(y)

  yy, xx = np.indices(weights.shape)
  cx = float(x0 + np.sum(xx * weights) / total)
  cy = float(y0 + np.sum(yy * weights) / total)
  return cx, cy


def upsert_label(labels, exposure_mode, star_id, plate_name, component, x, y):
  """Insert or update one component's pixel coordinates and return sorted labels."""
  table = labels.copy()
  mask = (
    (table["exposure_mode"].astype(str) == str(exposure_mode))
    & (table["star_id"].astype("Int64") == int(star_id))
    & (table["plate_name"].astype(str) == str(plate_name))
  )

  if not mask.any():
    row = {
      "exposure_mode": str(exposure_mode),
      "star_id": int(star_id),
      "plate_name": plate_name,
      "alpha_deg": PLATE_THETA_DEGREES[plate_name],
      "E_source_id": np.nan,
      "O_source_id": np.nan,
      "E_x": np.nan,
      "E_y": np.nan,
      "O_x": np.nan,
      "O_y": np.nan,
    }
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    mask = (
      (table["exposure_mode"].astype(str) == str(exposure_mode))
      & (table["star_id"].astype("Int64") == int(star_id))
      & (table["plate_name"].astype(str) == str(plate_name))
    )

  if component == "E":
    table.loc[mask, "E_x"] = float(x)
    table.loc[mask, "E_y"] = float(y)
  else:
    table.loc[mask, "O_x"] = float(x)
    table.loc[mask, "O_y"] = float(y)

  return table.sort_values(["star_id", "plate_name"]).reset_index(drop=True)


def compute_pair_flux_metrics(image, e_x, e_y, o_x, o_y, photometry_config):
  """Measure E/O apertures and return I_E, I_O, R_alpha and sigma_R_alpha."""
  e_meas = measure_source_photometry(image, float(e_x), float(e_y), photometry_config)
  o_meas = measure_source_photometry(image, float(o_x), float(o_y), photometry_config)
  rvals = compute_r_and_sigma_r(
    e_meas["net_flux"],
    o_meas["net_flux"],
    e_meas["background_counts_in_aperture"],
    o_meas["background_counts_in_aperture"],
  )
  return {
    "I_E": float(rvals["I_E"]),
    "I_O": float(rvals["I_O"]),
    "R_alpha": float(rvals["R_alpha"]) if np.isfinite(rvals["R_alpha"]) else np.nan,
    "sigma_R_alpha": float(rvals["sigma_R_alpha"])
    if np.isfinite(rvals["sigma_R_alpha"])
    else np.nan,
  }


def make_figure(image, plate_name, labels, zscale_contrast):
  """Build the Plotly image figure with E/O markers and pair segments."""
  zinterval = ZScaleInterval(contrast=float(zscale_contrast))
  vmin, vmax = zinterval.get_limits(image)
  vmin = float(vmin)
  vmax = float(vmax)

  fig = px.imshow(
    image,
    origin="lower",
    color_continuous_scale="gray",
    zmin=vmin,
    zmax=vmax,
  )
  fig.update_coloraxes(showscale=False)

  plate_rows = labels[labels["plate_name"] == plate_name].copy()

  e_rows = plate_rows[plate_rows["E_x"].notna() & plate_rows["E_y"].notna()]
  if len(e_rows) > 0:
    fig.add_trace(
      go.Scatter(
        x=e_rows["E_x"],
        y=e_rows["E_y"],
        mode="markers+text",
        marker=dict(color="deepskyblue", size=9),
        text=[f"{int(s)}E" for s in e_rows["star_id"]],
        textposition="top center",
        name="E",
      )
    )

  o_rows = plate_rows[plate_rows["O_x"].notna() & plate_rows["O_y"].notna()]
  if len(o_rows) > 0:
    fig.add_trace(
      go.Scatter(
        x=o_rows["O_x"],
        y=o_rows["O_y"],
        mode="markers+text",
        marker=dict(color="darkorange", size=9),
        text=[f"{int(s)}O" for s in o_rows["star_id"]],
        textposition="top center",
        name="O",
      )
    )

  for _, row in plate_rows.iterrows():
    if (
      pd.notna(row["E_x"])
      and pd.notna(row["E_y"])
      and pd.notna(row["O_x"])
      and pd.notna(row["O_y"])
    ):
      fig.add_trace(
        go.Scatter(
          x=[float(row["E_x"]), float(row["O_x"])],
          y=[float(row["E_y"]), float(row["O_y"])],
          mode="lines",
          line=dict(color="magenta", width=1.5),
          showlegend=False,
          hoverinfo="skip",
        )
      )

  fig.update_layout(
    title=f"{plate_name}: click to set selected component",
    margin=dict(l=0, r=0, t=36, b=0),
    dragmode=False,
    xaxis_title="x",
    yaxis_title="y",
    uirevision="keep",
  )
  fig.update_xaxes(fixedrange=True)
  fig.update_yaxes(fixedrange=True)
  return fig


def main():
  """Run the Dash E/O labeler server and save labels on demand."""
  parser = ArgumentParser(description="Full-image manual E/O labeler with zoom/pan")
  parser.add_argument("--output-csv", type=Path, default=None)
  parser.add_argument(
    "--exposure-mode",
    choices=["long", "short"],
    default="long",
    help="Exposure mode to label",
  )
  parser.add_argument("--port", type=int, default=8780)
  parser.add_argument("--host", type=str, default="127.0.0.1")
  parser.add_argument(
    "--show-existing",
    action="store_true",
    help="Show existing labels from output CSV on startup.",
  )
  args = parser.parse_args()

  if args.output_csv is None:
    args.output_csv = (
      Path("tables/manual_pair_labels.csv")
      if args.exposure_mode == "long"
      else Path("tables/manual_pair_labels_short.csv")
    )

  cache_path = PathConfig(
    visualization_directory=Path("visualizations/_labeler_cache"),
    table_directory=Path("tables/_labeler_cache"),
  )

  results = run_pipeline(
    cache_path,
    DetectionConfig(),
    PhotometryConfig(),
    PairingConfig(),
    AlignmentConfig(),
    PlotConfig(),
    manual_labels_path=None,
    apply_plate_bias=False,
    exposure_mode=args.exposure_mode,
  )
  photometry_config = PhotometryConfig()

  if args.exposure_mode == "long":
    images = {
      plate: products["long_stacked"]
      for plate, products in results["stacked_products"].items()
    }
  else:
    images = {
      plate: products["short_image"]
      for plate, products in results["stacked_products"].items()
      if products.get("short_image", None) is not None
    }
    if len(images) < 4:
      raise ValueError("Missing one or more short-exposure frames")

  plate_options = sorted(images.keys(), key=lambda p: PLATE_THETA_DEGREES[p])

  labels0 = empty_labels()
  backup_path = None
  if args.output_csv.exists():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = args.output_csv.with_name(
      f"{args.output_csv.stem}_backup_{timestamp}{args.output_csv.suffix}"
    )
    shutil.copy2(args.output_csv, backup_path)
    if args.show_existing:
      labels0 = load_labels(args.output_csv)

  app = dash.Dash(__name__)
  app.layout = html.Div(
    [
      html.H3("Full-image E/O Pair Labeler"),
      html.Div(f"Exposure mode: {args.exposure_mode}", style={"fontWeight": "bold"}),
      html.Div(
        (
          f"Existing labels backed up to: {backup_path}"
          if backup_path is not None
          else "No existing label CSV found; starting fresh"
        ),
        style={"marginBottom": "8px", "fontStyle": "italic"},
      ),
      html.Div(
        [
          html.Label("Plate"),
          dcc.Dropdown(
            id="plate",
            options=[{"label": p, "value": p} for p in plate_options],
            value=plate_options[0],
            clearable=False,
            style={"width": "140px"},
          ),
          html.Label("Star ID"),
          dcc.Input(id="star-id", type="number", min=1, step=1, value=1),
          html.Label("Component"),
          dcc.RadioItems(
            id="component",
            options=[{"label": "E", "value": "E"}, {"label": "O", "value": "O"}],
            value="E",
            inline=True,
          ),
          dcc.Checklist(
            id="refine",
            options=[{"label": "Refine centroid", "value": "on"}],
            value=["on"],
            inline=True,
          ),
          html.Label("Refine half-size"),
          dcc.Input(id="refine-size", type="number", min=2, max=12, step=1, value=4),
          html.Label("ZScale contrast"),
          dcc.Slider(
            id="zscale-contrast",
            min=0.05,
            max=1.0,
            step=0.05,
            value=0.25,
            tooltip={"always_visible": False},
          ),
          html.Button("Save CSV", id="save-btn", n_clicks=0),
        ],
        style={
          "display": "grid",
          "gridTemplateColumns": "repeat(4, max-content)",
          "gap": "8px 16px",
          "alignItems": "center",
        },
      ),
      html.Div(
        "Interaction: single-click to place E/O point.",
        style={"marginTop": "6px", "marginBottom": "6px", "fontStyle": "italic"},
      ),
      dcc.Graph(
        id="img",
        style={"height": "90vh", "width": "98vw"},
        config={
          "displayModeBar": False,
          "scrollZoom": False,
          "doubleClick": False,
        },
      ),
      html.Div(id="status"),
      html.H4("Current labels (selected plate)"),
      html.Div(id="table-div"),
      dcc.Store(id="labels-store", data=labels0.to_dict("records")),
    ],
    style={"padding": "4px", "width": "100vw"},
  )

  @app.callback(
    Output("img", "figure"),
    Output("table-div", "children"),
    Input("plate", "value"),
    Input("labels-store", "data"),
    Input("zscale-contrast", "value"),
  )
  def update_view(plate_name, labels_data, zscale_contrast):
    labels = ensure_label_columns(pd.DataFrame(labels_data))
    mode_rows = labels[labels["exposure_mode"].astype(str) == str(args.exposure_mode)]
    fig = make_figure(images[plate_name], plate_name, mode_rows, zscale_contrast)
    plate_rows = (
      mode_rows[mode_rows["plate_name"] == plate_name].copy().sort_values("star_id")
    )
    if len(plate_rows) == 0:
      table = html.Div("No labels yet for this plate")
    else:
      metrics_rows = []
      for _, row in plate_rows.iterrows():
        ie = ""
        io = ""
        rr = ""
        if (
          pd.notna(row["E_x"])
          and pd.notna(row["E_y"])
          and pd.notna(row["O_x"])
          and pd.notna(row["O_y"])
        ):
          metrics = compute_pair_flux_metrics(
            images[plate_name],
            float(row["E_x"]),
            float(row["E_y"]),
            float(row["O_x"]),
            float(row["O_y"]),
            photometry_config,
          )
          ie = f"{metrics['I_E']:.1f}"
          io = f"{metrics['I_O']:.1f}"
          rr = (
            ""
            if not np.isfinite(metrics["R_alpha"])
            else f"{metrics['R_alpha']:.4f}±{metrics['sigma_R_alpha']:.4f}"
          )
        metrics_rows.append((row, ie, io, rr))

      table = html.Table(
        [
          html.Tr(
            [
              html.Th(c)
              for c in ["star_id", "E_x", "E_y", "O_x", "O_y", "I_E", "I_O", "R_alpha"]
            ]
          )
        ]
        + [
          html.Tr(
            [
              html.Td(int(r["star_id"])),
              html.Td("" if pd.isna(r["E_x"]) else f"{float(r['E_x']):.2f}"),
              html.Td("" if pd.isna(r["E_y"]) else f"{float(r['E_y']):.2f}"),
              html.Td("" if pd.isna(r["O_x"]) else f"{float(r['O_x']):.2f}"),
              html.Td("" if pd.isna(r["O_y"]) else f"{float(r['O_y']):.2f}"),
              html.Td(ie),
              html.Td(io),
              html.Td(rr),
            ]
          )
          for r, ie, io, rr in metrics_rows
        ]
      )
    return fig, table

  @app.callback(
    Output("labels-store", "data"),
    Output("status", "children"),
    Input("img", "clickData"),
    State("plate", "value"),
    State("star-id", "value"),
    State("component", "value"),
    State("refine", "value"),
    State("refine-size", "value"),
    State("labels-store", "data"),
    prevent_initial_call=True,
  )
  def handle_click(
    click_data, plate_name, star_id, component, refine_opts, refine_size, labels_data
  ):
    if click_data is None or star_id is None:
      return labels_data, "No click registered"

    x = float(click_data["points"][0]["x"])
    y = float(click_data["points"][0]["y"])
    if "on" in (refine_opts or []):
      x, y = refine_centroid(images[plate_name], x, y, half_size=int(refine_size))

    labels = ensure_label_columns(pd.DataFrame(labels_data))

    labels = upsert_label(
      labels,
      args.exposure_mode,
      int(star_id),
      plate_name,
      component,
      x,
      y,
    )
    msg = (
      f"Set {component} for star {int(star_id)} on {plate_name} to ({x:.2f}, {y:.2f})"
    )

    current = labels[
      (labels["exposure_mode"].astype(str) == str(args.exposure_mode))
      & (labels["star_id"].astype("Int64") == int(star_id))
      & (labels["plate_name"].astype(str) == str(plate_name))
    ]
    if len(current) > 0:
      crow = current.iloc[0]
      if (
        pd.notna(crow["E_x"])
        and pd.notna(crow["E_y"])
        and pd.notna(crow["O_x"])
        and pd.notna(crow["O_y"])
      ):
        metrics = compute_pair_flux_metrics(
          images[plate_name],
          float(crow["E_x"]),
          float(crow["E_y"]),
          float(crow["O_x"]),
          float(crow["O_y"]),
          photometry_config,
        )
        if np.isfinite(metrics["R_alpha"]) and np.isfinite(metrics["sigma_R_alpha"]):
          msg += (
            f" | I_E={metrics['I_E']:.1f}, I_O={metrics['I_O']:.1f}, "
            f"R={metrics['R_alpha']:.4f}±{metrics['sigma_R_alpha']:.4f}"
          )
        else:
          msg += f" | I_E={metrics['I_E']:.1f}, I_O={metrics['I_O']:.1f}, R=invalid"

    return labels.to_dict("records"), msg

  @app.callback(
    Output("status", "children", allow_duplicate=True),
    Input("save-btn", "n_clicks"),
    State("labels-store", "data"),
    prevent_initial_call=True,
  )
  def save_csv(_, labels_data):
    labels = ensure_label_columns(pd.DataFrame(labels_data))
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(args.output_csv, index=False)
    saved_rows = labels[labels["exposure_mode"].astype(str) == str(args.exposure_mode)]
    complete = (
      int(((saved_rows["E_x"].notna()) & (saved_rows["O_x"].notna())).sum())
      if len(saved_rows) > 0
      else 0
    )
    return f"Saved {len(saved_rows)} rows ({complete} complete E/O rows) to {args.output_csv}"

  print(f"Open http://{args.host}:{args.port}")
  app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
  main()
