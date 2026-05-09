from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import ezpadova
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle
import numpy as np
import pandas as pd
from astroquery.gaia import Gaia
from astroquery.vizier import Vizier
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
REPORT_DIR = ROOT / "report"

GAIA_CSV = DATA_DIR / "ic4725_gaia_dr3.csv"
MEMBERSHIP_CSV = DATA_DIR / "ic4725_membership.csv"
SUMMARY_JSON = DATA_DIR / "ic4725_summary.json"
ISOCHRONE_CSV = DATA_DIR / "ic4725_best_isochrone.csv"
DISTANCE_METHODS_CSV = DATA_DIR / "ic4725_distance_methods.csv"
CMD_BOOTSTRAP_CSV = DATA_DIR / "ic4725_cmd_bootstrap.csv"
U_SGR_CSV = DATA_DIR / "u_sgr_summary.csv"
HYADES_CSV = DATA_DIR / "hyades_gaia_reference.csv"
HYADES_RIDGE_CSV = DATA_DIR / "hyades_reference_ridge.csv"
HYADES_FIT_CSV = DATA_DIR / "ic4725_hyades_cmd_fit.csv"

CLUSTER_NAME = "IC 4725 / M25"
CLUSTER_RA = 277.94791666666663
CLUSTER_DEC = -19.23972222222222
QUERY_RADIUS_DEG = 0.5
QUERY_G_LIMIT = 17.5

HYADES_NAME = "Hyades"
HYADES_RA = 66.75
HYADES_DEC = 15.87
HYADES_QUERY_RADIUS_DEG = 9.0
HYADES_QUERY_G_LIMIT = 17.0
HYADES_PARALLAX_MIN = 17.0
HYADES_PARALLAX_MAX = 28.0
HYADES_PMRA_MIN = 70.0
HYADES_PMRA_MAX = 125.0
HYADES_PMDEC_MIN = -55.0
HYADES_PMDEC_MAX = 10.0

U_SGR_NAME = "U Sgr"
U_SGR_SOURCE_ID = 4092905375639902464
U_SGR_PERIOD_DAYS = 6.745241

# Approximate Gaia EDR3 extinction coefficients used for a compact student analysis.
A_G_PER_AV = 0.83627
A_BP_PER_AV = 1.08337
A_RP_PER_AV = 0.63439
E_BPRP_PER_AV = A_BP_PER_AV - A_RP_PER_AV

PW_LAMBDA = 1.9
PW_SLOPE = -3.06
PW_INTERCEPT = -2.96

LIT_SHARED_DM = 9.2
LIT_SHARED_AV = 1.4
LIT_SHARED_AGE_MYR = 85.0
LIT_AUTO_AV = 0.84
LIT_AUTO_AGE_MYR = 110.0
LIT_M25_REVIEW_DISTANCE_PC = 600.0
LIT_M25_REVIEW_AV = 1.62
LIT_M25_REVIEW_AGE_MYR = 94.5

RNG_SEED = 66925
N_DISTANCE_BOOT = 400
N_CMD_BOOT = 160
N_CEPHEID_MC = 8000
N_HYADES_BOOT = 220
GAIA_PARALLAX_SYSTEMATIC_MAS = 0.015
PW_SLOPE_ERR = 0.11
PW_INTERCEPT_ERR = 0.10
HYADES_COLOR_MIN = 0.20
HYADES_COLOR_MAX = 1.35
HYADES_MG_MIN = 1.0
HYADES_MG_MAX = 7.0
HYADES_COLOR_BIN = 0.06


@dataclass
class DistanceResult:
    parallax_mean_mas: float
    parallax_mean_err_mas: float
    parallax_total_err_mas: float
    parallax_distance_pc: float
    parallax_distance_err_pc: float
    parallax_median_mas: float
    parallax_bootstrap_lo_pc: float
    parallax_bootstrap_hi_pc: float
    bj_distance_pc: float
    bj_distance_lo_pc: float
    bj_distance_hi_pc: float
    bj_bootstrap_lo_pc: float
    bj_bootstrap_hi_pc: float


@dataclass
class CepheidResult:
    source_id: int
    period_days: float
    gaia_g_mean_mag: float
    gaia_bp_rp: float
    observed_wg: float
    observed_wg_err: float
    absolute_wg: float
    absolute_wg_err: float
    distance_modulus: float
    distance_modulus_lo: float
    distance_modulus_hi: float
    distance_pc: float
    distance_lo_pc: float
    distance_hi_pc: float
    parallax_mas: float
    parallax_err_mas: float
    pmra_masyr: float
    pmra_err_masyr: float
    pmdec_masyr: float
    pmdec_err_masyr: float
    strict_member: bool
    metric_sigma: float


@dataclass
class IsochroneFit:
    dm: float
    av: float
    logage: float
    age_myr: float
    score: float
    grid_records: list[dict]
    best_isochrone: pd.DataFrame
    dm_lo: float
    dm_hi: float
    av_lo: float
    av_hi: float
    age_lo_myr: float
    age_hi_myr: float
    bootstrap_records: list[dict]


@dataclass
class HyadesFit:
    dm: float
    av: float
    distance_pc: float
    score: float
    delta_color: float
    delta_mag: float
    dm_lo: float
    dm_hi: float
    av_lo: float
    av_hi: float
    distance_lo_pc: float
    distance_hi_pc: float
    n_hyades: int
    n_m25: int
    color0_min: float
    color0_max: float
    mg_min: float
    mg_max: float
    ridge_records: list[dict]
    grid_records: list[dict]
    bootstrap_records: list[dict]


def ensure_dirs() -> None:
    for path in (DATA_DIR, FIG_DIR, REPORT_DIR):
        path.mkdir(parents=True, exist_ok=True)


def query_gaia() -> pd.DataFrame:
    if GAIA_CSV.exists():
        return pd.read_csv(GAIA_CSV)

    Vizier.ROW_LIMIT = -1
    vizier = Vizier(
        columns=[
            "Source", "RA_ICRS", "DE_ICRS", "Plx", "e_Plx", "pmRA", "e_pmRA",
            "pmDE", "e_pmDE", "Gmag", "e_Gmag", "BPmag", "e_BPmag", "RPmag",
            "e_RPmag", "BP-RP", "RUWE", "RV", "e_RV", "AG", "E(BP-RP)"
        ],
        column_filters={"Gmag": f"<{QUERY_G_LIMIT}"},
        row_limit=-1,
    )
    coord = SkyCoord(CLUSTER_RA * u.deg, CLUSTER_DEC * u.deg, frame="icrs")
    tables = vizier.query_region(coord, radius=QUERY_RADIUS_DEG * u.deg, catalog="I/355/gaiadr3")
    table = tables[0]
    df = table.to_pandas().rename(columns={
        "Source": "source_id",
        "RA_ICRS": "ra",
        "DE_ICRS": "dec",
        "Plx": "parallax",
        "e_Plx": "parallax_error",
        "pmRA": "pmra",
        "e_pmRA": "pmra_error",
        "pmDE": "pmdec",
        "e_pmDE": "pmdec_error",
        "Gmag": "phot_g_mean_mag",
        "BPmag": "phot_bp_mean_mag",
        "RPmag": "phot_rp_mean_mag",
        "BP-RP": "bp_rp",
        "RUWE": "ruwe",
        "RV": "radial_velocity",
        "e_RV": "radial_velocity_error",
        "AG": "gaia_ag",
        "E(BP-RP)": "gaia_ebprp",
    })
    df["source_id"] = pd.to_numeric(df["source_id"], errors="coerce").astype("Int64")
    for col in df.columns:
        if col != "source_id":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df.to_csv(GAIA_CSV, index=False)
    return df


def fetch_bailer_jones(source_ids: list[int]) -> pd.DataFrame:
    if not source_ids:
        return pd.DataFrame(columns=[
            "source_id", "r_med_geo", "r_lo_geo", "r_hi_geo",
            "r_med_photogeo", "r_lo_photogeo", "r_hi_photogeo", "bj_flag"
        ])

    chunks = [source_ids[i:i + 200] for i in range(0, len(source_ids), 200)]
    frames = []
    for chunk in chunks:
        ids = ",".join(str(int(x)) for x in chunk)
        query = f"""
        SELECT source_id, r_med_geo, r_lo_geo, r_hi_geo,
               r_med_photogeo, r_lo_photogeo, r_hi_photogeo, flag
        FROM external.gaiaedr3_distance
        WHERE source_id IN ({ids})
        """
        job = Gaia.launch_job(query)
        frame = job.get_results().to_pandas().rename(columns={"flag": "bj_flag"})
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def add_separation(df: pd.DataFrame) -> pd.DataFrame:
    center = SkyCoord(CLUSTER_RA * u.deg, CLUSTER_DEC * u.deg)
    coords = SkyCoord(df["ra"].to_numpy() * u.deg, df["dec"].to_numpy() * u.deg)
    df = df.copy()
    df["sep_deg"] = center.separation(coords).deg
    return df


def quality_filter(df: pd.DataFrame) -> pd.DataFrame:
    mask = (
        np.isfinite(df["parallax"])
        & np.isfinite(df["parallax_error"])
        & np.isfinite(df["pmra"])
        & np.isfinite(df["pmra_error"])
        & np.isfinite(df["pmdec"])
        & np.isfinite(df["pmdec_error"])
        & np.isfinite(df["bp_rp"])
        & np.isfinite(df["phot_g_mean_mag"])
        & np.isfinite(df["ruwe"])
        & (df["ruwe"] < 1.4)
        & (df["parallax_error"] < 0.25)
        & (df["pmra_error"] < 0.5)
        & (df["pmdec_error"] < 0.5)
        & (df["phot_g_mean_mag"] < QUERY_G_LIMIT)
    )
    return df.loc[mask].copy()


def robust_scale(values: np.ndarray) -> np.ndarray:
    med = np.nanmedian(values, axis=0)
    mad = np.nanmedian(np.abs(values - med), axis=0)
    scale = 1.4826 * mad
    scale = np.where(scale <= 0.02, 0.02, scale)
    return med, scale


def percentile_bounds(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    return float(np.nanmedian(values)), float(np.nanpercentile(values, 16)), float(np.nanpercentile(values, 84))


def symmetric_err_from_bounds(center: float, low: float, high: float) -> float:
    return float(0.5 * ((center - low) + (high - center)))


def query_hyades_reference() -> pd.DataFrame:
    if HYADES_CSV.exists():
        cached = pd.read_csv(HYADES_CSV)
        if "single_star_reference" not in cached.columns:
            cached = clean_hyades_reference(cached)
            cached.to_csv(HYADES_CSV, index=False)
        return cached

    query = f"""
    SELECT source_id, ra, dec, parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error,
           phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, bp_rp, ruwe
    FROM gaiadr3.gaia_source
    WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {HYADES_RA}, {HYADES_DEC}, {HYADES_QUERY_RADIUS_DEG})) = 1
      AND phot_g_mean_mag < {HYADES_QUERY_G_LIMIT}
      AND parallax BETWEEN {HYADES_PARALLAX_MIN} AND {HYADES_PARALLAX_MAX}
      AND pmra BETWEEN {HYADES_PMRA_MIN} AND {HYADES_PMRA_MAX}
      AND pmdec BETWEEN {HYADES_PMDEC_MIN} AND {HYADES_PMDEC_MAX}
      AND ruwe < 1.4
    """
    frame = Gaia.launch_job_async(query).get_results().to_pandas()
    frame["source_id"] = pd.to_numeric(frame["source_id"], errors="coerce").astype("Int64")
    for col in frame.columns:
        if col != "source_id":
            frame[col] = pd.to_numeric(frame[col], errors="coerce")

    mask = (
        np.isfinite(frame["parallax"])
        & np.isfinite(frame["parallax_error"])
        & np.isfinite(frame["pmra"])
        & np.isfinite(frame["pmra_error"])
        & np.isfinite(frame["pmdec"])
        & np.isfinite(frame["pmdec_error"])
        & np.isfinite(frame["phot_g_mean_mag"])
        & np.isfinite(frame["bp_rp"])
        & np.isfinite(frame["ruwe"])
        & (frame["ruwe"] < 1.4)
        & (frame["parallax"] > 0)
        & (frame["parallax_error"] > 0)
        & (frame["parallax"] / frame["parallax_error"] > 20)
        & (frame["parallax_error"] < 0.8)
        & (frame["pmra_error"] < 1.5)
        & (frame["pmdec_error"] < 1.5)
    )
    frame = frame.loc[mask].copy()

    center = SkyCoord(HYADES_RA * u.deg, HYADES_DEC * u.deg)
    coords = SkyCoord(frame["ra"].to_numpy() * u.deg, frame["dec"].to_numpy() * u.deg)
    frame["sep_deg"] = center.separation(coords).deg

    arr = frame[["parallax", "pmra", "pmdec"]].to_numpy()
    med0, scale0 = robust_scale(arr)
    metric0 = np.sqrt(np.sum(((arr - med0) / scale0) ** 2, axis=1))
    core = arr[metric0 < 2.8]
    med, scale = robust_scale(core if len(core) > 20 else arr)
    metric = np.sqrt(np.sum(((arr - med) / scale) ** 2, axis=1))

    frame["hyades_metric"] = metric
    frame = frame.loc[frame["hyades_metric"] < 2.6].copy()
    frame["bp_rp_0"] = frame["bp_rp"]
    frame["M_G"] = frame["phot_g_mean_mag"] + 5.0 * np.log10(frame["parallax"]) - 10.0
    frame = frame.loc[
        frame["bp_rp_0"].between(HYADES_COLOR_MIN - 0.10, HYADES_COLOR_MAX + 0.25)
        & frame["M_G"].between(HYADES_MG_MIN - 1.0, HYADES_MG_MAX + 1.5)
    ].copy()
    frame = frame.sort_values(["bp_rp_0", "M_G"]).reset_index(drop=True)
    frame = clean_hyades_reference(frame)
    frame.to_csv(HYADES_CSV, index=False)
    return frame


def build_hyades_ridge(df: pd.DataFrame) -> pd.DataFrame:
    work = df.loc[
        df["bp_rp_0"].between(HYADES_COLOR_MIN, HYADES_COLOR_MAX)
        & df["M_G"].between(HYADES_MG_MIN, HYADES_MG_MAX)
    ].copy()
    bins = np.arange(HYADES_COLOR_MIN, HYADES_COLOR_MAX + HYADES_COLOR_BIN, HYADES_COLOR_BIN)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sub = work[(work["bp_rp_0"] >= lo) & (work["bp_rp_0"] < hi)]
        if len(sub) < 2:
            continue
        rows.append({
            "bp_rp_0": float(sub["bp_rp_0"].median()),
            # A slightly fainter-than-median locus helps reduce unresolved-binary bias.
            "M_G": float(np.nanpercentile(sub["M_G"], 60)),
            "count": int(len(sub)),
        })
    ridge = pd.DataFrame(rows).sort_values("bp_rp_0").reset_index(drop=True)
    ridge["M_G"] = ridge["M_G"].rolling(window=3, center=True, min_periods=1).median()
    ridge.to_csv(HYADES_RIDGE_CSV, index=False)
    return ridge


def clean_hyades_reference(df: pd.DataFrame) -> pd.DataFrame:
    work = df.loc[
        df["bp_rp_0"].between(HYADES_COLOR_MIN, HYADES_COLOR_MAX)
        & df["M_G"].between(HYADES_MG_MIN, HYADES_MG_MAX)
    ].copy().sort_values("bp_rp_0")
    if len(work) < 20:
        return df.copy()

    # Following the spirit of published Hyades single-star sequence work,
    # iteratively clip broad photometric outliers and likely binaries around
    # a smooth CMD relation before constructing the empirical ridge.
    for _ in range(4):
        coeffs = np.polyfit(work["bp_rp_0"], work["M_G"], deg=4)
        pred = np.polyval(coeffs, work["bp_rp_0"])
        resid = work["M_G"] - pred
        keep = (resid > -0.22) & (resid < 0.20)
        if keep.sum() < 20:
            break
        work = work.loc[keep].copy()

    single_ids = set(work["source_id"].astype(int).tolist())
    out = df.copy()
    out["single_star_reference"] = out["source_id"].isin(single_ids)
    return out.loc[out["single_star_reference"]].copy().sort_values(["bp_rp_0", "M_G"]).reset_index(drop=True)


def extract_isochrone_main_sequence(iso: pd.DataFrame) -> pd.DataFrame:
    seq = iso[["Mini", "Gmag", "G_BPmag", "G_RPmag"]].astype(float).copy()
    seq["bp_rp_model_0"] = seq["G_BPmag"] - seq["G_RPmag"]
    seq = seq.loc[
        np.isfinite(seq["bp_rp_model_0"])
        & np.isfinite(seq["Gmag"])
        & seq["bp_rp_model_0"].between(-0.5, 6.5)
        & seq["Gmag"].between(-5.0, 16.0)
    ].copy()
    seq = seq.sort_values("Mini").reset_index(drop=True)
    turn_idx = int(np.nanargmin(seq["bp_rp_model_0"].to_numpy()))
    return seq.iloc[:turn_idx + 1].copy().reset_index(drop=True)


def restrict_isochrone_for_display(
    iso: pd.DataFrame,
    color_min: float,
    color_max: float,
    mag_min: float,
    mag_max: float,
    pad_color: float = 0.20,
    pad_mag: float = 0.75,
) -> pd.DataFrame:
    mask = (
        iso["bp_rp_model"].between(color_min - pad_color, color_max + pad_color)
        & iso["g_model"].between(mag_min - pad_mag, mag_max + pad_mag)
    )
    return iso.loc[mask].copy()


def find_astrometric_seed(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    central = df[(df["sep_deg"] < 0.30) & (df["parallax"] > 0.8) & (df["parallax"] < 2.5)].copy()
    if len(central) < 50:
        central = df[(df["sep_deg"] < 0.40) & (df["parallax"] > 0.5) & (df["parallax"] < 3.0)].copy()

    arr = central[["parallax", "pmra", "pmdec"]].to_numpy()
    med, scale = robust_scale(arr)
    scaled = (arr - med) / scale
    dist2 = np.sum((scaled[:, None, :] - scaled[None, :, :]) ** 2, axis=2)
    counts = (dist2 < 1.25**2).sum(axis=1)
    seed = arr[np.argmax(counts)]
    local_mask = np.sqrt(np.sum(((arr - seed) / scale) ** 2, axis=1)) < 1.5
    centroid = np.nanmedian(arr[local_mask], axis=0)
    sigma = 1.4826 * np.nanmedian(np.abs(arr[local_mask] - centroid), axis=0)
    sigma = np.where(sigma < np.array([0.05, 0.15, 0.15]), np.array([0.05, 0.15, 0.15]), sigma)
    return centroid, sigma


def assign_membership(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    centroid, sigma = find_astrometric_seed(df)
    arr = df[["parallax", "pmra", "pmdec"]].to_numpy()
    metric = np.sqrt(np.sum(((arr - centroid) / sigma) ** 2, axis=1))

    df = df.copy()
    df["astrometric_metric"] = metric
    df["candidate_member"] = metric < 3.2
    df["strict_member_astrometric"] = metric < 2.3

    candidate = df[df["candidate_member"]].copy()
    bins = np.linspace(0.0, QUERY_RADIUS_DEG, 13)
    counts, edges = np.histogram(candidate["sep_deg"], bins=bins)
    areas = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    density = counts / areas
    outer_density = density[-3:]
    background = float(np.median(outer_density))
    background_std = float(np.std(outer_density))

    radius = 0.35
    centers = 0.5 * (edges[:-1] + edges[1:])
    for c, d in zip(centers[2:], density[2:]):
        if d <= background + background_std:
            radius = float(c)
            break

    df["strict_member"] = df["strict_member_astrometric"] & (df["sep_deg"] <= radius)
    df["inner_candidate"] = df["candidate_member"] & (df["sep_deg"] <= radius)

    meta = {
        "centroid_parallax_mas": float(centroid[0]),
        "centroid_pmra_masyr": float(centroid[1]),
        "centroid_pmdec_masyr": float(centroid[2]),
        "sigma_parallax_mas": float(sigma[0]),
        "sigma_pmra_masyr": float(sigma[1]),
        "sigma_pmdec_masyr": float(sigma[2]),
        "cluster_radius_deg": radius,
        "background_surface_density": background,
        "background_surface_density_std": background_std,
        "radial_bin_centers_deg": centers.tolist(),
        "radial_density": density.tolist(),
    }
    return df, meta


def bootstrap_parallax_distance(parallax: np.ndarray, parallax_err: np.ndarray, n_boot: int = N_DISTANCE_BOOT) -> tuple[float, float, float]:
    rng = np.random.default_rng(RNG_SEED)
    n = len(parallax)
    samples = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        p = parallax[idx]
        pe = parallax_err[idx]
        weights = 1.0 / np.square(pe)
        mean_p = np.average(p, weights=weights)
        samples[i] = 1000.0 / mean_p
    return percentile_bounds(samples)


def bootstrap_bj_distance(distance: np.ndarray, n_boot: int = N_DISTANCE_BOOT) -> tuple[float, float, float]:
    rng = np.random.default_rng(RNG_SEED + 1)
    n = len(distance)
    samples = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        samples[i] = np.median(distance[idx])
    return percentile_bounds(samples)


def compute_distance_summary(df: pd.DataFrame) -> DistanceResult:
    members = df[df["strict_member"]].copy()
    weights = 1.0 / np.square(members["parallax_error"].to_numpy())
    p_mean = float(np.average(members["parallax"], weights=weights))
    p_err = float(np.sqrt(1.0 / weights.sum()))
    p_total_err = float(np.sqrt(p_err**2 + GAIA_PARALLAX_SYSTEMATIC_MAS**2))
    d_pc = 1000.0 / p_mean
    d_err = 1000.0 * p_total_err / (p_mean**2)

    p_median = float(members["parallax"].median())
    p_boot_center, p_boot_lo, p_boot_hi = bootstrap_parallax_distance(
        members["parallax"].to_numpy(), members["parallax_error"].to_numpy()
    )

    bj = members["r_med_photogeo"].dropna()
    bj_lo = members["r_lo_photogeo"].dropna()
    bj_hi = members["r_hi_photogeo"].dropna()
    if len(bj) == 0:
        bj = members["r_med_geo"].dropna()
        bj_lo = members["r_lo_geo"].dropna()
        bj_hi = members["r_hi_geo"].dropna()
    bj_center, bj_boot_lo, bj_boot_hi = bootstrap_bj_distance(bj.to_numpy())

    return DistanceResult(
        parallax_mean_mas=p_mean,
        parallax_mean_err_mas=p_err,
        parallax_total_err_mas=p_total_err,
        parallax_distance_pc=float(d_pc),
        parallax_distance_err_pc=float(d_err),
        parallax_median_mas=p_median,
        parallax_bootstrap_lo_pc=p_boot_lo,
        parallax_bootstrap_hi_pc=p_boot_hi,
        bj_distance_pc=float(bj_center),
        bj_distance_lo_pc=float(bj_lo.median()),
        bj_distance_hi_pc=float(bj_hi.median()),
        bj_bootstrap_lo_pc=bj_boot_lo,
        bj_bootstrap_hi_pc=bj_boot_hi,
    )


def fetch_isochrones(logage_min: float = 7.70, logage_max: float = 8.20, step: float = 0.02) -> pd.DataFrame:
    return ezpadova.get_isochrones(
        logage=(logage_min, logage_max, step),
        MH=(0.0, 0.0, 0.0),
        photsys_file="gaiaEDR3",
    )


def nearest_isochrone_score(obs_color: np.ndarray, obs_mag: np.ndarray, iso_color: np.ndarray, iso_mag: np.ndarray) -> float:
    dc = obs_color[:, None] - iso_color[None, :]
    dm = obs_mag[:, None] - iso_mag[None, :]
    metric = (dc / 0.08) ** 2 + (dm / 0.25) ** 2
    mins = np.sqrt(np.nanmin(metric, axis=1))
    return float(np.median(mins) + 0.25 * np.quantile(mins, 0.90))


def fit_isochrone(df: pd.DataFrame, isochrones: pd.DataFrame) -> IsochroneFit:
    members = df[df["strict_member"]].copy()
    members = members[members["source_id"] != U_SGR_SOURCE_ID].copy()
    members = members[members["phot_g_mean_mag"] > 7.5].copy()

    obs_color = members["bp_rp"].to_numpy()
    obs_mag = members["phot_g_mean_mag"].to_numpy()
    scaled_obs = np.column_stack([obs_color / 0.08, obs_mag / 0.25])

    logages = [age for age in sorted(set(np.round(isochrones["logAge"].astype(float), 2))) if 7.74 <= age <= 8.14]
    dms = np.arange(8.80, 9.51, 0.05)
    avs = np.arange(0.80, 1.81, 0.05)

    records: list[dict] = []
    best_iso_lookup: dict[float, pd.DataFrame] = {}
    star_distance_rows: list[np.ndarray] = []

    for logage in logages:
        iso = isochrones[np.isclose(isochrones["logAge"].astype(float), logage)].copy()
        iso = extract_isochrone_main_sequence(iso)
        best_iso_lookup[float(logage)] = iso.copy()
        base_color = iso["bp_rp_model_0"].to_numpy()
        base_mag = iso["Gmag"].to_numpy()

        for av in avs:
            shift_color = base_color + E_BPRP_PER_AV * av
            shift_mag_base = base_mag + A_G_PER_AV * av
            for dm in dms:
                shift_mag = shift_mag_base + dm
                scaled_model = np.column_stack([shift_color / 0.08, shift_mag / 0.25])
                tree = cKDTree(scaled_model)
                dists, _ = tree.query(scaled_obs, k=1)
                star_distance_rows.append(dists.astype(np.float32))
                score = float(np.median(dists) + 0.25 * np.quantile(dists, 0.90))
                rec = {"logage": float(logage), "av": float(av), "dm": float(dm), "score": score}
                records.append(rec)

    grid = pd.DataFrame(records)
    best_idx = int(grid["score"].idxmin())
    best = grid.loc[best_idx].to_dict()
    best_iso = best_iso_lookup[float(best["logage"])].copy()
    age_myr = (10 ** best["logage"]) / 1e6

    star_distance_matrix = np.vstack(star_distance_rows)
    rng = np.random.default_rng(RNG_SEED + 2)
    n_stars = star_distance_matrix.shape[1]
    bootstrap_records: list[dict] = []
    for _ in range(N_CMD_BOOT):
        idx = rng.integers(0, n_stars, size=n_stars)
        sampled = star_distance_matrix[:, idx]
        scores = np.median(sampled, axis=1) + 0.25 * np.quantile(sampled, 0.90, axis=1)
        rep_idx = int(np.argmin(scores))
        rec = grid.iloc[rep_idx].to_dict()
        bootstrap_records.append({
            "logage": float(rec["logage"]),
            "av": float(rec["av"]),
            "dm": float(rec["dm"]),
            "score": float(scores[rep_idx]),
            "age_myr": float((10 ** rec["logage"]) / 1e6),
        })

    boot_df = pd.DataFrame(bootstrap_records)
    _, dm_lo, dm_hi = percentile_bounds(boot_df["dm"].to_numpy())
    _, av_lo, av_hi = percentile_bounds(boot_df["av"].to_numpy())
    _, age_lo, age_hi = percentile_bounds(boot_df["age_myr"].to_numpy())

    return IsochroneFit(
        dm=best["dm"],
        av=best["av"],
        logage=best["logage"],
        age_myr=float(age_myr),
        score=best["score"],
        grid_records=grid.to_dict(orient="records"),
        best_isochrone=best_iso,
        dm_lo=dm_lo,
        dm_hi=dm_hi,
        av_lo=av_lo,
        av_hi=av_hi,
        age_lo_myr=age_lo,
        age_hi_myr=age_hi,
        bootstrap_records=bootstrap_records,
    )


def select_m25_hyades_fit_members(df: pd.DataFrame, seed_fit: IsochroneFit) -> pd.DataFrame:
    members = df[df["strict_member"]].copy()
    members = members[members["source_id"] != U_SGR_SOURCE_ID].copy()
    members["bp_rp_0_est"] = members["bp_rp"] - E_BPRP_PER_AV * seed_fit.av
    members["M_G_est"] = members["phot_g_mean_mag"] - seed_fit.dm - A_G_PER_AV * seed_fit.av
    mask = (
        members["bp_rp_0_est"].between(HYADES_COLOR_MIN, HYADES_COLOR_MAX)
        & members["M_G_est"].between(HYADES_MG_MIN, HYADES_MG_MAX)
    )
    return members.loc[mask].copy()


def fit_hyades_reference(df: pd.DataFrame, seed_fit: IsochroneFit, hyades_reference: pd.DataFrame) -> HyadesFit:
    fit_members = select_m25_hyades_fit_members(df, seed_fit)
    ridge = build_hyades_ridge(hyades_reference)

    if len(fit_members) < 20:
        raise RuntimeError("Not enough M25 main-sequence stars for the Hyades CMD comparison.")
    if len(ridge) < 12:
        raise RuntimeError("Hyades reference ridge is too sparse for the CMD comparison.")

    obs_color = fit_members["bp_rp"].to_numpy()
    obs_mag = fit_members["phot_g_mean_mag"].to_numpy()
    scaled_obs = np.column_stack([obs_color / 0.08, obs_mag / 0.25])

    ridge_color = ridge["bp_rp_0"].to_numpy()
    ridge_mag = ridge["M_G"].to_numpy()
    dms = np.arange(8.80, 9.51, 0.02)
    avs = np.arange(0.80, 1.81, 0.02)

    records: list[dict] = []
    star_distance_rows: list[np.ndarray] = []
    for av in avs:
        shift_color = ridge_color + E_BPRP_PER_AV * av
        shift_mag_base = ridge_mag + A_G_PER_AV * av
        for dm in dms:
            shift_mag = shift_mag_base + dm
            scaled_model = np.column_stack([shift_color / 0.08, shift_mag / 0.25])
            tree = cKDTree(scaled_model)
            dists, _ = tree.query(scaled_obs, k=1)
            star_distance_rows.append(dists.astype(np.float32))
            score = float(np.median(dists) + 0.25 * np.quantile(dists, 0.90))
            records.append({"dm": float(dm), "av": float(av), "score": score})

    grid = pd.DataFrame(records)
    best_idx = int(grid["score"].idxmin())
    best = grid.loc[best_idx].to_dict()

    star_distance_matrix = np.vstack(star_distance_rows)
    rng = np.random.default_rng(RNG_SEED + 4)
    n_stars = star_distance_matrix.shape[1]
    bootstrap_records: list[dict] = []
    for _ in range(N_HYADES_BOOT):
        idx = rng.integers(0, n_stars, size=n_stars)
        sampled = star_distance_matrix[:, idx]
        scores = np.median(sampled, axis=1) + 0.25 * np.quantile(sampled, 0.90, axis=1)
        rep_idx = int(np.argmin(scores))
        rec = grid.iloc[rep_idx].to_dict()
        dm = float(rec["dm"])
        av = float(rec["av"])
        bootstrap_records.append({
            "dm": dm,
            "av": av,
            "score": float(scores[rep_idx]),
            "distance_pc": float(10 ** ((dm + 5.0) / 5.0)),
            "delta_color": float(E_BPRP_PER_AV * av),
            "delta_mag": float(dm + A_G_PER_AV * av),
        })

    boot_df = pd.DataFrame(bootstrap_records)
    _, dm_lo, dm_hi = percentile_bounds(boot_df["dm"].to_numpy())
    _, av_lo, av_hi = percentile_bounds(boot_df["av"].to_numpy())
    distance_pc = float(10 ** ((best["dm"] + 5.0) / 5.0))
    distance_lo_pc = float(10 ** ((dm_lo + 5.0) / 5.0))
    distance_hi_pc = float(10 ** ((dm_hi + 5.0) / 5.0))

    return HyadesFit(
        dm=float(best["dm"]),
        av=float(best["av"]),
        distance_pc=distance_pc,
        score=float(best["score"]),
        delta_color=float(E_BPRP_PER_AV * best["av"]),
        delta_mag=float(best["dm"] + A_G_PER_AV * best["av"]),
        dm_lo=dm_lo,
        dm_hi=dm_hi,
        av_lo=av_lo,
        av_hi=av_hi,
        distance_lo_pc=distance_lo_pc,
        distance_hi_pc=distance_hi_pc,
        n_hyades=int(len(hyades_reference)),
        n_m25=int(len(fit_members)),
        color0_min=HYADES_COLOR_MIN,
        color0_max=HYADES_COLOR_MAX,
        mg_min=HYADES_MG_MIN,
        mg_max=HYADES_MG_MAX,
        ridge_records=ridge.to_dict(orient="records"),
        grid_records=grid.to_dict(orient="records"),
        bootstrap_records=bootstrap_records,
    )


def compute_cepheid_distance(df: pd.DataFrame, meta: dict) -> CepheidResult:
    row = df.loc[df["source_id"] == U_SGR_SOURCE_ID].iloc[0]
    logp = math.log10(U_SGR_PERIOD_DAYS)
    observed_wg = float(row["phot_g_mean_mag"] - PW_LAMBDA * row["bp_rp"])
    color_err = float(np.sqrt(row["e_BPmag"] ** 2 + row["e_RPmag"] ** 2))
    observed_wg_err = float(np.sqrt(row["e_Gmag"] ** 2 + (PW_LAMBDA * color_err) ** 2))
    absolute_wg = PW_SLOPE * logp + PW_INTERCEPT
    absolute_wg_err = float(np.sqrt((PW_SLOPE_ERR * logp) ** 2 + PW_INTERCEPT_ERR**2))
    dm = observed_wg - absolute_wg
    rng = np.random.default_rng(RNG_SEED + 3)
    g_s = rng.normal(row["phot_g_mean_mag"], row["e_Gmag"], N_CEPHEID_MC)
    bp_s = rng.normal(row["phot_bp_mean_mag"], row["e_BPmag"], N_CEPHEID_MC)
    rp_s = rng.normal(row["phot_rp_mean_mag"], row["e_RPmag"], N_CEPHEID_MC)
    slope_s = rng.normal(PW_SLOPE, PW_SLOPE_ERR, N_CEPHEID_MC)
    intercept_s = rng.normal(PW_INTERCEPT, PW_INTERCEPT_ERR, N_CEPHEID_MC)
    wg_obs_s = g_s - PW_LAMBDA * (bp_s - rp_s)
    wg_abs_s = slope_s * logp + intercept_s
    dm_s = wg_obs_s - wg_abs_s
    dist_s = 10 ** ((dm_s + 5.0) / 5.0)
    dm_center, dm_lo, dm_hi = percentile_bounds(dm_s)
    d_center, d_lo, d_hi = percentile_bounds(dist_s)

    offset_metric = math.sqrt(
        ((row["parallax"] - meta["centroid_parallax_mas"]) / meta["sigma_parallax_mas"]) ** 2
        + ((row["pmra"] - meta["centroid_pmra_masyr"]) / meta["sigma_pmra_masyr"]) ** 2
        + ((row["pmdec"] - meta["centroid_pmdec_masyr"]) / meta["sigma_pmdec_masyr"]) ** 2
    )

    return CepheidResult(
        source_id=int(U_SGR_SOURCE_ID),
        period_days=U_SGR_PERIOD_DAYS,
        gaia_g_mean_mag=float(row["phot_g_mean_mag"]),
        gaia_bp_rp=float(row["bp_rp"]),
        observed_wg=observed_wg,
        observed_wg_err=observed_wg_err,
        absolute_wg=absolute_wg,
        absolute_wg_err=absolute_wg_err,
        distance_modulus=dm_center,
        distance_modulus_lo=dm_lo,
        distance_modulus_hi=dm_hi,
        distance_pc=d_center,
        distance_lo_pc=d_lo,
        distance_hi_pc=d_hi,
        parallax_mas=float(row["parallax"]),
        parallax_err_mas=float(row["parallax_error"]),
        pmra_masyr=float(row["pmra"]),
        pmra_err_masyr=float(row["pmra_error"]),
        pmdec_masyr=float(row["pmdec"]),
        pmdec_err_masyr=float(row["pmdec_error"]),
        strict_member=bool(row["strict_member"]),
        metric_sigma=offset_metric,
    )


def plot_sky(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(df["ra"], df["dec"], s=4, alpha=0.25, label="quality-cut field")
    cand = df[df["candidate_member"]]
    strict = df[df["strict_member"]]
    ax.scatter(cand["ra"], cand["dec"], s=10, alpha=0.6, label="candidate members")
    ax.scatter(strict["ra"], strict["dec"], s=18, alpha=0.9, label="strict members")
    u = df[df["source_id"] == U_SGR_SOURCE_ID]
    ax.scatter(u["ra"], u["dec"], s=60, marker="*", label=U_SGR_NAME)
    ax.invert_xaxis()
    ax.set_xlabel("RA [deg]")
    ax.set_ylabel("Dec [deg]")
    ax.set_title(f"{CLUSTER_NAME}: Sky Distribution")
    ax.legend(markerscale=1.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_sky_distribution.png", dpi=180)
    plt.close(fig)


def plot_pm(df: pd.DataFrame, meta: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(df["pmra"], df["pmdec"], s=4, alpha=0.20, label="quality-cut field")
    cand = df[df["candidate_member"]]
    strict = df[df["strict_member"]]
    ax.scatter(cand["pmra"], cand["pmdec"], s=10, alpha=0.55, label="candidate members")
    ax.scatter(strict["pmra"], strict["pmdec"], s=18, alpha=0.9, label="strict members")
    ax.scatter([meta["centroid_pmra_masyr"]], [meta["centroid_pmdec_masyr"]], c="k", s=50, marker="x", label="centroid")
    for scale, ls in [(1.0, "--"), (2.3, ":")]:
        ell = Ellipse(
            (meta["centroid_pmra_masyr"], meta["centroid_pmdec_masyr"]),
            width=2 * scale * meta["sigma_pmra_masyr"],
            height=2 * scale * meta["sigma_pmdec_masyr"],
            facecolor="none",
            edgecolor="black",
            linestyle=ls,
            linewidth=1.2,
        )
        ax.add_patch(ell)
    u = df[df["source_id"] == U_SGR_SOURCE_ID].iloc[0]
    ax.scatter([u["pmra"]], [u["pmdec"]], s=110, marker="*", color="crimson", label=U_SGR_NAME)
    ax.set_xlabel("pmRA [mas/yr]")
    ax.set_ylabel("pmDec [mas/yr]")
    ax.set_title(f"{CLUSTER_NAME}: Proper Motion Selection")
    ax.legend(markerscale=1.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_proper_motion.png", dpi=180)
    plt.close(fig)


def plot_histograms(df: pd.DataFrame, dist: DistanceResult) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    strict = df[df["strict_member"]]
    axes[0].hist(df["parallax"], bins=50, alpha=0.35, label="quality-cut field")
    axes[0].hist(strict["parallax"], bins=25, alpha=0.75, label="strict members")
    axes[0].axvline(dist.parallax_mean_mas, color="k", ls="--", label="weighted mean")
    axes[0].axvspan(1000.0 / dist.parallax_bootstrap_hi_pc, 1000.0 / dist.parallax_bootstrap_lo_pc,
                    color="gray", alpha=0.15, label="bootstrap range")
    axes[0].set_xlabel("Parallax [mas]")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Parallax Distribution")
    axes[0].legend()

    bj = strict["r_med_photogeo"].dropna()
    if len(bj) == 0:
        bj = strict["r_med_geo"].dropna()
    axes[1].hist(bj, bins=25, alpha=0.8)
    axes[1].axvline(dist.bj_distance_pc, color="k", ls="--", label="median")
    axes[1].axvspan(dist.bj_bootstrap_lo_pc, dist.bj_bootstrap_hi_pc, color="gray", alpha=0.15, label="bootstrap range")
    axes[1].set_xlabel("Bailer-Jones distance [pc]")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Bailer-Jones Distance Distribution")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_distance_histograms.png", dpi=180)
    plt.close(fig)


def add_representative_cmd_errors(ax: plt.Axes, data: pd.DataFrame, fit: IsochroneFit | None = None) -> None:
    return None


def plot_cmds(df: pd.DataFrame, fit: IsochroneFit) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    axes[0].scatter(df["bp_rp"], df["phot_g_mean_mag"], s=5, alpha=0.25)
    axes[0].set_title("Raw Field CMD")
    axes[0].set_xlabel(r"$\mathrm{BP}-\mathrm{RP}$")
    axes[0].set_ylabel(r"$G$")
    axes[0].invert_yaxis()
    add_representative_cmd_errors(axes[0], df)

    strict = df[df["strict_member"]]
    axes[1].scatter(strict["bp_rp"], strict["phot_g_mean_mag"], s=16, alpha=0.9, label="strict members")
    u = df[df["source_id"] == U_SGR_SOURCE_ID].iloc[0]
    axes[1].scatter([u["bp_rp"]], [u["phot_g_mean_mag"]], s=110, marker="*", color="crimson", label=U_SGR_NAME)
    iso = fit.best_isochrone.copy()
    iso["bp_rp_model"] = iso["bp_rp_model_0"].astype(float) + E_BPRP_PER_AV * fit.av
    iso["g_model"] = iso["Gmag"].astype(float) + fit.dm + A_G_PER_AV * fit.av
    iso_plot = restrict_isochrone_for_display(
        iso,
        color_min=float(strict["bp_rp"].min()),
        color_max=float(strict["bp_rp"].max()),
        mag_min=float(strict["phot_g_mean_mag"].min()),
        mag_max=float(strict["phot_g_mean_mag"].max()),
    )
    axes[1].plot(
        iso_plot["bp_rp_model"],
        iso_plot["g_model"],
        color="crimson",
        lw=2,
        label="Best isochrone\n" + rf"$DM={fit.dm:.2f}$, $A_V={fit.av:.2f}$, age={fit.age_myr:.0f} Myr",
    )
    axes[1].set_title("Strict-Member CMD With Best Isochrone")
    axes[1].set_xlabel(r"$\mathrm{BP}-\mathrm{RP}$")
    axes[1].set_ylabel(r"$G$")
    axes[1].invert_yaxis()
    add_representative_cmd_errors(axes[1], strict)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_cmds.png", dpi=180)
    plt.close(fig)


def plot_absolute_cmd(df: pd.DataFrame, fit: IsochroneFit) -> None:
    strict = df[df["strict_member"]].copy()
    strict["bp_rp_0"] = strict["bp_rp"] - E_BPRP_PER_AV * fit.av
    strict["M_G"] = strict["phot_g_mean_mag"] - fit.dm - A_G_PER_AV * fit.av

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(strict["bp_rp_0"], strict["M_G"], s=16, alpha=0.9)
    iso = fit.best_isochrone.copy()
    iso["bp_rp_model"] = iso["bp_rp_model_0"].astype(float)
    iso["g_model"] = iso["Gmag"].astype(float)
    iso_plot = restrict_isochrone_for_display(
        iso,
        color_min=float(strict["bp_rp_0"].min()),
        color_max=float(strict["bp_rp_0"].max()),
        mag_min=float(strict["M_G"].min()),
        mag_max=float(strict["M_G"].max()),
    )
    ax.plot(iso_plot["bp_rp_model"], iso_plot["g_model"], color="crimson", lw=2)
    ax.set_xlabel(r"$(\mathrm{BP}-\mathrm{RP})_0$")
    ax.set_ylabel(r"$M_G$")
    ax.set_title("Extinction-Corrected Absolute CMD")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_absolute_cmd.png", dpi=180)
    plt.close(fig)


def plot_hyades_cmd_comparison(df: pd.DataFrame, seed_fit: IsochroneFit, hyades_reference: pd.DataFrame, hyades_fit: HyadesFit) -> None:
    strict = df[df["strict_member"]].copy()
    fit_members = select_m25_hyades_fit_members(df, seed_fit)
    fit_ids = set(fit_members["source_id"].dropna().astype(int).tolist())
    strict["in_hyades_fit"] = strict["source_id"].isin(fit_ids)
    ridge = pd.DataFrame(hyades_fit.ridge_records)
    shifted_hyades = hyades_reference.copy()
    shifted_hyades["distance_modulus"] = 10.0 - 5.0 * np.log10(shifted_hyades["parallax"])
    shifted_hyades["bp_rp_shifted"] = shifted_hyades["bp_rp"] + hyades_fit.delta_color
    shifted_hyades["g_shifted"] = shifted_hyades["phot_g_mean_mag"] - shifted_hyades["distance_modulus"] + hyades_fit.delta_mag
    hyades_dm_median = float(np.nanmedian(shifted_hyades["distance_modulus"]))
    delta_g_observed = hyades_fit.delta_mag - hyades_dm_median
    median_color = float(np.nanmedian(hyades_reference["bp_rp"]))
    median_g = float(np.nanmedian(hyades_reference["phot_g_mean_mag"]))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))

    axes[0].scatter(hyades_reference["bp_rp"], hyades_reference["phot_g_mean_mag"], s=18, alpha=0.75, color="black", label="Hyades reference stars")
    axes[0].scatter(fit_members["bp_rp"], fit_members["phot_g_mean_mag"], s=20, alpha=0.90, label="M25 comparison stars")
    axes[0].annotate(
        "",
        xy=(median_color + hyades_fit.delta_color, median_g + delta_g_observed),
        xytext=(median_color, median_g),
        arrowprops={"arrowstyle": "->", "color": "crimson", "lw": 2},
    )
    axes[0].text(
        median_color + 0.06,
        median_g + 0.5 * delta_g_observed,
        rf"$\Delta(\mathrm{{BP}}-\mathrm{{RP}})={hyades_fit.delta_color:.2f}$" + "\n" + rf"$\Delta G\approx {delta_g_observed:.2f}\,\mathrm{{mag}}$",
        color="crimson",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "crimson", "alpha": 0.85},
    )
    axes[0].set_title("Observed Gaia CMD Before Shift")
    axes[0].set_xlabel(r"$\mathrm{BP}-\mathrm{RP}$")
    axes[0].set_ylabel(r"$G$")
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=8)

    axes[1].scatter(shifted_hyades["bp_rp_shifted"], shifted_hyades["g_shifted"], s=18, alpha=0.55, color="black", label="Shifted Hyades stars")
    axes[1].scatter(fit_members["bp_rp"], fit_members["phot_g_mean_mag"], s=20, alpha=0.90, label="M25 comparison stars")
    axes[1].plot(
        ridge["bp_rp_0"] + hyades_fit.delta_color,
        ridge["M_G"] + hyades_fit.delta_mag,
        color="crimson",
        lw=2,
        label=rf"Shifted Hyades ridge" + "\n" + rf"$DM={hyades_fit.dm:.2f}$, $A_V={hyades_fit.av:.2f}$",
    )
    axes[1].set_title("Observed Gaia CMD After Shift")
    axes[1].set_xlabel(r"$\mathrm{BP}-\mathrm{RP}$")
    axes[1].set_ylabel(r"$G$")
    axes[1].invert_yaxis()
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "18_hyades_vs_m25_cmd.png", dpi=180)
    plt.close(fig)


def plot_radial_profile(meta: dict) -> None:
    centers = np.array(meta["radial_bin_centers_deg"])
    density = np.array(meta["radial_density"])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(centers, density, marker="o")
    ax.axhline(meta["background_surface_density"], color="k", ls="--", label="background")
    ax.axvline(meta["cluster_radius_deg"], color="crimson", ls=":", label="adopted radius")
    ax.set_xlabel("Separation from center [deg]")
    ax.set_ylabel("Candidate surface density [stars/deg^2]")
    ax.set_title("Radial Density Profile")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_radial_density.png", dpi=180)
    plt.close(fig)


def plot_inner_outer_cmd(df: pd.DataFrame, radius_deg: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    inner = df[df["sep_deg"] <= radius_deg]
    outer = df[(df["sep_deg"] > radius_deg) & (df["sep_deg"] <= QUERY_RADIUS_DEG)]
    axes[0].scatter(inner["bp_rp"], inner["phot_g_mean_mag"], s=5, alpha=0.35)
    axes[0].set_title("Inner Field CMD")
    axes[1].scatter(outer["bp_rp"], outer["phot_g_mean_mag"], s=5, alpha=0.35)
    axes[1].set_title("Outer Field CMD")
    for ax in axes:
        ax.set_xlabel(r"$\mathrm{BP}-\mathrm{RP}$")
        ax.set_ylabel(r"$G$")
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_inner_outer_cmd.png", dpi=180)
    plt.close(fig)


def plot_bj_vs_inverse_parallax(df: pd.DataFrame) -> None:
    strict = df[df["strict_member"]].copy()
    strict = strict.dropna(subset=["r_med_photogeo", "r_lo_photogeo", "r_hi_photogeo", "parallax", "parallax_error"])
    strict["inv_parallax_pc"] = 1000.0 / strict["parallax"]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(strict["inv_parallax_pc"], strict["r_med_photogeo"], s=12, alpha=0.5)
    lims = [
        min(strict["inv_parallax_pc"].min(), strict["r_med_photogeo"].min()),
        max(strict["inv_parallax_pc"].max(), strict["r_med_photogeo"].max()),
    ]
    ax.plot(lims, lims, ls="--", color="black")
    ax.set_xlabel("Inverse-parallax distance [pc]")
    ax.set_ylabel("Bailer-Jones photogeometric distance [pc]")
    ax.set_title("Member-star distance consistency")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "08_bj_vs_inverse_parallax.png", dpi=180)
    plt.close(fig)


def plot_sensitivity(df: pd.DataFrame) -> None:
    subsets = {
        "candidate": df[df["candidate_member"]],
        "strict astrometric": df[df["strict_member_astrometric"]],
        "strict + radius": df[df["strict_member"]],
    }
    rows = []
    for name, sub in subsets.items():
        if len(sub) < 5:
            continue
        weights = 1.0 / np.square(sub["parallax_error"].to_numpy())
        p = np.average(sub["parallax"], weights=weights)
        center = 1000.0 / p
        rows.append((name, center))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([r[0] for r in rows], [r[1] for r in rows])
    ax.set_ylabel("Parallax distance [pc]")
    ax.set_title("Distance Sensitivity To Membership Strictness")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "09_membership_sensitivity.png", dpi=180)
    plt.close(fig)


def plot_fit_diagnostics(fit: IsochroneFit) -> None:
    grid = pd.DataFrame(fit.grid_records)

    best_age = fit.logage
    dm_av = grid[np.isclose(grid["logage"], best_age)].pivot(index="av", columns="dm", values="score")
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(dm_av.values, origin="lower", aspect="auto",
                   extent=[dm_av.columns.min(), dm_av.columns.max(), dm_av.index.min(), dm_av.index.max()])
    ax.set_xlabel("Distance modulus")
    ax.set_ylabel(r"$A_V$")
    ax.set_title(f"Fit score at fixed age = {10**best_age/1e6:.0f} Myr")
    fig.colorbar(im, ax=ax, label="score")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "10_dm_av_heatmap.png", dpi=180)
    plt.close(fig)

    reduced = grid.groupby(["logage", "av"], as_index=False)["score"].min()
    age_av = reduced.pivot(index="av", columns="logage", values="score")
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(age_av.values, origin="lower", aspect="auto",
                   extent=[age_av.columns.min(), age_av.columns.max(), age_av.index.min(), age_av.index.max()])
    ax.set_xlabel(r"$\log_{10}(\mathrm{age}/\mathrm{yr})$")
    ax.set_ylabel(r"$A_V$")
    ax.set_title("Best-fit score over age-extinction grid")
    fig.colorbar(im, ax=ax, label="score")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "11_age_av_heatmap.png", dpi=180)
    plt.close(fig)


def plot_cmd_bootstrap(fit: IsochroneFit) -> None:
    boot = pd.DataFrame(fit.bootstrap_records)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].hist(boot["dm"], bins=np.arange(8.75, 9.55, 0.05), alpha=0.85)
    axes[0].axvline(fit.dm, color="k", ls="--")
    axes[0].set_xlabel("Distance modulus")
    axes[0].set_ylabel("Bootstrap count")
    axes[0].set_title("CMD bootstrap: DM")

    axes[1].hist(boot["av"], bins=np.arange(0.75, 1.9, 0.05), alpha=0.85)
    axes[1].axvline(fit.av, color="k", ls="--")
    axes[1].set_xlabel(r"$A_V$")
    axes[1].set_title("CMD bootstrap: extinction")

    axes[2].hist(boot["age_myr"], bins=12, alpha=0.85)
    axes[2].axvline(fit.age_myr, color="k", ls="--")
    axes[2].set_xlabel("Age [Myr]")
    axes[2].set_title("CMD bootstrap: age")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "12_cmd_bootstrap_histograms.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sc = axes[0].scatter(boot["dm"], boot["av"], c=boot["age_myr"], s=18, alpha=0.7)
    axes[0].set_xlabel("Distance modulus")
    axes[0].set_ylabel(r"$A_V$")
    axes[0].set_title("CMD bootstrap: DM vs A_V")
    fig.colorbar(sc, ax=axes[0], label="Age [Myr]")

    axes[1].scatter(boot["age_myr"], boot["av"], s=18, alpha=0.7)
    axes[1].set_xlabel("Age [Myr]")
    axes[1].set_ylabel(r"$A_V$")
    axes[1].set_title("CMD bootstrap: age vs A_V")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "13_cmd_bootstrap_scatter.png", dpi=180)
    plt.close(fig)


def plot_hyades_diagnostics(hyades_fit: HyadesFit) -> None:
    grid = pd.DataFrame(hyades_fit.grid_records)
    boot = pd.DataFrame(hyades_fit.bootstrap_records)
    dm_av = grid.pivot(index="av", columns="dm", values="score")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    im = axes[0].imshow(
        dm_av.values,
        origin="lower",
        aspect="auto",
        extent=[dm_av.columns.min(), dm_av.columns.max(), dm_av.index.min(), dm_av.index.max()],
    )
    axes[0].set_xlabel("Distance modulus")
    axes[0].set_ylabel(r"$A_V$")
    axes[0].set_title("Hyades CMD fit score")
    fig.colorbar(im, ax=axes[0], label="score")

    axes[1].hist(boot["dm"], bins=np.arange(8.78, 9.54, 0.02), alpha=0.85)
    axes[1].axvline(hyades_fit.dm, color="k", ls="--")
    axes[1].set_xlabel("Distance modulus")
    axes[1].set_ylabel("Bootstrap count")
    axes[1].set_title("Hyades fit bootstrap: DM")

    axes[2].hist(boot["av"], bins=np.arange(0.78, 1.84, 0.02), alpha=0.85)
    axes[2].axvline(hyades_fit.av, color="k", ls="--")
    axes[2].set_xlabel(r"$A_V$")
    axes[2].set_title("Hyades fit bootstrap: extinction")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "19_hyades_shift_diagnostics.png", dpi=180)
    plt.close(fig)


def plot_u_sgr_panels(df: pd.DataFrame) -> None:
    strict = df[df["strict_member"]]
    u = df[df["source_id"] == U_SGR_SOURCE_ID].iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].scatter(strict["ra"], strict["dec"], s=14, alpha=0.8)
    axes[0].scatter(u["ra"], u["dec"], s=100, marker="*", color="crimson")
    axes[0].invert_xaxis()
    axes[0].set_xlabel("RA [deg]")
    axes[0].set_ylabel("Dec [deg]")
    axes[0].set_title("U Sgr in sky plane")

    axes[1].scatter(strict["pmra"], strict["pmdec"], s=14, alpha=0.8)
    axes[1].scatter([u["pmra"]], [u["pmdec"]], s=110, marker="*", color="crimson")
    axes[1].set_xlabel("pmRA [mas/yr]")
    axes[1].set_ylabel("pmDec [mas/yr]")
    axes[1].set_title("U Sgr in proper-motion space")

    axes[2].scatter(strict["bp_rp"], strict["phot_g_mean_mag"], s=14, alpha=0.8)
    axes[2].scatter([u["bp_rp"]], [u["phot_g_mean_mag"]], s=110, marker="*", color="crimson")
    axes[2].invert_yaxis()
    axes[2].set_xlabel(r"$\mathrm{BP}-\mathrm{RP}$")
    axes[2].set_ylabel(r"$G$")
    axes[2].set_title("U Sgr in the cluster CMD")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "14_u_sgr_membership_panels.png", dpi=180)
    plt.close(fig)


def plot_u_sgr_astrometric_offsets(df: pd.DataFrame, meta: dict, cepheid: CepheidResult) -> None:
    strict = df[df["strict_member"]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    params = [
        ("parallax", meta["centroid_parallax_mas"], meta["sigma_parallax_mas"], "Parallax [mas]"),
        ("pmra", meta["centroid_pmra_masyr"], meta["sigma_pmra_masyr"], "pmRA [mas/yr]"),
        ("pmdec", meta["centroid_pmdec_masyr"], meta["sigma_pmdec_masyr"], "pmDec [mas/yr]"),
    ]
    for ax, (col, center, sigma, label) in zip(axes, params):
        ax.hist(strict[col], bins=30, alpha=0.75)
        ax.axvline(center, color="k", ls="--", label="cluster centroid")
        ax.axvspan(center - sigma, center + sigma, color="gray", alpha=0.15, label="1 sigma cluster width")
        if col == "parallax":
            u_val = cepheid.parallax_mas
        elif col == "pmra":
            u_val = cepheid.pmra_masyr
        else:
            u_val = cepheid.pmdec_masyr
        ax.scatter([u_val], [ax.get_ylim()[1] * 0.85], marker="*", color="crimson", s=110, label=U_SGR_NAME)
        ax.set_xlabel(label)
        ax.set_ylabel("Count")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "15_u_sgr_astrometric_offsets.png", dpi=180)
    plt.close(fig)


def plot_distance_comparison(dist: DistanceResult, fit: IsochroneFit, hyades_fit: HyadesFit, cepheid: CepheidResult) -> None:
    methods = ["Gaia parallax", "Bailer-Jones", "PARSEC CMD", "Hyades CMD", "Cepheid PW"]
    values = [
        dist.parallax_distance_pc,
        dist.bj_distance_pc,
        10 ** ((fit.dm + 5.0) / 5.0),
        hyades_fit.distance_pc,
        cepheid.distance_pc,
    ]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(methods, values)
    ax.set_ylabel("Distance [pc]")
    ax.set_title("Distance Comparison Across Methods")
    ax.tick_params(axis="x", rotation=18)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "16_distance_comparison.png", dpi=180)
    plt.close(fig)


def plot_literature_comparison(dist: DistanceResult, fit: IsochroneFit, hyades_fit: HyadesFit) -> None:
    this_cmd_distance = 10 ** ((fit.dm + 5.0) / 5.0)
    labels = ["This work\n(parallax)", "This work\n(PARSEC CMD)", "This work\n(Hyades CMD)", "Reference\nstudy", "M25 review"]
    distances = [dist.parallax_distance_pc, this_cmd_distance, hyades_fit.distance_pc, 10 ** ((LIT_SHARED_DM + 5.0) / 5.0), LIT_M25_REVIEW_DISTANCE_PC]
    avs = [np.nan, fit.av, hyades_fit.av, LIT_SHARED_AV, LIT_M25_REVIEW_AV]
    ages = [np.nan, fit.age_myr, np.nan, LIT_SHARED_AGE_MYR, LIT_M25_REVIEW_AGE_MYR]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    x = np.arange(len(labels))
    axes[0].scatter(x[:3], np.array(distances[:3]), marker="o", label="this work")
    axes[0].scatter(x[3:], np.array(distances[3:]), marker="s", label="literature")
    axes[0].set_xticks(x, labels)
    axes[0].set_title("Distance")
    axes[0].set_ylabel("pc")
    axes[1].scatter(x[1:3], np.array(avs[1:3]), marker="o", label="this work")
    axes[1].scatter(x[3:], np.array(avs[3:]), marker="s", label="literature")
    axes[1].set_xticks(x[1:], labels[1:])
    axes[1].set_title(r"$A_V$")
    axes[2].scatter(x[1:2], np.array(ages[1:2]), marker="o", label="this work")
    axes[2].scatter(x[3:], np.array(ages[3:]), marker="s", label="literature")
    axes[2].set_xticks(np.concatenate([x[1:2], x[3:]]), [labels[1], labels[3], labels[4]])
    axes[2].set_title("Age")
    axes[2].set_ylabel("Myr")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "17_literature_comparison.png", dpi=180)
    plt.close(fig)


def save_outputs(
    df: pd.DataFrame,
    meta: dict,
    dist: DistanceResult,
    fit: IsochroneFit,
    hyades_reference: pd.DataFrame,
    hyades_fit: HyadesFit,
    cepheid: CepheidResult,
) -> None:
    df.to_csv(MEMBERSHIP_CSV, index=False)
    pd.DataFrame(fit.bootstrap_records).to_csv(CMD_BOOTSTRAP_CSV, index=False)
    hyades_reference.to_csv(HYADES_CSV, index=False)
    pd.DataFrame(hyades_fit.ridge_records).to_csv(HYADES_RIDGE_CSV, index=False)
    pd.DataFrame([{
        "distance_modulus": hyades_fit.dm,
        "distance_modulus_lo": hyades_fit.dm_lo,
        "distance_modulus_hi": hyades_fit.dm_hi,
        "distance_pc": hyades_fit.distance_pc,
        "distance_lo_pc": hyades_fit.distance_lo_pc,
        "distance_hi_pc": hyades_fit.distance_hi_pc,
        "av": hyades_fit.av,
        "av_lo": hyades_fit.av_lo,
        "av_hi": hyades_fit.av_hi,
        "delta_color": hyades_fit.delta_color,
        "delta_mag": hyades_fit.delta_mag,
        "score": hyades_fit.score,
        "n_hyades": hyades_fit.n_hyades,
        "n_m25": hyades_fit.n_m25,
        "color0_min": hyades_fit.color0_min,
        "color0_max": hyades_fit.color0_max,
        "mg_min": hyades_fit.mg_min,
        "mg_max": hyades_fit.mg_max,
    }]).to_csv(HYADES_FIT_CSV, index=False)

    iso = fit.best_isochrone.copy().astype(float)
    iso["bp_rp_model"] = iso["G_BPmag"] - iso["G_RPmag"] + E_BPRP_PER_AV * fit.av
    iso["g_model"] = iso["Gmag"] + fit.dm + A_G_PER_AV * fit.av
    iso.to_csv(ISOCHRONE_CSV, index=False)

    this_cmd_distance = 10 ** ((fit.dm + 5.0) / 5.0)
    this_cmd_lo = 10 ** ((fit.dm_lo + 5.0) / 5.0)
    this_cmd_hi = 10 ** ((fit.dm_hi + 5.0) / 5.0)
    distance_methods = pd.DataFrame([
        {
            "method": "gaia_parallax",
            "distance_pc": dist.parallax_distance_pc,
            "lower_pc": dist.parallax_bootstrap_lo_pc,
            "upper_pc": dist.parallax_bootstrap_hi_pc,
            "notes": "weighted mean parallax with bootstrap range; total parallax error includes 0.015 mas systematic floor",
        },
        {
            "method": "bailer_jones_photogeometric",
            "distance_pc": dist.bj_distance_pc,
            "lower_pc": dist.bj_bootstrap_lo_pc,
            "upper_pc": dist.bj_bootstrap_hi_pc,
            "notes": "median member-star photogeometric distance with bootstrap range",
        },
        {
            "method": "cmd_isochrone_fit",
            "distance_pc": this_cmd_distance,
            "lower_pc": this_cmd_lo,
            "upper_pc": this_cmd_hi,
            "notes": "distance from best-fit DM with bootstrap range over member resamples",
        },
        {
            "method": "hyades_empirical_cmd_fit",
            "distance_pc": hyades_fit.distance_pc,
            "lower_pc": hyades_fit.distance_lo_pc,
            "upper_pc": hyades_fit.distance_hi_pc,
            "notes": "empirical Hyades main-sequence reference fit over the shared unevolved Gaia CMD with bootstrap range",
        },
        {
            "method": "u_sgr_period_wesenheit",
            "distance_pc": cepheid.distance_pc,
            "lower_pc": cepheid.distance_lo_pc,
            "upper_pc": cepheid.distance_hi_pc,
            "notes": "Monte Carlo propagation of Gaia photometric errors and PW calibration errors",
        },
    ])
    distance_methods.to_csv(DISTANCE_METHODS_CSV, index=False)
    pd.DataFrame([cepheid.__dict__]).to_csv(U_SGR_CSV, index=False)

    summary = {
        "cluster": CLUSTER_NAME,
        "query_radius_deg": QUERY_RADIUS_DEG,
        "query_g_limit": QUERY_G_LIMIT,
        "n_raw": int(len(pd.read_csv(GAIA_CSV))),
        "n_quality": int(len(df)),
        "n_candidate": int(df["candidate_member"].sum()),
        "n_strict_astrometric": int(df["strict_member_astrometric"].sum()),
        "n_strict": int(df["strict_member"].sum()),
        "meta": meta,
        "parallax_distance": dist.__dict__,
        "best_fit": {
            "distance_modulus": fit.dm,
            "distance_pc": this_cmd_distance,
            "distance_lo_pc": this_cmd_lo,
            "distance_hi_pc": this_cmd_hi,
            "av": fit.av,
            "av_lo": fit.av_lo,
            "av_hi": fit.av_hi,
            "logage": fit.logage,
            "age_myr": fit.age_myr,
            "age_lo_myr": fit.age_lo_myr,
            "age_hi_myr": fit.age_hi_myr,
            "score": fit.score,
        },
        "hyades_cmd_fit": {
            "distance_modulus": hyades_fit.dm,
            "distance_modulus_lo": hyades_fit.dm_lo,
            "distance_modulus_hi": hyades_fit.dm_hi,
            "distance_pc": hyades_fit.distance_pc,
            "distance_lo_pc": hyades_fit.distance_lo_pc,
            "distance_hi_pc": hyades_fit.distance_hi_pc,
            "av": hyades_fit.av,
            "av_lo": hyades_fit.av_lo,
            "av_hi": hyades_fit.av_hi,
            "delta_color": hyades_fit.delta_color,
            "delta_mag": hyades_fit.delta_mag,
            "score": hyades_fit.score,
            "n_hyades": hyades_fit.n_hyades,
            "n_m25": hyades_fit.n_m25,
            "fit_window": {
                "color0_min": hyades_fit.color0_min,
                "color0_max": hyades_fit.color0_max,
                "mg_min": hyades_fit.mg_min,
                "mg_max": hyades_fit.mg_max,
            },
        },
        "cepheid": cepheid.__dict__,
        "literature": {
            "shared_paper_dm": LIT_SHARED_DM,
            "shared_paper_av": LIT_SHARED_AV,
            "shared_paper_age_myr": LIT_SHARED_AGE_MYR,
            "automated_age_myr": LIT_AUTO_AGE_MYR,
            "automated_av": LIT_AUTO_AV,
            "m25_review_distance_pc": LIT_M25_REVIEW_DISTANCE_PC,
            "m25_review_av": LIT_M25_REVIEW_AV,
            "m25_review_age_myr": LIT_M25_REVIEW_AGE_MYR,
        },
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2))


def main() -> None:
    ensure_dirs()
    raw = query_gaia()
    raw = add_separation(raw)
    quality = quality_filter(raw)
    quality, meta = assign_membership(quality)
    bj = fetch_bailer_jones(quality.loc[quality["strict_member"], "source_id"].astype(int).tolist())
    if not bj.empty:
        quality = quality.merge(bj, how="left", on="source_id")
    else:
        for col in ["r_med_geo", "r_lo_geo", "r_hi_geo", "r_med_photogeo", "r_lo_photogeo", "r_hi_photogeo", "bj_flag"]:
            quality[col] = np.nan
    dist = compute_distance_summary(quality)
    isochrones = fetch_isochrones()
    fit = fit_isochrone(quality, isochrones)
    hyades_reference = query_hyades_reference()
    hyades_fit = fit_hyades_reference(quality, fit, hyades_reference)
    cepheid = compute_cepheid_distance(quality, meta)

    plot_sky(quality)
    plot_pm(quality, meta)
    plot_histograms(quality, dist)
    plot_cmds(quality, fit)
    plot_absolute_cmd(quality, fit)
    plot_hyades_cmd_comparison(quality, fit, hyades_reference, hyades_fit)
    plot_radial_profile(meta)
    plot_inner_outer_cmd(quality, meta["cluster_radius_deg"])
    plot_bj_vs_inverse_parallax(quality)
    plot_sensitivity(quality)
    plot_fit_diagnostics(fit)
    plot_cmd_bootstrap(fit)
    plot_hyades_diagnostics(hyades_fit)
    plot_u_sgr_panels(quality)
    plot_u_sgr_astrometric_offsets(quality, meta, cepheid)
    plot_distance_comparison(dist, fit, hyades_fit, cepheid)
    plot_literature_comparison(dist, fit, hyades_fit)

    save_outputs(quality, meta, dist, fit, hyades_reference, hyades_fit, cepheid)

    print(f"Quality-cut stars: {len(quality)}")
    print(f"Strict members: {int(quality['strict_member'].sum())}")
    print(f"Parallax distance: {dist.parallax_distance_pc:.1f} +/- {dist.parallax_distance_err_pc:.1f} pc")
    print(f"Bailer-Jones median distance: {dist.bj_distance_pc:.1f} pc")
    print(f"Best CMD fit: DM={fit.dm:.2f}, Av={fit.av:.2f}, age={fit.age_myr:.1f} Myr")
    print(f"Hyades CMD fit: DM={hyades_fit.dm:.2f}, Av={hyades_fit.av:.2f}, distance={hyades_fit.distance_pc:.1f} pc")
    print(f"Cepheid PW distance ({U_SGR_NAME}): {cepheid.distance_pc:.1f} pc")


if __name__ == "__main__":
    main()
