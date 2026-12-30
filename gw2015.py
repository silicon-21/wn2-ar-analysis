"""AR detection based on Guan and Waliser (2015), "GW2015". More details are
provided in the README.

Guan, B., and D. E. Waliser (2015), Detection of atmospheric rivers: Evaluation
and application of an algorithm for global studies, J. Geophys. Res. Atmos.,
120, 12514-12535, doi:10.1002/2015JD024257.

Preprocessing (once): the IVT thresholds, from ERA5 on the model's 1 deg grid.
    python gw2015.py thresholds                   # 1997-2014 as in the paper
    python gw2015.py thresholds --years 1991 2020

ERA5's IVT (regridded to 1° to match WN2-mini resolution) is used for the 
climatology. It runs a few percent higher than our IVT, so the thresholds are 
scaled to match, by a factor measured at the cached event times where we have both.

Sample plots, for events analysis.py has already run (default: a few chosen ones):
    python gw2015.py samples
    python gw2015.py samples --events 2023-01-04 --length-min 1500
    python gw2015.py samples --fixed-threshold 250  # before the thresholds exist
These save gw2015_<max>.gif (ERA5 and the forecasts over the event) and print the 
US West Coast landfall latitudes next to the old IVT-weighted mean latitude.

IWV next to the detections, to see where IVT comes from moisture or from wind:
    python gw2015.py iwv                          # same options as samples

This saves gw2015_iwv_<max>.gif and gw2015_iwv_<max>_max.png: per source, IVT with
the detections, IWV, its climatological percentile (once computed, below) and
IVT / IWV (the moisture-weighted wind). Only forecast IVT
was cached, so the first run reruns the forecasts (and checks they reproduce it)
and caches iwv_fc_<init>_<steps>steps.nc and iwv_era5_<time>.nc. The IWV
percentiles, per cell and month from ERA5's total column water vapour (scaled to
our IWV like the IVT thresholds), are computed once with
    python gw2015.py iwv-percentiles              # 1991-2020

GW2015 with IWV, climatological vs constant thresholds (needs the IWV
percentiles):
    python gw2015.py compare                      # --events, --years as samples

Saves gw2015_<max>_comparison.gif and gw2015_<max>_comparison_max.png and prints 
the landfall latitudes.
"""

import argparse
import concurrent.futures
import contextlib
import dataclasses
import multiprocessing
import pathlib
import time

import numpy as np
import pandas as pd
from scipy import ndimage
import xarray

import analysis
import model
import plot_ivt

GW_DIR = model.DATA_DIR / "gw2015"

# Region kept for the climatology and searched for ARs: the North Pacific and
# North America, wide enough to hold whole ARs that reach the US West Coast.
LAT_MIN, LAT_MAX = 0.0, 90.0
LON_MIN, LON_MAX = 100.0, 330.0  # deg E, i.e. 100E eastward to 30W

ERA5_IWV_VAR = "total_column_water_vapour"
ERA5_IVT_VARS = ("vertical_integral_of_eastward_water_vapour_flux",
                 "vertical_integral_of_northward_water_vapour_flux")

PERCENTILE = 85.0
WINDOW_MONTHS = 5  # Percentile of the 5 calendar months centred on each month.
CLIMATOLOGY_YEARS = (1997, 2014)  # As in the paper.
IWV_YEARS = (1991, 2020)  # For the IWV percentiles.
IWV_QUANTILES = (10, 25, 50, 60, 70, 75, 80, 85, 90, 92.5, 95, 97.5, 99)

# Detection criteria, all from the paper.
LOWER_LIMIT = 100.0          # Thresholds are at least this IVT (kg m-1 s-1).
COHERENCE_ANGLE = 45.0       # A cell's IVT "deviates" if more than this (deg) from
COHERENCE_FRACTION = 0.5     # the object's mean IVT; discard if more cells do.
POLEWARD_MIN = 50.0          # Mean northward IVT (kg m-1 s-1).
ORIENTATION_ANGLE = 45.0     # Max angle between mean IVT and orientation (deg).
LENGTH_MIN = 2000.0          # km. The paper finds detection most sensitive to this.
RATIO_MIN = 2.0              # Length / width.
LANDFALL_OCEAN_LENGTH = 1000.0  # km of axis over the ocean needed for a landfall.
MIN_LAND_AREA = (2.5 * np.pi / 180 * 6371.0) ** 2  # km2: a 2.5 deg cell at the equator.

# For picking the AR to compare along the US West Coast.
US_WEST_COAST_LATS = (32.5, 49.0)
US_WEST_COAST_LONS = (-130.0, -116.0)  # degrees E, so Asian landfalls are excluded
REFERENCE_LAT = 37.5         # Of several US landfalls, take the nearest to this.

EARTH_RADIUS = 6371.0  # km

SAMPLE_EVENTS = ["2023-01-04", "2023-03-09", "2024-02-04", "2025-11-17"]
PLOT_EXTENT = [160, 260, 12, 62]  # lon (deg E), lon, lat, lat
AXIS_COLOR = "#d55e00"
MIN_CELLS_TO_LABEL = 15  # Smaller rejected objects aren't drawn.

# IWV (mm) and the IVT-weighted wind IVT / IWV (m/s): single-hue sequential ramps,
# green and purple, so they don't read as IVT (blue).
IWV_LEVELS = [10, 15, 20, 25, 30, 35, 40, 50, 60]
IWV_COLORS = ["#e5f5e0", "#c7e9c0", "#a1d99b", "#74c476",
              "#41ab5d", "#238b45", "#006d2c", "#00441b"]
IWV_AR = 20.0  # mm: the IWV criterion for ARs of Ralph et al. (2004), contoured.
# Percentile of IWV for the cell and time of year: orange, light -> dark.
IWV_PERCENTILE_LEVELS = [50, 70, 80, 85, 90, 95, 97.5, 99, 100]
IWV_PERCENTILE_COLORS = ["#fff1e0", "#fdd9b0", "#fdb97a", "#f9964a",
                         "#ec7424", "#d0560f", "#a63f06", "#7a2e04"]
WIND_LEVELS = [0, 5, 10, 15, 20, 25, 30, 40]
WIND_COLORS = ["#efedf5", "#dadaeb", "#bcbddc", "#9e9ac8",
               "#807dba", "#6a51a3", "#4a1486"]


# -----------------------------------------------------------------------------
# Preprocessing: IVT thresholds
# -----------------------------------------------------------------------------


def crop(da):
    """Crops a (..., lat, lon) array, lon in [0, 360), to the detection region."""
    return da.sel(lat=slice(LAT_MIN, LAT_MAX), lon=slice(LON_MIN, LON_MAX))


def climatology_month_path(month, field="ivt"):
    """Where one month of ERA5 IVT (or IWV) for the climatology is cached."""
    return GW_DIR / f"era5_{field}" / f"era5_{field}_{month:%Y-%m}.nc"


def thresholds_path(first_year, last_year):
    return GW_DIR / f"ivt_p{PERCENTILE:g}_{first_year}-{last_year}.nc"


@contextlib.contextmanager
def quiet_fetches():
    """Silences model.fetch_era5, which reports every variable it fetches."""
    model.print = lambda *args, **kwargs: None
    try:
        yield
    finally:
        del model.print


def fetch_era5_ivt(times):
    """ERA5's own IVT magnitude at `times`, regridded to 1 deg and cropped."""
    era5 = model.fetch_era5(times, ERA5_IVT_VARS, levels=[1000])
    ivt = np.hypot(era5[ERA5_IVT_VARS[0]], era5[ERA5_IVT_VARS[1]])
    return crop(ivt).rename("ivt")


def fetch_era5_tcwv(times):
    """ERA5's own IWV (total column water vapour) at `times`, 1 deg, cropped."""
    era5 = model.fetch_era5(times, (ERA5_IWV_VAR,), levels=[1000])
    return crop(era5[ERA5_IWV_VAR]).rename("iwv")


CLIMATOLOGY_FETCH = {"ivt": fetch_era5_ivt, "iwv": fetch_era5_tcwv}


def download_climatology_month(month, field="ivt", batch=40):
    """Downloads one month of 6-hourly ERA5 IVT (or IWV), unless it's cached."""
    path = climatology_month_path(month, field)
    if path.exists():
        return
    times = pd.date_range(month, month + pd.offsets.MonthBegin(1), freq="6h",
                          inclusive="left")
    with quiet_fetches():
        parts = [CLIMATOLOGY_FETCH[field](times[i:i + batch])
                 for i in range(0, len(times), batch)]
    data = xarray.concat(parts, "time").drop_vars("level", errors="ignore")
    model.save_netcdf(data.astype(np.float32).to_dataset(), path)


def download_climatology(months, field, workers=3):
    """Downloads months of ERA5 IVT (or IWV), several at once."""
    missing = [m for m in months if not climatology_month_path(m, field).exists()]
    if not missing:
        return
    print(f"Downloading {len(missing)} months of ERA5 {field.upper()} with "
          f"{workers} processes ...", flush=True)
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(download_climatology_month, m, field)
                   for m in missing]
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            if i % 12 == 0 or i == len(missing):
                print(f"  {i} of {len(missing)} months "
                      f"({(time.time() - t0) / 60:.0f} min)", flush=True)


def scale_to_our_ivt():
    """Ratio of our 13-level IVT to ERA5's IVT, at the 85th percentile.

    Uses the times for which ERA5 IVT is already cached in the event folders, as
    computed by analysis.py, and downloads ERA5's IVT at the same times.
    """
    files = sorted(model.DATA_DIR.glob("*/ivt_era5_*.nc"))
    if not files:
        raise RuntimeError("No cached ERA5 IVT in data/*/: run analysis.py first.")
    times = pd.to_datetime([f.stem.removeprefix("ivt_era5_") for f in files],
                           format="%Y%m%dT%H")
    ours = crop(xarray.concat(
        [xarray.load_dataset(f)["ivt"].drop_vars("time", errors="ignore")
         for f in files], dim=pd.DatetimeIndex(times, name="time")))
    with quiet_fetches():
        theirs = xarray.concat([fetch_era5_ivt(times[i:i + 40])
                                for i in range(0, len(times), 40)], "time")
    scale = (np.nanpercentile(ours, PERCENTILE)
             / np.nanpercentile(theirs.values, PERCENTILE))
    return float(scale), len(times)


def compute_thresholds(first_year, last_year):
    """Downloads ERA5 IVT and saves the monthly 85th percentiles, scaled."""
    months = pd.date_range(f"{first_year}-01", f"{last_year}-12", freq="MS")
    t0 = time.time()
    for i, month in enumerate(months, 1):
        download_climatology_month(month)
        if i % 12 == 0 or i == len(months):
            print(f"  ERA5 IVT downloaded to {month:%Y-%m} "
                  f"({(time.time() - t0) / 60:.0f} min)", flush=True)

    percentiles = []
    for calendar_month in range(1, 13):
        offsets = range(-(WINDOW_MONTHS // 2), WINDOW_MONTHS // 2 + 1)
        window = {(calendar_month - 1 + k) % 12 + 1 for k in offsets}
        ivt = xarray.concat(
            [xarray.load_dataset(climatology_month_path(m))["ivt"]
             for m in months if m.month in window], "time")
        percentiles.append(ivt.quantile(PERCENTILE / 100, dim="time")
                           .drop_vars("quantile"))
        print(f"  percentile for month {calendar_month}: {ivt.sizes['time']} times",
              flush=True)
    raw = xarray.concat(percentiles, pd.Index(range(1, 13), name="month"))

    scale, num_times = scale_to_our_ivt()
    thresholds = xarray.Dataset({
        "ivt_percentile_era5": raw.astype(np.float32),
        "ivt_percentile": (raw * scale).astype(np.float32),
    })
    thresholds.attrs.update(
        description=(f"{PERCENTILE:g}th percentile of 6-hourly IVT (kg m-1 s-1) for "
                     f"each grid cell and calendar month, over the {WINDOW_MONTHS} "
                     f"months centred on it, {first_year}-{last_year}. "
                     "ivt_percentile_era5 is from ERA5's vertical integrals of water "
                     "vapour flux; ivt_percentile is scaled to our 13-level IVT."),
        scale=scale,
        scale_note=(f"ratio of the {PERCENTILE:g}th percentiles of our IVT and "
                    f"ERA5's IVT at {num_times} cached event times"),
    )
    out = thresholds_path(first_year, last_year)
    model.save_netcdf(thresholds, out)
    print(f"Scale to our IVT: {scale:.3f} (from {num_times} times)")
    print(f"Saved {out}")
    return thresholds


def iwv_percentiles_path(first_year, last_year):
    return GW_DIR / f"iwv_percentiles_{first_year}-{last_year}.nc"


def scale_to_our_iwv():
    """Ratio of our 13-level IWV to ERA5's total column water vapour.

    Like `scale_to_our_ivt`, at the times IWV is cached in the event folders
    (`python gw2015.py iwv`), as the ratio of their 85th percentiles.
    """
    files = sorted(model.DATA_DIR.glob("*/iwv_era5_*.nc"))
    if not files:
        raise RuntimeError("No cached ERA5 IWV in data/*/: run `gw2015.py iwv`.")
    times = pd.to_datetime([f.stem.removeprefix("iwv_era5_") for f in files],
                           format="%Y%m%dT%H")
    ours = crop(xarray.concat(
        [xarray.load_dataset(f)["iwv"].drop_vars("time", errors="ignore")
         for f in files], dim=pd.DatetimeIndex(times, name="time")))
    with quiet_fetches():
        theirs = xarray.concat([fetch_era5_tcwv(times[i:i + 40])
                                for i in range(0, len(times), 40)], "time")
    scale = (np.nanpercentile(ours, PERCENTILE)
             / np.nanpercentile(theirs.values, PERCENTILE))
    return float(scale), len(times)


def compute_iwv_percentiles(first_year, last_year, workers=3):
    """Downloads ERA5 IWV and saves monthly IWV_QUANTILES per cell, scaled."""
    months = pd.date_range(f"{first_year}-01", f"{last_year}-12", freq="MS")
    download_climatology(months, "iwv", workers)
    quantiles = []
    for calendar_month in range(1, 13):
        offsets = range(-(WINDOW_MONTHS // 2), WINDOW_MONTHS // 2 + 1)
        window = {(calendar_month - 1 + k) % 12 + 1 for k in offsets}
        iwv = xarray.concat(
            [xarray.load_dataset(climatology_month_path(m, "iwv"))["iwv"]
             for m in months if m.month in window], "time")
        quantiles.append(iwv.quantile(np.array(IWV_QUANTILES) / 100, dim="time")
                         .assign_coords(quantile=list(IWV_QUANTILES))
                         .rename(quantile="percentile").astype(np.float32))
        print(f"  percentiles for month {calendar_month}: {iwv.sizes['time']} "
              "times", flush=True)
    raw = xarray.concat(quantiles, pd.Index(range(1, 13), name="month"))
    scale, num_times = scale_to_our_iwv()
    out = xarray.Dataset({"iwv_era5": raw, "iwv": (raw * scale).astype(np.float32)})
    out.attrs.update(
        description=(f"Percentiles of 6-hourly IWV (mm) for each grid cell and "
                     f"calendar month, over the {WINDOW_MONTHS} months centred on it, "
                     f"{first_year}-{last_year}. iwv_era5 is from ERA5's total "
                     "column water vapour; iwv is scaled to our 13-level IWV."),
        scale=scale,
        scale_note=(f"ratio of the {PERCENTILE:g}th percentiles of our IWV and "
                    f"ERA5's at {num_times} cached event times"))
    path = iwv_percentiles_path(first_year, last_year)
    model.save_netcdf(out, path)
    print(f"Scale to our IWV: {scale:.3f} (from {num_times} times)\nSaved {path}")
    return out


def iwv_percentile_rank(iwv, percentiles):
    """The climatological percentile of each cell's IWV, interpolated.

    `percentiles` is (percentile, lat, lon) for the month; below the lowest
    stored percentile the result is 0, above the highest it's 100.
    """
    levels = percentiles.percentile.values
    values = percentiles.values  # (percentile, lat, lon), increasing
    x = iwv.values
    rank = np.empty_like(x, dtype=float)
    below = x < values[0]
    above = x >= values[-1]
    index = np.clip((x[None] >= values).sum(0) - 1, 0, len(levels) - 2)
    lo = np.take_along_axis(values, index[None], 0)[0]
    hi = np.take_along_axis(values, index[None] + 1, 0)[0]
    fraction = np.clip((x - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
    rank[:] = levels[index] + fraction * (levels[index + 1] - levels[index])
    rank[below], rank[above] = 0.0, 100.0
    return iwv.copy(data=rank).rename("iwv_percentile")


# -----------------------------------------------------------------------------
# Detection
# -----------------------------------------------------------------------------


def load_thresholds(years=CLIMATOLOGY_YEARS):
    """IVT thresholds (month, lat, lon): the percentile, at least LOWER_LIMIT."""
    path = thresholds_path(*years)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: run `python gw2015.py thresholds` first.")
    percentile = xarray.load_dataset(path)["ivt_percentile"]
    return np.maximum(percentile, LOWER_LIMIT).rename("ivt_threshold")


def land_mask():
    """Land for landfall (lat, lon) on the region grid, as in section 3.4.

    ERA5's land-sea mask (land where above 0.5), with water bodies enclosed by
    land counted as land, and land masses smaller than MIN_LAND_AREA (islands)
    counted as ocean.
    """
    path = GW_DIR / "land_sea_mask.nc"
    if not path.exists():
        with quiet_fetches():
            lsm = model.fetch_era5([pd.Timestamp("2020-01-01")], ["land_sea_mask"],
                                   levels=[1000])["land_sea_mask"]
        model.save_netcdf(lsm.to_dataset(), path)
    lsm = crop(xarray.load_dataset(path)["land_sea_mask"])
    land = ndimage.binary_fill_holes(lsm.values > 0.5)
    labels, count = ndimage.label(land, structure=np.ones((3, 3)))
    areas = ndimage.sum(_cell_areas(lsm.lat.values, lsm.lon.size), labels,
                        range(1, count + 1))
    small = np.isin(labels, 1 + np.flatnonzero(areas < MIN_LAND_AREA))
    return xarray.DataArray(land & ~small, coords=lsm.coords, dims=lsm.dims)


@dataclasses.dataclass
class DetectedObject:
    """A contiguous region of IVT above the threshold, and whether it's an AR.

    Directions are bearings, in degrees clockwise from north. Points are
    (lat, lon), lon in [0, 360).
    """
    mask: np.ndarray            # (lat, lon) cells of the object, on the region grid
    num_cells: int
    area: float                 # km2
    centroid: tuple
    mean_ivt: tuple             # area-weighted (eastward, northward), kg m-1 s-1
    mean_direction: float
    coherent_fraction: float    # of cells with IVT within COHERENCE_ANGLE of the mean
    ends: tuple                 # A and B: the boundary cells furthest apart
    orientation: float          # mean azimuth of arc AB, pointed along the mean IVT
    axis: list                  # axis cells, in the direction of the mean IVT
    length: float               # km
    width: float                # km, area / length
    failed: tuple = ()          # criteria not met; empty for an AR
    landfall: tuple = None      # (lat, lon) for ARs; see _landfall
    landfall_peak: tuple = None  # (lat, lon): coastal cell of most onshore IVT
    axis_landfall: tuple = None  # where the axis first crosses the coast, for ARs

    @property
    def is_ar(self):
        return not self.failed


def _cell_areas(lat, num_lon):
    """Area (km2) of the 1 deg cells, (lat, lon)."""
    rows = EARTH_RADIUS ** 2 * np.radians(1.0) ** 2 * np.cos(np.radians(lat))
    return np.repeat(np.clip(rows, 0, None)[:, None], num_lon, axis=1)


def _bearing(east, north):
    return np.degrees(np.arctan2(east, north)) % 360


def _angle_between(a, b):
    """Smallest angle (deg) between two bearings."""
    return abs((a - b + 180) % 360 - 180)


def _to_vector(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                     np.sin(lat)], axis=-1)


def _to_lat_lon(vector):
    lat = np.degrees(np.arcsin(np.clip(vector[..., 2], -1, 1)))
    lon = np.degrees(np.arctan2(vector[..., 1], vector[..., 0])) % 360
    return lat, lon


def _distance(p, q):
    """Great-circle distance (km) between (lat, lon) points."""
    dot = np.clip(np.dot(_to_vector(*p), _to_vector(*q)), -1, 1)
    return float(EARTH_RADIUS * np.arccos(dot))


def _axis_length(cells, lat, lon, keep=None):
    """Length (km) along axis cells, skipping steps of two or more cells.

    `keep`, if given, says which cells count (e.g. those over the ocean): a step
    counts only if both its cells do.
    """
    length = 0.0
    for (i0, j0), (i1, j1) in zip(cells, cells[1:]):
        if max(abs(i1 - i0), abs(j1 - j0)) >= 2:
            continue
        if keep is not None and not (keep[i0, j0] and keep[i1, j1]):
            continue
        length += _distance((lat[i0], lon[j0]), (lat[i1], lon[j1]))
    return length


def _ends(mask, lat, lon):
    """A and B: the two boundary cells of the object furthest apart."""
    boundary = mask & ~ndimage.binary_erosion(mask, border_value=0)
    rows, cols = np.nonzero(boundary)
    vectors = _to_vector(lat[rows], lon[cols])
    k = np.argmin(vectors @ vectors.T)  # Smallest dot product: furthest apart.
    a, b = np.unravel_index(k, (rows.size, rows.size))
    return (rows[a], cols[a]), (rows[b], cols[b])


def _axis_and_orientation(mask, ivt, lat, lon, a, b):
    """The axis and the mean azimuth of arc AB (from A to B), as in section 3.3.

    Arc AB is split into as many segments as there are zonal or meridional cells
    between A and B, whichever is more. At the middle of each, the great circle
    perpendicular to the arc is followed (a half circle, 0.25 deg steps) and, of
    the object's cells it passes through, the one with the most IVT joins the axis.
    """
    if a == b:  # A single cell: no arc, and no orientation.
        return [a], np.nan
    va, vb = _to_vector(lat[a[0]], lon[a[1]]), _to_vector(lat[b[0]], lon[b[1]])
    normal = np.cross(va, vb)
    normal /= np.linalg.norm(normal)
    angle = np.arccos(np.clip(va @ vb, -1, 1))
    num_segments = max(abs(b[0] - a[0]), abs(b[1] - a[1]), 1)
    across = np.radians(np.arange(-90, 90.001, 0.25))
    cells, bearings = [], []
    for k in range(num_segments):
        t = angle * (k + 0.5) / num_segments
        point = (np.sin(angle - t) * va + np.sin(t) * vb) / np.sin(angle)
        tangent = np.cross(normal, point)  # Direction of travel from A to B.
        plat, plon = np.radians(_to_lat_lon(point))
        east = np.array([-np.sin(plon), np.cos(plon), 0])
        north = np.array([-np.sin(plat) * np.cos(plon), -np.sin(plat) * np.sin(plon),
                          np.cos(plat)])
        bearings.append(_bearing(tangent @ east, tangent @ north))

        line = np.cos(across)[:, None] * point + np.sin(across)[:, None] * normal
        line_lat, line_lon = _to_lat_lon(line)
        i = np.rint(line_lat - lat[0]).astype(int)
        j = np.rint(line_lon - lon[0]).astype(int)
        inside = (i >= 0) & (i < lat.size) & (j >= 0) & (j < lon.size)
        i, j = i[inside], j[inside]
        on_object = mask[i, j]
        if not on_object.any():
            continue
        i, j = i[on_object], j[on_object]
        best = np.argmax(ivt[i, j])
        cell = (int(i[best]), int(j[best]))
        if not cells or cells[-1] != cell:
            cells.append(cell)
    radians = np.radians(bearings)
    orientation = _bearing(np.sin(radians).mean(), np.cos(radians).mean())
    return cells, float(orientation)


def _onshore_ivt(u, v, land, lat, lon, i, j):
    """IVT at an ocean cell towards its adjoining land cells (max over them)."""
    best = -np.inf
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            ni, nj = i + di, j + dj
            if ((di, dj) == (0, 0) or not (0 <= ni < lat.size)
                    or not (0 <= nj < lon.size) or not land[ni, nj]):
                continue
            east = np.cos(np.radians(lat[i])) * dj
            norm = np.hypot(east, di)
            best = max(best, (u * east + v * di) / norm)
    return best


def _landfall(obj, u, v, land, lat, lon, ocean_length=LANDFALL_OCEAN_LENGTH,
              require_land=True, box=None, weighted=False):
    """Landfall of an AR: (position, peak), or None.

    As in section 3.4 by default: position and peak are both the AR's coastal
    cell with most onshore IVT. Coastal cells are the AR's ocean cells next to
    land. Onshore IVT is IVT towards an adjoining land cell (its component in
    that direction; the paper says "IVT strength", which this takes as the
    component). The mean IVT must be onshore there too, and at least
    `ocean_length` (km) of the axis must be over the ocean. With `require_land`
    (the paper's rule) the AR must also include land; without, reaching the
    coast is enough.

    `box` (lat_min, lat_max, lon_min, lon_max; deg E) keeps only the coastal
    cells in it. With `weighted`, the onshore test is on those cells' mean
    onshore IVT instead of the whole AR's mean IVT (which, for an AR curving in
    from the tropics, can point offshore while its IVT at the coast is onshore),
    and the position is the mean (lat, lon) of the cells with onshore IVT,
    weighted by it. The peak stays the cell with most onshore IVT, so if the AR
    splits at the coast the position can fall between its pieces, while the
    peak is in one of them.
    """
    mask = obj.mask
    if require_land and not (mask & land).any():
        return None
    coastal = mask & ~land & ndimage.binary_dilation(land, structure=np.ones((3, 3)))
    if box is not None:
        lat_min, lat_max, lon_min, lon_max = box
        coastal &= ((lat >= lat_min) & (lat <= lat_max))[:, None]
        coastal &= ((lon >= lon_min) & (lon <= lon_max))[None, :]
    cells = np.argwhere(coastal)
    if not len(cells):
        return None
    onshore = np.array([_onshore_ivt(u[i, j], v[i, j], land, lat, lon, i, j)
                        for i, j in cells])
    k = int(np.argmax(onshore))
    if onshore[k] <= 0:
        return None
    peak = (float(lat[cells[k, 0]]), float(lon[cells[k, 1]]))
    if weighted:
        if onshore.mean() <= 0:
            return None
    elif _onshore_ivt(*obj.mean_ivt, land, lat, lon, *cells[k]) <= 0:
        return None
    if (ocean_length > 0
            and _axis_length(obj.axis, lat, lon, keep=~land) < ocean_length):
        return None
    if not weighted:
        return peak, peak
    weights = np.clip(onshore, 0, None)
    position = (float(np.average(lat[cells[:, 0]], weights=weights)),
                float(np.average(lon[cells[:, 1]], weights=weights)))
    return position, peak


def _axis_landfall(axis, land, lat, lon):
    """Where the axis first goes from an ocean cell to a land cell."""
    for (i0, j0), (i1, j1) in zip(axis, axis[1:]):
        if not land[i0, j0] and land[i1, j1]:
            return (float((lat[i0] + lat[i1]) / 2), float((lon[j0] + lon[j1]) / 2))
    return None


def detect(ivt, threshold, land, length_min=LENGTH_MIN, iwv=None,
           iwv_threshold=None, poleward=True, ratio_min=RATIO_MIN,
           landfall_ocean_length=LANDFALL_OCEAN_LENGTH,
           landfall_requires_land=True, coherence=True,
           orientation_angle=ORIENTATION_ANGLE, landfall_box=None,
           landfall_weighted=False):
    """Finds the objects of IVT above `threshold` and tests which are ARs.

    Args:
        ivt: Dataset with `ivt`, `ivt_u`, `ivt_v` on (lat, lon), lat ascending and
            lon in [0, 360), as from analysis.py's IVT; cropped to the region here.
        threshold: (lat, lon) IVT threshold for the time, e.g.
            `load_thresholds().sel(month=...)`.
        land: from `land_mask()`.
        length_min: The length criterion (km).
        iwv, iwv_threshold: Optional IWV and (lat, lon) IWV threshold. If given,
            only cells with IWV at or above it are kept in the IVT objects, which
            can split them; the criteria apply to the pieces.
        poleward: Whether to apply the poleward IVT criterion. The object must
            not reach the equator either way.
        ratio_min: The length / width criterion.
        landfall_ocean_length: km of axis over the ocean a landfall needs.
        landfall_requires_land: Whether a landfall needs the AR to include land
            (as in the paper) or only to reach the coast.
        coherence: Whether to apply the coherence criterion. Its coherent
            fraction is computed either way.
        orientation_angle: Max angle (deg) between mean IVT and orientation.
        landfall_box, landfall_weighted: see _landfall's box and weighted.

    Returns:
        A list of DetectedObject, ARs and rejected objects alike.
    """
    ivt = crop(ivt)
    lat, lon = ivt.lat.values.astype(float), ivt.lon.values.astype(float)
    magnitude, u, v = (ivt[k].values for k in ("ivt", "ivt_u", "ivt_v"))
    land = land.values
    keep = magnitude >= crop(threshold).values
    if iwv_threshold is not None:
        keep &= crop(iwv).values >= crop(iwv_threshold).values
    labels, count = ndimage.label(keep, structure=np.ones((3, 3)))
    cell_area = _cell_areas(lat, lon.size)

    objects = []
    for label in range(1, count + 1):
        mask = labels == label
        weights = cell_area[mask]
        area = float(weights.sum())
        mean_u = float(np.average(u[mask], weights=weights))
        mean_v = float(np.average(v[mask], weights=weights))
        mean_direction = float(_bearing(mean_u, mean_v))
        deviation = _angle_between(_bearing(u[mask], v[mask]), mean_direction)
        coherent = float(np.mean(deviation <= COHERENCE_ANGLE))

        a, b = _ends(mask, lat, lon)
        axis, orientation = _axis_and_orientation(mask, magnitude, lat, lon, a, b)
        # The arc has no direction of its own: point it, and the axis, along the
        # mean IVT, so the orientation test compares lines, not arrows.
        if _angle_between(orientation, mean_direction) > 90:
            a, b, axis = b, a, axis[::-1]
            orientation = (orientation + 180) % 360
        length = _axis_length(axis, lat, lon)
        width = area / length if length else np.inf

        rows, cols = np.nonzero(mask)
        failed = tuple(name for name, ok in (
            ("coherence", not coherence or coherent >= 1 - COHERENCE_FRACTION),
            ("poleward", not poleward or mean_v > POLEWARD_MIN),
            ("equator", lat[rows].min() > 0),
            ("orientation",
             _angle_between(orientation, mean_direction) <= orientation_angle),
            ("length", length > length_min),
            (f"length/width {length/width:.2f}", length > ratio_min * width),
        ) if not ok)
        obj = DetectedObject(
            mask=mask, num_cells=int(mask.sum()), area=area,
            centroid=(float(np.average(lat[rows], weights=weights)),
                      float(np.average(lon[cols], weights=weights))),
            mean_ivt=(mean_u, mean_v), mean_direction=mean_direction,
            coherent_fraction=coherent,
            ends=((float(lat[a[0]]), float(lon[a[1]])),
                  (float(lat[b[0]]), float(lon[b[1]]))),
            orientation=orientation,
            axis=[(int(i), int(j)) for i, j in axis],
            length=length, width=width, failed=failed)
        if obj.is_ar:
            found = _landfall(obj, u, v, land, lat, lon, landfall_ocean_length,
                              landfall_requires_land, landfall_box,
                              landfall_weighted)
            obj.landfall, obj.landfall_peak = found or (None, None)
            obj.axis_landfall = _axis_landfall(obj.axis, land, lat, lon)
        obj.axis = [(float(lat[i]), float(lon[j])) for i, j in obj.axis]
        objects.append(obj)
    return objects


def west_coast_ar(objects, which="landfall"):
    """The AR reaching the US West Coast nearest REFERENCE_LAT, or None.

    `which` is "landfall" (the paper's) or "axis_landfall".
    """
    lat_min, lat_max = US_WEST_COAST_LATS
    hits = [o for o in objects if o.is_ar and getattr(o, which) is not None
            and lat_min <= getattr(o, which)[0] <= lat_max
            and US_WEST_COAST_LONS[0] <= getattr(o, which)[1] - 360 <= US_WEST_COAST_LONS[1]]
    return min(hits, key=lambda o: abs(getattr(o, which)[0] - REFERENCE_LAT),
               default=None)


# -----------------------------------------------------------------------------
# Plots of sample events
# -----------------------------------------------------------------------------


def _map_axes(ax, title):
    """Sets up one Pacific-centred map panel."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    ax.set_extent(PLOT_EXTENT, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="#f0efec", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6, edgecolor="#5f5e5a")
    ax.add_feature(cfeature.STATES, linewidth=0.3, edgecolor="#a3a29d")
    ax.set_title(title, fontsize=10, loc="left")
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#d6d5d0")
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"size": 8, "color": "#5f5e5a"}


def _halo(width=3.5):
    import matplotlib.patheffects as patheffects
    return [patheffects.withStroke(linewidth=width, foreground="white")]


def _draw_objects(ax, objects, lat, lon, label=None, detail=True,
                  all_failures=False):
    """Outlines objects: ARs in black, rejected ones dashed grey.

    Rejected objects smaller than MIN_CELLS_TO_LABEL are skipped. With `detail`,
    ARs also get their axis, arc AB and landfall, and rejected objects are
    labelled with the first criterion they fail (or all of them, with
    `all_failures`). `label(obj)` instead
    gives the text placed on every labelled object. Returns a line per AR centred
    on the map, for the corner text.
    """
    import cartopy.crs as ccrs

    data = ccrs.PlateCarree()
    lines = []
    for obj in sorted(objects, key=lambda o: o.is_ar):
        if not obj.is_ar and obj.num_cells < MIN_CELLS_TO_LABEL:
            continue
        mask = obj.mask.astype(float)
        if obj.is_ar:
            ax.contour(lon, lat, mask, levels=[0.5], colors="#1a1a19",
                       linewidths=1.8, transform=data, zorder=4)
        else:
            ax.contour(lon, lat, mask, levels=[0.5], colors="#7d7c77",
                       linewidths=0.9, linestyles="--", transform=data, zorder=3)
        if label is not None:
            ax.text(obj.centroid[1], obj.centroid[0], label(obj), fontsize=7.5,
                    color="#1a1a19" if obj.is_ar else "#5f5e5a",
                    weight="bold" if obj.is_ar else "normal", ha="center",
                    va="center", path_effects=_halo(), transform=data, zorder=6,
                    clip_on=True)
        if not detail:
            continue
        if not obj.is_ar:
            if label is None:
                ax.text(obj.centroid[1], obj.centroid[0],
                        ",\n".join(obj.failed) if all_failures else obj.failed[0],
                        fontsize=7, color="#5f5e5a", style="italic", ha="center",
                        va="center", path_effects=_halo(), transform=data,
                        zorder=4, clip_on=True)
            continue
        (lat_a, lon_a), (lat_b, lon_b) = obj.ends
        ax.plot([lon_a, lon_b], [lat_a, lat_b], color="#5f5e5a", linewidth=1,
                linestyle=":", transform=ccrs.Geodetic(), zorder=4)
        axis_lat, axis_lon = zip(*obj.axis)
        ax.plot(axis_lon, axis_lat, color=AXIS_COLOR, linewidth=1.8, marker="o",
                markersize=2.5, path_effects=_halo(), transform=data, zorder=5)
        text = f"AR: {obj.length:.0f} km, L/W {obj.length / obj.width:.1f}"
        if obj.axis_landfall is not None:
            ax.plot(obj.axis_landfall[1], obj.axis_landfall[0], marker="o",
                    markersize=8, markerfacecolor="none", markeredgecolor=AXIS_COLOR,
                    markeredgewidth=1.8, transform=data, zorder=6)
        if obj.landfall is not None:
            if obj.landfall_peak != obj.landfall:
                ax.plot(obj.landfall_peak[1], obj.landfall_peak[0], marker="D",
                        markersize=6, markerfacecolor="white",
                        markeredgecolor=plot_ivt.MARKER_COLOR, markeredgewidth=1.6,
                        transform=data, zorder=7)
            ax.plot(obj.landfall[1], obj.landfall[0], marker="o", markersize=8,
                    markerfacecolor=plot_ivt.MARKER_COLOR, markeredgecolor="white",
                    markeredgewidth=1.3, transform=data, zorder=8)
            text += f", landfall {obj.landfall[0]:.0f}\N{DEGREE SIGN}N"
        lon_min, lon_max, lat_min, lat_max = PLOT_EXTENT
        if (lon_min <= obj.centroid[1] <= lon_max
                and lat_min <= obj.centroid[0] <= lat_max):
            lines.append(text)
    return lines


def _corner_text(ax, lines):
    ax.text(0.99, 0.98, "\n".join(lines), transform=ax.transAxes, ha="right",
            va="top", fontsize=7.5, color="#2b2a27",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2})


def _ivt_mesh(ax, region, ivt_min=plot_ivt.IVT_LEVELS[0]):
    import cartopy.crs as ccrs
    import matplotlib.colors as mcolors

    levels, colors = plot_ivt.ivt_levels(ivt_min)
    cmap = mcolors.ListedColormap(colors)
    cmap.set_over("#0a2a54")
    norm = mcolors.BoundaryNorm(levels, cmap.N)
    return ax.pcolormesh(region.lon, region.lat,
                         region.ivt.where(region.ivt >= levels[0]),
                         cmap=cmap, norm=norm, transform=ccrs.PlateCarree(),
                         shading="nearest")


DETECTION_KEY = (
    "Black outline: AR, with its axis (orange) and arc AB (dotted).  Red dot: "
    "landfall (GW2015).  Orange ring: where the axis\ncrosses the coast.  Dashed "
    "grey: above the IVT threshold but not an AR, labelled with the first criterion "
    "failed.")


def draw_detections(panels, suptitle):
    """IVT maps with the detected objects outlined, one panel per entry.

    `panels` holds (title, ivt dataset or None, objects). ARs are outlined in
    black, with their axis, arc AB (dotted) and landfall; rejected objects are
    dashed grey, labelled with the first criterion they fail.
    """
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    proj = ccrs.PlateCarree(central_longitude=180)  # Pacific-centred map
    ncols = min(len(panels), 3)
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.0 * ncols, 3.3 * nrows + 1.3),
                             subplot_kw={"projection": proj}, squeeze=False,
                             layout="constrained")
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)

    mesh = None
    for ax, (title, ivt, objects) in zip(axes.flat, panels):
        _map_axes(ax, title)
        if ivt is None:
            continue
        region = crop(ivt)
        mesh = _ivt_mesh(ax, region)
        lines = _draw_objects(ax, objects, region.lat.values, region.lon.values)
        _corner_text(ax, lines or ["no AR detected"])

    if mesh is not None:
        cbar = fig.colorbar(mesh, ax=axes, orientation="horizontal", extend="max",
                            shrink=0.6, aspect=40, pad=0.02)
        cbar.set_label("IVT (kg m$^{-1}$ s$^{-1}$), unshaded below 250.  "
                       + DETECTION_KEY, fontsize=9)
        cbar.ax.tick_params(labelsize=8)
    fig.suptitle(suptitle, fontsize=12)
    return fig


def load_event_ivt(event, leads=(1, 3, 5, 7)):
    """The IVT analysis.py cached for an event, keyed by lead in days (None for
    ERA5) and then valid time; None before a forecast starts."""
    folder = analysis.event_dir(event)
    times = analysis.event_times(event)
    ivt = {None: {t: xarray.load_dataset(analysis.era5_ivt_path(t, folder))
                  for t in times}}
    for lead in leads:
        init_time, num_steps = analysis.forecast_window(event, lead)
        path = analysis.forecast_ivt_path(init_time, num_steps, folder)
        forecast = xarray.load_dataset(path).swap_dims(time="valid_time")
        ivt[lead] = {t: (forecast.sel(valid_time=t).drop_vars("time")
                         if t in forecast.valid_time else None) for t in times}
    return ivt


def detect_event(event, thresholds, land, leads=(1, 3, 5, 7), length_min=LENGTH_MIN):
    """Runs the detection on the IVT analysis.py cached for an event.

    Returns (ivt, detections), both keyed by lead in days (None for ERA5) and then
    valid time; there are no detections before a forecast starts.
    """
    ivt = load_event_ivt(event, leads)
    detections = {lead: {t: ([] if ds is None else
                             detect(ds, thresholds.sel(month=t.month), land,
                                    length_min))
                         for t, ds in by_time.items()}
                  for lead, by_time in ivt.items()}
    return ivt, detections


def plot_sample_event(event, ivt, detections, threshold_name, suffix=""):
    """GIF of the detections over an event (ERA5 and forecasts), PNG at the max."""
    max_time = event["Max Date"]

    def figure(t):
        panels = []
        for lead in ivt:
            if lead is None:
                title = f"ERA5 (observed)\nvalid {t:%Y-%m-%d %H}Z"
            else:
                title = analysis.forecast_title(event, lead, t)
            panels.append((title, ivt[lead][t], detections[lead][t]))
        offset = (t - max_time) // pd.Timedelta(hours=1)
        when = f"{offset:+d}h from event max" if offset else "event max"
        return draw_detections(
            panels, f"GW2015 AR detection, valid {t:%Y-%m-%d %H}Z ({when}); "
                    f"IVT threshold: {threshold_name}")

    stem = analysis.event_dir(event) / f"gw2015_{max_time:%Y%m%dT%H}{suffix}"
    fig = figure(max_time)
    fig.savefig(f"{stem}_max.png", dpi=130)
    import matplotlib.pyplot as plt
    plt.close(fig)
    plot_ivt.save_gif((figure(t) for t in ivt[None]), pathlib.Path(f"{stem}.gif"),
                      seconds_per_frame=1.5,
                      reserved_colors=(AXIS_COLOR, "#1a1a19", "#7d7c77", "#5f5e5a"))
    print(f"Saved {stem}_max.png\nSaved {stem}.gif")


# -----------------------------------------------------------------------------
# IWV, for comparison with the detections
# -----------------------------------------------------------------------------

IWV_ERA5_VARS = ("specific_humidity", "geopotential", "geopotential_at_surface")


def era5_iwv_path(valid_time, folder):
    return folder / f"iwv_era5_{valid_time:%Y%m%dT%H}.nc"


def forecast_iwv_path(init_time, num_steps, folder):
    return analysis.forecast_iwv_path(init_time, num_steps, folder)


def fetch_era5_iwv(valid_time, levels, folder):
    """Caches ERA5 IWV at `valid_time`, on the same levels and grid as our IVT."""
    era5 = model.fetch_era5([valid_time], IWV_ERA5_VARS, levels)
    iwv = plot_ivt.compute_iwv(era5.isel(time=0), era5["geopotential_at_surface"])
    model.save_netcdf(iwv.to_dataset(), era5_iwv_path(valid_time, folder))


def forecast_iwv(forward, task, init_time, num_steps, folder):
    """Reruns a forecast analysis.py made (only its IVT is cached) and caches IWV.

    Also checks that the rerun reproduces the cached IVT.
    """
    dataset = model.fetch_era5_inputs(init_time, task, num_steps, folder)
    t0 = time.time()
    predictions = model.run_forecast(forward, task, dataset, num_steps)
    predictions = predictions.isel(sample=0, batch=0)
    surface = dataset["geopotential_at_surface"]
    iwv = plot_ivt.compute_iwv(predictions, surface)
    ivt = plot_ivt.compute_ivt(predictions[list(analysis.IVT_INPUT_VARS)], surface)
    cached = xarray.load_dataset(analysis.forecast_ivt_path(init_time, num_steps, folder))
    difference = float(np.abs(ivt.ivt - cached.ivt).max())
    print(f"  {init_time:%Y-%m-%d %H}Z, {num_steps} steps: {time.time() - t0:.0f}s; "
          f"max IVT difference from the cached run {difference:.2g}")
    iwv = iwv.assign_coords(
        valid_time=("time", (init_time + pd.to_timedelta(iwv.time.values)).values))
    iwv.attrs["ivt_max_abs_difference_from_cached_run"] = difference
    model.save_netcdf(iwv.to_dataset(), forecast_iwv_path(init_time, num_steps, folder))


def ensure_iwv(events, leads):
    """Computes the IWV the events need that isn't cached yet.

    ERA5 downloads in the background while the forecasts rerun.
    """
    jobs = [(event, lead) for event in events for lead in leads
            if not forecast_iwv_path(*analysis.forecast_window(event, lead),
                                     analysis.event_dir(event)).exists()]
    missing_era5 = [(t, analysis.event_dir(event)) for event in events
                    for t in analysis.event_times(event)
                    if not era5_iwv_path(t, analysis.event_dir(event)).exists()]
    if not jobs and not missing_era5:
        return
    config, ckpt = model.load_model()
    levels = config.task.pressure_levels
    downloader = analysis.Downloader()
    try:
        for t, folder in missing_era5:
            downloader.submit(era5_iwv_path(t, folder), fetch_era5_iwv, t, levels,
                              folder)
        if jobs:
            print(f"Rerunning {len(jobs)} forecasts for IWV ...")
            forward = model.build_forward(config, ckpt)
            with quiet_fetches():
                for event, lead in jobs:
                    init_time, num_steps = analysis.forecast_window(event, lead)
                    forecast_iwv(forward, config.task, init_time, num_steps,
                                 analysis.event_dir(event))
        for t, folder in missing_era5:
            downloader.wait(era5_iwv_path(t, folder))
    finally:
        downloader.close()


def load_iwv(event, leads):
    """IWV keyed by lead (None for ERA5) and valid time, like `detect_event`'s IVT."""
    folder = analysis.event_dir(event)
    times = analysis.event_times(event)
    iwv = {None: {t: xarray.load_dataset(era5_iwv_path(t, folder)).iwv for t in times}}
    for lead in leads:
        path = forecast_iwv_path(*analysis.forecast_window(event, lead), folder)
        forecast = xarray.load_dataset(path).iwv.swap_dims(time="valid_time")
        iwv[lead] = {t: (forecast.sel(valid_time=t).drop_vars("time")
                         if t in forecast.valid_time else None) for t in times}
    return iwv


def draw_iwv(rows, suptitle):
    """A row per source: IVT with the detections, IWV, its percentile, IVT / IWV.

    `rows` holds (title, ivt dataset or None, iwv or None, threshold, IWV
    percentiles for the month or None, objects). The IWV percentile column is
    left out if no row has percentiles. Objects are labelled with their mean IWV,
    median IWV percentile, and total IVT / total IWV.
    """
    import cartopy.crs as ccrs
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    data = ccrs.PlateCarree()
    with_percentile = any(row[4] is not None for row in rows)
    ncols = 4 if with_percentile else 3
    fig, axes = plt.subplots(len(rows), ncols,
                             figsize=(5.5 * ncols, 2.85 * len(rows) + 1.7),
                             subplot_kw={"projection": ccrs.PlateCarree(
                                 central_longitude=180)},
                             squeeze=False, layout="constrained")
    iwv_cmap = mcolors.ListedColormap(IWV_COLORS)
    iwv_cmap.set_over("#002910")
    iwv_norm = mcolors.BoundaryNorm(IWV_LEVELS, iwv_cmap.N)
    pct_cmap = mcolors.ListedColormap(IWV_PERCENTILE_COLORS)
    pct_norm = mcolors.BoundaryNorm(IWV_PERCENTILE_LEVELS, pct_cmap.N)
    wind_cmap = mcolors.ListedColormap(WIND_COLORS)
    wind_cmap.set_over("#2d004b")
    wind_norm = mcolors.BoundaryNorm(WIND_LEVELS, wind_cmap.N)

    titles = ["IWV", "IVT / IWV, where IVT is above the threshold"]
    if with_percentile:
        titles.insert(1, f"IWV percentile ({IWV_YEARS[0]}-{IWV_YEARS[1]})")
    meshes = [None] * ncols
    for row, (title, ivt, iwv, threshold, percentiles, objects) in zip(axes, rows):
        for ax, column in zip(row, [title, *titles]):
            _map_axes(ax, column)
        if ivt is None:
            continue
        region, water = crop(ivt), crop(iwv)
        lat, lon = region.lat.values, region.lon.values
        ivt_values, iwv_values = region.ivt.values, water.values

        meshes[0] = _ivt_mesh(row[0], region)
        _corner_text(row[0], _draw_objects(row[0], objects, lat, lon)
                     or ["no AR detected"])

        meshes[1] = row[1].pcolormesh(lon, lat, water.where(water >= IWV_LEVELS[0]),
                                      cmap=iwv_cmap, norm=iwv_norm, transform=data,
                                      shading="nearest")
        row[1].contour(lon, lat, iwv_values, levels=[IWV_AR], colors="white",
                       linewidths=1.0, transform=data, zorder=2)
        _draw_objects(row[1], objects, lat, lon, detail=False,
                      label=lambda o: f"{iwv_values[o.mask].mean():.0f} mm")

        if with_percentile:
            rank = iwv_percentile_rank(water, percentiles)
            rank_values = rank.values
            meshes[2] = row[2].pcolormesh(
                lon, lat, rank.where(rank >= IWV_PERCENTILE_LEVELS[0]), cmap=pct_cmap,
                norm=pct_norm, transform=data, shading="nearest")
            _draw_objects(row[2], objects, lat, lon, detail=False,
                          label=lambda o: f"p{np.median(rank_values[o.mask]):.0f}")

        wind = (region.ivt / water).where(region.ivt > crop(threshold))
        meshes[-1] = row[-1].pcolormesh(lon, lat, wind, cmap=wind_cmap,
                                        norm=wind_norm, transform=data,
                                        shading="nearest")
        _draw_objects(row[-1], objects, lat, lon, detail=False,
                      label=lambda o: f"{ivt_values[o.mask].sum() / iwv_values[o.mask].sum():.0f} m/s")

    labels = [
        ("IVT (kg m$^{-1}$ s$^{-1}$), unshaded below 250", "max"),
        (f"IWV (mm), unshaded below {IWV_LEVELS[0]}; white contour: {IWV_AR:g} mm. "
         "Labels: object mean", "max"),
        ("IVT / IWV (m s$^{-1}$), the moisture-weighted wind. Labels: object total "
         "IVT / total IWV", "max"),
    ]
    if with_percentile:
        labels.insert(2, (
            f"Percentile of IWV for the cell and time of year, unshaded below "
            f"{IWV_PERCENTILE_LEVELS[0]}.\nLabels: object median", "neither"))
    for j, (mesh, (label, extend)) in enumerate(zip(meshes, labels)):
        if mesh is None:
            continue
        cbar = fig.colorbar(mesh, ax=axes[:, j], orientation="horizontal",
                            extend=extend, shrink=0.92, aspect=30, pad=0.01,
                            format="%g")
        cbar.set_label(label, fontsize=8.5)
        cbar.ax.tick_params(labelsize=8)
    fig.suptitle(suptitle + "\nBlack outline: AR; dashed grey: object above the IVT "
                 "threshold that isn't an AR (left: labelled with the first criterion "
                 "failed, plus axis and landfall as in the gw2015 plots).",
                 fontsize=11)
    return fig


def load_iwv_percentiles(years=IWV_YEARS):
    """IWV percentiles (month, percentile, lat, lon), or None if not computed."""
    path = iwv_percentiles_path(*years)
    return xarray.load_dataset(path)["iwv"] if path.exists() else None


def plot_iwv_event(event, ivt, iwv, detections, thresholds, threshold_name):
    """GIF of IVT, IWV (and its percentile) over an event"""
    import matplotlib.pyplot as plt

    max_time = event["Max Date"]
    percentiles = load_iwv_percentiles()

    def figure(t):
        rows = []
        for lead in ivt:
            if lead is None:
                title = f"ERA5 (observed), valid {t:%Y-%m-%d %H}Z"
            else:
                init = analysis.forecast_window(event, lead)[0]
                hours = (t - init) // pd.Timedelta(hours=1)
                title = (f"{lead}-day forecast, init {init:%m-%d %H}Z "
                         + (f"(+{hours}h)" if hours > 0 else "(not started)"))
            rows.append((title, ivt[lead][t], iwv[lead][t],
                         thresholds.sel(month=t.month),
                         None if percentiles is None else percentiles.sel(month=t.month),
                         detections[lead][t]))
        offset = (t - max_time) // pd.Timedelta(hours=1)
        when = f"{offset:+d}h from event max" if offset else "event max"
        return draw_iwv(rows, f"IVT and IWV, valid {t:%Y-%m-%d %H}Z ({when}); "
                              f"GW2015 IVT threshold: {threshold_name}")

    stem = analysis.event_dir(event) / f"gw2015_iwv_{max_time:%Y%m%dT%H}"
    plot_ivt.save_gif((figure(t) for t in ivt[None]), pathlib.Path(f"{stem}.gif"),
                      seconds_per_frame=2.0, dpi=80,
                      reserved_colors=(AXIS_COLOR, "#1a1a19", "#7d7c77", "#5f5e5a",
                                       *IWV_COLORS, *IWV_PERCENTILE_COLORS,
                                       *WIND_COLORS))
    print(f"Saved {stem}.gif")


# -----------------------------------------------------------------------------
# GW2015 with IWV: comparison of variants
# -----------------------------------------------------------------------------

# GW2015 with IWV: the IVT objects keep only their cells with IWV at or above a
# threshold, which can split them; then the GW2015 criteria, with a shorter
# length, a smaller length / width and landfall not needing any of the axis over
# the ocean. Two sets of thresholds: climatological (IVT as in GW2015, IWV
# min(85th percentile, 20 mm)) and constant.
IWV_OBJECT_PERCENTILE = 85.0
IWV_OBJECT_CAP = 20.0        # mm: the climatological IWV threshold is min(p85, this).
FIXED_IVT = 200.0            # kg m-1 s-1
FIXED_IWV = 20.0             # mm
IWV_LENGTH_MIN = 1000.0      # km
IWV_RATIO_MIN = 1.5
VARIANTS = {
    "climatology": (f"IVT \u2265 p{PERCENTILE:g} (\u2265 {LOWER_LIMIT:g}), IWV "
                    f"\u2265 min(p{IWV_OBJECT_PERCENTILE:g}, {IWV_OBJECT_CAP:g} mm)"),
    "fixed": f"IVT \u2265 {FIXED_IVT:g}, IWV \u2265 {FIXED_IWV:g} mm",
    "hybrid": (f"IVT \u2265 max(p{PERCENTILE:g}, {FIXED_IVT:g}), IWV \u2265 "
               f"{FIXED_IWV:g} mm"),
}
ARROW_STRIDE = 3       # Grid cells (degrees) between IVT arrows.
ARROW_COLOR = "#5f5e5a"


def variant_thresholds(variant, thresholds, percentiles, month):
    """(IVT, IWV) thresholds (lat, lon) of a variant for the month."""
    ivt_threshold = thresholds.sel(month=month)
    if variant == "fixed":
        return (xarray.full_like(ivt_threshold, FIXED_IVT),
                xarray.full_like(ivt_threshold, FIXED_IWV))
    if variant == "hybrid":
        return (np.maximum(ivt_threshold, FIXED_IVT),
                xarray.full_like(ivt_threshold, FIXED_IWV))
    pct = percentiles.sel(month=month, percentile=IWV_OBJECT_PERCENTILE)
    return ivt_threshold, np.minimum(pct, IWV_OBJECT_CAP)


# The rule chosen from the comparison: hybrid thresholds, length / width > 1.
HYBRID_RATIO_MIN = 1.0
# No coherence criterion, and mean IVT within 75 deg of the orientation (not 45):
# the paper's coherence compares each cell with the whole object's mean IVT, so it
# rejects ARs that curve smoothly, like plumes drawing tropical moisture from far
# to the south and east into California (e.g. 2025-12-23), whose orientation then
# also strays from their mean IVT. Testing coherence in ~400 km boxes instead
# rejected no objects at all: at 1 deg, IVT direction only turns over long
# distances. (The arc is pointed along the mean IVT, so 90 deg would mean no
# orientation criterion.)
HYBRID_ORIENTATION_ANGLE = 75.0
# Landfall only on the coast in the maps' box (lat, lat, lon, lon; deg E), at
# the onshore-IVT-weighted position of the AR's coastal cells there; see
# _landfall. A big AR can reach other coasts (Mexico's, even the Caribbean's).
HYBRID_LANDFALL_BOX = (plot_ivt.LAT_MIN, plot_ivt.LAT_MAX,
                       plot_ivt.LON_MIN % 360, plot_ivt.LON_MAX % 360)


def detect_hybrid(ivt, iwv, thresholds, land, month, **options):
    """The chosen detection: IVT >= max(p85, FIXED_IVT), IWV >= FIXED_IWV, length
    > IWV_LENGTH_MIN, length / width > HYBRID_RATIO_MIN, no poleward criterion
    (zonal and southward ARs reach California too), no coherence criterion and
    orientation within HYBRID_ORIENTATION_ANGLE (see there), landfall in
    HYBRID_LANDFALL_BOX at the IVT-weighted position of the coastal cells, and
    landfall not needing any of the axis over the ocean, nor the AR to include land: with IVT and IWV this high needed over land, ARs often stop
    at the coastline, so reaching the coast is enough. `options` override
    detect()'s arguments, for testing."""
    ivt_threshold, iwv_threshold = variant_thresholds("hybrid", thresholds, None,
                                                      month)
    return detect(ivt, ivt_threshold, land, IWV_LENGTH_MIN, iwv=iwv,
                  iwv_threshold=iwv_threshold, poleward=False,
                  **{"ratio_min": HYBRID_RATIO_MIN, "landfall_ocean_length": 0,
                     "landfall_requires_land": False, "coherence": False,
                     "orientation_angle": HYBRID_ORIENTATION_ANGLE,
                     "landfall_box": HYBRID_LANDFALL_BOX, "landfall_weighted": True,
                     **options})


def detect_variants(event, thresholds, land, percentiles, leads=(1, 3, 5, 7)):
    """Runs every variant on an event.

    Returns (ivt, detections, ivt_thresholds): detections are keyed by variant,
    lead and valid time; ivt_thresholds by variant and valid time.
    """
    ivt = load_event_ivt(event, leads)
    iwv = load_iwv(event, leads)
    times = list(ivt[None])
    limits = {v: {t: variant_thresholds(v, thresholds, percentiles, t.month)
                  for t in times} for v in VARIANTS}
    detections = {
        v: {lead: {t: ([] if ds is None else detect(
                ds, limits[v][t][0], land, IWV_LENGTH_MIN, iwv=iwv[lead][t],
                iwv_threshold=limits[v][t][1], ratio_min=IWV_RATIO_MIN,
                landfall_ocean_length=0))
                   for t, ds in by_time.items()}
            for lead, by_time in ivt.items()}
        for v in VARIANTS}
    return ivt, detections, {v: {t: lim[0] for t, lim in by_time.items()}
                             for v, by_time in limits.items()}


IVT_OBJECT_COLOR = "#2f9e9a"  # Outline of the IVT objects, before the IWV threshold.


def _ivt_arrows(ax, region):
    """IVT direction and strength everywhere, every ARROW_STRIDE cells."""
    import cartopy.crs as ccrs

    sub = region.isel(lat=slice(None, None, ARROW_STRIDE),
                      lon=slice(None, None, ARROW_STRIDE))
    return ax.quiver(sub.lon.values, sub.lat.values, sub.ivt_u.values,
                     sub.ivt_v.values, transform=ccrs.PlateCarree(),
                     color=ARROW_COLOR, scale=15000, width=0.0022, headwidth=3.5,
                     headlength=4, zorder=2.5)


def draw_comparison(rows, suptitle):
    """A row per source, a column per variant: IVT and the detections.

    `rows` holds (title, ivt dataset or None, {variant: objects},
    {variant: IVT threshold}). The objects of IVT above the threshold, before the
    IWV threshold, are outlined in teal.
    """
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    data = ccrs.PlateCarree()
    ncols = len(VARIANTS)
    fig, axes = plt.subplots(len(rows), ncols,
                             figsize=(5.8 * ncols, 2.95 * len(rows) + 1.6),
                             subplot_kw={"projection": ccrs.PlateCarree(
                                 central_longitude=180)},
                             squeeze=False, layout="constrained")
    mesh = arrows = None
    for row, (title, ivt, by_variant, ivt_limits) in zip(axes, rows):
        for ax, (variant, name) in zip(row, VARIANTS.items()):
            _map_axes(ax, f"{title}\n{name}")
            if ivt is None:
                continue
            region = crop(ivt)
            lat, lon = region.lat.values, region.lon.values
            mesh = _ivt_mesh(ax, region)
            arrows = _ivt_arrows(ax, region)
            above = region.ivt.values >= crop(ivt_limits[variant]).values
            labels, count = ndimage.label(above, structure=np.ones((3, 3)))
            sizes = ndimage.sum(above, labels, range(1, count + 1))
            big = np.isin(labels, 1 + np.flatnonzero(sizes >= MIN_CELLS_TO_LABEL))
            if big.any():
                ax.contour(lon, lat, big.astype(float), levels=[0.5],
                           colors=IVT_OBJECT_COLOR, linewidths=1.3,
                           transform=data, zorder=3)
            lines = _draw_objects(ax, by_variant[variant], lat, lon)
            _corner_text(ax, lines or ["no AR detected"])
    if arrows is not None:
        axes[-1, -1].quiverkey(arrows, 0.86, -0.13, 500, "500 kg m$^{-1}$ s$^{-1}$",
                               labelpos="E", coordinates="axes",
                               fontproperties={"size": 8})
    if mesh is not None:
        cbar = fig.colorbar(mesh, ax=axes, orientation="horizontal", extend="max",
                            shrink=0.6, aspect=40, pad=0.015)
        cbar.set_label("IVT (kg m$^{-1}$ s$^{-1}$), unshaded below 250; arrows "
                       "everywhere.\n" + DETECTION_KEY + "\nTeal: the objects of "
                       "IVT above the threshold, before the IWV threshold.",
                       fontsize=9)
        cbar.ax.tick_params(labelsize=8)
    fig.suptitle(suptitle, fontsize=12)
    return fig


def plot_comparison(event, ivt, detections, ivt_limits):
    """GIF of the variants over an event, and PNG at the max."""
    import matplotlib.pyplot as plt

    max_time = event["Max Date"]

    def figure(t):
        rows = []
        for lead in ivt:
            if lead is None:
                title = f"ERA5, valid {t:%Y-%m-%d %H}Z"
            else:
                init = analysis.forecast_window(event, lead)[0]
                hours = (t - init) // pd.Timedelta(hours=1)
                title = (f"{lead}-day forecast, init {init:%m-%d %H}Z "
                         + (f"(+{hours}h)" if hours > 0 else "(not started)"))
            rows.append((title, ivt[lead][t],
                         {v: detections[v][lead][t] for v in VARIANTS},
                         {v: ivt_limits[v][t] for v in VARIANTS}))
        offset = (t - max_time) // pd.Timedelta(hours=1)
        when = f"{offset:+d}h from event max" if offset else "event max"
        return draw_comparison(
            rows, f"AR detection (GW2015 with IWV), valid {t:%Y-%m-%d %H}Z "
                  f"({when}).\nClimatological, constant and hybrid thresholds; IVT p"
                  f"{PERCENTILE:g} {CLIMATOLOGY_YEARS[0]}-{CLIMATOLOGY_YEARS[1]}, "
                  f"IWV percentiles {IWV_YEARS[0]}-{IWV_YEARS[1]}.\nLength > "
                  f"{IWV_LENGTH_MIN:g} km, length / width > {IWV_RATIO_MIN:g}, no "
                  f"ocean length for landfall")

    stem = analysis.event_dir(event) / f"gw2015_{max_time:%Y%m%dT%H}_comparison"
    fig = figure(max_time)
    fig.savefig(f"{stem}_max.png", dpi=110)
    plt.close(fig)
    plot_ivt.save_gif((figure(t) for t in ivt[None]), pathlib.Path(f"{stem}.gif"),
                      seconds_per_frame=2.0, dpi=85,
                      reserved_colors=(AXIS_COLOR, "#1a1a19", "#7d7c77", "#5f5e5a",
                                       IVT_OBJECT_COLOR))
    print(f"Saved {stem}_max.png\nSaved {stem}.gif")


def comparison_table(event, detections):
    """US West Coast landfall latitude by source, time and variant."""
    short = {"climatology": "clim", "fixed": "fixed", "hybrid": "hyb"}
    columns = {}
    for lead in detections["climatology"]:
        name = analysis.source_name(lead).replace(" forecast", "")
        for variant, label in short.items():
            columns[name, label] = {
                t: (round(ar.landfall[0], 1)
                    if (ar := west_coast_ar(objects)) else np.nan)
                for t, objects in detections[variant][lead].items()}
    table = pd.DataFrame(columns)
    table.index = table.index.strftime("%m-%d %HZ")
    return table


def landfall_table(event, detections):
    """US West Coast latitude by source and time: GW2015, axis crossing, old."""
    old = pd.read_csv(next(analysis.event_dir(event).glob("ar_*_coast_max.csv")),
                      parse_dates=["valid_time"]).set_index(["source", "valid_time"])
    columns = {}
    for lead, by_time in detections.items():
        name = analysis.source_name(lead).replace(" forecast", "")
        for label, which in (("GW2015", "landfall"), ("axis", "axis_landfall")):
            columns[name, label] = {
                t: (round(ar.__dict__[which][0], 1)
                    if (ar := west_coast_ar(objects, which)) else np.nan)
                for t, objects in by_time.items()}
        columns[name, "old"] = old.loc[analysis.source_name(lead), "mean_lat"].round(1)
    table = pd.DataFrame(columns)
    table.index = table.index.strftime("%m-%d %HZ")
    return table


# -----------------------------------------------------------------------------
# The primary AR and its landfall, for analysis.py's object method
# -----------------------------------------------------------------------------

REFERENCE_POINT = (37.5, 237.5)  # lat, lon (deg E): the catalogue's point
CONTEXT_DISTANCE = 1000.0  # km: without a landfall, outline an AR this near.


def _great_circle(lat0, lon0, lat1, lon1):
    """km between points, in degrees; broadcasts."""
    lat0, lon0, lat1, lon1 = map(np.radians, (lat0, lon0, lat1, lon1))
    cos = (np.sin(lat0) * np.sin(lat1)
           + np.cos(lat0) * np.cos(lat1) * np.cos(lon1 - lon0))
    return np.arccos(np.clip(cos, -1, 1)) * EARTH_RADIUS


def _distance_to_reference(obj, lat, lon):
    """km from REFERENCE_POINT to the object's nearest cell."""
    rows, cols = np.nonzero(obj.mask)
    return float(_great_circle(*REFERENCE_POINT, lat[rows], lon[cols]).min())


def object_distance(a, b, lat, lon):
    """km between the nearest cells of two (lat, lon) masks; 0 if they overlap.

    The nearest cells are always on the boundaries, so only those are compared.
    """
    if (a & b).any():
        return 0.0
    rows_a, cols_a = np.nonzero(a & ~ndimage.binary_erosion(a))
    rows_b, cols_b = np.nonzero(b & ~ndimage.binary_erosion(b))
    return float(_great_circle(lat[rows_a][:, None], lon[cols_a][:, None],
                               lat[rows_b][None], lon[cols_b][None]).min())


def _in_box(point):
    lat_min, lat_max, lon_min, lon_max = HYBRID_LANDFALL_BOX
    return lat_min <= point[0] <= lat_max and lon_min <= point[1] <= lon_max


def primary_ar(objects, ivt):
    """(primary AR, its distance in km, whether its landfall counts).

    The AR nearest REFERENCE_POINT with a landfall in HYBRID_LANDFALL_BOX; else the
    nearest AR within CONTEXT_DISTANCE; else (None, nan, False).
    """
    region = crop(ivt)
    lat, lon = region.lat.values.astype(float), region.lon.values.astype(float)
    ars = sorted((_distance_to_reference(o, lat, lon), i)
                 for i, o in enumerate(objects) if o.is_ar)
    for distance, i in ars:
        if objects[i].landfall is not None and _in_box(objects[i].landfall):
            return objects[i], distance, True
    if ars and ars[0][0] <= CONTEXT_DISTANCE:
        return objects[ars[0][1]], ars[0][0], False
    return None, np.nan, False


def primary_summary(ivt, objects):
    """One row describing the primary AR at a time and source."""
    obj, distance, landed = primary_ar(objects, ivt)
    row = {"ar": obj is not None, "distance_km": distance,
           "landfall_lat": np.nan, "landfall_lon": np.nan, "peak_lat": np.nan,
           "peak_lon": np.nan, "peak_ivt": np.nan,
           "length_km": np.nan, "ratio": np.nan, "num_ars": sum(o.is_ar for o in objects)}

    if obj is None:
        return row, None
    row.update(length_km=obj.length, ratio=obj.length / obj.width)
    if landed:
        peak_lat, peak_lon = obj.landfall_peak
        row.update(landfall_lat=obj.landfall[0], landfall_lon=obj.landfall[1] - 360,
                   peak_lat=peak_lat, peak_lon=peak_lon - 360,
                   peak_ivt=float(ivt.ivt.sel(lat=peak_lat, lon=peak_lon)))
    return row, obj


def draw_detection(event, ivt, objects, thresholds, valid):
    """One figure, a map per source, of the detection at `valid`.

    IVT shaded from the lowest detection threshold, with arrows; the objects of
    IVT above the threshold (before the IWV threshold) outlined in teal; then the
    objects after it: ARs with their axis and landfall, rejected objects with
    every criterion they fail.
    """
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    data = ccrs.PlateCarree()
    fig, axes = plt.subplots(2, 3, figsize=(17.4, 8.4), layout="constrained",
                             subplot_kw={"projection": ccrs.PlateCarree(
                                 central_longitude=180)})
    ivt_threshold = variant_thresholds("hybrid", thresholds, None,
                                              valid.month)[0]
    mesh = arrows = None
    for ax, lead in zip(axes.flat, ivt):
        title = (f"ERA5 (observed)\nvalid {valid:%Y-%m-%d %H}Z" if lead is None
                 else analysis.forecast_title(event, lead, valid))
        _map_axes(ax, title)
        ds = ivt[lead][valid]
        if ds is None:
            continue
        region = crop(ds)
        lat, lon = region.lat.values, region.lon.values
        mesh = _ivt_mesh(ax, region, ivt_min=FIXED_IVT)
        arrows = _ivt_arrows(ax, region)
        above = region.ivt.values >= crop(ivt_threshold).values
        labels, count = ndimage.label(above, structure=np.ones((3, 3)))
        sizes = ndimage.sum(above, labels, range(1, count + 1))
        big = np.isin(labels, 1 + np.flatnonzero(
            sizes >= MIN_CELLS_TO_LABEL))
        if big.any():
            ax.contour(lon, lat, big.astype(float), levels=[0.5],
                       colors=IVT_OBJECT_COLOR, linewidths=1.3,
                       transform=data, zorder=3)
        lines = _draw_objects(ax, objects[lead][valid], lat, lon,
                                     all_failures=True)
        _corner_text(ax, lines or ["no AR detected"])
    key = axes.flat[-1]
    key.set_axis_off()
    key.text(0.02, 0.98, DETECTION_KEY.replace("\n", " ").replace(
        "the first criterion failed", "every criterion it fails").replace(
        "landfall (GW2015).", "landfall, the onshore-IVT-weighted mean of the "
        "AR's coastal cells in the box.  White diamond: peak (most onshore IVT)."
        ).replace(
        ".  ", ".\n\n") + "\n\nTeal: the objects of IVT above the threshold, "
        "before the IWV threshold.\n\nRejected objects of fewer than "
        f"{MIN_CELLS_TO_LABEL} cells aren't drawn.", transform=key.transAxes,
        va="top", ha="left", fontsize=9, wrap=True, color="#2b2a27")
    if arrows is not None:
        key.quiverkey(arrows, 0.69, 0.13, 500, "500 kg m$^{-1}$ s$^{-1}$",
                      labelpos="E", coordinates="figure",
                      fontproperties={"size": 9})
    if mesh is not None:
        cbar = fig.colorbar(mesh, ax=axes, orientation="horizontal", extend="max",
                            shrink=0.5, aspect=40, pad=0.015)
        cbar.set_label("IVT (kg m$^{-1}$ s$^{-1}$), unshaded below "
                       f"{FIXED_IVT:g}; arrows everywhere", fontsize=9)
        cbar.ax.tick_params(labelsize=8)
    offset = (valid - event["Max Date"]) // pd.Timedelta(hours=1)
    when = f"{offset:+d}h from event max" if offset else "event max"
    fig.suptitle(
        f"AR detection, valid {valid:%Y-%m-%d %H}Z ({when}).  IVT \u2265 max(p"
        f"{PERCENTILE:g}, {FIXED_IVT:g}), IWV \u2265 "
        f"{FIXED_IWV:g} mm; length > {IWV_LENGTH_MIN:g} km, length / "
        f"width > {HYBRID_RATIO_MIN:g}, orientation within "
        f"{HYBRID_ORIENTATION_ANGLE:g}\u00b0; no poleward or coherence criterion",
        fontsize=12)
    return fig


def plot_detection(event, ivt, objects, thresholds):
    """GIF of `draw_detection` over the event, and PNG at the max."""
    import matplotlib.pyplot as plt

    stem = analysis.event_dir(event) / f"ar_{event['Max Date']:%Y%m%dT%H}_detection"
    fig = draw_detection(event, ivt, objects, thresholds, event["Max Date"])
    fig.savefig(f"{stem}_max.png", dpi=110)
    plt.close(fig)
    plot_ivt.save_gif(
        (draw_detection(event, ivt, objects, thresholds, t) for t in ivt[None]),
        stem.parent / f"{stem.name}.gif", seconds_per_frame=2.0, dpi=85,
        reserved_colors=(plot_ivt.LOW_IVT_COLOR, AXIS_COLOR, "#1a1a19",
                         "#7d7c77", "#5f5e5a", IVT_OBJECT_COLOR))
    print(f"Saved {stem}_max.png, {stem}.gif")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("thresholds", help="Compute the IVT thresholds (once).")
    p.add_argument("--years", type=int, nargs=2, default=list(CLIMATOLOGY_YEARS),
                   metavar=("FIRST", "LAST"))
    p = sub.add_parser("iwv-percentiles",
                       help="Compute the IWV percentiles for the iwv plots (once).")
    p.add_argument("--years", type=int, nargs=2, default=list(IWV_YEARS),
                   metavar=("FIRST", "LAST"))
    p.add_argument("--workers", type=int, default=3,
                   help="Months downloaded at once (default: %(default)s).")
    for name, help_ in (("samples", "Plot detections for sample events."),
                        ("iwv", "Plot IVT, IWV and IVT / IWV for sample events."),
                        ("compare", "Plot GW2015 with and without IWV thresholds.")):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--events", nargs="+", default=SAMPLE_EVENTS,
                       help="Start days (YYYY-MM-DD) of events analysis.py has run.")
        p.add_argument("--length-min", type=float, default=LENGTH_MIN,
                       help="Length criterion in km (default: %(default)g, as in "
                            "GW2015).")
        p.add_argument("--years", type=int, nargs=2, default=list(CLIMATOLOGY_YEARS),
                       metavar=("FIRST", "LAST"),
                       help="Climatology of the thresholds.")
        p.add_argument("--fixed-threshold", type=float,
                       help="Use this IVT threshold everywhere instead of the "
                            "climatology, e.g. 250 for a quick look.")
    args = parser.parse_args()
    if args.command == "thresholds":
        compute_thresholds(*args.years)
        return
    if args.command == "iwv-percentiles":
        compute_iwv_percentiles(*args.years, workers=args.workers)
        return

    if args.fixed_threshold is None:
        thresholds = load_thresholds(args.years)
        threshold_name = (f"{PERCENTILE:g}th percentile, {args.years[0]}-"
                          f"{args.years[1]}, at least {LOWER_LIMIT:g}")
    else:
        lat = np.arange(-90, 91, dtype=np.float32)
        lon = np.arange(0, 360, dtype=np.float32)
        thresholds = xarray.DataArray(
            np.full((12, lat.size, lon.size), args.fixed_threshold),
            coords={"month": range(1, 13), "lat": lat, "lon": lon},
            dims=("month", "lat", "lon"))
        threshold_name = f"fixed {args.fixed_threshold:g}"
    land = land_mask()
    suffix = "" if args.length_min == LENGTH_MIN else f"_length{args.length_min:g}"
    catalogue = analysis.load_ar_events()
    events = []
    for day in args.events:
        match = catalogue[catalogue["Start Date"].dt.normalize() == pd.Timestamp(day)]
        if len(match) != 1:
            parser.error(f"Expected one event starting on {day}, found {len(match)}.")
        events.append(match.iloc[0])
    leads = (1, 3, 5, 7)
    if args.command in ("iwv", "compare"):
        ensure_iwv(events, leads)
    if args.command == "compare":
        percentiles = load_iwv_percentiles()
        if percentiles is None:
            parser.error("Run `python gw2015.py iwv-percentiles` first.")
        for event in events:
            print(f"\n=== {analysis.event_dir(event).name}: max IVT "
                  f"{event['Max IVT']:.0f} at {event['Max Date']} ===")
            ivt, detections, ivt_limits = detect_variants(
                event, thresholds, land, percentiles, leads)
            plot_comparison(event, ivt, detections, ivt_limits)
            print("US West Coast landfall latitude: climatological thresholds "
                  f"(IVT p{PERCENTILE:g}, IWV min(p{IWV_OBJECT_PERCENTILE:g}, "
                  f"{IWV_OBJECT_CAP:g} mm)) and constant (IVT {FIXED_IVT:g}, IWV "
                  f"{FIXED_IWV:g} mm), and hybrid (IVT max(p{PERCENTILE:g}, "
                  f"{FIXED_IVT:g}), IWV {FIXED_IWV:g} mm)")
            print(comparison_table(event, detections).to_string(na_rep="-"))
        return
    for event in events:
        print(f"\n=== {analysis.event_dir(event).name}: max IVT "
              f"{event['Max IVT']:.0f} at {event['Max Date']} ===")
        ivt, detections = detect_event(event, thresholds, land, leads,
                                       length_min=args.length_min)
        if args.command == "iwv":
            plot_iwv_event(event, ivt, load_iwv(event, leads), detections,
                           thresholds, threshold_name)
            continue
        plot_sample_event(event, ivt, detections, threshold_name, suffix)
        print(f"US West Coast latitude: GW2015 landfall, axis crossing and old IVT-"
              f"weighted mean (nearest {REFERENCE_LAT}\N{DEGREE SIGN}N if several)")
        print(landfall_table(event, detections).to_string(na_rep="-"))

if __name__ == "__main__":
    main()
