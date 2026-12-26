"""AR detection after Guan and Waliser (2015), "GW2015".

Guan, B., and D. E. Waliser (2015), Detection of atmospheric rivers: Evaluation
and application of an algorithm for global studies, J. Geophys. Res. Atmos.,
120, 12514-12535, doi:10.1002/2015JD024257. Section numbers below are the paper's.

Steps, for IVT at one time:
    1. Objects (3.1): contiguous cells with IVT above the threshold, the greater of
       the 85th percentile for that cell and month and 100 kg m-1 s-1.
    2. Criteria (3.2, 3.3). An object is discarded if
       - more than half of its cells have IVT more than 45 deg from its mean IVT;
       - its mean IVT has no appreciable poleward component (> 50), or it
         straddles the equator;
       - its mean IVT is more than 45 deg from its orientation, the mean azimuth
         of the great-circle arc between the two boundary cells furthest apart (A
         and B);
       - it's 2000 km long or less, or its length/width is 2 or less.
       Axis: at evenly spaced points along arc AB, the cell with the most IVT on
       the great circle perpendicular to it. Length is summed along the axis,
       skipping gaps of two or more cells, and width is area / length.
    3. Landfall (3.4): if the AR overlaps land, and the mean IVT is onshore, the
       coastal cell with the strongest onshore IVT; not if less than 1000 km of
       the axis is over the ocean. Islands smaller than a 2.5 x 2.5 deg cell at the
       equator and enclosed water bodies are ignored.

Where the paper leaves a detail open, the choice made is noted in the code. Also
given, for comparison: where the axis first crosses the coast.

Differences from the paper: ERA5 on a 1 deg grid and 13 levels (1000-50 hPa)
instead of ERA-Interim at 1.5 deg on 17 levels (1000-300 hPa); and detection
over a region (the North Pacific and North America) instead of the globe, so
objects crossing its edges are cut there.

Preprocessing (once): the IVT thresholds, from ERA5 on the model's 1 deg grid.
    python gw2015.py thresholds                   # 1997-2014 as in the paper
    python gw2015.py thresholds --years 1991 2020

ERA5's IVT (its vertical integrals of water vapour flux, conservatively regridded
to 1 deg like everything else here) is used for the climatology, because
recomputing our 13-level IVT for decades of ERA5 would take days of downloading.
It runs a few percent higher than our IVT, so the thresholds are scaled to match,
by a factor measured at the cached event times where we have both.

Sample plots, for events analysis.py has already run (default: a few chosen ones):
    python gw2015.py samples
    python gw2015.py samples --events 2023-01-04 --length-min 1500
    python gw2015.py samples --fixed-threshold 250  # before the thresholds exist
These save gw2015_<max>.gif (ERA5 and the forecasts over the event) and
gw2015_<max>_max.png (at the max) in each event's folder, and print the US West
Coast landfall latitudes next to the old IVT-weighted mean latitude.
"""

import argparse
import contextlib
import dataclasses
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

ERA5_IVT_VARS = ("vertical_integral_of_eastward_water_vapour_flux",
                 "vertical_integral_of_northward_water_vapour_flux")

PERCENTILE = 85.0
WINDOW_MONTHS = 5  # Percentile of the 5 calendar months centred on each month.
CLIMATOLOGY_YEARS = (1997, 2014)  # As in the paper.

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
MIN_CELLS_TO_LABEL = 15  # Smaller rejected objects are outlined but not labelled.


# -----------------------------------------------------------------------------
# Preprocessing: IVT thresholds
# -----------------------------------------------------------------------------


def crop(da):
    """Crops a (..., lat, lon) array, lon in [0, 360), to the detection region."""
    return da.sel(lat=slice(LAT_MIN, LAT_MAX), lon=slice(LON_MIN, LON_MAX))


def climatology_month_path(month):
    """Where one month of ERA5 IVT for the climatology is cached."""
    return GW_DIR / "era5_ivt" / f"era5_ivt_{month:%Y-%m}.nc"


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


def download_climatology_month(month, batch=40):
    """Downloads one month of 6-hourly ERA5 IVT, unless it's cached."""
    path = climatology_month_path(month)
    if path.exists():
        return
    times = pd.date_range(month, month + pd.offsets.MonthBegin(1), freq="6h",
                          inclusive="left")
    with quiet_fetches():
        parts = [fetch_era5_ivt(times[i:i + batch])
                 for i in range(0, len(times), batch)]
    ivt = xarray.concat(parts, "time").drop_vars("level", errors="ignore")
    model.save_netcdf(ivt.astype(np.float32).to_dataset(), path)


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
    landfall: tuple = None      # as in the paper (section 3.4), for ARs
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


def _landfall(obj, u, v, land, lat, lon):
    """Landfall as in section 3.4: the AR's coastal cell with most onshore IVT.

    Coastal cells are the AR's ocean cells next to land. Onshore IVT is IVT
    towards an adjoining land cell (its component in that direction; the paper
    says "IVT strength", which this takes as the component). The mean IVT must
    be onshore there too, and at least LANDFALL_OCEAN_LENGTH of the axis must
    be over the ocean.
    """
    mask = obj.mask
    if not (mask & land).any():
        return None
    coastal = mask & ~land & ndimage.binary_dilation(land, structure=np.ones((3, 3)))
    best, best_onshore = None, 0.0
    for i, j in zip(*np.nonzero(coastal)):
        onshore = _onshore_ivt(u[i, j], v[i, j], land, lat, lon, i, j)
        if onshore > best_onshore:
            best, best_onshore = (i, j), onshore
    if best is None:
        return None
    if _onshore_ivt(*obj.mean_ivt, land, lat, lon, *best) <= 0:
        return None
    if _axis_length(obj.axis, lat, lon, keep=~land) < LANDFALL_OCEAN_LENGTH:
        return None
    return (float(lat[best[0]]), float(lon[best[1]]))


def _axis_landfall(axis, land, lat, lon):
    """Where the axis first goes from an ocean cell to a land cell."""
    for (i0, j0), (i1, j1) in zip(axis, axis[1:]):
        if not land[i0, j0] and land[i1, j1]:
            return (float((lat[i0] + lat[i1]) / 2), float((lon[j0] + lon[j1]) / 2))
    return None


def detect(ivt, threshold, land, length_min=LENGTH_MIN):
    """Finds the objects of IVT above `threshold` and tests which are ARs.

    Args:
        ivt: Dataset with `ivt`, `ivt_u`, `ivt_v` on (lat, lon), lat ascending and
            lon in [0, 360), as from analysis.py's IVT; cropped to the region here.
        threshold: (lat, lon) IVT threshold for the time, e.g.
            `load_thresholds().sel(month=...)`.
        land: from `land_mask()`.
        length_min: The length criterion (km).

    Returns:
        A list of DetectedObject, ARs and rejected objects alike.
    """
    ivt = crop(ivt)
    lat, lon = ivt.lat.values.astype(float), ivt.lon.values.astype(float)
    magnitude, u, v = (ivt[k].values for k in ("ivt", "ivt_u", "ivt_v"))
    land = land.values
    labels, count = ndimage.label(magnitude >= crop(threshold).values,
                                  structure=np.ones((3, 3)))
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
            ("coherence", coherent >= 1 - COHERENCE_FRACTION),
            ("poleward", mean_v > POLEWARD_MIN and lat[rows].min() > 0),
            ("orientation",
             _angle_between(orientation, mean_direction) <= ORIENTATION_ANGLE),
            ("length", length > length_min),
            ("length/width", length > RATIO_MIN * width),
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
            obj.landfall = _landfall(obj, u, v, land, lat, lon)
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


def draw_detections(panels, suptitle):
    """IVT maps with the detected objects outlined, one panel per entry.

    `panels` holds (title, ivt dataset or None, objects). ARs are outlined in
    black, with their axis, arc AB (dotted) and landfall; rejected objects are
    dashed grey, labelled with the first criterion they fail.
    """
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib.colors as mcolors
    import matplotlib.patheffects as patheffects
    import matplotlib.pyplot as plt

    proj = ccrs.PlateCarree(central_longitude=180)  # Pacific-centred map
    data = ccrs.PlateCarree()  # coordinates: lon in [0, 360), continuous here
    ncols = min(len(panels), 3)
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.0 * ncols, 3.3 * nrows + 1.3),
                             subplot_kw={"projection": proj}, squeeze=False,
                             layout="constrained")
    cmap = mcolors.ListedColormap(plot_ivt.IVT_COLORS)
    cmap.set_over("#0a2a54")
    norm = mcolors.BoundaryNorm(plot_ivt.IVT_LEVELS, cmap.N)
    halo = [patheffects.withStroke(linewidth=3.5, foreground="white")]
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)

    mesh = None
    for ax, (title, ivt, objects) in zip(axes.flat, panels):
        ax.set_extent(PLOT_EXTENT, crs=data)
        ax.add_feature(cfeature.LAND, facecolor="#f0efec", zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.6, edgecolor="#5f5e5a")
        ax.add_feature(cfeature.STATES, linewidth=0.3, edgecolor="#a3a29d")
        ax.set_title(title, fontsize=10, loc="left")
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#d6d5d0")
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {"size": 8, "color": "#5f5e5a"}
        if ivt is None:
            continue
        region = crop(ivt)
        lat, lon = region.lat.values, region.lon.values
        mesh = ax.pcolormesh(lon, lat,
                             region.ivt.where(region.ivt >= plot_ivt.IVT_LEVELS[0]),
                             cmap=cmap, norm=norm, transform=data, shading="nearest")
        lines = []
        for obj in sorted(objects, key=lambda o: o.is_ar):
            mask = obj.mask.astype(float)
            if obj.is_ar:
                ax.contour(lon, lat, mask, levels=[0.5], colors="#1a1a19",
                           linewidths=1.8, transform=data, zorder=4)
                (lat_a, lon_a), (lat_b, lon_b) = obj.ends
                ax.plot([lon_a, lon_b], [lat_a, lat_b], color="#5f5e5a",
                        linewidth=1, linestyle=":", transform=ccrs.Geodetic(),
                        zorder=4)
                axis_lat, axis_lon = zip(*obj.axis)
                ax.plot(axis_lon, axis_lat, color=AXIS_COLOR, linewidth=1.8,
                        marker="o", markersize=2.5, path_effects=halo,
                        transform=data, zorder=5)
                text = f"AR: {obj.length:.0f} km, L/W {obj.length / obj.width:.1f}"
                if obj.axis_landfall is not None:
                    ax.plot(obj.axis_landfall[1], obj.axis_landfall[0], marker="o",
                            markersize=8, markerfacecolor="none",
                            markeredgecolor=AXIS_COLOR, markeredgewidth=1.8,
                            transform=data, zorder=6)
                if obj.landfall is not None:
                    ax.plot(obj.landfall[1], obj.landfall[0], marker="o",
                            markersize=8, markerfacecolor=plot_ivt.MARKER_COLOR,
                            markeredgecolor="white", markeredgewidth=1.3,
                            transform=data, zorder=7)
                    text += f", landfall {obj.landfall[0]:.0f}\N{DEGREE SIGN}N"
                lines.append(text)
            elif obj.num_cells >= MIN_CELLS_TO_LABEL:
                ax.contour(lon, lat, mask, levels=[0.5], colors="#7d7c77",
                           linewidths=0.9, linestyles="--", transform=data, zorder=3)
                ax.text(obj.centroid[1], obj.centroid[0], obj.failed[0],
                        fontsize=7, color="#5f5e5a", style="italic", ha="center",
                        va="center", path_effects=halo, transform=data, zorder=4,
                        clip_on=True)
        ax.text(0.99, 0.98, "\n".join(lines or ["no AR detected"]),
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
                color="#2b2a27", bbox={"facecolor": "white", "edgecolor": "none",
                                       "alpha": 0.85, "pad": 2})

    if mesh is not None:
        cbar = fig.colorbar(mesh, ax=axes, orientation="horizontal", extend="max",
                            shrink=0.6, aspect=40, pad=0.02)
        cbar.set_label(
            "IVT (kg m$^{-1}$ s$^{-1}$), unshaded below 250.  Black outline: AR, with "
            "its axis (orange) and arc AB (dotted).  Red dot: landfall (GW2015).  "
            "Orange ring: where the axis\ncrosses the coast.  Dashed grey: above the "
            "IVT threshold but not an AR, labelled with the first criterion failed.",
            fontsize=9)
        cbar.ax.tick_params(labelsize=8)
    fig.suptitle(suptitle, fontsize=12)
    return fig


def detect_event(event, thresholds, land, leads=(1, 3, 5, 7), length_min=LENGTH_MIN):
    """Runs the detection on the IVT analysis.py cached for an event.

    Returns (ivt, detections), both keyed by lead in days (None for ERA5) and then
    valid time; ivt is None, and there are no detections, before a forecast starts.
    """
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
                init = max_time - pd.Timedelta(days=lead)
                hours = (t - init) // pd.Timedelta(hours=1)
                title = (f"Forecast from {lead} day{'s' * (lead > 1)} before max\n"
                         f"init {init:%Y-%m-%d %H}Z "
                         + (f"(+{hours}h)" if hours > 0 else "(not started)"))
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("thresholds", help="Compute the IVT thresholds (once).")
    p.add_argument("--years", type=int, nargs=2, default=list(CLIMATOLOGY_YEARS),
                   metavar=("FIRST", "LAST"))
    p = sub.add_parser("samples", help="Plot detections for sample events.")
    p.add_argument("--events", nargs="+", default=SAMPLE_EVENTS,
                   help="Start days (YYYY-MM-DD) of events analysis.py has run.")
    p.add_argument("--length-min", type=float, default=LENGTH_MIN,
                   help="Length criterion in km (default: %(default)g, as in GW2015).")
    p.add_argument("--years", type=int, nargs=2, default=list(CLIMATOLOGY_YEARS),
                   metavar=("FIRST", "LAST"), help="Climatology of the thresholds.")
    p.add_argument("--fixed-threshold", type=float,
                   help="Use this IVT threshold everywhere instead of the "
                        "climatology, e.g. 250 for a quick look.")
    args = parser.parse_args()
    if args.command == "thresholds":
        compute_thresholds(*args.years)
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
    for day in args.events:
        match = catalogue[catalogue["Start Date"].dt.normalize() == pd.Timestamp(day)]
        if len(match) != 1:
            parser.error(f"Expected one event starting on {day}, found {len(match)}.")
        event = match.iloc[0]
        print(f"\n=== {analysis.event_dir(event).name}: max IVT "
              f"{event['Max IVT']:.0f} at {event['Max Date']} ===")
        ivt, detections = detect_event(event, thresholds, land,
                                       length_min=args.length_min)
        plot_sample_event(event, ivt, detections, threshold_name, suffix)
        print(f"US West Coast latitude: GW2015 landfall, axis crossing and old IVT-"
              f"weighted mean (nearest {REFERENCE_LAT}\N{DEGREE SIGN}N if several)")
        print(landfall_table(event, detections).to_string(na_rep="-"))


if __name__ == "__main__":
    main()
