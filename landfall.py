"""Landfall of the primary AR, forecast vs ERA5, by object-based AR detection.

For each event that analysis.py has run, the ARs are detected at every time and
source (ERA5 and the 1, 3, 5 and 7-day forecasts) with gw2015.detect_hybrid:
GW2015 on the objects of IVT >= max(85th percentile, 200), keeping only their
cells with IWV >= 20 mm, with length > 1000 km, length / width > 1, mean IVT
within 75 deg of the orientation, and no poleward or coherence criterion.
Landfall uses only the AR's coastal cells within the maps' box (25-55N,
160-105W): its position is their mean, weighted by onshore IVT, and its strength
the IVT at the one with most onshore IVT (the peak), which needn't be at the
position if the AR splits at the coast. The primary AR is, of the ARs with a
landfall, the one with a cell nearest 37.5N, 122.5W (the catalogue's point);
its landfall latitude and peak IVT are compared. Without one, the nearest AR
within CONTEXT_DISTANCE is outlined on the maps, with no landfall.

For an event with max IVT at <max>, saves in the event's folder:
    ar_<max>_landfall.png       landfall latitude and peak onshore IVT, by source
    ar_<max>_landfall.csv       the same as a table, with the primary AR's details
    ar_<max>_landfall_ivt.gif   IVT maps, primary AR outlined, landfall marked
    ar_<max>_landfall_primary.nc  the primary AR's mask, by source and time, for
                                matching forecast and ERA5 ARs in the scores
and, with --detection, to see why objects are or aren't ARs:
    ar_<max>_detection.gif      every object and the criteria it fails, over
                                the North Pacific
    ar_<max>_detection_max.png  the same at the max
and, over the events, summary/landfall_<first>_to_<last>.csv with each event's
scores by lead time, and .png plotting them.

IWV isn't in analysis.py's cache: the first run reruns the forecasts for it (and
downloads ERA5's), as `gw2015.py iwv` does.

Usage:
    python landfall.py --sample 10           # 10 random events (fixed seed)
    python landfall.py --events 2023-01-04 2024-02-04     # by start day
    python landfall.py --sample 10 --detection   # also the detection plots
    python landfall.py --events ... --rescore    # scores from the saved tables
"""

import argparse

from scipy import ndimage
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray

import analysis
import gw2015
import plot_ivt

REFERENCE_POINT = (37.5, 237.5)  # lat, lon (deg E): the catalogue's point
# Landfalls count only in this box, the maps' (lat, lat, lon, lon; deg E).
LANDFALL_BOX = gw2015.HYBRID_LANDFALL_BOX
CONTEXT_DISTANCE = 1000.0  # km: without a landfall, outline an AR this near.
# Landfalling primary ARs further apart than this (km, between their nearest
# cells; 0 if they overlap) are taken to be different ARs: a miss and a false
# alarm, not a hit. Without saved masks, landfalls more than MATCH_LAT (deg
# latitude) apart are instead.
MATCH_DISTANCE = 200.0
MATCH_LAT = 5.0
LEADS = (1, 3, 5, 7)
# Events already examined with gw2015.py, left out of random samples.
EXAMINED = gw2015.SAMPLE_EVENTS
SEED = 2026


def _distance_to_reference(obj, lat, lon):
    """km from REFERENCE_POINT to the object's nearest cell."""
    rows, cols = np.nonzero(obj.mask)
    lat0, lon0 = np.radians(REFERENCE_POINT)
    lat1, lon1 = np.radians(lat[rows]), np.radians(lon[cols])
    cos = (np.sin(lat0) * np.sin(lat1)
           + np.cos(lat0) * np.cos(lat1) * np.cos(lon1 - lon0))
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))).min()
                 * np.pi / 180 * gw2015.EARTH_RADIUS)


def _great_circle(lat0, lon0, lat1, lon1):
    """km between points, in degrees; broadcasts."""
    lat0, lon0, lat1, lon1 = map(np.radians, (lat0, lon0, lat1, lon1))
    cos = (np.sin(lat0) * np.sin(lat1)
           + np.cos(lat0) * np.cos(lat1) * np.cos(lon1 - lon0))
    return np.arccos(np.clip(cos, -1, 1)) * gw2015.EARTH_RADIUS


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


def save_primaries(ivt, primaries, path):
    """Saves the primary AR's mask at every source and time, False without one."""
    region = gw2015.crop(next(ds for by_time in ivt.values()
                              for ds in by_time.values() if ds is not None).ivt)
    masks = {(analysis.source_name(lead), t): (np.zeros(region.shape, bool)
                                               if obj is None else obj.mask)
             for lead, by_time in primaries.items() for t, obj in by_time.items()}
    index = pd.MultiIndex.from_tuples(list(masks), names=["source", "valid_time"])
    xarray.DataArray(np.stack(list(masks.values())),
                     coords={"lat": region.lat.values, "lon": region.lon.values},
                     dims=["entry", "lat", "lon"], name="primary_mask").assign_coords(
        source=("entry", index.get_level_values(0)),
        valid_time=("entry", index.get_level_values(1))).to_netcdf(
        path, encoding={"primary_mask": {"dtype": "u1", "zlib": True}})


def load_primaries(path):
    """{(source, valid_time): mask} and the grid's lat, lon, from save_primaries."""
    with xarray.open_dataarray(path) as da:
        masks = {(s, pd.Timestamp(t)): m.astype(bool) for s, t, m in
                 zip(da.source.values, da.valid_time.values, da.values)}
        return masks, da.lat.values.astype(float), da.lon.values.astype(float)


def _in_box(point):
    lat_min, lat_max, lon_min, lon_max = LANDFALL_BOX
    return lat_min <= point[0] <= lat_max and lon_min <= point[1] <= lon_max


def primary_ar(objects, ivt):
    """(primary AR, its distance in km, whether its landfall counts).

    The AR nearest REFERENCE_POINT with a landfall in LANDFALL_BOX; else the
    nearest AR within CONTEXT_DISTANCE; else (None, nan, False).
    """
    region = gw2015.crop(ivt)
    lat, lon = region.lat.values.astype(float), region.lon.values.astype(float)
    ars = sorted((_distance_to_reference(o, lat, lon), i)
                 for i, o in enumerate(objects) if o.is_ar)
    for distance, i in ars:
        if objects[i].landfall is not None and _in_box(objects[i].landfall):
            return objects[i], distance, True
    if ars and ars[0][0] <= CONTEXT_DISTANCE:
        return objects[ars[0][1]], ars[0][0], False
    return None, np.nan, False


def summarise(ivt, objects):
    """One row describing the primary AR at a time and source."""
    obj, distance, landed = primary_ar(objects, ivt)
    row = {"ar": obj is not None, "distance_km": distance,
           "landfall_lat": np.nan, "landfall_lon": np.nan, "peak_lat": np.nan,
           "peak_lon": np.nan, "peak_ivt": np.nan,
           "length_km": np.nan, "ratio": np.nan, "num_ars": sum(o.is_ar
                                                               for o in objects)}
    if obj is None:
        return row, None
    row.update(length_km=obj.length, ratio=obj.length / obj.width)
    if landed:
        peak_lat, peak_lon = obj.landfall_peak
        row.update(landfall_lat=obj.landfall[0], landfall_lon=obj.landfall[1] - 360,
                   peak_lat=peak_lat, peak_lon=peak_lon - 360,
                   peak_ivt=float(ivt.ivt.sel(lat=peak_lat, lon=peak_lon)))
    return row, obj


def analyse(event, thresholds, land):
    """Detects the ARs of an event.

    Returns (ivt, table, primary objects, all objects), the objects keyed by lead
    and valid time.
    """
    ivt = gw2015.load_event_ivt(event, LEADS)
    iwv = gw2015.load_iwv(event, LEADS)
    rows, primaries, objects = {}, {}, {}
    for lead, by_time in ivt.items():
        primaries[lead], objects[lead] = {}, {}
        for t, ds in by_time.items():
            if ds is None:
                primaries[lead][t], objects[lead][t] = None, []
                continue
            objects[lead][t] = gw2015.detect_hybrid(ds, iwv[lead][t], thresholds,
                                                    land, t.month)
            rows[analysis.source_name(lead), t], primaries[lead][t] = summarise(
                ds, objects[lead][t])
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.names = ["source", "valid_time"]
    return ivt, table, primaries, objects


def plot_landfall(table, event, out_path):
    """Peak IVT at the primary AR's landfall and its latitude, by source and time."""
    fig, (ax_ivt, ax_lat) = plt.subplots(2, 1, figsize=(9, 8), sharex=True,
                                         layout="constrained")
    times = analysis.event_times(event)
    for ax, column in ((ax_ivt, "peak_ivt"), (ax_lat, "landfall_lat")):
        ax.axvspan(event["Start Date"], event["End Date"], color="#f0efec", zorder=0,
                   label="AR at 37.5\N{DEGREE SIGN}N (CW3E)")
        ax.axvline(event["Max Date"], color="#a3a29d", linewidth=1, linestyle=":",
                   zorder=1)
        for lead in (None, *LEADS):
            name = analysis.source_name(lead)
            if name not in table.index.get_level_values("source"):
                continue
            series = table.loc[name, column].reindex(times)
            color, marker = (analysis.ERA5_STYLE if lead is None
                             else analysis.LEAD_STYLES[lead])
            ax.plot(series.index, series.values, color=color, marker=marker,
                    markersize=7, markeredgecolor="white", markeredgewidth=0.8,
                    linewidth=3 if lead is None else 1.8, clip_on=False,
                    zorder=2 if lead is None else 3, label=name)
        ax.grid(axis="y", color="#e4e3df", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    ax_ivt.set_title("Landfall strength: IVT at the primary AR's coastal cell of "
                     "most onshore IVT", loc="left", fontsize=11)
    ax_ivt.set_ylabel("IVT (kg m$^{-1}$ s$^{-1}$)")
    ax_ivt.set_ylim(bottom=0)
    ax_lat.set_title("Landfall latitude: mean of the primary AR's coastal cells, "
                     "weighted by onshore IVT\n(blank: no AR, or it doesn't make "
                     "landfall)", loc="left", fontsize=11)
    ax_lat.set_ylabel("Latitude (\N{DEGREE SIGN}N)")
    lats = table["landfall_lat"].dropna()
    ax_lat.set_ylim(min(30, lats.min() - 1) if len(lats) else 30,
                    max(50, lats.max() + 1) if len(lats) else 50)
    ax_lat.set_xticks(times)
    ax_lat.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%HZ"))
    fig.legend(*ax_ivt.get_legend_handles_labels(), loc="outside lower center",
               ncols=3, frameon=False)
    fig.suptitle(f"AR event of {event['Max Date']:%Y-%m-%d}: primary AR landfall, "
                 "ERA5 vs WeatherNextCyclones_Mini_<2023", fontsize=12)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def draw_frames(ivt, table, primaries, event):
    """Yields one figure of IVT maps (ERA5 and each forecast) per valid time."""
    max_time = event["Max Date"]
    for valid in ivt[None]:
        panels, marks, outlines = [], [], []
        for lead, by_time in ivt.items():
            ds = by_time[valid]
            if lead is None:
                title = f"ERA5 (observed)\nvalid {valid:%Y-%m-%d %H}Z"
            else:
                title = analysis.forecast_title(event, lead, valid)
            if ds is None:  # Not started: an empty map.
                ds = ivt[None][valid] * np.nan
                panels.append((title, plot_ivt.to_plot_domain(ds)))
                marks.append(None)
                outlines.append(None)
                continue
            panels.append((title, plot_ivt.to_plot_domain(ds)))
            obj = primaries[lead][valid]
            if obj is None:
                marks.append((None, "no AR landfall"))
                outlines.append(None)
                continue
            region = gw2015.crop(ds)
            outlines.append(plot_ivt.to_plot_domain(xarray.DataArray(
                obj.mask, coords={"lat": region.lat, "lon": region.lon},
                dims=("lat", "lon"))))
            row = table.loc[(analysis.source_name(lead), valid)]
            if np.isnan(row["landfall_lat"]):
                marks.append((None, f"nearest AR: no landfall\n"
                                    f"{row['distance_km']:.0f} km from 37.5N"))
            else:
                marks.append(((row["landfall_lat"], row["landfall_lon"]),
                              f"landfall {row['landfall_lat']:.1f}\N{DEGREE SIGN}N\n"
                              f"peak IVT {row['peak_ivt']:.0f} at "
                              f"{row['peak_lat']:.0f}\N{DEGREE SIGN}N"))
        offset = (valid - max_time) // pd.Timedelta(hours=1)
        when = f"{offset:+d}h from event max" if offset else "event max"
        yield plot_ivt.draw_panels(
            panels,
            f"IVT valid {valid:%Y-%m-%d %H}Z ({when}): ERA5 vs "
            "WeatherNextCyclones_Mini_<2023\nOutline: primary AR (nearest "
            "37.5\N{DEGREE SIGN}N, 122.5\N{DEGREE SIGN}W, with a landfall in "
            "the box); dot: its landfall (onshore-IVT-weighted)",
            marks=marks, ivt_min=gw2015.FIXED_IVT, outlines=outlines,
            threshold_label=f"{gw2015.FIXED_IVT:g}, the lowest AR detection "
                            "threshold")


def draw_detection(event, ivt, objects, thresholds, valid):
    """One figure, a map per source, of the detection at `valid`.

    IVT shaded from the lowest detection threshold, with arrows; the objects of
    IVT above the threshold (before the IWV threshold) outlined in teal; then the
    objects after it: ARs with their axis and landfall, rejected objects with
    every criterion they fail.
    """
    import cartopy.crs as ccrs

    data = ccrs.PlateCarree()
    fig, axes = plt.subplots(2, 3, figsize=(17.4, 8.4), layout="constrained",
                             subplot_kw={"projection": ccrs.PlateCarree(
                                 central_longitude=180)})
    ivt_threshold = gw2015.variant_thresholds("hybrid", thresholds, None,
                                              valid.month)[0]
    mesh = arrows = None
    for ax, lead in zip(axes.flat, ivt):
        title = (f"ERA5 (observed)\nvalid {valid:%Y-%m-%d %H}Z" if lead is None
                 else analysis.forecast_title(event, lead, valid))
        gw2015._map_axes(ax, title)
        ds = ivt[lead][valid]
        if ds is None:
            continue
        region = gw2015.crop(ds)
        lat, lon = region.lat.values, region.lon.values
        mesh = gw2015._ivt_mesh(ax, region, ivt_min=gw2015.FIXED_IVT)
        arrows = gw2015._ivt_arrows(ax, region)
        above = region.ivt.values >= gw2015.crop(ivt_threshold).values
        labels, count = gw2015.ndimage.label(above, structure=np.ones((3, 3)))
        sizes = gw2015.ndimage.sum(above, labels, range(1, count + 1))
        big = np.isin(labels, 1 + np.flatnonzero(
            sizes >= gw2015.MIN_CELLS_TO_LABEL))
        if big.any():
            ax.contour(lon, lat, big.astype(float), levels=[0.5],
                       colors=gw2015.IVT_OBJECT_COLOR, linewidths=1.3,
                       transform=data, zorder=3)
        lines = gw2015._draw_objects(ax, objects[lead][valid], lat, lon,
                                     all_failures=True)
        gw2015._corner_text(ax, lines or ["no AR detected"])
    key = axes.flat[-1]
    key.set_axis_off()
    key.text(0.02, 0.98, gw2015.DETECTION_KEY.replace("\n", " ").replace(
        "the first criterion failed", "every criterion it fails").replace(
        "landfall (GW2015).", "landfall, the onshore-IVT-weighted mean of the "
        "AR's coastal cells in the box.  White diamond: peak (most onshore IVT)."
        ).replace(
        ".  ", ".\n\n") + "\n\nTeal: the objects of IVT above the threshold, "
        "before the IWV threshold.\n\nRejected objects of fewer than "
        f"{gw2015.MIN_CELLS_TO_LABEL} cells aren't drawn.", transform=key.transAxes,
        va="top", ha="left", fontsize=9, wrap=True, color="#2b2a27")
    if arrows is not None:
        key.quiverkey(arrows, 0.69, 0.13, 500, "500 kg m$^{-1}$ s$^{-1}$",
                      labelpos="E", coordinates="figure",
                      fontproperties={"size": 9})
    if mesh is not None:
        cbar = fig.colorbar(mesh, ax=axes, orientation="horizontal", extend="max",
                            shrink=0.5, aspect=40, pad=0.015)
        cbar.set_label("IVT (kg m$^{-1}$ s$^{-1}$), unshaded below "
                       f"{gw2015.FIXED_IVT:g}; arrows everywhere", fontsize=9)
        cbar.ax.tick_params(labelsize=8)
    offset = (valid - event["Max Date"]) // pd.Timedelta(hours=1)
    when = f"{offset:+d}h from event max" if offset else "event max"
    fig.suptitle(
        f"AR detection, valid {valid:%Y-%m-%d %H}Z ({when}).  IVT \u2265 max(p"
        f"{gw2015.PERCENTILE:g}, {gw2015.FIXED_IVT:g}), IWV \u2265 "
        f"{gw2015.FIXED_IWV:g} mm; length > {gw2015.IWV_LENGTH_MIN:g} km, length / "
        f"width > {gw2015.HYBRID_RATIO_MIN:g}, orientation within "
        f"{gw2015.HYBRID_ORIENTATION_ANGLE:g}\u00b0; no poleward or coherence criterion",
        fontsize=12)
    return fig


def plot_detection(event, ivt, objects, thresholds):
    """GIF of `draw_detection` over the event, and PNG at the max."""
    stem = analysis.event_dir(event) / f"ar_{event['Max Date']:%Y%m%dT%H}_detection"
    fig = draw_detection(event, ivt, objects, thresholds, event["Max Date"])
    fig.savefig(f"{stem}_max.png", dpi=110)
    plt.close(fig)
    plot_ivt.save_gif(
        (draw_detection(event, ivt, objects, thresholds, t) for t in ivt[None]),
        stem.parent / f"{stem.name}.gif", seconds_per_frame=2.0, dpi=85,
        reserved_colors=(plot_ivt.LOW_IVT_COLOR, gw2015.AXIS_COLOR, "#1a1a19",
                         "#7d7c77", "#5f5e5a", gw2015.IVT_OBJECT_COLOR))
    print(f"Saved {stem}_max.png, {stem}.gif")


def score(table, primaries=None):
    """Scores each forecast's landfalls against ERA5's, by lead.

    hits: times both ERA5 and the forecast have a landfall, of the same AR: their
    primary ARs within MATCH_DISTANCE of each other, given `primaries` (as
    load_primaries returns), else landfalls within MATCH_LAT; misses: ERA5's
    landfall has no such match; false_alarms: the forecast's has none;
    mismatches: both have one, but of different ARs, counted in misses and
    false_alarms too. lat_error: mean absolute latitude error over the hits;
    ivt_error, ivt_bias: mean absolute and signed error of the peak IVT at
    landfall over the hits.
    """
    observed = table.loc["ERA5"]
    scores = {}
    for lead in LEADS:
        name = analysis.source_name(lead)
        forecast = table.loc[name]
        obs = observed.reindex(forecast.index)
        has_fc, has_obs = forecast["landfall_lat"].notna(), obs["landfall_lat"].notna()
        both = has_fc & has_obs
        if primaries is None:
            same = (forecast["landfall_lat"] - obs["landfall_lat"]).abs() <= MATCH_LAT
        else:
            masks, lat, lon = primaries
            same = pd.Series({t: both[t] and object_distance(
                masks[name, t], masks["ERA5", t], lat, lon) <= MATCH_DISTANCE
                for t in forecast.index})
        hits = both & same
        mismatches = both & ~hits
        lat_error = (forecast["landfall_lat"] - obs["landfall_lat"])[hits]
        ivt_error = (forecast["peak_ivt"] - obs["peak_ivt"])[hits]
        scores[lead] = {"hits": int(hits.sum()),
                        "misses": int((has_obs & ~hits).sum()),
                        "false_alarms": int((has_fc & ~hits).sum()),
                        "mismatches": int(mismatches.sum()),
                        "lat_error": lat_error.abs().mean(),
                        "ivt_error": ivt_error.abs().mean(),
                        "ivt_bias": ivt_error.mean(), "times": len(forecast)}
    return pd.DataFrame.from_dict(scores, orient="index").rename_axis("lead_days")


def total_scores(scores):
    """Totals of `score` results, concatenated over events, for each lead.

    Counts are summed; hit_rate (hits / ERA5 landfalls) and false_alarm_ratio
    (false alarms / forecast landfalls) come from the totals, and the errors are
    averaged over all hits, so every time counts equally, not every event.
    """
    by_lead = scores.groupby("lead_days")
    totals = by_lead[["hits", "misses", "false_alarms", "mismatches",
                      "times"]].sum()
    for column in ("lat_error", "ivt_error", "ivt_bias"):
        totals[column] = ((scores[column] * scores["hits"]).groupby("lead_days").sum()
                          / totals["hits"])
    return _add_rates(totals)


def _add_rates(scores):
    return scores.assign(
        hit_rate=scores["hits"] / (scores["hits"] + scores["misses"]),
        false_alarm_ratio=scores["false_alarms"] / (scores["hits"]
                                                    + scores["false_alarms"]))


def plot_scores(scores, out_path):
    """Plots the landfall scores against lead time: each event, and all pooled."""
    totals = total_scores(scores)
    scores = _add_rates(scores)
    num_events = scores.index.get_level_values("event").nunique()
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), layout="constrained")
    for ax, column, title, ylabel, label_format in (
            (axes[0, 0], "hit_rate", "Hit rate (higher is better)",
             "Hits / ERA5 landfalls", "{:.2f}"),
            (axes[0, 1], "false_alarm_ratio", "False alarm ratio (lower is better)",
             "False alarms / forecast landfalls", "{:.2f}"),
            (axes[1, 0], "lat_error", "Landfall latitude error, over hits "
             "(lower is better)", "Mean absolute error (\N{DEGREE SIGN} latitude)",
             "{:.1f}"),
            (axes[1, 1], "ivt_error", "Landfall strength (peak IVT) error, over "
             "hits (lower is better)", "Mean absolute error (kg m$^{-1}$ s$^{-1}$)",
             "{:.0f}")):
        by_event = scores[column].unstack("event")
        ax.plot(by_event.index, by_event.values, color="#c9c8c2", linewidth=1,
                marker="o", markersize=3.5, zorder=2,
                label=["One event"] + [None] * (num_events - 1))
        ax.plot(totals.index, totals[column], color=analysis.LEAD_STYLES[1][0],
                linewidth=2.5, marker="o", markersize=8, markeredgecolor="white",
                markeredgewidth=1.2, zorder=3,
                label=f"All {num_events} events pooled")
        for lead, value in totals[column].items():
            ax.annotate(label_format.format(value), (lead, value), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=10,
                        fontweight="bold", color="#2b2a27", zorder=4,
                        bbox={"facecolor": "white", "edgecolor": "none",
                              "alpha": 0.8, "pad": 0.8})
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Forecast start (days before the event's start)")
        ax.set_xticks(totals.index)
        ax.margins(x=0.1)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#e4e3df", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[0]:
        ax.set_ylim(0, 1.05)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
               ncols=2, frameon=False)
    starts = pd.to_datetime(scores.index.get_level_values("event"), format="%Y%m%dT%H")
    fig.suptitle(f"{num_events} AR events starting {starts.min():%Y-%m-%d} to "
                 f"{starts.max():%Y-%m-%d}: primary AR landfall, "
                 "WeatherNextCyclones_Mini_<2023 vs ERA5\nHit: both land, with "
                 f"their ARs within {MATCH_DISTANCE:.0f} km of each other. Grey "
                 "gaps: no ERA5 or forecast landfalls, or no hits", fontsize=12)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def summarise_events(scores):
    """Prints and saves the scores of several events, {event name: `score`}."""
    scores = pd.concat(scores, names=["event"])
    names = scores.index.get_level_values("event")
    print(f"\n=== Over {names.nunique()} events ===")
    print(total_scores(scores).round({"lat_error": 1, "ivt_error": 0, "ivt_bias": 0,
                                      "hit_rate": 2, "false_alarm_ratio": 2})
          .to_string())
    folder = analysis.model.DATA_DIR / "summary"
    folder.mkdir(exist_ok=True)
    stem = folder / f"landfall_{names.min()}_to_{names.max()}"
    scores.to_csv(f"{stem}.csv")
    plot_scores(scores, f"{stem}.png")
    print(f"Saved {stem}.csv, {stem}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--events", nargs="+",
                       help="Start days (YYYY-MM-DD) of events analysis.py has run.")
    group.add_argument("--sample", type=int,
                       help="This many random events analysis.py has run, leaving "
                            "out the ones already examined.")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="For --sample (default: %(default)s).")
    parser.add_argument("--detection", action="store_true",
                        help="Also plot every object and why it is or isn't an AR.")
    parser.add_argument("--rescore", action="store_true",
                        help="Only re-score the events from their saved landfall "
                             "tables, without detecting or plotting again.")
    args = parser.parse_args()

    catalogue = analysis.load_ar_events()
    ran = catalogue[[analysis.event_dir(e).exists()
                     and any(analysis.event_dir(e).glob("ivt_fc_*.nc"))
                     for _, e in catalogue.iterrows()]]
    if args.sample:
        pool = ran[~ran["Start Date"].dt.normalize().isin(pd.to_datetime(EXAMINED))]
        chosen = pool.sample(n=min(args.sample, len(pool)), random_state=args.seed)
        events = [e for _, e in chosen.sort_values("Start Date").iterrows()]
    else:
        events = []
        for day in args.events:
            match = ran[ran["Start Date"].dt.normalize() == pd.Timestamp(day)]
            if len(match) != 1:
                parser.error(f"Expected one run event starting on {day}, found "
                             f"{len(match)}.")
            events.append(match.iloc[0])
    print("Events:", ", ".join(analysis.event_dir(e).name for e in events))

    if args.rescore:
        scores = {}
        for event in events:
            folder = analysis.event_dir(event)
            path = folder / f"ar_{event['Max Date']:%Y%m%dT%H}_landfall.csv"
            table = pd.read_csv(path, parse_dates=["valid_time"])
            masks = path.with_name(path.stem + "_primary.nc")
            scores[folder.name] = score(table.set_index(["source", "valid_time"]),
                                        load_primaries(masks) if masks.exists()
                                        else None)
        summarise_events(scores)
        return

    gw2015.ensure_iwv(events, LEADS)
    thresholds, land = gw2015.load_thresholds(), gw2015.land_mask()
    scores = {}
    for event in events:
        folder, max_time = analysis.event_dir(event), event["Max Date"]
        print(f"\n=== {folder.name}: max IVT {event['Max IVT']:.0f} at {max_time} ===")
        ivt, table, primaries, objects = analyse(event, thresholds, land)
        print("Primary AR landfall latitude (peak onshore IVT)")
        cells = table.apply(lambda r: "-" if np.isnan(r["landfall_lat"]) else
                            f"{r['landfall_lat']:.1f} ({r['peak_ivt']:.0f})",
                            axis=1).unstack("source")
        cells.index = cells.index.strftime("%m-%d %HZ")
        print(cells[[analysis.source_name(l) for l in (None, *LEADS)
                     if analysis.source_name(l) in cells]].fillna("").to_string())
        stem = folder / f"ar_{max_time:%Y%m%dT%H}_landfall"
        table.to_csv(f"{stem}.csv")
        save_primaries(ivt, primaries, f"{stem}_primary.nc")
        plot_landfall(table, event, f"{stem}.png")
        plot_ivt.save_gif(draw_frames(ivt, table, primaries, event),
                          stem.parent / f"{stem.name}_ivt.gif",
                          reserved_colors=(plot_ivt.LOW_IVT_COLOR,
                                           plot_ivt.OUTLINE_COLOR))
        print(f"Saved {stem}.csv, {stem}.png, {stem}_ivt.gif")
        if args.detection:
            plot_detection(event, ivt, objects, thresholds)
        scores[folder.name] = score(table, load_primaries(f"{stem}_primary.nc"))
    if len(scores) > 1:
        summarise_events(scores)


if __name__ == "__main__":
    main()
