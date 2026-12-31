"""Forecast vs reanalysis AR landfalls over the duration of observed AR events.

For each AR event, from the CW3E AR catalogue at 37.5N, 122.5W
(./data/CW3E_ARoutput_375_1225.csv):
    1. Initialize WeatherNextCyclones_Mini_<2023 from ERA5 1, 3, 5 and 7 days
       before the event's start.
    2. Run each forecast to the end of the event.
    3. Compute IVT and IWV every 6h over the event, for the forecasts and for ERA5
       (the same way, on the same 13 levels and 1 deg grid, so they compare like
       for like).
    4. At each of those times, compare where and how strongly the AR reaches the
       US West Coast, by one of two methods (--method):

objects (the default): our AR detection algorithm (described in the README)

coast: IVT-weighted average of cell positions above AR_THRESHOLD (position)

The event (hourly in the catalogue) is covered every 6h, in steps aligned with
its max IVT, from the last step at or before its start to the first at or after
its end. Forecasts are initialised exactly N days before the first of those
steps (so up to 6h more than N days before the start), so their steps are valid
at the same times and one is valid exactly at the max. Initialisation times are
therefore not always 00/06/12/18Z, the synoptic hours the model was trained from.

Each event has its own folder, ./data/<start>/, named after the event's start
(e.g. 20230104T10). For an event with max IVT at <max>, the outputs are
    objects:
        ar_<max>_landfall.csv           the primary AR's landfall, by source and time
        ar_<max>_landfall.png           time series of its latitude and peak IVT
        ar_<max>_landfall_ivt.gif       IVT maps, primary AR outlined, landfall marked
        ar_<max>_landfall_primary.nc    the primary AR's mask, to match ARs in scoring
        ar_<max>_landfall_bias.png      each forecast's latitude and peak IVT bias
                                        at its hits, against time
        with --detection, every object and the criteria it fails:
        ar_<max>_detection.gif, ar_<max>_detection_max.png (at the max)
    coast:
        ar_<max>_coast_max.csv          the three measures, by source and time
        ar_<max>_coast_max.png          time series of them
        ar_<max>_ivt.gif                IVT maps, the AR's mean latitude marked

With several events, their scores are also summarized by lead time, for the events
that start from <first> to <last>, in summary/landfall_<first>_to_<last>.csv and
.png (objects) or summary/ar_<first>_to_<last>.csv and .png (coast); for objects,
also summary/landfall_<first>_to_<last>_bias.png (latitude and peak IVT bias).

The data behind each event is cached in its folder too, so re-running only redoes
what's missing (and only loads the model if a forecast is):
    era5_1deg_<init>.nc             ERA5 initial conditions of a forecast
    ivt_fc_<init>_<steps>steps.nc   forecast IVT, all lead times, global
    iwv_fc_<init>_<steps>steps.nc   forecast IWV, the same
    ivt_era5_<time>.nc              ERA5 IVT at one time, global
    iwv_era5_<time>.nc              ERA5 IWV, the same (objects only)

ERA5 is downloaded in the background, in the order it's needed, while the model
runs.

Usage:
    python analysis.py                          # event peaking on 2024-02-04
    python analysis.py --event 2024020416 --leads 1 3
    python analysis.py --event 2024-02-04 2023-01-13      # several, by max IVT
    python analysis.py --start 2023-01-04 2024-02-03      # by start day
    python analysis.py --since 2023-01-01 --until 2023-03-31    # by event start
    python analysis.py --sample 10              # 10 random events already run
    python analysis.py --since 2023-01-01 --method coast
    python analysis.py --start 2023-01-04 --detection     # also detection plots
    python analysis.py --since 2023-01-01 --rescore       # from the saved tables
"""

import argparse
import concurrent.futures
import contextlib
import io
import multiprocessing
import sys
import time
import traceback

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray

# gw2015 imports this module in turn, so use it only inside functions.
import gw2015
import model
import plot_ivt

EVENTS_CSV = model.DATA_DIR / "CW3E_ARoutput_375_1225.csv"

# The US West Coast on the model's 1 deg grid, as {lat: lon}: in each row from San
# Diego to Cape Flattery, the cell that contains the mainland shoreline.
WEST_COAST = {
    33: -117, 34: -119, 35: -121, 36: -122, 37: -122, 38: -123, 39: -124, 40: -124,
    41: -124, 42: -124, 43: -124, 44: -124, 45: -124, 46: -124, 47: -124, 48: -125,
}

AR_THRESHOLD = 250.0  # IVT (kg m-1 s-1) above which a coastal cell counts as AR.

# Landfalling primary ARs further apart than this (km, between their nearest
# cells; 0 if they overlap) are taken to be different ARs: a miss and a false
# alarm, not a hit.
MATCH_DISTANCE = 200.0

# Line style per source: (colour, marker). Colours are from the colourblind-safe
# Okabe-Ito palette; a lead keeps its style whichever leads are plotted.
ERA5_STYLE = ("#1a1a19", "o")
LEAD_STYLES = {1: ("#0072B2", "s"), 3: ("#E69F00", "^"),
               5: ("#009E73", "D"), 7: ("#CC79A7", "v")}
MODEL_NAME = "WeatherNextCyclones_Mini_<2023"

IVT_INPUT_VARS = ("specific_humidity", "u_component_of_wind",
                                    "v_component_of_wind", "geopotential")
DATE_COLUMNS = ("Start Date", "Max Date", "End Date")
SEED = 2026  # For --sample.


def load_ar_events(path=EVENTS_CSV):
    """Returns the AR catalogue with its date columns parsed (UTC)."""
    events = pd.read_csv(path, dtype={c: str for c in DATE_COLUMNS})
    for c in DATE_COLUMNS:
        events[c] = pd.to_datetime(events[c], format="%Y%m%d%H")
    return events


def find_event(events, when):
    """Returns the event whose max IVT is at `when` (YYYYMMDDHH) or on that day."""
    if len(when) == 10 and when.isdigit():
        match = events[events["Max Date"] == pd.to_datetime(when, format="%Y%m%d%H")]
    else:
        match = events[events["Max Date"].dt.normalize() == pd.Timestamp(when)]
    if len(match) != 1:
        raise ValueError(
                f"Expected one event with max IVT at {when}, found {len(match)}:\n"
                f"{match.to_string()}")
    return match.iloc[0]


def find_event_by_start(events, day):
    """Returns the event that starts on `day` (YYYY-MM-DD)."""
    match = events[events["Start Date"].dt.normalize() == pd.Timestamp(day)]
    if len(match) != 1:
        raise ValueError(f"Expected one event starting on {day}, found {len(match)}.")
    return match.iloc[0]


def event_dir(event):
    """Returns the folder for the event's files, named after its start."""
    return model.DATA_DIR / f"{event['Start Date']:%Y%m%dT%H}"


def _run_download(fetch, *args):
    """Runs `fetch`, which caches its result, quietly; returns the seconds taken."""
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        fetch(*args)
    return time.time() - t0


class Downloader:
    """Fills cache files in the background, one at a time, in the order submitted.

    It uses a process rather than a thread because the NetCDF library can't safely
    be used from two threads at once.
    """

    def __init__(self):
        self._pool = concurrent.futures.ProcessPoolExecutor(
            1, mp_context=multiprocessing.get_context("spawn"))
        self._futures = {}
        self.download_seconds = self.wait_seconds = 0.0

    def submit(self, path, fetch, *args):
        """Queues `fetch(*args)`, which must create `path`, unless it exists."""
        if not path.exists():
            self._futures[path] = self._pool.submit(_run_download, fetch, *args)

    def wait(self, path):
        """Waits until `path` is downloaded, if it was queued; raises if it failed."""
        future = self._futures.pop(path, None)
        if future is None:
            return
        t0 = time.time()
        seconds = future.result()
        waited = time.time() - t0
        self.download_seconds += seconds
        self.wait_seconds += waited
        print(f"Downloaded {path.name} in {seconds:.0f}s (waited {waited:.0f}s)")

    def close(self):
        """Stops, dropping downloads that haven't started."""
        self._pool.shutdown(cancel_futures=True)


def _ivt_from_state(ds, surface_geopotential):
    """IVT (ivt, ivt_u, ivt_v) from a dataset with IVT_INPUT_VARS."""
    return plot_ivt.compute_ivt(ds[list(IVT_INPUT_VARS)], surface_geopotential)


def forecast_ivt_path(init_time, num_steps, cache_dir):
    """Returns where `forecast_ivt` caches its result."""
    return cache_dir / f"ivt_fc_{init_time:%Y%m%dT%H}_{num_steps}steps.nc"


def forecast_iwv_path(init_time, num_steps, cache_dir):
    """Returns where `forecast_ivt` caches the forecast's IWV."""
    return cache_dir / f"iwv_fc_{init_time:%Y%m%dT%H}_{num_steps}steps.nc"


def era5_ivt_path(valid_time, cache_dir):
    """Returns where `era5_ivt` caches its result."""
    return cache_dir / f"ivt_era5_{valid_time:%Y%m%dT%H}.nc"


def forecast_ivt(forward, task, init_time, num_steps, cache_dir):
    """Runs the model from `init_time` and returns IVT for every lead time.

    The result has dims (time, lat, lon), `time` being lead time, plus a
    `valid_time` coordinate. It is cached in `cache_dir`, and so is the
    forecast's IWV (`forecast_iwv_path`).
    """
    cache = forecast_ivt_path(init_time, num_steps, cache_dir)
    if cache.exists():
        return xarray.load_dataset(cache)

    dataset = model.fetch_era5_inputs(init_time, task, num_steps, cache_dir)
    print(f"Running {num_steps} x 6h steps from {init_time} ...")
    t0 = time.time()
    predictions = model.run_forecast(forward, task, dataset, num_steps)
    print(f"Forecast took {time.time() - t0:.0f}s")

    state = predictions.isel(sample=0, batch=0)
    surface = dataset["geopotential_at_surface"]
    valid_time = ("time", (init_time + pd.to_timedelta(state.time.values)).values)
    iwv = plot_ivt.compute_iwv(state, surface).assign_coords(valid_time=valid_time)
    iwv.attrs["init_time"] = str(init_time)
    model.save_netcdf(iwv.to_dataset(),
                      forecast_iwv_path(init_time, num_steps, cache_dir))
    ivt = _ivt_from_state(state, surface).assign_coords(valid_time=valid_time)
    ivt.attrs["init_time"] = str(init_time)
    model.save_netcdf(ivt, cache)
    return ivt


def era5_ivt(valid_time, levels, cache_dir):
    """Returns ERA5 IVT (lat, lon) at `valid_time`, cached in `cache_dir`."""
    cache = era5_ivt_path(valid_time, cache_dir)
    if cache.exists():
        return xarray.load_dataset(cache)
    print(f"Fetching ERA5 at {valid_time} for observed IVT ...")
    era5 = model.fetch_era5(
            [valid_time], IVT_INPUT_VARS + ("geopotential_at_surface",), levels)
    ivt = _ivt_from_state(era5.isel(time=0), era5["geopotential_at_surface"])
    model.save_netcdf(ivt, cache)
    return ivt


def event_times(event):
    """Returns the 6-hourly times, aligned with the max IVT, spanning the event."""
    step, max_time = model.STEP, event["Max Date"]
    before = int(np.ceil((max_time - event["Start Date"]) / step))
    after = int(np.ceil((event["End Date"] - max_time) / step))
    return pd.date_range(max_time - before * step, max_time + after * step, freq=step)


def forecast_window(event, lead):
    """Returns (init_time, num_steps) of the forecast from `lead` days before the
    event's start (its first time, from `event_times`), to its end."""
    times = event_times(event)
    init_time = times[0] - pd.Timedelta(days=lead)
    return init_time, int((times[-1] - init_time) / model.STEP)


def forecast_title(event, lead, valid_time):
    """Panel title of the forecast from `lead` days before the event's start."""
    init = forecast_window(event, lead)[0]
    hours = (valid_time - init) // pd.Timedelta(hours=1)
    return (f"Forecast from {lead} day{'s' * (lead > 1)} before start\n"
            f"init {init:%Y-%m-%d %H}Z "
            + (f"(+{hours}h)" if hours > 0 else "(not started)"))




def source_name(lead):
    """Display name of a series: ERA5 (lead None) or an N-day forecast."""
    return "ERA5" if lead is None else f"{lead}-day forecast"


def _time_offset(event, valid):
    offset = (valid - event["Max Date"]) // pd.Timedelta(hours=1)
    return f"{offset:+d}h from event max" if offset else "event max"


# -----------------------------------------------------------------------------
# Running the forecasts and caching what the methods need
# -----------------------------------------------------------------------------

def submit_downloads(downloader, event, leads, task, iwv=False):
    """Queues the ERA5 data that `cache_event` needs, in the order it needs it,
    and ERA5's IWV too if `iwv`."""
    folder = event_dir(event)
    for lead in leads:
        init_time, num_steps = forecast_window(event, lead)
        if not forecast_ivt_path(init_time, num_steps, folder).exists():
            downloader.submit(model.initial_conditions_path(init_time, folder),
                              model.fetch_initial_conditions, init_time, task, folder)
    for t in event_times(event):
        downloader.submit(era5_ivt_path(t, folder),
                          era5_ivt, t, task.pressure_levels, folder)
        if iwv:
            downloader.submit(gw2015.era5_iwv_path(t, folder), gw2015.fetch_era5_iwv,
                              t, task.pressure_levels, folder)


def is_cached(event, leads):
    """Whether the forecast and ERA5 IVT of the event are all cached."""
    folder = event_dir(event)
    return (all(forecast_ivt_path(*forecast_window(event, lead), folder).exists()
                for lead in leads)
            and all(era5_ivt_path(t, folder).exists() for t in event_times(event)))


def cache_event(event, leads, forward, task, downloader, iwv=False):
    """Runs the event's forecasts and fetches its ERA5, unless cached."""
    folder = event_dir(event)
    times = event_times(event)
    print(f"AR event: {event['Start Date']} -> {event['End Date']}, "
          f"max IVT {event['Max IVT']:.0f} at {event['Max Date']} "
          f"(AR{event['AR scale']}, {event['Duration (hr)']}h)")
    print(f"{len(times)} times, {times[0]} -> {times[-1]}")
    for lead in leads:
        init_time, num_steps = forecast_window(event, lead)
        downloader.wait(model.initial_conditions_path(init_time, folder))
        forecast_ivt(forward, task, init_time, num_steps, folder)
    for t in times:
        downloader.wait(era5_ivt_path(t, folder))
        era5_ivt(t, task.pressure_levels, folder)
        if iwv:
            downloader.wait(gw2015.era5_iwv_path(t, folder))


def run_forecasts(events, leads, iwv=False):
    """Caches whatever the events are missing; returns the names of any that fail.

    The model is only loaded if a forecast is missing.
    """
    todo = [event for event in events if not is_cached(event, leads)]
    if not todo:
        return []
    config, ckpt = model.load_model()
    forward = model.build_forward(config, ckpt)
    downloader = Downloader()
    failed = []
    try:
        for event in todo:
            submit_downloads(downloader, event, leads, config.task, iwv)
        for i, event in enumerate(todo, 1):
            print(f"\n=== Running event {i} of {len(todo)}: {event_dir(event).name} ===")
            try:
                cache_event(event, leads, forward, config.task, downloader, iwv)
            except Exception:  # Keep going: the other events don't depend on it.
                traceback.print_exc()
                failed.append(event_dir(event).name)
    finally:
        downloader.close()
    print(f"\nDownloads took {downloader.download_seconds / 60:.1f} min, of which "
          f"{downloader.wait_seconds / 60:.1f} min held up the model.")
    return failed


# -----------------------------------------------------------------------------
# Plots shared by the methods
# -----------------------------------------------------------------------------

def plot_event_series(table, event, panels, suptitle, out_path):
    """Plots columns of a method's table against time, one panel each, by source.

    `table` is indexed by (source, valid_time); `panels` lists (column, title,
    ylabel, (bottom, top)), either limit None to leave it free.
    """
    times = event_times(event)
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 0.5 + 3.6 * len(panels)),
                             sharex=True, layout="constrained", squeeze=False)
    axes = axes[:, 0]
    sources = table.index.get_level_values("source")
    for ax, (column, title, ylabel, limits) in zip(axes, panels):
        ax.axvspan(event["Start Date"], event["End Date"], color="#f0efec", zorder=0,
                   label="AR at 37.5\N{DEGREE SIGN}N (CW3E)")
        ax.axvline(event["Max Date"], color="#a3a29d", linewidth=1, linestyle=":",
                   zorder=1)
        for lead in (None, *LEAD_STYLES):
            name = source_name(lead)
            if name not in sources:
                continue
            series = table.loc[name, column].reindex(times)
            color, marker = ERA5_STYLE if lead is None else LEAD_STYLES[lead]
            ax.plot(series.index, series.values, color=color, marker=marker,
                    markersize=7, markeredgecolor="white", markeredgewidth=0.8,
                    linewidth=3 if lead is None else 1.8, clip_on=False,
                    zorder=2 if lead is None else 3, label=name)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*limits)
        if limits[0] is not None and limits[0] < 0:
            ax.axhline(0, color="#7d7c77", linewidth=1, zorder=1)
        ax.grid(axis="y", color="#e4e3df", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xticks(times)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%HZ"))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncols=3, frameon=False)
    fig.suptitle(f"AR event of {event['Max Date']:%Y-%m-%d}: {suptitle}", fontsize=12)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def draw_event_frames(ivt, table, event, mark, outlines=None, note="",
                      **map_options):
    """Yields one figure of IVT maps (ERA5 and each forecast) per valid time.

    `ivt` is keyed by lead in days (None for ERA5) and valid time, None before a
    forecast starts; `table` is a method's, indexed by (source, valid_time).
    `mark(row)` gives a panel's marker, as plot_ivt.draw_panels takes, from its
    row of `table`; `outlines`, if given, maps (lead, valid time) to a boolean
    (lat, lon) DataArray of an object to outline. `note` is added to the title,
    `map_options` passed to plot_ivt.draw_panels.
    """
    for valid in ivt[None]:
        panels, marks, outlined = [], [], []
        for lead, by_time in ivt.items():
            ds = by_time[valid]
            if lead is None:
                title = f"ERA5 (observed)\nvalid {valid:%Y-%m-%d %H}Z"
            else:
                title = forecast_title(event, lead, valid)
            if ds is None:  # Not started: an empty map.
                panels.append((title, plot_ivt.to_plot_domain(ivt[None][valid] * np.nan)))
                marks.append(None)
                outlined.append(None)
                continue
            panels.append((title, plot_ivt.to_plot_domain(ds)))
            marks.append(mark(table.loc[(source_name(lead), valid)]))
            outline = None if outlines is None else outlines.get((lead, valid))
            outlined.append(None if outline is None
                            else plot_ivt.to_plot_domain(outline))
        yield plot_ivt.draw_panels(
            panels, f"IVT valid {valid:%Y-%m-%d %H}Z ({_time_offset(event, valid)}): "
                    f"ERA5 vs {MODEL_NAME}{note}",
            marks=marks, outlines=outlined if outlines is not None else None,
            **map_options)


def _symmetric_limits(values, margin=1.1):
    """(-m, m) covering the finite values, for a signed quantity."""
    values = np.asarray(values, float)
    extent = np.nanmax(np.abs(values)) if np.isfinite(values).any() else 1.0
    return -margin * extent, margin * extent


def event_bootstrap(scores, column, weight="hits", samples=20000, seed=0):
    """95% interval of the `weight`-weighted mean of `column` over events, by
    lead, resampling whole events: times within an event aren't independent.

    Returns a DataFrame indexed by lead_days with columns low, high.
    """
    rng = np.random.default_rng(seed)
    intervals = {}
    for lead, group in scores.groupby("lead_days"):
        group = group[group[column].notna() & (group[weight] > 0)]
        sums = (group[column] * group[weight]).values
        weights = group[weight].values
        picks = rng.integers(0, len(group), (samples, len(group)))
        means = sums[picks].sum(axis=1) / weights[picks].sum(axis=1)
        intervals[lead] = np.percentile(means, [2.5, 97.5])
    return pd.DataFrame.from_dict(intervals, orient="index", columns=["low", "high"]
                                  ).rename_axis("lead_days")


def plot_scores(scores, overall, panels, overall_label, note, out_path,
                intervals=False):
    """Plots scores against lead time: each event's, and over all of them.

    `scores` is indexed by (event, lead_days), `overall` by lead_days; `panels`
    lists (column, title, ylabel, label format, top of the y-axis or None, or
    "signed" for an axis symmetric about a zero line). With `intervals`, the
    overall line gets a shaded `event_bootstrap` 95% interval.
    """
    num_events = scores.index.get_level_values("event").nunique()
    ncols = 3 if len(panels) == 3 else 2
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols if ncols == 3 else 11,
                                                    1.0 + 3.6 * nrows),
                             layout="constrained", squeeze=False)
    for ax, (column, title, ylabel, label_format, top) in zip(axes.flat, panels):
        by_event = scores[column].unstack("event")
        ax.plot(by_event.index, by_event.values, color="#c9c8c2", linewidth=1,
                marker="o", markersize=3.5, zorder=2,
                label=["One event"] + [None] * (num_events - 1))
        ax.plot(overall.index, overall[column], color=LEAD_STYLES[1][0],
                linewidth=2.5, marker="o", markersize=8, markeredgecolor="white",
                markeredgewidth=1.2, zorder=3,
                label=overall_label.format(num_events=num_events))
        if intervals:
            band = event_bootstrap(scores, column)
            ax.fill_between(band.index, band["low"], band["high"],
                            color=LEAD_STYLES[1][0], alpha=0.3, linewidth=0,
                            zorder=2.5, label="95% interval, resampling events")
        for lead, value in overall[column].items():
            ax.annotate(label_format.format(value), (lead, value), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=10,
                        fontweight="bold", color="#2b2a27", zorder=4,
                        bbox={"facecolor": "white", "edgecolor": "none",
                              "alpha": 0.8, "pad": 0.8})
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Forecast start (days before the event's start)")
        ax.set_xticks(overall.index)
        ax.margins(x=0.1)
        if top == "signed":
            ax.set_ylim(*_symmetric_limits(by_event.values))
            ax.axhline(0, color="#7d7c77", linewidth=1, zorder=1)
        else:
            ax.set_ylim(0, top)
        ax.grid(axis="y", color="#e4e3df", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    handles = axes.flat[0].get_legend_handles_labels()
    fig.legend(*handles, loc="outside lower center", ncols=len(handles[0]),
               frameon=False)
    starts = pd.to_datetime(scores.index.get_level_values("event"), format="%Y%m%dT%H")
    fig.suptitle(f"{num_events} AR events starting {starts.min():%Y-%m-%d} to "
                 f"{starts.max():%Y-%m-%d}: {MODEL_NAME} vs ERA5{note}", fontsize=12)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# -----------------------------------------------------------------------------
# The coast method: IVT along WEST_COAST, without AR detection
# -----------------------------------------------------------------------------

def coastal_ivt(by_time):
    """Returns IVT along WEST_COAST as a DataFrame (valid time x latitude).

    `by_time` maps valid time to a dataset with `ivt` on (lat, lon), lon in
    [0, 360), or None for no data (NaN).
    """
    lats = np.array(list(WEST_COAST))
    lons = np.array(list(WEST_COAST.values())) % 360
    rows = {t: (np.full(len(lats), np.nan) if ds is None else
                ds["ivt"].sel(lat=xarray.DataArray(lats, dims="point"),
                              lon=xarray.DataArray(lons, dims="point")).values)
            for t, ds in by_time.items()}
    return pd.DataFrame.from_dict(rows, orient="index", columns=lats).rename_axis(
        "valid_time")


def coastal_overlap(forecast, observed):
    """Returns how much of the AR's stretch of coast a forecast gets right.

    The score is the number of coastal cells with IVT above AR_THRESHOLD in both,
    divided by the number above it in either: 1 is a perfect match and 0 is no cell
    in common, as for a missed AR or a false alarm. It is NaN where neither has an
    AR at the coast, or either has no data. Both arguments are from `coastal_ivt`.
    """
    in_forecast, in_observed = forecast > AR_THRESHOLD, observed > AR_THRESHOLD
    both = (in_forecast & in_observed).sum(axis=1)
    either = (in_forecast | in_observed).sum(axis=1)
    has_data = forecast.notna().all(axis=1) & observed.notna().all(axis=1)
    return (both / either.where(either > 0)).where(has_data)


def coastal_summary(coast, observed=None):
    """Summarises coastal IVT, from `coastal_ivt`, for each time.

    Returns a DataFrame indexed by valid time, NaN at times without data, with
        ivt, lat, lon: the max IVT and where it is.
        mean_lat: mean latitude of the coastal cells, weighted by how far their IVT
            exceeds AR_THRESHOLD; NaN where none does. Weighting by the excess rather
            than by IVT itself keeps background IVT from pulling the mean towards the
            middle of the coast, and a cell that just crosses the threshold from
            making it jump. If separate bands reach the coast at once, the mean falls
            between them.
        overlap: `coastal_overlap` with `observed`; NaN if that isn't given.
    """
    has_data = coast.notna().all(axis=1)
    max_lat = coast.fillna(-np.inf).idxmax(axis=1)
    excess = (coast - AR_THRESHOLD).clip(lower=0)
    total = excess.sum(axis=1)
    return pd.DataFrame({
        "lat": max_lat,
        "lon": max_lat.map(WEST_COAST),
        "ivt": coast.max(axis=1),
        "mean_lat": (excess * coast.columns).sum(axis=1) / total.where(total > 0),
        "overlap": np.nan if observed is None else coastal_overlap(coast, observed),
    }).where(has_data)


class CoastMethod:
    """IVT along WEST_COAST: its max, IVT-weighted mean latitude and overlap."""

    name = "coast"
    summary_prefix = "ar"
    needs_iwv = False
    series_title = f"ERA5 vs {MODEL_NAME}"
    overall_label = "Average of {num_events} events"
    summary_note = ""
    score_panels = (
        ("ivt_error", "Max IVT error (lower is better)",
         "Mean absolute error (kg m$^{-1}$ s$^{-1}$)", "{:.0f}", None),
        ("lat_error", "Mean latitude error (lower is better)",
         "Mean absolute error (\N{DEGREE SIGN} latitude)", "{:.1f}", None),
        ("overlap", "Coast-wide score (higher is better)",
         "Overlap with ERA5 (0 = none, 1 = exact)", "{:.2f}", 1))
    rounding = {"overlap": 2, "lat_error": 1, "ivt_error": 0, "ivt_bias": 0}
    frame_note = ""
    map_options = {}
    gif_colors = ()

    def paths(self, event):
        stem = f"ar_{event['Max Date']:%Y%m%dT%H}"
        return {key: event_dir(event) / f"{stem}{suffix}" for key, suffix in (
            ("csv", "_coast_max.csv"), ("series", "_coast_max.png"),
            ("gif", "_ivt.gif"))}

    def evaluate(self, event, ivt):
        """Returns (table indexed by (source, valid_time), extra state: none)."""
        coasts = {lead: coastal_ivt(by_time) for lead, by_time in ivt.items()}
        table = pd.concat({source_name(lead): coastal_summary(
            coast, None if lead is None else coasts[None])
            for lead, coast in coasts.items()}, names=["source"])
        return table, None

    def save(self, table, extra, paths):
        table.to_csv(paths["csv"])

    def load(self, paths):
        table = pd.read_csv(paths["csv"], parse_dates=["valid_time"])
        return table.set_index(["source", "valid_time"]), None

    def print_table(self, table):
        for column, title, decimals in (
                ("ivt", "Max IVT along the coast (kg m-1 s-1)", 0),
                ("mean_lat", "IVT-weighted mean latitude (deg N)", 1),
                ("overlap", "Coast-wide score: overlap with ERA5 (0 to 1)", 2)):
            print(f"\n{title}")
            print(table[column].unstack("source", sort=False).dropna(axis=1, how="all")
                  .round(decimals).to_string())

    def series_panels(self, table):
        return (
            ("ivt", "Max IVT along the US West Coast", "IVT (kg m$^{-1}$ s$^{-1}$)",
             (0, None)),
            ("mean_lat", "IVT-weighted mean latitude of the AR at the coast (weight: "
             f"IVT above {AR_THRESHOLD:.0f}; blank if none)",
             "Latitude (\N{DEGREE SIGN}N)", (min(WEST_COAST) - 0.5,
                                             max(WEST_COAST) + 0.5)),
            ("overlap", "Coast-wide score: overlap with ERA5 of the coast under the "
             f"AR (IVT above {AR_THRESHOLD:.0f})", "Overlap (0 = none, 1 = exact)",
             (0, 1)))

    def mark(self, row):
        """The marker is the IVT-weighted mean latitude, placed on the coast."""
        if np.isnan(row["ivt"]):
            return None
        text = f"coast max {row['ivt']:.0f}"
        if np.isnan(row["mean_lat"]):
            return None, f"no AR at the coast\n{text}"
        lon = np.interp(row["mean_lat"], list(WEST_COAST), list(WEST_COAST.values()))
        return (row["mean_lat"], lon), f"AR at {row['mean_lat']:.1f}\N{DEGREE SIGN}N\n{text}"

    def outlines(self, extra):
        return None

    def score(self, table, extra):
        """Scores each forecast of one event against ERA5, averaged over its times.

        Returns a DataFrame indexed by lead, with
            overlap: mean coast-wide score.
            lat_error: mean absolute error of the AR's mean latitude, over the times
                when both the forecast and ERA5 have an AR at the coast.
            ivt_error, ivt_bias: mean absolute and mean signed error of the max IVT.
            missed: number of times ERA5 has an AR at the coast but the forecast
                doesn't.
            times: number of times the forecast covers (not those before it starts).
        """
        observed = table.loc["ERA5"]
        scores = {}
        for lead in _leads_in(table):
            forecast = table.loc[source_name(lead)].reindex(observed.index)
            lat_error = forecast["mean_lat"] - observed["mean_lat"]
            ivt_error = forecast["ivt"] - observed["ivt"]
            covered = forecast["ivt"].notna()
            scores[lead] = {
                "overlap": forecast["overlap"].mean(),
                "lat_error": lat_error.abs().mean(),
                "ivt_error": ivt_error.abs().mean(),
                "ivt_bias": ivt_error.mean(),
                "missed": (covered & observed["mean_lat"].notna()
                           & forecast["mean_lat"].isna()).sum(),
                "times": covered.sum(),
            }
        return pd.DataFrame.from_dict(scores, orient="index").rename_axis("lead_days")

    def overall(self, scores):
        """Averages `score` results over events, for each lead.

        Every event counts equally, however long it is. `missed` and `times` are
        totals.
        """
        by_lead = scores.groupby("lead_days")
        averages = by_lead[["overlap", "lat_error", "ivt_error", "ivt_bias"]].mean()
        return averages.join(by_lead[["missed", "times"]].sum().astype(int))

    bias_panels = None

    def plot_bias(self, table, extra, event, paths):
        pass

    def plot_detection(self, event, ivt, extra):
        raise ValueError("The coast method has no detection to plot.")


def _leads_in(table):
    sources = set(table.index.get_level_values("source"))
    return [lead for lead in LEAD_STYLES if source_name(lead) in sources]


# -----------------------------------------------------------------------------
# The objects method: the primary AR, by object-based detection, and its landfall
# -----------------------------------------------------------------------------

def save_primaries(masks, lat, lon, index, path):
    """Saves the primary AR's mask at every (source, valid_time) of `index`,
    all False without one; `masks` maps (source, valid_time) to a mask."""
    empty = np.zeros((len(lat), len(lon)), bool)
    xarray.DataArray(
        np.stack([masks.get(key, empty) for key in index]),
        coords={"lat": lat, "lon": lon,
                "source": ("entry", index.get_level_values("source")),
                "valid_time": ("entry", index.get_level_values("valid_time"))},
        dims=["entry", "lat", "lon"], name="primary_mask").to_netcdf(
        path, encoding={"primary_mask": {"dtype": "u1", "zlib": True}})


def load_primaries(path):
    """{(source, valid_time): mask}, lat, lon, from save_primaries."""
    with xarray.open_dataarray(path) as da:
        masks = {(s, pd.Timestamp(t)): m.astype(bool) for s, t, m in
                 zip(da.source.values, da.valid_time.values, da.values)}
        return masks, da.lat.values.astype(float), da.lon.values.astype(float)


class ObjectsMethod:
    """The primary AR, by gw2015.detect_hybrid, and its landfall."""

    name = "objects"
    summary_prefix = "landfall"
    needs_iwv = True
    series_title = f"primary AR landfall, ERA5 vs {MODEL_NAME}"
    overall_label = "All {num_events} events pooled"
    summary_note = ("\nHit: both land, with their ARs within "
                    f"{MATCH_DISTANCE:.0f} km of each other. Grey gaps: no ERA5 "
                    "or forecast landfalls, or no hits")
    score_panels = (
        ("hit_rate", "Hit rate (higher is better)", "Hits / ERA5 landfalls",
         "{:.2f}", 1.05),
        ("false_alarm_ratio", "False alarm ratio (lower is better)",
         "False alarms / forecast landfalls", "{:.2f}", 1.05),
        ("lat_error", "Landfall latitude error, over hits (lower is better)",
         "Mean absolute error (\N{DEGREE SIGN} latitude)", "{:.1f}", None),
        ("ivt_error", "Landfall strength (peak IVT) error, over hits (lower is "
         "better)", "Mean absolute error (kg m$^{-1}$ s$^{-1}$)", "{:.0f}", None))
    rounding = {"lat_error": 1, "lat_bias": 1, "ivt_error": 0, "ivt_bias": 0,
                "ivt_bias_pct": 1, "hit_rate": 2, "false_alarm_ratio": 2}
    bias_panels = (
        ("lat_bias", "Landfall latitude bias, over hits (+: forecast too far "
         "north)", "Mean forecast \u2212 ERA5 (\N{DEGREE SIGN} latitude)", "{:+.1f}",
         "signed"),
        ("ivt_bias_pct", "Landfall strength (peak IVT) bias, over hits",
         "Mean forecast \u2212 ERA5 (% of ERA5)", "{:+.0f}%", "signed"))
    frame_note = ("\nOutline: primary AR (nearest 37.5\N{DEGREE SIGN}N, "
                  "122.5\N{DEGREE SIGN}W); dot: its onshore-IVT-weighted landfall")
    gif_colors = (plot_ivt.LOW_IVT_COLOR, plot_ivt.OUTLINE_COLOR)

    def __init__(self):
        self._thresholds = self._land = None
        self.map_options = {"ivt_min": gw2015.FIXED_IVT,
                            "threshold_label": f"{gw2015.FIXED_IVT:g}, the lowest "
                                               "AR detection threshold"}

    def paths(self, event):
        stem = f"ar_{event['Max Date']:%Y%m%dT%H}_landfall"
        return {key: event_dir(event) / f"{stem}{suffix}" for key, suffix in (
            ("csv", ".csv"), ("series", ".png"), ("gif", "_ivt.gif"),
            ("primary", "_primary.nc"), ("bias", "_bias.png"))}

    def evaluate(self, event, ivt):
        """Detects the ARs at every source and time.

        Returns (table indexed by (source, valid_time), extra): extra holds the
        primary ARs' masks, their grid and every object, for plotting and scoring.
        Times before a forecast starts have no row.
        """
        if self._thresholds is None:
            self._thresholds, self._land = gw2015.load_thresholds(), gw2015.land_mask()
        iwv = gw2015.load_iwv(event, [lead for lead in ivt if lead is not None])
        rows, masks, objects = {}, {}, {}
        lat = lon = None
        for lead, by_time in ivt.items():
            objects[lead] = {}
            for t, ds in by_time.items():
                if ds is None:
                    objects[lead][t] = []
                    continue
                objects[lead][t] = gw2015.detect_hybrid(
                    ds, iwv[lead][t], self._thresholds, self._land, t.month)
                key = source_name(lead), t
                rows[key], primary = gw2015.primary_summary(ds, objects[lead][t])
                if lat is None:
                    region = gw2015.crop(ds.ivt)
                    lat, lon = region.lat.values.astype(float), region.lon.values.astype(float)
                if primary is not None:
                    masks[key] = primary.mask
        table = pd.DataFrame.from_dict(rows, orient="index")
        table.index.names = ["source", "valid_time"]
        return table, {"masks": masks, "lat": lat, "lon": lon, "objects": objects}

    def save(self, table, extra, paths):
        table.to_csv(paths["csv"])
        save_primaries(extra["masks"], extra["lat"], extra["lon"], table.index,
                       paths["primary"])

    def load(self, paths):
        table = pd.read_csv(paths["csv"], parse_dates=["valid_time"])
        masks, lat, lon = load_primaries(paths["primary"])
        return (table.set_index(["source", "valid_time"]),
                {"masks": masks, "lat": lat, "lon": lon})

    def print_table(self, table):
        print("\nPrimary AR landfall latitude (peak onshore IVT)")
        cells = table.apply(lambda r: "-" if np.isnan(r["landfall_lat"]) else
                            f"{r['landfall_lat']:.1f} ({r['peak_ivt']:.0f})",
                            axis=1).unstack("source")
        cells.index = cells.index.strftime("%m-%d %HZ")
        print(cells[[source_name(lead) for lead in (None, *LEAD_STYLES)
                     if source_name(lead) in cells]].fillna("").to_string())

    def series_panels(self, table):
        lats = table["landfall_lat"].dropna()
        return (
            ("peak_ivt", "Landfall strength: IVT at the primary AR's coastal cell of "
             "most onshore IVT", "IVT (kg m$^{-1}$ s$^{-1}$)", (0, None)),
            ("landfall_lat", "Landfall latitude: mean of the primary AR's coastal "
             "cells, weighted by onshore IVT\n(blank: no AR, or it doesn't make "
             "landfall)", "Latitude (\N{DEGREE SIGN}N)",
             (min(30, lats.min() - 1) if len(lats) else 30,
              max(50, lats.max() + 1) if len(lats) else 50)))

    def mark(self, row):
        if not row["ar"]:
            return None, "no AR landfall"
        if np.isnan(row["landfall_lat"]):
            return None, (f"nearest AR: no landfall\n{row['distance_km']:.0f} km "
                          "from 37.5N")
        return ((row["landfall_lat"], row["landfall_lon"]),
                f"landfall {row['landfall_lat']:.1f}\N{DEGREE SIGN}N\npeak IVT "
                f"{row['peak_ivt']:.0f} at {row['peak_lat']:.0f}\N{DEGREE SIGN}N")

    def outlines(self, extra):
        coords = {"lat": extra["lat"], "lon": extra["lon"]}
        leads = {source_name(lead): lead for lead in (None, *LEAD_STYLES)}
        return {(leads[source], t): xarray.DataArray(mask, coords=coords,
                                                     dims=("lat", "lon"))
                for (source, t), mask in extra["masks"].items()}

    def matches(self, table, extra, lead):
        """(forecast, ERA5 at its times, hits) for a lead: tables of the forecast's
        and ERA5's rows, and where both have a landfall, of the same AR (their
        primary ARs within MATCH_DISTANCE of each other)."""
        masks, lat, lon = extra["masks"], extra["lat"], extra["lon"]
        name = source_name(lead)
        forecast = table.loc[name]
        obs = table.loc["ERA5"].reindex(forecast.index)
        both = forecast["landfall_lat"].notna() & obs["landfall_lat"].notna()
        hits = pd.Series({t: both[t] and gw2015.object_distance(
            masks[name, t], masks["ERA5", t], lat, lon) <= MATCH_DISTANCE
            for t in forecast.index}, dtype=bool)
        return forecast, obs, hits

    @staticmethod
    def _biases(forecast, obs):
        """Signed landfall latitude error (deg) and peak IVT error (% of ERA5's)."""
        return pd.DataFrame({
            "lat_bias": forecast["landfall_lat"] - obs["landfall_lat"],
            "ivt_bias_pct": 100 * (forecast["peak_ivt"] - obs["peak_ivt"])
                            / obs["peak_ivt"]})

    def score(self, table, extra):
        """Scores each forecast's landfalls against ERA5's, by lead.

        hits: times both ERA5 and the forecast have a landfall, of the same AR
        (`matches`); misses: ERA5's landfall has no such match; false_alarms: the
        forecast's has none; mismatches: both have one, but of different ARs,
        counted in misses and false_alarms too. Over the hits: lat_error, lat_bias:
        mean absolute and signed latitude error (+: forecast too far north);
        ivt_error, ivt_bias: mean absolute and signed error of the peak IVT;
        ivt_bias_pct: mean signed error of the peak IVT as a percentage of
        ERA5's.
        """
        scores = {}
        for lead in _leads_in(table):
            forecast, obs, hits = self.matches(table, extra, lead)
            has_fc = forecast["landfall_lat"].notna()
            has_obs = obs["landfall_lat"].notna()
            lat_error = (forecast["landfall_lat"] - obs["landfall_lat"])[hits]
            ivt_error = (forecast["peak_ivt"] - obs["peak_ivt"])[hits]
            biases = self._biases(forecast, obs)[hits]
            scores[lead] = {"hits": int(hits.sum()),
                            "misses": int((has_obs & ~hits).sum()),
                            "false_alarms": int((has_fc & ~hits).sum()),
                            "mismatches": int((has_fc & has_obs & ~hits).sum()),
                            "lat_error": lat_error.abs().mean(),
                            "lat_bias": biases["lat_bias"].mean(),
                            "ivt_error": ivt_error.abs().mean(),
                            "ivt_bias": ivt_error.mean(),
                            "ivt_bias_pct": biases["ivt_bias_pct"].mean(),
                            "times": len(forecast)}
        return _add_rates(pd.DataFrame.from_dict(scores, orient="index")
                          .rename_axis("lead_days"))

    def plot_bias(self, table, extra, event, paths):
        """Time series of each forecast's biases at its hits."""
        biases = {}
        for lead in _leads_in(table):
            forecast, obs, hits = self.matches(table, extra, lead)
            biases[source_name(lead)] = self._biases(forecast, obs).where(hits)
        biases = pd.concat(biases, names=["source"])
        plot_event_series(biases, event, (
            ("lat_bias", "Landfall latitude bias: forecast − ERA5 (+: forecast "
             "too far north)", "Latitude error (\N{DEGREE SIGN})",
             _symmetric_limits(biases["lat_bias"])),
            ("ivt_bias_pct", "Landfall strength bias: forecast − ERA5 peak IVT, "
             "as a percentage of ERA5's", "IVT error (% of ERA5)",
             _symmetric_limits(biases["ivt_bias_pct"]))),
            f"{MODEL_NAME} bias vs ERA5 at hits\n(the forecast's primary AR "
            "lands, and is ERA5's; blank: no hit)", paths["bias"])

    def overall(self, scores):
        """Totals of `score` results over events, for each lead.

        Counts are summed, hit_rate and false_alarm_ratio come from the totals, and
        the errors are averaged over all hits, so every time counts equally, not
        every event.
        """
        by_lead = scores.groupby("lead_days")
        totals = by_lead[["hits", "misses", "false_alarms", "mismatches",
                          "times"]].sum()
        for column in ("lat_error", "lat_bias", "ivt_error", "ivt_bias",
                       "ivt_bias_pct"):
            totals[column] = ((scores[column] * scores["hits"]).groupby("lead_days")
                              .sum() / totals["hits"])
        return _add_rates(totals)

    def plot_detection(self, event, ivt, extra):
        gw2015.plot_detection(event, ivt, extra["objects"], self._thresholds)


def _add_rates(scores):
    """Adds hit_rate (hits / ERA5 landfalls) and false_alarm_ratio (false alarms
    / forecast landfalls)."""
    return scores.assign(
        hit_rate=scores["hits"] / (scores["hits"] + scores["misses"]),
        false_alarm_ratio=scores["false_alarms"] / (scores["hits"]
                                                    + scores["false_alarms"]))


METHODS = {"objects": ObjectsMethod, "coast": CoastMethod}


# -----------------------------------------------------------------------------
# Evaluating events
# -----------------------------------------------------------------------------

def evaluate_event(method, event, leads, detection=False):
    """Compares one event's forecasts with ERA5 by `method`, saves the outputs,
    returns its scores."""
    print(f"max IVT {event['Max IVT']:.0f} at {event['Max Date']}")
    ivt = gw2015.load_event_ivt(event, leads)
    table, extra = method.evaluate(event, ivt)
    method.print_table(table)
    paths = method.paths(event)
    method.save(table, extra, paths)
    plot_event_series(table, event, method.series_panels(table), method.series_title,
                      paths["series"])
    plot_ivt.save_gif(draw_event_frames(ivt, table, event, method.mark,
                                        method.outlines(extra), method.frame_note,
                                        **method.map_options),
                      paths["gif"], reserved_colors=method.gif_colors)
    method.plot_bias(table, extra, event, paths)
    print()
    for path in paths.values():
        print(f"Saved {path}")
    if detection:
        method.plot_detection(event, ivt, extra)
    return method.score(table, extra)


def summarise_events(method, scores):
    """Prints and saves the scores of several events, {event name: method.score}."""
    scores = pd.concat(scores, names=["event"])
    names = scores.index.get_level_values("event")
    overall = method.overall(scores)
    print(f"\n=== Over {names.nunique()} events ===")
    print(overall.round(method.rounding).to_string())
    folder = model.DATA_DIR / "summary"
    folder.mkdir(exist_ok=True)
    stem = folder / f"{method.summary_prefix}_{names.min()}_to_{names.max()}"
    scores.to_csv(f"{stem}.csv")
    plot_scores(scores, overall, method.score_panels, method.overall_label,
                method.summary_note, f"{stem}.png")
    print(f"\nSaved {stem}.csv\nSaved {stem}.png")
    if method.bias_panels:
        plot_scores(scores, overall, method.bias_panels, method.overall_label,
                    method.summary_note + ".\nShaded: 95% interval of the pooled "
                    "bias, resampling whole events (times within one aren't "
                    "independent)", f"{stem}_bias.png",
                    intervals=True)
        print(f"Saved {stem}_bias.png")


def select_events(parser, args):
    catalogue = load_ar_events()
    try:
        if args.event:
            return [find_event(catalogue, when) for when in args.event]
        if args.start:
            return [find_event_by_start(catalogue, day) for day in args.start]
    except ValueError as error:
        parser.error(str(error))
    if args.since:
        start_day = catalogue["Start Date"].dt.normalize()
        selected = start_day >= args.since
        if args.until:
            selected &= start_day <= args.until
        events = [event for _, event in catalogue[selected].iterrows()]
        if not events:
            parser.error("No events start in that period.")
        return events
    if args.sample:
        ran = catalogue[[any(event_dir(e).glob("ivt_fc_*.nc"))
                         for _, e in catalogue.iterrows()]]
        examined = pd.to_datetime(gw2015.SAMPLE_EVENTS)
        pool = ran[~ran["Start Date"].dt.normalize().isin(examined)]
        chosen = pool.sample(n=min(args.sample, len(pool)), random_state=args.seed)
        return [e for _, e in chosen.sort_values("Start Date").iterrows()]
    return [find_event(catalogue, "2024-02-04")]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--event", nargs="+",
                       help="Day (YYYY-MM-DD) or hour (YYYYMMDDHH) of each event's "
                            "max IVT. Default: 2024-02-04.")
    which.add_argument("--start", nargs="+",
                       help="Day (YYYY-MM-DD) each event starts.")
    which.add_argument("--since", type=pd.Timestamp,
                       help="All events that start on or after this day ...")
    which.add_argument("--sample", type=int,
                       help="This many random events already run, leaving out "
                            "gw2015.SAMPLE_EVENTS.")
    parser.add_argument("--until", type=pd.Timestamp,
                        help="... and on or before this one (default: no limit).")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="For --sample (default: %(default)s).")
    parser.add_argument("--leads", type=int, nargs="+", default=[1, 3, 5, 7],
                        help="Forecast start, in days before the event's start.")
    parser.add_argument("--method", choices=list(METHODS), default="objects",
                        help="How to compare forecasts with ERA5 (default: "
                             "%(default)s); see above.")
    parser.add_argument("--detection", action="store_true",
                        help="Objects method: also plot every object and why it is "
                             "or isn't an AR.")
    parser.add_argument("--rescore", action="store_true",
                        help="Only re-score the events from their saved tables "
                             "and redraw the plots of the scores, without running, "
                             "detecting or drawing the maps again.")
    args = parser.parse_args()
    if args.until and not args.since:
        parser.error("--until needs --since.")
    if args.detection and args.method != "objects":
        parser.error("--detection is for the objects method.")
    events = select_events(parser, args)
    leads = sorted(set(args.leads))
    method = METHODS[args.method]()
    names = [event_dir(event).name for event in events]
    print(f"{len(events)} events, by the {method.name} method: {', '.join(names)}")

    t0 = time.time()
    if args.rescore:
        scores = {}
        for event in events:
            paths = method.paths(event)
            table, extra = method.load(paths)
            method.plot_bias(table, extra, event, paths)
            scores[event_dir(event).name] = method.score(table, extra)
        summarise_events(method, scores)
        return

    failed = run_forecasts(events, leads, iwv=method.needs_iwv)
    events = [event for event in events if event_dir(event).name not in failed]
    if method.needs_iwv:
        gw2015.ensure_iwv(events, leads)
    scores = {}
    for i, event in enumerate(events, 1):
        print(f"\n=== Event {i} of {len(events)}: {event_dir(event).name} ===")
        try:
            scores[event_dir(event).name] = evaluate_event(method, event, leads,
                                                           args.detection)
        except Exception:  # Keep going: the other events don't depend on it.
            traceback.print_exc()
            failed.append(event_dir(event).name)
    if len(scores) > 1:
        summarise_events(method, scores)

    print(f"\nFinished in {(time.time() - t0) / 60:.1f} min.")
    if failed:
        sys.exit(f"Failed, re-run to retry: {', '.join(failed)}")


if __name__ == "__main__":
    main()
