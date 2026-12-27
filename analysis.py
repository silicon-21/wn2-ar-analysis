"""Forecast vs reanalysis IVT over the duration of observed AR events.

For each AR event, from the CW3E AR catalogue at 37.5N, 122.5W
(./data/CW3E_ARoutput_375_1225.csv):
    1. Initialise WeatherNextCyclones_Mini_<2023 from ERA5 1, 3, 5 and 7 days
       before the event's start.
    2. Run each forecast to the end of the event.
    3. Compute IVT every 6h over the event, for the forecasts and for ERA5
       (the same way, on the same 13 levels and 1 deg grid, so they compare like
       for like).
    4. At each of those times, compare three measures along the US West Coast:
       the max IVT (strength), the IVT-weighted mean latitude of the AR (position)
       and how much of its stretch of coast the forecast gets right (overlap).

The event (hourly in the catalogue) is covered every 6h, in steps aligned with
its max IVT, from the last step at or before its start to the first at or after
its end. Forecasts are initialised exactly N days before the first of those
steps (so up to 6h more than N days before the start), so their steps are valid
at the same times and one is valid exactly at the max. Initialisation times are
therefore not always 00/06/12/18Z, the synoptic hours the model was trained from.

Each event has its own folder, ./data/<start>/, named after the event's start
(e.g. 20230104T10). For an event with max IVT at <max>, the outputs are:
    ar_<max>_ivt.gif                IVT maps over the event, AR position marked
    ar_<max>_coast_max.png          time series of the three measures
    ar_<max>_coast_max.csv          the same as a table, plus where the max is

With several events, their scores are also summarised by lead time, for the events
that start from <first> to <last>:
    summary/ar_<first>_to_<last>.csv    each event's scores, one row per lead
    summary/ar_<first>_to_<last>.png    the three measures against lead time

The data behind each event is cached in its folder too, so re-running only redoes what's missing:
    era5_1deg_<init>.nc             ERA5 initial conditions of a forecast
    ivt_fc_<init>_<steps>steps.nc   forecast IVT, all lead times, global
    iwv_fc_<init>_<steps>steps.nc   forecast IWV, the same (for landfall.py)
    ivt_era5_<time>.nc              ERA5 IVT at one time, global

ERA5 is downloaded in the background, in the order it's needed, while the model
runs.

Usage:
    python analysis.py                          # event peaking on 2024-02-04
    python analysis.py --event 2024020416 --leads 1 3
    python analysis.py --event 2024-02-04 2023-01-13      # several events
    python analysis.py --since 2023-01-01 --until 2023-03-31    # by event start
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

# Line style per source: (colour, marker). Colours are from the colourblind-safe
# Okabe-Ito palette; a lead keeps its style whichever leads are plotted.
ERA5_STYLE = ("#1a1a19", "o")
LEAD_STYLES = {1: ("#0072B2", "s"), 3: ("#E69F00", "^"),
               5: ("#009E73", "D"), 7: ("#CC79A7", "v")}

IVT_INPUT_VARS = ("specific_humidity", "u_component_of_wind",
                                    "v_component_of_wind", "geopotential")
DATE_COLUMNS = ("Start Date", "Max Date", "End Date")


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


def coastal_ivt(ivt):
    """Returns IVT along WEST_COAST as a DataFrame (valid time x latitude).

    `ivt` is a dataset with `ivt` on (valid_time, lat, lon), lon in [0, 360).
    """
    lats = np.array(list(WEST_COAST))
    lons = np.array(list(WEST_COAST.values()))
    coast = ivt["ivt"].sel(lat=xarray.DataArray(lats, dims="point"),
                           lon=xarray.DataArray(lons % 360, dims="point"))
    return pd.DataFrame(
        coast.transpose("valid_time", "point").values, columns=lats,
        index=pd.DatetimeIndex(ivt["valid_time"].values, name="valid_time"))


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


def source_name(lead):
    """Display name of a series: ERA5 (lead None) or an N-day forecast."""
    return "ERA5" if lead is None else f"{lead}-day forecast"


def draw_event_frames(ivt, summaries, event):
    """Yields one figure of IVT maps (ERA5 and each forecast) per valid time.

    `ivt` and `summaries` are keyed by lead in days, None being ERA5. The marker is
    the IVT-weighted mean latitude, placed on the coast.
    """
    max_time = event["Max Date"]
    for valid_time in ivt[None]["valid_time"].values:
        valid = pd.Timestamp(valid_time)
        panels, marks = [], []
        for lead, ds in ivt.items():
            if lead is None:
                title = f"ERA5 (observed)\nvalid {valid:%Y-%m-%d %H}Z"
            else:
                title = forecast_title(event, lead, valid)
            panels.append((title, plot_ivt.to_plot_domain(ds.sel(valid_time=valid_time))))
            row = summaries[lead].loc[valid]
            if np.isnan(row["ivt"]):
                marks.append(None)
                continue
            text = f"coast max {row['ivt']:.0f}"
            if np.isnan(row["mean_lat"]):
                marks.append((None, f"no AR at the coast\n{text}"))
            else:
                lon = np.interp(row["mean_lat"], list(WEST_COAST),
                                list(WEST_COAST.values()))
                marks.append(((row["mean_lat"], lon),
                              f"AR at {row['mean_lat']:.1f}\N{DEGREE SIGN}N\n{text}"))
        offset = (valid - max_time) // pd.Timedelta(hours=1)
        when = f"{offset:+d}h from event max" if offset else "event max"
        yield plot_ivt.draw_panels(
            panels,
            f"IVT valid {valid:%Y-%m-%d %H}Z ({when}): "
            "ERA5 vs WeatherNextCyclones_Mini_<2023",
            marks=marks)


def plot_summaries(summaries, event, out_path):
    """Plots the coastal max IVT, the AR's mean latitude and the overlap score."""
    fig, (ax_ivt, ax_lat, ax_overlap) = plt.subplots(
        3, 1, figsize=(9, 11), sharex=True, layout="constrained")
    for ax, column in ((ax_ivt, "ivt"), (ax_lat, "mean_lat"), (ax_overlap, "overlap")):
        ax.axvspan(event["Start Date"], event["End Date"], color="#f0efec", zorder=0,
                   label="AR at 37.5\N{DEGREE SIGN}N (CW3E)")
        ax.axvline(event["Max Date"], color="#a3a29d", linewidth=1, linestyle=":",
                   zorder=1)
        for lead, df in summaries.items():
            color, marker = (ERA5_STYLE if lead is None
                             else LEAD_STYLES.get(lead, (None, "x")))
            ax.plot(df.index, df[column], color=color, marker=marker,
                    markersize=7, markeredgecolor="white", markeredgewidth=0.8,
                    linewidth=3 if lead is None else 1.8, clip_on=False,
                    zorder=2 if lead is None else 3, label=source_name(lead))
        ax.grid(axis="y", color="#e4e3df", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)

    ax_ivt.set_title("Max IVT along the US West Coast", loc="left", fontsize=11)
    ax_ivt.set_ylabel("IVT (kg m$^{-1}$ s$^{-1}$)")
    ax_ivt.set_ylim(bottom=0)
    ax_lat.set_title("IVT-weighted mean latitude of the AR at the coast (weight: IVT "
                     f"above {AR_THRESHOLD:.0f}; blank if none)", loc="left", fontsize=11)
    ax_lat.set_ylabel("Latitude (\N{DEGREE SIGN}N)")
    ax_lat.set_ylim(min(WEST_COAST) - 0.5, max(WEST_COAST) + 0.5)
    ax_overlap.set_title("Coast-wide score: overlap with ERA5 of the coast under the AR "
                         f"(IVT above {AR_THRESHOLD:.0f})", loc="left", fontsize=11)
    ax_overlap.set_ylabel("Overlap (0 = none, 1 = exact)")
    ax_overlap.set_ylim(0, 1)
    ax_overlap.set_xticks(summaries[None].index)
    ax_overlap.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%HZ"))
    fig.legend(*ax_ivt.get_legend_handles_labels(), loc="outside lower center",
               ncols=3, frameon=False)
    fig.suptitle(f"AR event of {event['Max Date']:%Y-%m-%d}: ERA5 vs "
                 "WeatherNextCyclones_Mini_<2023", fontsize=12)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def score_event(summaries):
    """Scores each forecast of one event against ERA5, averaged over its times.

    `summaries` holds a `coastal_summary` per lead in days, None being ERA5. Returns
    a DataFrame indexed by lead, with
        overlap: mean coast-wide score.
        lat_error: mean absolute error of the AR's mean latitude, over the times when
            both the forecast and ERA5 have an AR at the coast.
        ivt_error, ivt_bias: mean absolute and mean signed error of the max IVT.
        missed: number of times ERA5 has an AR at the coast but the forecast doesn't.
        times: number of times the forecast covers (not those before it starts).
    """
    observed = summaries[None]
    scores = {}
    for lead, forecast in summaries.items():
        if lead is None:
            continue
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


def average_scores(scores):
    """Averages `score_event` results, concatenated over events, for each lead.

    Every event counts equally, however long it is. `missed` and `times` are totals.
    """
    by_lead = scores.groupby("lead_days")
    averages = by_lead[["overlap", "lat_error", "ivt_error", "ivt_bias"]].mean()
    return averages.join(by_lead[["missed", "times"]].sum().astype(int))


def plot_scores(scores, out_path):
    """Plots the three measures against lead time: each event, and the average."""
    averages = average_scores(scores)
    num_events = scores.index.get_level_values("event").nunique()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), layout="constrained")
    for ax, column, title, ylabel, label_format in (
            (axes[0], "ivt_error", "Max IVT error (lower is better)",
             "Mean absolute error (kg m$^{-1}$ s$^{-1}$)", "{:.0f}"),
            (axes[1], "lat_error", "Mean latitude error (lower is better)",
             "Mean absolute error (\N{DEGREE SIGN} latitude)", "{:.1f}"),
            (axes[2], "overlap", "Coast-wide score (higher is better)",
             "Overlap with ERA5 (0 = none, 1 = exact)", "{:.2f}")):
        by_event = scores[column].unstack("event")
        ax.plot(by_event.index, by_event.values, color="#c9c8c2", linewidth=1,
                marker="o", markersize=3.5, zorder=2,
                label=["One event"] + [None] * (num_events - 1))
        ax.plot(averages.index, averages[column], color=LEAD_STYLES[1][0],
                linewidth=2.5, marker="o", markersize=8, markeredgecolor="white",
                markeredgewidth=1.2, zorder=3, label=f"Average of {num_events} events")
        for lead, value in averages[column].items():
            ax.annotate(label_format.format(value), (lead, value), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=10,
                        fontweight="bold", color="#2b2a27", zorder=4,
                        bbox={"facecolor": "white", "edgecolor": "none",
                              "alpha": 0.8, "pad": 0.8})
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Forecast start (days before the event's start)")
        ax.set_xticks(averages.index)
        ax.margins(x=0.1)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#e4e3df", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[2].set_ylim(0, 1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncols=2, frameon=False)
    starts = pd.to_datetime(scores.index.get_level_values("event"), format="%Y%m%dT%H")
    fig.suptitle(f"{num_events} AR events starting {starts.min():%Y-%m-%d} to "
                 f"{starts.max():%Y-%m-%d}: WeatherNextCyclones_Mini_<2023 vs ERA5",
                 fontsize=12)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def summarise_events(scores):
    """Prints and saves the scores of several events, {event name: `score_event`}."""
    scores = pd.concat(scores, names=["event"])
    names = scores.index.get_level_values("event")
    print(f"\n=== Average over {names.nunique()} events ===")
    print(average_scores(scores).round(
        {"overlap": 2, "lat_error": 1, "ivt_error": 0, "ivt_bias": 0}).to_string())
    folder = model.DATA_DIR / "summary"
    folder.mkdir(exist_ok=True)
    stem = f"ar_{names.min()}_to_{names.max()}"
    scores.to_csv(folder / f"{stem}.csv")
    plot_scores(scores, folder / f"{stem}.png")
    print()
    for suffix in ("csv", "png"):
        print(f"Saved {folder / stem}.{suffix}")


def submit_downloads(downloader, event, leads, task):
    """Queues the ERA5 data that `analyse_event` needs, in the order it needs it."""
    folder = event_dir(event)
    for lead in leads:
        init_time, num_steps = forecast_window(event, lead)
        if not forecast_ivt_path(init_time, num_steps, folder).exists():
            downloader.submit(model.initial_conditions_path(init_time, folder),
                              model.fetch_initial_conditions, init_time, task, folder)
    for t in event_times(event):
        downloader.submit(era5_ivt_path(t, folder),
                          era5_ivt, t, task.pressure_levels, folder)


def analyse_event(event, leads, forward, task, downloader):
    """Compares one event's forecasts with ERA5, saves the outputs, returns scores."""
    folder = event_dir(event)
    max_time, times = event["Max Date"], event_times(event)
    print(f"AR event: {event['Start Date']} -> {event['End Date']}, "
          f"max IVT {event['Max IVT']:.0f} at {max_time} "
          f"(AR{event['AR scale']}, {event['Duration (hr)']}h)")
    print(f"Analysing {len(times)} times, {times[0]} -> {times[-1]}")

    forecasts = {}
    for lead in leads:
        init_time, num_steps = forecast_window(event, lead)
        downloader.wait(model.initial_conditions_path(init_time, folder))
        forecasts[lead] = forecast_ivt(forward, task, init_time, num_steps, folder)
    observed = []
    for t in times:
        downloader.wait(era5_ivt_path(t, folder))
        observed.append(era5_ivt(t, task.pressure_levels, folder)
                        .drop_vars("time", errors="ignore"))

    # IVT on (valid_time, lat, lon), keyed by lead in days; None is ERA5.
    ivt = {None: xarray.concat(observed, dim=pd.DatetimeIndex(times, name="valid_time"))}
    for lead, forecast in forecasts.items():
        # Times before a forecast starts (long events, short leads) become NaN.
        ivt[lead] = (forecast.swap_dims(time="valid_time").drop_vars("time")
                     .reindex(valid_time=times))

    coasts = {lead: coastal_ivt(ds) for lead, ds in ivt.items()}
    summaries = {lead: coastal_summary(coast, None if lead is None else coasts[None])
                 for lead, coast in coasts.items()}
    table = pd.concat({source_name(lead): df for lead, df in summaries.items()},
                      names=["source"])
    for column, title, decimals in (
            ("ivt", "Max IVT along the coast (kg m-1 s-1)", 0),
            ("mean_lat", "IVT-weighted mean latitude (deg N)", 1),
            ("overlap", "Coast-wide score: overlap with ERA5 (0 to 1)", 2)):
        print(f"\n{title}")
        print(table[column].unstack("source", sort=False).dropna(axis=1, how="all")
              .round(decimals).to_string())

    stem = f"ar_{max_time:%Y%m%dT%H}"
    outputs = {
        "csv": folder / f"{stem}_coast_max.csv",
        "series": folder / f"{stem}_coast_max.png",
        "gif": folder / f"{stem}_ivt.gif",
    }
    table.to_csv(outputs["csv"])
    plot_summaries(summaries, event, outputs["series"])
    plot_ivt.save_gif(draw_event_frames(ivt, summaries, event), outputs["gif"])
    print()
    for path in outputs.values():
        print(f"Saved {path}")
    return score_event(summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--event", nargs="+",
                        help="Day (YYYY-MM-DD) or hour (YYYYMMDDHH) of each event's "
                             "max IVT. Default: 2024-02-04.")
    parser.add_argument("--since", type=pd.Timestamp,
                        help="Analyse all events that start on or after this day ...")
    parser.add_argument("--until", type=pd.Timestamp,
                        help="... and on or before this one (default: no limit).")
    parser.add_argument("--leads", type=int, nargs="+", default=[1, 3, 5, 7],
                        help="Forecast start, in days before the event's start.")
    args = parser.parse_args()
    if args.event and (args.since or args.until):
        parser.error("--event can't be combined with --since or --until.")
    if args.until and not args.since:
        parser.error("--until needs --since.")

    catalogue = load_ar_events()
    if args.since:
        start_day = catalogue["Start Date"].dt.normalize()
        selected = start_day >= args.since
        if args.until:
            selected &= start_day <= args.until
        events = [event for _, event in catalogue[selected].iterrows()]
        if not events:
            parser.error("No events start in that period.")
    else:
        events = [find_event(catalogue, when) for when in args.event or ["2024-02-04"]]
    leads = sorted(set(args.leads))

    t0 = time.time()
    config, ckpt = model.load_model()
    forward = model.build_forward(config, ckpt)
    downloader = Downloader()
    scores, failed = {}, []
    try:
        for event in events:
            submit_downloads(downloader, event, leads, config.task)
        for i, event in enumerate(events, 1):
            print(f"\n=== Event {i} of {len(events)}: {event_dir(event).name} ===")
            try:
                scores[event_dir(event).name] = analyse_event(
                    event, leads, forward, config.task, downloader)
            except Exception:  # Keep going: the other events don't depend on it.
                traceback.print_exc()
                failed.append(event_dir(event).name)
    finally:
        downloader.close()
    if len(scores) > 1:
        summarise_events(scores)

    print(f"\nFinished in {(time.time() - t0) / 60:.1f} min. Downloads took "
          f"{downloader.download_seconds / 60:.1f} min, of which "
          f"{downloader.wait_seconds / 60:.1f} min held up the model.")
    if failed:
        sys.exit(f"Failed, re-run to retry: {', '.join(failed)}")


if __name__ == "__main__":
    main()
