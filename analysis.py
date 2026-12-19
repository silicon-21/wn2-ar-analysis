"""Forecast vs reanalysis IVT over the duration of an observed AR event.

For one AR event from the CW3E AR catalogue at 37.5N, 122.5W
(./data/CW3E_ARoutput_375_1225.csv):
    1. Initialise WeatherNextCyclones_Mini_<2023 from ERA5 1, 3, 5 and 7 days
       before the event's time of max IVT.
    2. Run each forecast to the end of the event.
    3. Compute IVT every 6h over the event, for the forecasts and for ERA5
       (the same way, on the same 13 levels and 1 deg grid, so they compare like
       for like).
    4. At each of those times, find the max IVT along the US West Coast and its
       latitude.

Forecasts are initialised exactly N days before the max, so one step is valid
exactly at the max. The other steps are 6h apart from there, and the event
(hourly in the catalogue) is covered from the last step at or before its start to
the first at or after its end. Initialisation times are therefore not always
00/06/12/18Z, the synoptic hours the model was trained from.

Outputs, for an event with max IVT at <max>:
    figures/ar_<max>_ivt.gif             IVT maps over the event, coastal max marked
    figures/ar_<max>_coast_max.png       time series of the coastal max IVT and its
                                         latitude
    data/ar_<max>_coast_max.csv          the same time series as a table

IVT is cached in ./data, so re-running only redoes what's missing:
    ivt_fc_<init>_<steps>steps.nc   forecast IVT, all lead times, global
    ivt_era5_<time>.nc              ERA5 IVT at one time, global

Usage:
    python analysis.py                          # event peaking on 2024-02-04
    python analysis.py --event 2024020416 --leads 1 3
"""

import argparse
import time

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

# Line style per source: (colour, marker, latitude offset). Colours are from the
# colourblind-safe Okabe-Ito palette; a lead keeps its style whichever leads are
# plotted. Latitudes are whole degrees, so lines often coincide: they are drawn
# offset by a fraction of a degree to keep them all visible.
ERA5_STYLE = ("#1a1a19", "o", 0.0)
LEAD_STYLES = {1: ("#0072B2", "s", 0.14), 3: ("#E69F00", "^", -0.14),
               5: ("#009E73", "D", 0.28), 7: ("#CC79A7", "v", -0.28)}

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


def _ivt_from_state(ds, surface_geopotential):
    """IVT (ivt, ivt_u, ivt_v) from a dataset with IVT_INPUT_VARS."""
    return plot_ivt.compute_ivt(ds[list(IVT_INPUT_VARS)], surface_geopotential)


def forecast_ivt(config, ckpt, init_time, num_steps):
    """Runs the model from `init_time` and returns IVT for every lead time.

    The result has dims (time, lat, lon), `time` being lead time, plus a
    `valid_time` coordinate. It is cached in ./data.
    """
    cache = model.DATA_DIR / f"ivt_fc_{init_time:%Y%m%dT%H}_{num_steps}steps.nc"
    if cache.exists():
        return xarray.load_dataset(cache)

    dataset = model.fetch_era5_inputs(init_time, config.task, num_steps)
    print(f"Running {num_steps} x 6h steps from {init_time} ...")
    t0 = time.time()
    predictions = model.run_forecast(config, ckpt, dataset, num_steps)
    print(f"Forecast took {time.time() - t0:.0f}s")

    ivt = _ivt_from_state(predictions.isel(sample=0, batch=0),
                                                dataset["geopotential_at_surface"])
    ivt = ivt.assign_coords(
            valid_time=("time", (init_time + pd.to_timedelta(ivt.time.values)).values))
    ivt.attrs["init_time"] = str(init_time)
    ivt.to_netcdf(cache)
    return ivt


def era5_ivt(valid_time, levels):
    """Returns ERA5 IVT (lat, lon) at `valid_time`, cached in ./data."""
    cache = model.DATA_DIR / f"ivt_era5_{valid_time:%Y%m%dT%H}.nc"
    if cache.exists():
        return xarray.load_dataset(cache)
    print(f"Fetching ERA5 at {valid_time} for observed IVT ...")
    era5 = model.fetch_era5(
            [valid_time], IVT_INPUT_VARS + ("geopotential_at_surface",), levels)
    ivt = _ivt_from_state(era5.isel(time=0), era5["geopotential_at_surface"])
    ivt.to_netcdf(cache)
    return ivt


def event_times(event):
    """Returns the 6-hourly times, aligned with the max IVT, spanning the event."""
    step, max_time = model.STEP, event["Max Date"]
    before = int(np.ceil((max_time - event["Start Date"]) / step))
    after = int(np.ceil((event["End Date"] - max_time) / step))
    return pd.date_range(max_time - before * step, max_time + after * step, freq=step)


def coastal_max(ivt):
    """Returns the max IVT along WEST_COAST and where it is, for each time.

    Args:
        ivt: Dataset with `ivt` on (valid_time, lat, lon), lon in [0, 360).

    Returns:
        DataFrame indexed by valid time with columns lat, lon and ivt. All are NaN
        at times without data.
    """
    lats = np.array(list(WEST_COAST))
    lons = np.array(list(WEST_COAST.values()))
    coast = ivt["ivt"].sel(lat=xarray.DataArray(lats, dims="point"),
                           lon=xarray.DataArray(lons % 360, dims="point"))
    values = coast.transpose("valid_time", "point").values
    best = np.where(np.isnan(values), -np.inf, values).argmax(axis=1)
    result = pd.DataFrame(
        {"lat": lats[best], "lon": lons[best],
         "ivt": values[np.arange(len(values)), best]},
        index=pd.DatetimeIndex(ivt["valid_time"].values, name="valid_time"),
    )
    return result.where(result["ivt"].notna())


def source_name(lead):
    """Display name of a series: ERA5 (lead None) or an N-day forecast."""
    return "ERA5" if lead is None else f"{lead}-day forecast"


def draw_event_frames(ivt, maxima, max_time):
    """Yields one figure of IVT maps (ERA5 and each forecast) per valid time.

    `ivt` and `maxima` are keyed by lead in days, None being ERA5.
    """
    for valid_time in ivt[None]["valid_time"].values:
        valid = pd.Timestamp(valid_time)
        panels, marks = [], []
        for lead, ds in ivt.items():
            if lead is None:
                title = f"ERA5 (observed)\nvalid {valid:%Y-%m-%d %H}Z"
            else:
                init = max_time - pd.Timedelta(days=lead)
                hours = (valid - init) // pd.Timedelta(hours=1)
                title = (f"Forecast from {lead} day{'s' * (lead > 1)} before max\n"
                         f"init {init:%Y-%m-%d %H}Z "
                         + (f"(+{hours}h)" if hours > 0 else "(not started)"))
            panels.append((title, plot_ivt.to_plot_domain(ds.sel(valid_time=valid_time))))
            row = maxima[lead].loc[valid]
            marks.append(None if np.isnan(row["ivt"])
                         else (row["lat"], row["lon"], row["ivt"]))
        offset = (valid - max_time) // pd.Timedelta(hours=1)
        when = f"{offset:+d}h from event max" if offset else "event max"
        yield plot_ivt.draw_panels(
            panels,
            f"IVT valid {valid:%Y-%m-%d %H}Z ({when}): "
            "ERA5 vs WeatherNextCyclones_Mini_<2023",
            coast_maxima=marks)


def plot_coastal_max(maxima, event, out_path):
    """Plots time series of the coastal max IVT and of its latitude."""
    fig, (ax_ivt, ax_lat) = plt.subplots(
        2, 1, figsize=(9, 8), sharex=True, layout="constrained")
    for ax, column in ((ax_ivt, "ivt"), (ax_lat, "lat")):
        ax.axvspan(event["Start Date"], event["End Date"], color="#f0efec", zorder=0,
                   label="AR at 37.5\N{DEGREE SIGN}N (CW3E)")
        ax.axvline(event["Max Date"], color="#a3a29d", linewidth=1, linestyle=":",
                   zorder=1)
        for lead, df in maxima.items():
            color, marker, lat_offset = (
                ERA5_STYLE if lead is None
                else LEAD_STYLES.get(lead, (None, "x", 0.0)))
            y = df[column] + (lat_offset if column == "lat" else 0.0)
            ax.plot(df.index, y, color=color, marker=marker,
                    markersize=7, markeredgecolor="white", markeredgewidth=0.8,
                    linewidth=3 if lead is None else 1.8,
                    zorder=2 if lead is None else 3, label=source_name(lead))
        ax.grid(axis="y", color="#e4e3df", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)

    ax_ivt.set_title("Max IVT along the US West Coast", loc="left", fontsize=11)
    ax_ivt.set_ylabel("IVT (kg m$^{-1}$ s$^{-1}$)")
    ax_ivt.set_ylim(bottom=0)
    ax_lat.set_title("Max IVT Latitude", loc="left", fontsize=11)
    ax_lat.set_ylabel("Latitude (\N{DEGREE SIGN}N)")
    ax_lat.set_ylim(min(WEST_COAST) - 0.5, max(WEST_COAST) + 0.5)
    ax_lat.set_xticks(maxima[None].index)
    ax_lat.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%HZ"))
    fig.legend(*ax_ivt.get_legend_handles_labels(), loc="outside lower center",
               ncols=3, frameon=False)
    fig.suptitle(f"AR event of {event['Max Date']:%Y-%m-%d}: ERA5 vs "
                 "WeatherNextCyclones_Mini_<2023", fontsize=12)
    out_path.parent.mkdir(exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--event", default="2024-02-04",
                        help="Day (YYYY-MM-DD) or hour (YYYYMMDDHH) of the event's "
                             "max IVT.")
    parser.add_argument("--leads", type=int, nargs="+", default=[1, 3, 5, 7],
                        help="Forecast start, in days before the max IVT.")
    args = parser.parse_args()

    event = find_event(load_ar_events(), args.event)
    max_time = event["Max Date"]
    times = event_times(event)
    print(f"AR event: {event['Start Date']} -> {event['End Date']}, "
          f"max IVT {event['Max IVT']:.0f} at {max_time} "
          f"(AR{event['AR scale']}, {event['Duration (hr)']}h)")
    print(f"Analysing {len(times)} times, {times[0]} -> {times[-1]}")

    config, ckpt = model.load_model()

    # IVT on (valid_time, lat, lon), keyed by lead in days; None is ERA5.
    levels = config.task.pressure_levels
    ivt = {None: xarray.concat(
        [era5_ivt(t, levels).drop_vars("time", errors="ignore") for t in times],
        dim=pd.DatetimeIndex(times, name="valid_time"))}
    for lead in sorted(set(args.leads)):
        init_time = max_time - pd.Timedelta(days=lead)
        num_steps = int((times[-1] - init_time) / model.STEP)
        forecast = forecast_ivt(config, ckpt, init_time, num_steps)
        # Times before a forecast starts (long events, short leads) become NaN.
        ivt[lead] = (forecast.swap_dims(time="valid_time").drop_vars("time")
                     .reindex(valid_time=times))

    maxima = {lead: coastal_max(ds) for lead, ds in ivt.items()}
    table = pd.concat({source_name(lead): df for lead, df in maxima.items()},
                      names=["source"])
    for column, title in (("ivt", "Max IVT along the coast (kg m-1 s-1)"),
                          ("lat", "Max IVT Latitude (deg N)")):
        print(f"\n{title}")
        print(table[column].unstack("source", sort=False).round(0).to_string())

    stem = f"ar_{max_time:%Y%m%dT%H}"
    outputs = {
        "csv": model.DATA_DIR / f"{stem}_coast_max.csv",
        "series": plot_ivt.FIG_DIR / f"{stem}_coast_max.png",
        "gif": plot_ivt.FIG_DIR / f"{stem}_ivt.gif",
    }
    table.to_csv(outputs["csv"])
    plot_coastal_max(maxima, event, outputs["series"])
    plot_ivt.save_gif(draw_event_frames(ivt, maxima, max_time), outputs["gif"])
    print()
    for path in outputs.values():
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
