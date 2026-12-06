"""Forecast IVT for an observed AR event at multiple lead times.

For one AR event from the CW3E AR catalogue at 37.5N, 122.5W
(./data/CW3E_ARoutput_375_1225.csv):
    1. Initialise WeatherNextCyclones_Mini_<2023 from ERA5 1, 3, 5 and 7 days
       before the event's time of max IVT.
    2. Run each forecast up to the time of max IVT.
    3. Compute IVT for every lead time, and IVT from ERA5 at the time of max IVT
       (computed the same way, on the same 13 levels and 1 deg grid, so they
       compare like for like).
    4. Plot ERA5 alongside the forecasts, all valid at the time of max IVT.

Initialisation times are exactly N days before the max (the catalogue is
hourly, e.g. 16Z), so they are not always at 00/06/12/18Z, the synoptic hours
the model was trained from. ERA5 is hourly, so this costs nothing in data, and
it makes every forecast valid exactly at the time of max IVT.

Results are cached in ./data, so re-running only redoes what's missing:
    ivt_fc_<init>_<steps>steps.nc   forecast IVT, all lead times, global
    ivt_era5_<time>.nc              ERA5 IVT at the time of max IVT, global

Usage:
    python analysis.py                          # event peaking on 2024-02-04
    python analysis.py --event 2024020416 --leads 1 3
"""

import argparse
import time

import numpy as np
import pandas as pd
import xarray

import model
import plot_ivt

EVENTS_CSV = model.DATA_DIR / "CW3E_ARoutput_375_1225.csv"
SITE = (37.5, -122.5)  # (lat, lon) of the AR catalogue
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--event", default="2024-02-04",
                                            help="Day (YYYY-MM-DD) or hour (YYYYMMDDHH) of the "
                                                     "event's max IVT.")
    parser.add_argument("--leads", type=int, nargs="+", default=[1, 3, 5, 7],
                                            help="Lead times in days before the max IVT.")
    args = parser.parse_args()

    event = find_event(load_ar_events(), args.event)
    max_time = event["Max Date"]
    print(f"AR event: {event['Start Date']} -> {event['End Date']}, "
                f"max IVT {event['Max IVT']:.0f} at {max_time} "
                f"(AR{event['AR scale']}, {event['Duration (hr)']}h)")

    config, ckpt = model.load_model()
    levels = config.task.pressure_levels

    observed = era5_ivt(max_time, levels)
    forecasts = {}
    for days in sorted(args.leads):
        init_time = max_time - pd.Timedelta(days=days)
        ivt = forecast_ivt(config, ckpt, init_time, num_steps=days * 4)
        forecasts[days] = ivt.sel(time=pd.Timedelta(days=days))

    # Summary at the site and over the plot domain.
    def stats(frame):
        domain = plot_ivt.to_plot_domain(frame)
        at_site = float(domain.ivt.interp(lat=SITE[0], lon=SITE[1]))
        box = domain.ivt.sel(lat=slice(plot_ivt.LAT_MIN, plot_ivt.LAT_MAX),
                                                 lon=slice(plot_ivt.LON_MIN, plot_ivt.LON_MAX))
        return at_site, float(box.max())

    print(f"\nIVT valid {max_time:%Y-%m-%d %H}Z (kg m-1 s-1)")
    print(f"  {'source':24s} {'at site':>8s} {'domain max':>11s}")
    print(f"  {'CW3E catalogue':24s} {event['Max IVT']:8.0f} {'':>11s}")
    rows = [("ERA5 (13 levels, 1 deg)", observed)]
    rows += [(f"forecast -{d}d", f) for d, f in forecasts.items()]
    for name, frame in rows:
        at_site, box_max = stats(frame)
        print(f"  {name:24s} {at_site:8.0f} {box_max:11.0f}")

    panels = [(f"ERA5 (observed)\nvalid {max_time:%Y-%m-%d %H}Z",
                         plot_ivt.to_plot_domain(observed))]
    for days, frame in forecasts.items():
        init_time = max_time - pd.Timedelta(days=days)
        panels.append((f"Forecast from {days} day{'s' * (days > 1)} before\n"
                                     f"init {init_time:%Y-%m-%d %H}Z (+{days * 24}h)",
                                     plot_ivt.to_plot_domain(frame)))
    out_path = plot_ivt.FIG_DIR / f"ar_{max_time:%Y%m%dT%H}_ivt_leads.png"
    plot_ivt.plot_panels(
            panels,
            f"IVT at max of AR event {max_time:%Y-%m-%d %H}Z "
            f"(37.5\N{DEGREE SIGN}N, 122.5\N{DEGREE SIGN}W): "
            "ERA5 vs WeatherNextCyclones_Mini_<2023",
            out_path, site=SITE)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
