"""Run WeatherNextCyclones_Mini_<2023 from ERA5 initial conditions.

Pipeline:
    1. Load the model config (shipped with the `weathernext` package) and the
         checkpoint (from gs://dm_graphcast, cached under ./data).
    2. Fetch ERA5 initial conditions (t0 - 6h and t0) from Google's ARCO-ERA5
         store (0.25 deg, hourly, kept up to date), and conservatively regrid them
         to the 1 deg grid the Mini model runs on. WeatherBench 2's ERA5 stores end
         on 2023-01-10, so they can't initialise forecasts for later dates.
    3. Roll the model out autoregressively in 6h steps.
    4. Report the output variables and pressure levels, and save the forecast
         to ./data for plotting.
         
Next steps:
 - Plot IVT using the formula. Need specific_humidity, u_wind, v_wind (For wind vector magnitude)
 - For each AR, check initial conditions 1 / 3 / 5 / 7 days before landfall
 - Extract landfall latitude / peak IVT. Bonus: AR category
 - Compare with archived GFS runs

Usage:
    python model.py                                   # 2024-02-03T00, 24h
    python model.py --init 2024-02-03T12 --steps 8    # 48h forecast
"""

import argparse
import dataclasses
import os
import pathlib
import time
import urllib.parse
import urllib.request

import haiku as hk
import jax
import numpy as np
import pandas as pd
import xarray
import xarray_jax

from weathernext.utils import checkpoint
from weathernext.utils import data_utils
from weathernext.utils import fiddle_config_io
from weathernext.utils import rollout
from weathernext.weathernext2 import fgn

MODEL_NAME = "WeatherNextCyclones_Mini"
SPLIT = "2023"  # Trained on data before 2023.
STEP = pd.Timedelta("6h")
RESOLUTION = 1.0  # Mini runs on a 1 deg (181 x 360) lat/lon grid with poles.

DATA_DIR = pathlib.Path(__file__).parent / "data"
PARAMS_URL = (
        "https://storage.googleapis.com/dm_graphcast/weathernext2/params/"
        + urllib.parse.quote(f"{MODEL_NAME}_<{SPLIT}.npz")
)
ARCO_ERA5_URL = (
        "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/"
        "full_37-1h-0p25deg-chunk-1.zarr-v3"
)

# ERA5 fields that are static in time; the model expects them without
# batch/time dims.
STATIC_VARS = ("geopotential_at_surface", "land_sea_mask")


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------


def load_model():
    """Returns (config, checkpoint) for the Mini model."""
    config = fiddle_config_io.get_fiddle_config_by_name(
            f"weathernext2/configs/{MODEL_NAME}"
    )

    # The config defaults to splash attention, a TPU-only Pallas kernel. Use the
    # portable block-diagonal implementation elsewhere (as the official demo
    # does on GPU).
    transformer_kwargs = config.predictor_kwargs["noisy_function_kwargs"][
            "mesh_model_ctor"
    ].keywords["transformer_kwargs"]
    if jax.default_backend() == "tpu":
        for k in ("block_q", "block_kv", "block_kv_compute",
                            "block_q_dkv", "block_kv_dkv", "block_kv_dkv_compute"):
            transformer_kwargs[k] = 128
    else:
        transformer_kwargs["attention_type"] = "triblockdiag_mha"

    params_path = DATA_DIR / f"{MODEL_NAME}_<{SPLIT}.npz"
    if not params_path.exists():
        print(f"Downloading {PARAMS_URL} ...")
        DATA_DIR.mkdir(exist_ok=True)
        urllib.request.urlretrieve(PARAMS_URL, params_path)
    with open(params_path, "rb") as f:
        ckpt = checkpoint.load(f, fgn.CheckPoint)
    return config, ckpt


# -----------------------------------------------------------------------------
# ERA5 initial conditions
# -----------------------------------------------------------------------------


def _conservative_lat_weights(src_lat, dst_lat):
    """[dst, src] area-weighted overlap weights; cells are clipped at the poles."""
    def edges(lat):
        half = abs(lat[1] - lat[0]) / 2
        return np.clip(lat - half, -90, 90), np.clip(lat + half, -90, 90)
    s_lo, s_hi = edges(np.asarray(src_lat, np.float64))
    d_lo, d_hi = edges(np.asarray(dst_lat, np.float64))
    lo = np.deg2rad(np.maximum(d_lo[:, None], s_lo[None, :]))
    hi = np.deg2rad(np.minimum(d_hi[:, None], s_hi[None, :]))
    w = np.clip(np.sin(hi) - np.sin(lo), 0, None)
    return w / w.sum(axis=1, keepdims=True)


def _conservative_lon_weights(src_lon, dst_lon):
    """[dst, src] overlap weights on a periodic longitude axis."""
    src_lon = np.asarray(src_lon, np.float64)
    dst_lon = np.asarray(dst_lon, np.float64)
    s_half = abs(src_lon[1] - src_lon[0]) / 2
    d_half = abs(dst_lon[1] - dst_lon[0]) / 2
    # Source cell centres relative to each destination centre, in [-180, 180).
    offset = (src_lon[None, :] - dst_lon[:, None] + 180) % 360 - 180
    lo = np.maximum(-d_half, offset - s_half)
    hi = np.minimum(d_half, offset + s_half)
    w = np.clip(hi - lo, 0, None)
    return w / w.sum(axis=1, keepdims=True)


def regrid_conservative(x, w_lat, w_lon, min_valid_fraction=1e-9):
    """Regrids [..., lat, lon] with separable weights, ignoring NaNs.

    A destination cell is NaN when less than `min_valid_fraction` of its area is
    covered by valid source data (e.g. sea surface temperature over land). The
    default, NaN only when entirely NaN, reproduces WeatherBench 2's 1 deg ERA5
    exactly (verified against it on 2023-01-05, including the SST land mask).
    """
    x = np.asarray(x, np.float64)
    valid = ~np.isnan(x)
    out = w_lat @ (np.where(valid, x, 0.0) @ w_lon.T)
    if valid.all():
        return out.astype(np.float32)
    frac = w_lat @ (valid.astype(np.float64) @ w_lon.T)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(frac >= min_valid_fraction, out / frac, np.nan)
    return out.astype(np.float32)


def fetch_era5(times, variables, levels):
    """Fetches ERA5 fields from ARCO-ERA5, conservatively regridded to 1 deg.

    Args:
        times: Times (UTC) to fetch. ERA5 is hourly, so any hour works.
        variables: ERA5 variable names (as in ARCO-ERA5 / the model).
        levels: Pressure levels (hPa) for the upper-air variables.

    Returns:
        Dataset on (time, [level,] lat, lon), lat ascending and lon in [0, 360).
        STATIC_VARS are taken at the last time and have no time dim.
    """
    times = pd.DatetimeIndex(times)
    lat = np.linspace(-90, 90, int(180 / RESOLUTION) + 1, dtype=np.float32)
    lon = np.arange(0, 360, RESOLUTION, dtype=np.float32)

    # chunks=None opens lazily without dask; a dask graph over this store's
    # ~1.3M time chunks per variable does not fit in memory.
    arco = xarray.open_zarr(ARCO_ERA5_URL, chunks=None)
    last_valid = pd.Timestamp(arco.attrs["valid_time_stop_era5t"])
    if times.max() > last_valid:
        raise ValueError(f"ARCO-ERA5 only has data up to {last_valid}.")
    w_lat = _conservative_lat_weights(arco.latitude.values, lat)
    w_lon = _conservative_lon_weights(arco.longitude.values, lon)

    data_vars = {}
    for var in variables:
        t0 = time.time()
        da = arco[var]
        if var in STATIC_VARS:
            da = da.sel(time=times[-1])
        else:
            da = da.sel(time=times)
        if "level" in da.dims:
            da = da.sel(level=list(levels))
        dims = da.dims[:-2] + ("lat", "lon")
        data_vars[var] = (dims, regrid_conservative(da.values, w_lat, w_lon))
        print(f"  {var:28s} {time.time() - t0:5.1f}s")
    return xarray.Dataset(
            data_vars,
            coords={"time": times, "level": list(levels), "lat": lat, "lon": lon},
    )


def save_netcdf(ds, path):
    """Saves `ds` so that `path` only ever exists complete, even if interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique per process, so that two processes filling the same cache can't clash.
    partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
    ds.to_netcdf(partial)
    partial.replace(path)


def initial_conditions_path(init_time, cache_dir=DATA_DIR):
    """Returns where `fetch_initial_conditions` caches its result."""
    return cache_dir / f"era5_1deg_{init_time:%Y%m%dT%H}.nc"


def fetch_initial_conditions(init_time, task, cache_dir=DATA_DIR):
    """Returns the model's input frames (t0 - 6h, t0) from ERA5, with caching."""
    cache = initial_conditions_path(init_time, cache_dir)
    if cache.exists():
        return xarray.load_dataset(cache)
    input_times = pd.date_range(
            end=init_time, periods=pd.Timedelta(task.input_duration) // STEP,
            freq=STEP)
    era5_vars = [v for v in task.input_variables
                             if v not in task.forcing_variables]
    print(f"Fetching ERA5 {list(input_times.strftime('%Y-%m-%dT%H'))} "
                "from ARCO-ERA5 ...")
    ics = fetch_era5(input_times, era5_vars, task.pressure_levels)
    save_netcdf(ics, cache)
    return ics


def fetch_era5_inputs(init_time, task, num_steps, cache_dir=DATA_DIR):
    """Builds the model's input dataset from ARCO-ERA5 at 1 deg.

    Returns a dataset with dims (batch, time, level, lat, lon), where the time
    axis covers the input frames (t0 - 6h, t0) followed by `num_steps` target
    frames. Target frames are NaN: only their coordinates are used, as a
    template for the predictions and to compute the forcings.

    The regridded initial conditions are cached in `cache_dir`.
    """
    init_time = pd.Timestamp(init_time)
    ics = fetch_initial_conditions(init_time, task, cache_dir)
    all_times = pd.date_range(
            ics.time.values[0], periods=ics.sizes["time"] + num_steps, freq=STEP)

    # Pad the time axis with NaN target frames and add the variables the model
    # predicts but doesn't take as input (precipitation, cyclone fields).
    ds = ics.reindex(time=all_times)
    template_2d = xarray.full_like(ds["2m_temperature"], np.nan)
    for var in task.target_variables:
        if var not in ds:
            ds[var] = template_2d
    for var in ds.data_vars:
        if var not in STATIC_VARS:
            ds[var] = ds[var].expand_dims("batch")

    # Layout expected by data_utils: `time` as lead time relative to the first
    # frame and the absolute time as a (batch, time) `datetime` coordinate.
    ds = ds.assign_coords(
            time=all_times - all_times[0],
            datetime=(("batch", "time"), all_times.values[None]),
    )
    return ds


# -----------------------------------------------------------------------------
# Forecast
# -----------------------------------------------------------------------------


def build_forward(config, ckpt):
    """Returns the model's one-step function, for `run_forecast`.

    It is compiled the first time it runs. Share one between forecasts: compiling
    again for each one takes time and memory.
    """
    inference_config = fgn.PredictorConfig(
            task=config.task,
            predictor_constructor=config.predictor_constructor,
            predictor_kwargs=config.predictor_kwargs,
            # The last wrapper builds an ensemble for training; drop it and get
            # members from the rollout instead.
            predictor_wrappers=config.predictor_wrappers[:-1],
    )

    @hk.transform
    def forward(inputs, targets_template, forcings):
        predictor = fgn.construct_predictor(inference_config)
        return predictor(inputs, targets_template=targets_template,
                                         forcings=forcings)

    forward_jitted = jax.jit(
            lambda rng, i, t, f: forward.apply(ckpt.params, rng, i, t, f))
    return xarray_jax.pmap(forward_jitted, dim="sample")


def run_forecast(forward, task, dataset, num_steps, num_members=1, seed=0):
    """Rolls the model out and returns the predictions.

    `forward` is from `build_forward` and `dataset` from `fetch_era5_inputs`.
    Predictions have dims (sample, batch, time, [level,] lat, lon), with `time`
    as lead time from t0. Each ensemble member (`sample`) uses a different noise
    seed; the model is an FGN, so members differ only through that noise.
    """
    inputs, targets, forcings = data_utils.extract_inputs_targets_forcings(
            dataset,
            target_lead_times=slice(STEP, num_steps * STEP),
            **dataclasses.asdict(task),
    )

    devices = jax.local_devices()[:num_members]

    rng = jax.random.PRNGKey(seed)
    rngs = np.stack([jax.random.fold_in(rng, i) for i in range(num_members)])

    chunks = []
    for chunk in rollout.chunked_prediction_generator_multiple_runs(
            predictor_fn=forward,
            rngs=rngs,
            inputs=inputs,
            targets_template=targets * np.nan,
            forcings=forcings,
            num_steps_per_chunk=1,
            num_samples=num_members,
            pmap_devices=devices,
    ):
        lead = pd.Timedelta(chunk.time.values[-1])
        print(f"  done +{lead.total_seconds() / 3600:.0f}h")
        chunks.append(chunk)
    return xarray.combine_by_coords(chunks)


def describe_outputs(predictions):
    """Prints the output variables and pressure levels."""
    levels = predictions.level.values.tolist()
    upper = sorted(v for v in predictions.data_vars
                                 if "level" in predictions[v].dims)
    surface = sorted(v for v in predictions.data_vars
                                     if "level" not in predictions[v].dims)
    print(f"\nOutput dims: {dict(predictions.sizes)}")
    print(f"Lead times (h): "
                f"{(predictions.time.values / np.timedelta64(1, 'h')).tolist()}")
    print(f"Pressure levels (hPa, {len(levels)}): {levels}")
    print(f"\nUpper-air variables ({len(upper)}):")
    for v in upper:
        print(f"  {v}")
    print(f"\nSurface / single-level variables ({len(surface)}):")
    for v in surface:
        print(f"  {v}")
    return {"pressure_levels": levels, "upper_air": upper, "surface": surface}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--init", default="2024-02-03T00",
                                            help="Initialisation time (UTC), on a 6h boundary.")
    parser.add_argument("--steps", type=int, default=4,
                                            help="Number of 6h steps to forecast.")
    parser.add_argument("--members", type=int, default=1,
                                            help="Ensemble members (at most one per local device).")
    args = parser.parse_args()

    init_time = pd.Timestamp(args.init)
    if init_time.hour % 6 or init_time.minute:
        parser.error("--init must be at 00, 06, 12 or 18 UTC.")
    if args.members > len(jax.local_devices()):
        parser.error(f"--members must be <= {len(jax.local_devices())} "
                                 "(local devices).")

    print(f"JAX backend: {jax.default_backend()} ({len(jax.local_devices())} "
                "device(s))")
    config, ckpt = load_model()
    print(f"Loaded {ckpt.description}")

    dataset = fetch_era5_inputs(init_time, config.task, args.steps)

    print(f"Running {args.steps} x 6h steps from {init_time} ...")
    t0 = time.time()
    predictions = run_forecast(build_forward(config, ckpt), config.task, dataset,
                                                         args.steps, args.members)
    print(f"Forecast took {time.time() - t0:.0f}s")

    describe_outputs(predictions)

    out_path = DATA_DIR / f"forecast_{init_time:%Y%m%dT%H}_{args.steps}steps.nc"
    predictions.to_netcdf(out_path)
    print(f"\nSaved predictions to {out_path}")


if __name__ == "__main__":
    main()
