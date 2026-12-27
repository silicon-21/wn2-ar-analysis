"""Plot integrated vapor transport (IVT) from a WeatherNext forecast.

        IVT = (1/g) * | integral_{p_top}^{p_sfc} q * V dp |

where q is specific humidity, V = (u, v) the horizontal wind, and the integral
runs over the model's pressure levels (1000 -> 50 hPa), using the trapezoid
rule in pressure (Pa). Levels below the ground are excluded. A level counts as 
underground where its geopotential is below the surface geopotential.

Reads the outputs of model.py (./data/forecast_*.nc) and the cached ERA5
initial conditions (./data/era5_1deg_*.nc), which provide t0 and the surface
geopotential.

Usage:
    python plot_ivt.py                                  # 2024-02-03T00, 4 steps
    python plot_ivt.py --init 2024-02-03T12 --steps 8
"""

import argparse
import io
import pathlib

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageColor
import xarray

DATA_DIR = pathlib.Path(__file__).parent / "data"
FIG_DIR = pathlib.Path(__file__).parent / "figures"
G = 9.80665  # m s-2

# Plot domain: upper-left (55N, 160W) to lower-right (25N, 105W).
LAT_MIN, LAT_MAX = 25.0, 55.0
LON_MIN, LON_MAX = -160.0, -105.0

# 250 kg m-1 s-1 is the conventional AR threshold, so shading starts there.
# Sequential single-hue (blue) ramp, light -> dark.
IVT_LEVELS = [250, 300, 400, 500, 600, 700, 800, 1000, 1200]
IVT_COLORS = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
                            "#256abf", "#1c5cab", "#104281", "#0d366b"]
MARKER_COLOR = "#e5484d"  # Position of the AR at the coast.
LOW_IVT_COLOR = "#e8f1fd"  # Shading below 250, when a lower threshold is shown.
OUTLINE_COLOR = "#1a1a19"  # Outline of an AR object.


def ivt_levels(ivt_min=IVT_LEVELS[0]):
    """(levels, colours) of the IVT shading, starting from `ivt_min`."""
    if ivt_min >= IVT_LEVELS[0]:
        return IVT_LEVELS, IVT_COLORS
    return [ivt_min] + IVT_LEVELS, [LOW_IVT_COLOR] + IVT_COLORS


def compute_ivt(ds, surface_geopotential=None):
    """Returns IVT magnitude and its components (kg m-1 s-1) for `ds`.

    Args:
        ds: Dataset with specific_humidity, u/v_component_of_wind (and geopotential
            if `surface_geopotential` is given) on a `level` dim in hPa.
        surface_geopotential: Optional (lat, lon) surface geopotential (m2 s-2).
            If given, underground levels are excluded from the integral.

    Returns:
        Dataset with `ivt`, `ivt_u`, `ivt_v`.
    """
    ds = ds.sortby("level", ascending=False)  # surface -> top
    q = ds["specific_humidity"]
    qu = q * ds["u_component_of_wind"]
    qv = q * ds["v_component_of_wind"]
    if surface_geopotential is not None:
        above_ground = ds["geopotential"] >= surface_geopotential
        qu = qu.where(above_ground, 0.0)
        qv = qv.where(above_ground, 0.0)

    # Pressure decreases upward, so integrate over -p to keep the sign of
    # the vertical integral from the surface to the top.
    minus_p = -ds["level"].values.astype(np.float64) * 100.0  # hPa -> Pa
    ivt_u = qu.assign_coords(level=minus_p).integrate("level") / G
    ivt_v = qv.assign_coords(level=minus_p).integrate("level") / G
    return xarray.Dataset({
            "ivt": np.hypot(ivt_u, ivt_v),
            "ivt_u": ivt_u,
            "ivt_v": ivt_v,
    })


def compute_iwv(ds, surface_geopotential=None):
    """Returns IWV (kg m-2, i.e. mm), (1/g) * integral of q dp, like `compute_ivt`.

    `ds` has specific_humidity (and geopotential if `surface_geopotential` is
    given, to exclude underground levels) on a `level` dim in hPa.
    """
    ds = ds.sortby("level", ascending=False)  # surface -> top
    q = ds["specific_humidity"]
    if surface_geopotential is not None:
        q = q.where(ds["geopotential"] >= surface_geopotential, 0.0)
    minus_p = -ds["level"].values.astype(np.float64) * 100.0  # hPa -> Pa
    return (q.assign_coords(level=minus_p).integrate("level") / G).rename("iwv")


def to_plot_domain(da):
    """Converts lon to [-180, 180) and crops to the plot domain (with margin)."""
    da = da.assign_coords(lon=((da.lon + 180) % 360) - 180).sortby("lon")
    return da.sel(lat=slice(LAT_MIN - 2, LAT_MAX + 2),
                                lon=slice(LON_MIN - 2, LON_MAX + 2))


def load_ivt(init_time, steps):
    """Returns IVT with a `valid_time` dim: t0 (ERA5) followed by the forecast."""
    forecast = xarray.load_dataset(
            DATA_DIR / f"forecast_{init_time:%Y%m%dT%H}_{steps}steps.nc")
    era5 = xarray.load_dataset(DATA_DIR / f"era5_1deg_{init_time:%Y%m%dT%H}.nc")
    zs = era5["geopotential_at_surface"]

    vars_ = ["specific_humidity", "u_component_of_wind",
                     "v_component_of_wind", "geopotential"]
    analysis = era5[vars_].sel(time=init_time).drop_vars("time")
    fc = forecast[vars_].isel(sample=0, batch=0)

    ivt0 = compute_ivt(analysis, zs).expand_dims(time=[np.timedelta64(0, "ns")])
    ivt_fc = compute_ivt(fc, zs)
    ivt = xarray.concat([ivt0, ivt_fc], dim="time")
    ivt = ivt.assign_coords(
            valid_time=("time", (init_time + pd.to_timedelta(ivt.time.values)).values))
    return to_plot_domain(ivt)


def draw_panels(panels, suptitle, marks=None, ncols=3, ivt_min=IVT_LEVELS[0],
                outlines=None, threshold_label=None):
    """Draws IVT maps, one panel per (title, frame), and returns the figure.

    Args:
        panels: List of (title, frame) where frame is a Dataset with `ivt`,
            `ivt_u`, `ivt_v` on (lat, lon), lon in [-180, 180) as returned by
            `to_plot_domain`.
        suptitle: Figure title.
        marks: Optional list with one entry per panel: None, or (point, text) with
            the (lat, lon) to mark (None for no marker) and a line for the corner
            label.
        ncols: Panels per row.
        ivt_min: IVT below which there's no shading and no arrows.
        outlines: Optional list with one entry per panel: None, or a boolean
            DataArray on (lat, lon), lon in [-180, 180), of an object to outline.
        threshold_label: Describes `ivt_min` in the colour bar label.
    """
    n = len(panels)
    ncols = min(n, ncols)
    nrows = int(np.ceil(n / ncols))
    proj = ccrs.PlateCarree()
    fig, axes = plt.subplots(
            nrows, ncols, figsize=(5.2 * ncols, 3.6 * nrows + 0.9),
            subplot_kw={"projection": proj}, squeeze=False, layout="constrained")

    levels, colors = ivt_levels(ivt_min)
    cmap = mcolors.ListedColormap(colors)
    cmap.set_over("#0a2a54")
    norm = mcolors.BoundaryNorm(levels, cmap.N)

    for ax in axes.flat[n:]:
        ax.set_visible(False)
    marks = marks or [None] * n
    outlines = outlines or [None] * n
    for ax, (title, frame), mark, outline in zip(axes.flat, panels, marks, outlines):
        ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], crs=proj)
        mesh = ax.pcolormesh(
                frame.lon, frame.lat, frame.ivt.where(frame.ivt >= levels[0]),
                cmap=cmap, norm=norm, transform=proj, shading="nearest")
        ax.add_feature(cfeature.LAND, facecolor="#f0efec", zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.6, edgecolor="#5f5e5a")
        ax.add_feature(cfeature.STATES, linewidth=0.3, edgecolor="#a3a29d")
        ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor="#7d7c77")

        # Transport direction where IVT reaches the AR threshold.
        sub = frame.isel(lat=slice(None, None, 2), lon=slice(None, None, 2))
        strong = sub.ivt >= levels[0]
        ax.quiver(sub.lon, sub.lat,
                            sub.ivt_u.where(strong), sub.ivt_v.where(strong),
                            transform=proj, color="#2b2a27", scale=12000, width=0.0028,
                            headwidth=3.5)

        if outline is not None and outline.any():
            ax.contour(outline.lon, outline.lat, outline.astype(float),
                       levels=[0.5], colors=OUTLINE_COLOR, linewidths=1.6,
                       transform=proj, zorder=4)

        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#d6d5d0",
                                            x_inline=False, y_inline=False)
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {"size": 8, "color": "#5f5e5a"}
        ax.set_title(title, fontsize=10, loc="left")

        in_box = frame.ivt.sel(lat=slice(LAT_MIN, LAT_MAX),
                                                     lon=slice(LON_MIN, LON_MAX))
        if in_box.isnull().all():
            continue  # No data, e.g. a forecast that hasn't started: nothing to report.
        label = f"max {float(in_box.max()):.0f}"
        if mark is not None:
            point, text = mark
            label = f"{text}\nbox {label}"
            if point is not None:
                ax.plot(point[1], point[0], marker="o", markersize=7,
                                markerfacecolor=MARKER_COLOR, markeredgecolor="white",
                                markeredgewidth=1.2, transform=proj, zorder=5)
        ax.text(0.99, 0.98, label,
                        transform=ax.transAxes, ha="right", va="top", fontsize=8,
                        color="#2b2a27",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8,
                                    "pad": 2})

    cbar = fig.colorbar(mesh, ax=axes, orientation="horizontal", extend="max",
                                            shrink=0.6, aspect=40, pad=0.02)
    cbar.set_label("IVT (kg m$^{-1}$ s$^{-1}$); unshaded below "
                   + (threshold_label or f"the {levels[0]:g} AR threshold"),
                   fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    fig.suptitle(suptitle, fontsize=12)
    return fig


def save_gif(figures, out_path, seconds_per_frame=1.0, dpi=100,
             reserved_colors=()):
    """Saves an iterable of same-sized figures as a looping GIF, closing each.

    `reserved_colors` are kept exact, on top of the IVT and marker colours.
    """
    images = []
    for fig in figures:
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=dpi)
        plt.close(fig)
        images.append(Image.open(buffer).convert("RGB"))

    # GIFs hold 256 colours. Use one palette for all frames, so that colours
    # don't shift from frame to frame, and reserve entries for the ones that carry
    # meaning: small areas such as the marker would otherwise lose theirs.
    width, height = images[0].size
    stacked = Image.new("RGB", (width, height * len(images)))
    for i, image in enumerate(images):
        stacked.paste(image, (0, i * height))
    reserved = [channel for color in ["white", MARKER_COLOR, *IVT_COLORS,
                                      *reserved_colors]
                            for channel in ImageColor.getrgb(color)]
    num_free = 256 - len(reserved) // 3
    free = stacked.quantize(num_free, dither=Image.Dither.NONE).getpalette()
    palette = Image.new("P", (1, 1))
    palette.putpalette(reserved + free[:3 * num_free])
    images = [image.quantize(palette=palette, dither=Image.Dither.NONE)
                        for image in images]

    out_path.parent.mkdir(exist_ok=True)
    images[0].save(out_path, save_all=True, append_images=images[1:],
                                  duration=int(seconds_per_frame * 1000), loop=0)


def plot_ivt(ivt, init_time, out_path):
    """Plots one map per lead time of a single forecast."""
    panels = []
    for i in range(ivt.sizes["time"]):
        frame = ivt.isel(time=i)
        lead_h = int(frame.time.values / np.timedelta64(1, "h"))
        valid = pd.Timestamp(frame.valid_time.values)
        source = "ERA5 analysis" if lead_h == 0 else f"Forecast +{lead_h}h"
        panels.append((f"{source}\nvalid {valid:%Y-%m-%d %H}Z", frame))
    fig = draw_panels(panels,
                            f"Integrated vapor transport: WeatherNextCyclones_Mini_<2023, "
                            f"init {init_time:%Y-%m-%d %H}Z")
    out_path.parent.mkdir(exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--init", default="2024-02-03T00",
                                            help="Initialisation time used for model.py.")
    parser.add_argument("--steps", type=int, default=4,
                                            help="Number of 6h steps used for model.py.")
    args = parser.parse_args()
    init_time = pd.Timestamp(args.init)

    ivt = load_ivt(init_time, args.steps)
    out_path = FIG_DIR / f"ivt_{init_time:%Y%m%dT%H}_{args.steps}steps.png"
    plot_ivt(ivt, init_time, out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
