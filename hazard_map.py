"""Combine slope and detected craters into one hazard map, then rank landing sites by risk.

Run:  python hazard_map.py
The first run finds every crater on Site01 (needs the GPU, a few minutes) and saves the list to
results/site01_craters.csv. Later runs reuse it. Add --redetect to find them again.

Blocked ground, where nothing can land:
  - slope of 10 degrees or more
  - steep craters under 1 km wide (average wall steeper than 10 degrees), floor and rim included
  - the edge of the map
Bigger steep craters are only blocked where the ground itself is too steep, so a flat floor is
allowed. It gets the full crater risk, though: walls all around can block sunlight and radio, and
make it hard to drive out. Shallow craters under 1 km also add risk. Wider shallow ones are
really just gentle terrain, and their slopes already count.

Risk runs from 0 (best) to 100 and mixes four things measured over the landing zone. The weights
are a judgment call, so use the score to compare sites, not as a chance of failure.
"""
import argparse
import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from scipy.ndimage import (binary_erosion, distance_transform_edt, gaussian_filter1d,
                           map_coordinates, maximum_filter)
from scipy.signal import fftconvolve
from projection import xy_to_latlon

DEM5 = "data/Site01_final_adj_5mpp_surf.tif"
DEM20 = "data/LDEM_80S_20MPP_ADJ.tiff"
CRATERS = "results/site01_craters.csv"
SITES = "results/site01_landing_sites.csv"
FIGURE = "figures/Site 01 - Hazard Map.png"

PIX = 5
SLOPE_LIMIT = 10          # degrees
WALL_LIMIT = 10           # a crater counts as steep above this average wall slope, degrees
BIG_M = 1000              # craters this wide can have a floor big enough to land on
RIM_MARGIN = 1.1          # block steep craters out to 10% past the rim
ZONE_M = 100              # landing zone width: all of it must be unblocked
SAFE_CLEARANCE_M = 200    # this far from blocked ground adds no risk
ROUGH_M = 0.5             # bumps this tall (typical height off a flat surface) count as fully rough
WEIGHTS = {"slope": 40, "clearance": 30, "craters": 20, "roughness": 10}
N_SITES, SPACING_M = 5, 1000


def find_craters(z):
    """Small craters on the 5 m map plus big ones from the 20 m map around it."""
    from ml_detect import (CUTOFF, SMALL_CUTOFF, SMALL_MODELS, detect, detect_small,
                           load_final, load_model)
    loaded = [load_model(p) for p in SMALL_MODELS]
    device = loaded[0][1]
    print("Finding small craters on", device, "...")
    s = detect_small(z, PIX, [m for m, _ in loaded], device)
    s = s[:, (s[3] > SMALL_CUTOFF) & (s[2] < 710)]
    print("Finding big craters...")
    nets, device = load_final()
    pad = 22000
    with rasterio.open(DEM5) as a, rasterio.open(DEM20) as b:
        col = int((a.bounds.left - pad - b.bounds.left) / 20)
        row = int((b.bounds.top - a.bounds.top - pad) / 20)
        size = int((a.width * PIX + 2 * pad) / 20)
        big = detect(b.read(1, window=Window(col, row, size, size)), 20, nets, device)
    g = np.array(big)
    g[:2] -= pad
    side = z.shape[0] * PIX
    r = g[2] / 2
    g = g[:, (g[3] > CUTOFF) & (g[2] >= 710) & (g[0] > -r) & (g[0] < side + r)
          & (g[1] > -r) & (g[1] < side + r)]
    return pd.DataFrame(np.concatenate([s, g], axis=1).T.round(2), columns=["x_m", "y_m", "diameter_m", "score"])


def measure_craters(df, z):
    """Depth and average wall slope of each crater, read off the elevation map."""
    th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    depth, wall = [], []
    for x, y, d in df[["x_m", "y_m", "diameter_m"]].to_numpy():
        r = d / 2 / PIX
        rr = np.linspace(0, 1.2 * r, 60)
        rows = y / PIX - 0.5 + rr[:, None] * np.sin(th)
        cols = x / PIX - 0.5 + rr[:, None] * np.cos(th)
        ring = map_coordinates(z, [rows, cols], order=1, mode="constant", cval=np.nan)
        with np.errstate(all="ignore"):
            whole = np.isfinite(ring).all(0)
        if whole.sum() < 24:             # mostly off the map
            depth.append(np.nan), wall.append(np.nan)
            continue
        # Opposite directions cancel out the tilt of the ground, so only use complete pairs
        whole &= np.roll(whole, 32)
        p = ring[:, whole if whole.any() else np.isfinite(ring).all(0)].mean(1)
        steep = np.gradient(gaussian_filter1d(p, 2), rr[1] * PIX)
        depth.append(p[rr > 0.8 * r].max() - p[:3].mean())
        band = (rr > 0.4 * r) & (rr < 0.95 * r)
        wall.append(np.degrees(np.arctan(steep[band].mean())))
    df["depth_m"], df["wall_deg"] = np.round(depth, 1), np.round(wall, 1)
    df["type"] = np.where(df["wall_deg"].isna(), "off map",
                          np.where(df["wall_deg"] >= WALL_LIMIT, "steep", "shallow"))
    return df


def disk(radius_px):
    y, x = np.ogrid[-radius_px:radius_px + 1, -radius_px:radius_px + 1]
    return x ** 2 + y ** 2 <= radius_px ** 2


def paint(shape, df, grow=1.0):
    """True inside every crater in the table."""
    out = np.zeros(shape, bool)
    for x, y, d in df[["x_m", "y_m", "diameter_m"]].to_numpy():
        c, r, rad = x / PIX - 0.5, y / PIX - 0.5, d / 2 / PIX * grow
        r0, r1 = max(0, int(r - rad)), min(shape[0], int(r + rad) + 2)
        c0, c1 = max(0, int(c - rad)), min(shape[1], int(c + rad) + 2)
        if r0 < r1 and c0 < c1:
            yy, xx = np.ogrid[r0:r1, c0:c1]
            out[r0:r1, c0:c1] |= (yy - r) ** 2 + (xx - c) ** 2 <= rad ** 2
    return out


def zone_mean(a, k):
    return fftconvolve(a, k / k.sum(), mode="same")


def roughness(z, k):
    """Typical height of bumps after removing the best flat (tilted) surface from each zone."""
    n = k.shape[0] // 2
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1].astype(float)
    z = z - z.mean()
    z = z.astype(np.float64)
    var = zone_mean(z ** 2, k) - zone_mean(z, k) ** 2
    spread = (xx ** 2 * k).sum() / k.sum()
    # fftconvolve flips the kernel; the sign disappears when squared
    gx = fftconvolve(z, xx * k / k.sum(), mode="same")
    gy = fftconvolve(z, yy * k / k.sum(), mode="same")
    return np.sqrt(np.clip(var - (gx ** 2 + gy ** 2) / spread, 0, None))


def level(risk):
    return "Low" if risk < 25 else "Medium" if risk < 50 else "High"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--redetect", action="store_true")
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    with rasterio.open(DEM5) as src:
        z = src.read(1).astype(np.float32)
        left, top = src.bounds.left, src.bounds.top
    if args.redetect or not os.path.exists(CRATERS):
        find_craters(z).to_csv(CRATERS, index=False)
    df = measure_craters(pd.read_csv(CRATERS), z)
    df.to_csv(CRATERS, index=False)
    print(f"{len(df)} craters:", df["type"].value_counts().to_dict())

    gy, gx = np.gradient(z, PIX)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    big = df["diameter_m"] >= BIG_M
    steep = paint(z.shape, df[(df["type"] == "steep") & ~big], RIM_MARGIN)
    # Risky but allowed: small shallow craters, and the inside of big steep ones
    inside_big = paint(z.shape, df[(df["type"] == "steep") & big])
    risky = paint(z.shape, df[(df["type"] == "shallow") & ~big]) | inside_big
    blocked = (slope >= SLOPE_LIMIT) | steep
    edge = np.zeros_like(blocked)
    edge[[0, -1], :] = edge[:, [0, -1]] = True
    blocked |= edge

    k = disk(ZONE_M // 2 // PIX)
    fits = binary_erosion(~blocked, structure=k)
    before = binary_erosion((slope < SLOPE_LIMIT) & ~edge, structure=k)
    print(f"Room for a {ZONE_M} m zone: {before.mean():.2%} of the map by slope alone, "
          f"{fits.mean():.2%} with craters")

    clearance = distance_transform_edt(~blocked) * PIX
    parts = {
        "slope": np.clip(zone_mean(slope, k) / SLOPE_LIMIT, 0, 1),
        "clearance": np.clip(1 - clearance / SAFE_CLEARANCE_M, 0, 1),
        "craters": np.clip(zone_mean(risky.astype(float), k), 0, 1),
        "roughness": np.clip(roughness(z, k) / ROUGH_M, 0, 1),
    }
    risk = sum(WEIGHTS[n] * v for n, v in parts.items())
    risk_map = np.where(fits, risk, np.nan)

    def describe(r, c):
        x, y = left + (c + 0.5) * PIX, top - (r + 0.5) * PIX
        lat, lon = xy_to_latlon(x, y)
        return {"risk": round(float(risk[r, c]), 1), "level": level(risk[r, c]),
                "lat": round(float(lat), 4), "lon_east": round(float(lon), 3),
                "km_across": round((c + 0.5) * PIX / 1000, 3), "km_down": round((r + 0.5) * PIX / 1000, 3),
                "elevation_m": round(float(z[r, c]), 1),
                "avg_slope_deg": round(float(zone_mean_at(slope, r, c, k)), 1),
                "clearance_m": round(float(clearance[r, c])),
                "crater_pct": round(float(parts["craters"][r, c] * 100)),
                "in_big_crater": bool(inside_big[r, c]),
                "bumps_m": round(float(parts["roughness"][r, c] * ROUGH_M), 2)}

    print(f"Room inside big steep craters: {(fits & inside_big).mean():.2%} of the map")
    if (fits & inside_big).any():
        i = np.unravel_index(np.argmin(np.where(fits & inside_big, risk, np.inf)), z.shape)
        print("Best spot inside one:", describe(*i))

    left_over, sites = np.where(fits, risk, np.inf), []
    yy, xx = np.ogrid[:z.shape[0], :z.shape[1]]
    while len(sites) < N_SITES and np.isfinite(left_over).any():
        r, c = np.unravel_index(np.argmin(left_over), left_over.shape)
        sites.append({"site": len(sites) + 1, **describe(r, c)})
        left_over[(yy - r) ** 2 + (xx - c) ** 2 < (SPACING_M / PIX) ** 2] = np.inf
    table = pd.DataFrame(sites)
    table.to_csv(SITES, index=False)
    print(table.to_string(index=False))

    # Would different weights pick different sites? Try 200 random mixes (each weight halved to doubled).
    rng = np.random.default_rng(0)
    rows, cols = np.nonzero(fits)
    vals = np.stack([parts[n][rows, cols] for n in WEIGHTS])
    base = np.array(list(WEIGHTS.values()), float)
    near = np.zeros(len(table))
    for _ in range(200):
        i = np.argmin((base * 2 ** rng.uniform(-1, 1, 4)) @ vals)
        x, y = (cols[i] + 0.5) * PIX / 1000, (rows[i] + 0.5) * PIX / 1000
        near += np.hypot(table["km_across"] - x, table["km_down"] - y) < SPACING_M / 2000
    print("\nBest site under 200 random weightings:",
          ", ".join(f"site {n + 1}: {v / 2:.0f}%" for n, v in enumerate(near)),
          f", elsewhere: {100 - near.sum() / 2:.0f}%")

    r, c = int(2940 / PIX), int(10085 / PIX)     # find_landing_site.py's pick
    old = describe(r, c)
    print(f"\nOld slope-only site: risk {old['risk']} ({old['level']}), clearance {old['clearance_m']} m, "
          f"craters {old['crater_pct']}%, "
          + ("still allowed" if fits[r, c] else "now BLOCKED"))
    draw(slope, blocked, steep, risk_map, table)


def zone_mean_at(a, r, c, k):
    n = k.shape[0] // 2
    return a[r - n:r + n + 1, c - n:c + n + 1][k].mean()


def draw(slope, blocked, steep, risk_map, table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    side = slope.shape[0] * PIX / 1000
    ext = [0, side, side, 0]
    fig, ax = plt.subplots(1, 2, figsize=(20, 9.6))
    kind = np.zeros(slope.shape)
    kind[slope >= SLOPE_LIMIT], kind[steep] = 1, 2
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    colors = ["#2f7d5b", "#8c8c8c", "#b5452c"]
    ax[0].imshow(kind, cmap=ListedColormap(colors), vmin=0, vmax=2, extent=ext, interpolation="nearest")
    ax[0].legend(handles=[Patch(color=c, label=t) for c, t in zip(
        colors, ["Open ground", f"Slope {SLOPE_LIMIT}° or more", "Steep crater under 1 km"])], loc="upper right")
    ax[0].set_title("What's blocked")
    ax[1].imshow(slope, cmap="gray", vmax=30, extent=ext)
    # each pixel is a possible zone center; thicken them a little so small areas can be seen
    show = -maximum_filter(-np.where(np.isnan(risk_map), 999, risk_map), size=3)
    im = ax[1].imshow(np.ma.masked_greater(show, 100), cmap="viridis", extent=ext, vmin=0, vmax=60,
                      interpolation="nearest")
    fig.colorbar(im, ax=ax[1], label="Risk score (lower is safer)", extend="max", fraction=0.046)
    for s in table.itertuples():
        ax[1].plot(s.km_across, s.km_down, "o", ms=17, mfc="none", mec="red", mew=2)
        ax[1].annotate(str(s.site), (s.km_across, s.km_down), (11, 9), textcoords="offset points",
                       color="red", fontsize=15, weight="bold")
    ax[1].set_title(f"Risk where a {ZONE_M} m landing zone fits, with the top {len(table)} sites")
    for a in ax:
        a.set_xlabel("km")
        a.set_ylabel("km")
    plt.tight_layout()
    plt.savefig(FIGURE, dpi=85)
    print("Saved", FIGURE)


if __name__ == "__main__":
    main()
