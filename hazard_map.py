"""Combine slope and detected craters into one hazard map, then rank landing sites by risk.

Run:  python hazard_map.py --area Site01
The first run on an area finds all its craters (needs the GPU, a few minutes) and saves the list
in results/. Later runs reuse it. Add --redetect to find them again.

Blocked ground, where nothing can land:
  - slope of 10 degrees or more
  - steep craters under 1 km wide (average wall steeper than 10 degrees), floor and rim included
  - the edge of the map
Bigger steep craters are only blocked where the ground itself is too steep, so a flat floor is
allowed. It gets the full crater risk, though: walls all around can block sunlight and radio, and
make it hard to drive out. Shallow craters under 1 km also add risk. Wider shallow ones are
really just gentle terrain, and their slopes already count.

A site also needs a way in. If the simulated descent (descent_sim.py) hits terrain from all 72
directions, the spot is ruled out however good the ground is, and listed separately.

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
from scipy.signal import oaconvolve
from areas import Area
from descent_sim import blocked_directions
from projection import xy_to_latlon

DEM20 = "data/LDEM_80S_20MPP_ADJ.tiff"

PIX = 5
SLOPE_LIMIT = 10          # degrees
WALL_LIMIT = 10           # a crater counts as steep above this average wall slope, degrees
BIG_M = 1000              # craters this wide can have a floor big enough to land on
RIM_MARGIN = 1.1          # block steep craters out to 10% past the rim
ZONE_M = 100              # landing zone width: all of it must be unblocked
SAFE_CLEARANCE_M = 200    # this far from blocked ground adds no risk
ROUGH_M = 0.5             # bumps this tall (typical height off a flat surface) count as fully rough
WEIGHTS = {"slope": 40, "clearance": 30, "craters": 20, "roughness": 10}
N_SITES, SPACING_M = 5, 3000   # keep the sites apart, so they are real alternatives
RULED_OUT_M = 1000        # skip this much ground around a spot nothing can reach
MAX_TRIES = 60            # give up on finding reachable sites after this many


def find_craters(z, dem):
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
    pad = 22000            # look well past the edges so craters cut by the border are seen whole
    with rasterio.open(dem) as a, rasterio.open(DEM20) as b:
        box = b.bounds
        x0, x1 = max(a.bounds.left - pad, box.left), min(a.bounds.right + pad, box.right)
        y0, y1 = max(a.bounds.bottom - pad, box.bottom), min(a.bounds.top + pad, box.top)
        if a.bounds.left < x0 or a.bounds.right > x1 or a.bounds.top > y1 or a.bounds.bottom < y0:
            raise SystemExit("This area isn't fully inside the 20 m regional map.")
        shift = np.array([a.bounds.left - x0, y1 - a.bounds.top])
        win = Window(int((x0 - box.left) / 20), int((box.top - y1) / 20),
                     int((x1 - x0) / 20), int((y1 - y0) / 20))
        big = detect(b.read(1, window=win), 20, nets, device)
    g = np.array(big)
    g[:2] -= shift[:, None]
    high, wide = z.shape[0] * PIX, z.shape[1] * PIX
    r = g[2] / 2
    g = g[:, (g[3] > CUTOFF) & (g[2] >= 710) & (g[0] > -r) & (g[0] < wide + r)
          & (g[1] > -r) & (g[1] < high + r)]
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
    return oaconvolve(a, k / k.sum(), mode="same")


def roughness(z, k, band=1000):
    """Roughness of the whole map, worked out in strips to save memory."""
    n, out = k.shape[0], np.empty(z.shape, np.float32)
    for r in range(0, z.shape[0], band):
        a, b = max(0, r - n), min(z.shape[0], r + band + n)
        out[r:r + band] = strip_roughness(z[a:b], k)[r - a:r - a + band]
    return out


def strip_roughness(z, k):
    """Typical height of bumps after removing the best flat (tilted) surface from each zone."""
    n = k.shape[0] // 2
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1].astype(float)
    z = z - z.mean()
    z = z.astype(np.float64)
    var = zone_mean(z ** 2, k) - zone_mean(z, k) ** 2
    spread = (xx ** 2 * k).sum() / k.sum()
    # oaconvolve flips the kernel; the sign disappears when squared
    gx = oaconvolve(z, xx * k / k.sum(), mode="same")
    gy = oaconvolve(z, yy * k / k.sum(), mode="same")
    return np.sqrt(np.clip(var - (gx ** 2 + gy ** 2) / spread, 0, None))


def level(risk):
    return "Low" if risk < 25 else "Medium" if risk < 50 else "High"


def run(area, redetect=False):
    """Whole hazard map for one area. Returns the arrays the 3D viewer needs."""
    area.check()
    os.makedirs("results", exist_ok=True)
    with rasterio.open(area.dem) as src:
        z = src.read(1).astype(np.float32)
        left, top = src.bounds.left, src.bounds.top
    if not np.isfinite(z).all():
        raise SystemExit(f"{area.dem} has gaps in it, which this code can't handle yet.")
    print(f"\n=== {area.id}: {area.name} ({z.shape[1] * PIX / 1000:g} x {z.shape[0] * PIX / 1000:g} km) ===")
    if redetect or not os.path.exists(area.craters):
        find_craters(z, area.dem).to_csv(area.craters, index=False)
    df = measure_craters(pd.read_csv(area.craters), z)
    df.to_csv(area.craters, index=False)
    print(f"{len(df)} craters:", df["type"].value_counts().to_dict())

    gy, gx = np.gradient(z, PIX)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    del gx, gy                           # the biggest maps are tight on memory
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

    clearance = (distance_transform_edt(~blocked) * PIX).astype(np.float32)
    parts = {
        "slope": np.clip(zone_mean(slope, k) / SLOPE_LIMIT, 0, 1).astype(np.float32),
        "clearance": np.clip(1 - clearance / SAFE_CLEARANCE_M, 0, 1).astype(np.float32),
        "craters": np.clip(zone_mean(risky.astype(np.float32), k), 0, 1).astype(np.float32),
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
                "bumps_m": round(float(parts["roughness"][r, c] * ROUGH_M), 2),
                **{f"pts_{n}": round(float(WEIGHTS[n] * parts[n][r, c]), 2) for n in WEIGHTS}}

    print(f"Room inside big steep craters: {(fits & inside_big).mean():.2%} of the map")
    if (fits & inside_big).any():
        i = np.unravel_index(np.argmin(np.where(fits & inside_big, risk, np.inf)), z.shape)
        print("Best spot inside one:", describe(*i))

    left_over, sites, ruled_out = np.where(fits, risk, np.inf), [], []
    yy, xx = np.ogrid[:z.shape[0], :z.shape[1]]
    while len(sites) < N_SITES and len(ruled_out) < MAX_TRIES and np.isfinite(left_over).any():
        r, c = np.unravel_index(np.argmin(left_over), left_over.shape)
        spot = describe(r, c)
        if blocked_directions(spot["lat"], spot["lon_east"], spot["elevation_m"]) == 72:
            ruled_out.append(spot)
            skip = RULED_OUT_M
        else:
            sites.append({"site": len(sites) + 1, **spot})
            skip = SPACING_M
        left_over[(yy - r) ** 2 + (xx - c) ** 2 < (skip / PIX) ** 2] = np.inf
    if ruled_out:
        best = ruled_out[0]
        print(f"Ruled out {len(ruled_out)} spots that no direction can reach. The best had risk {best['risk']} "
              f"at {-best['lat']:.4f} S, {best['lon_east']:.3f} E, elevation {best['elevation_m']:.0f} m")
    if not sites:
        print("No place on this map fits the landing zone and can be reached.")
        return None
    table = pd.DataFrame(sites)
    table.to_csv(area.sites, index=False)
    print(table.drop(columns=[f"pts_{n}" for n in WEIGHTS]).to_string(index=False))

    # Would different weights pick different sites? Try 200 random mixes (each weight halved to doubled).
    rng = np.random.default_rng(0)
    ok = fits.copy()
    for spot in ruled_out:
        r, c = spot["km_down"] * 1000 / PIX - 0.5, spot["km_across"] * 1000 / PIX - 0.5
        ok &= (yy - r) ** 2 + (xx - c) ** 2 >= (RULED_OUT_M / PIX) ** 2
    rows, cols = np.nonzero(ok)
    vals = np.stack([parts[n][rows, cols] for n in WEIGHTS])
    base = np.array(list(WEIGHTS.values()), float)
    near = np.zeros(len(table))
    for _ in range(200):
        i = np.argmin((base * 2 ** rng.uniform(-1, 1, 4)) @ vals)
        x, y = (cols[i] + 0.5) * PIX / 1000, (rows[i] + 0.5) * PIX / 1000
        near += np.hypot(table["km_across"] - x, table["km_down"] - y) < 0.5
    print("\nBest site under 200 random weightings:",
          ", ".join(f"site {n + 1}: {v / 2:.0f}%" for n, v in enumerate(near)),
          f", elsewhere: {100 - near.sum() / 2:.0f}%")

    if area.id == "Site01":
        r, c = int(2940 / PIX), int(10085 / PIX)     # find_landing_site.py's pick
        old = describe(r, c)
        print(f"\nOld slope-only site: risk {old['risk']} ({old['level']}), clearance {old['clearance_m']} m, "
              f"craters {old['crater_pct']}%, "
              + ("still allowed" if fits[r, c] else "now BLOCKED"))
    draw(area, slope, blocked, steep, risk_map, table)
    return {"z": z, "slope": slope, "steep": steep, "risk": risk_map, "craters": df, "sites": table, "ruled_out": ruled_out,
            "left": left, "top": top}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="Site01")
    ap.add_argument("--redetect", action="store_true")
    args = ap.parse_args()
    run(Area(args.area), args.redetect)


def zone_mean_at(a, r, c, k):
    n = k.shape[0] // 2
    return a[r - n:r + n + 1, c - n:c + n + 1][k].mean()


def draw(area, slope, blocked, steep, risk_map, table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ext = [0, slope.shape[1] * PIX / 1000, slope.shape[0] * PIX / 1000, 0]
    fig, ax = plt.subplots(1, 2, figsize=(20, 9.6))
    kind = np.zeros(slope.shape, np.uint8)
    kind[slope >= SLOPE_LIMIT], kind[steep] = 1, 2
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    colors = ["#2f7d5b", "#8c8c8c", "#b5452c"]
    half = np.s_[::2, ::2]               # plenty for a picture this size
    ax[0].imshow(kind[half], cmap=ListedColormap(colors), vmin=0, vmax=2, extent=ext, interpolation="nearest")
    ax[0].legend(handles=[Patch(color=c, label=t) for c, t in zip(
        colors, ["Open ground", f"Slope {SLOPE_LIMIT}° or more", "Steep crater under 1 km"])], loc="upper right")
    ax[0].set_title("What's blocked")
    ax[1].imshow(slope[half], cmap="gray", vmax=30, extent=ext)
    # each pixel is a possible zone center; thicken them a little so small areas can be seen
    show = -maximum_filter(-np.where(np.isnan(risk_map), 999, risk_map), size=3)
    im = ax[1].imshow(np.ma.masked_greater(show[half], 100), cmap="viridis", extent=ext, vmin=0, vmax=60,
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
    plt.savefig(area.figure, dpi=85)
    print("Saved", area.figure)
    plt.close(fig)


if __name__ == "__main__":
    main()
