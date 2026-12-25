"""Turn finished landing areas into small files the 3D web page can load.

Run:  python export_viewer.py            (every area that add_site.py has finished)
      python export_viewer.py Site01     (just some)

Writes docs/data/. The page itself is docs/index.html.
"""
import argparse
import gzip
import json
import os
import numpy as np
import pandas as pd
import rasterio
import rasterio.windows
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
import descent_sim
import hazard_map as hm
from areas import Area, all_areas
from projection import R

OUT = "docs/data"
BASE_K = 2                # whole area at one height per 10 m
PATCH_PX = 400            # 2 km around each landing site at the full 5 m
NEAR_K, NEAR_M = 4, 26000 # 26 km around the area at one height per 80 m
REGION_K = 40             # everything beyond that at one height per 800 m
POLE_M = 210000           # the little map covers this far from the pole in each direction
SUN_EL = 9.0              # degrees. Higher than the real Sun gets at the pole, so you can see


def pack(a, path):
    """Heights as 16-bit steps, stored as row-by-row differences so they compress well."""
    a = np.asarray(a, np.float64)
    lo, step = float(a.min()), max(float(a.max() - a.min()) / 65000, 1e-4)
    q = np.round((a - lo) / step).astype(np.int64)
    d = q.copy()
    d[:, 1:] = q[:, 1:] - q[:, :-1]
    d[1:, 0] = q[1:, 0] - q[:-1, 0]
    raw = (d & 0xFFFF).astype("<u2")
    # low bytes and high bytes separately: the high bytes are nearly all the same
    data = (raw & 255).astype(np.uint8).tobytes() + (raw >> 8).astype(np.uint8).tobytes()
    with open(path, "wb") as f:
        f.write(gzip.compress(data, 9, mtime=0))
    return {"file": os.path.basename(path), "w": a.shape[1], "h": a.shape[0], "lo": lo, "step": step}


def shade(z, pix, az):
    return shade_onto(z, z, pix, az)


def pick_sun(n, pix, x0, y0, sites, wide, high):
    """The Sun circles the horizon at the pole, so use the direction that lights the most sites."""
    n, pix = n[::2, ::2], pix * 2
    rows = ((sites["km_down"] * 1000 - y0) / pix).astype(int)
    cols = ((sites["km_across"] * 1000 - x0) / pix).astype(int)
    here = np.s_[int(-y0 / pix):int((high - y0) / pix), int(-x0 / pix):int((wide - x0) / pix)]
    def score(az):
        lit = shade(n, pix, az)
        return np.minimum(lit[rows, cols], 0.9).sum() + lit[here].mean()
    return max(range(0, 360, 15), key=score)


def shade_onto(z, casters, pix, az):
    """How much sunlight reaches each spot (0 dark, 1 lit), from marching toward the Sun."""
    a = np.radians(az)
    dx, dy = np.sin(a), -np.cos(a)          # map right, map down
    rise = np.tan(np.radians(SUN_EL)) * pix
    lit = np.ones(z.shape, np.float32)
    h, w = z.shape
    reach = (z.max() - z.min()) / rise
    step = 1.0
    d = 1.5
    while d < min(reach, max(h, w)):
        sx, sy = int(round(dx * d)), int(round(dy * d))
        r0, r1, c0, c1 = max(0, -sy), min(h, h - sy), max(0, -sx), min(w, w - sx)
        if r0 < r1 and c0 < c1:
            over = casters[r0 + sy:r1 + sy, c0 + sx:c1 + sx] - (z[r0:r1, c0:c1] + rise * np.hypot(sx, sy))
            soft = 0.012 * pix * d + 0.5     # shadow edges blur with distance
            lit[r0:r1, c0:c1] = np.minimum(lit[r0:r1, c0:c1], np.clip(0.5 - over / (2 * soft), 0, 1))
        step = max(1.0, d * 0.02)
        d += step
    return gaussian_filter(lit, 0.7)


def surroundings(res, folder):
    """Coarser land around the area, and the shadows that land casts onto the area."""
    z, pix = res["z"], 20 * NEAR_K
    wide, high = z.shape[1] * 5, z.shape[0] * 5
    with rasterio.open(hm.DEM20) as src:
        b = src.bounds
        c0 = max(0, int((res["left"] - NEAR_M - b.left) / 20))
        r0 = max(0, int((b.top - res["top"] - NEAR_M) / 20))
        c1 = min(src.width, int((res["left"] + wide + NEAR_M - b.left) / 20))
        r1 = min(src.height, int((b.top - res["top"] + high + NEAR_M) / 20))
        c1, r1 = c0 + (c1 - c0) // NEAR_K * NEAR_K, r0 + (r1 - r0) // NEAR_K * NEAR_K
        n = src.read(1, window=rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0))
    n = n.reshape(n.shape[0] // NEAR_K, NEAR_K, n.shape[1] // NEAR_K, NEAR_K).mean((1, 3))
    x0, y0 = b.left + c0 * 20 - res["left"], res["top"] - (b.top - r0 * 20)      # from the area's corner
    info = pack(n, f"{folder}/near.bin")
    az = pick_sun(n, pix, x0, y0, res["sites"], wide, high)
    Image.fromarray((shade(n, pix, az) * 255).astype(np.uint8)).save(f"{folder}/near.webp", quality=75)
    # Sink the area itself, so only the land outside it casts shadows here
    i0, j0 = int(-y0 / pix), int(-x0 / pix)
    i1, j1 = int(np.ceil((high - y0) / pix)), int(np.ceil((wide - x0) / pix))
    m = n.copy()
    top = m.copy()
    top[i0:i1, j0:j1] = -1e5
    outside = shade_onto(m, top, pix, az)
    rows = (np.arange(high // (5 * BASE_K)) * 5 * BASE_K + 5 - y0) / pix - 0.5
    cols = (np.arange(wide // (5 * BASE_K)) * 5 * BASE_K + 5 - x0) / pix - 0.5
    grid = np.meshgrid(rows, cols, indexing="ij")
    return ({**info, "pix": pix, "x0": x0, "y0": y0}, az,
            map_coordinates(outside, grid, order=1, mode="nearest"))


def sites_json(res, area, folder):
    out = []
    z = res["z"]
    for s in res["sites"].to_dict("records"):
        n = int(s["site"])
        fly = descent_sim.land(area, n, plot=n == 1)
        p, ev = fly["path"], fly["events"]
        end = p["x"].iloc[-1]
        keep = np.unique(np.concatenate([np.arange(0, len(p), 10), [len(p) - 1]]))   # one a second
        q = p.iloc[keep]
        lat, lon = descent_sim.track(s["lat"], s["lon_east"], fly["bearing"], end - q["x"].to_numpy())
        r, c = int(s["km_down"] * 1000 / 5), int(s["km_across"] * 1000 / 5)
        r0 = int(np.clip(r - PATCH_PX // 2, 0, z.shape[0] - PATCH_PX - 1))
        c0 = int(np.clip(c - PATCH_PX // 2, 0, z.shape[1] - PATCH_PX - 1))
        r0, c0 = r0 // 2 * 2, c0 // 2 * 2
        patch = pack(z[r0:r0 + PATCH_PX, c0:c0 + PATCH_PX], f"{folder}/patch{n}.bin")
        patch.update(row0=r0, col0=c0)
        path = {"t": q["t"].round(1).tolist(), "h": q["h"].round(2).tolist(),
                "lat": np.round(lat, 7).tolist(), "lon": np.round(lon, 6).tolist(),
                "vx": q["vx"].round(2).tolist(), "vy": q["vy"].round(2).tolist(),
                "tilt": q["tilt_deg"].round(2).tolist(),
                "fuel": (q["mass"] - (p["mass"].iloc[0] - descent_sim.PROP)).round(1).tolist(),
                "thrust": (q["thrust"] / descent_sim.APOLLO.rated_thrust).round(3).tolist(),
                "to_go": (end - q["x"]).round(1).tolist()}
        with open(f"{folder}/path{n}.json", "w") as f:
            json.dump(path, f, separators=(",", ":"))
        out.append({**{k: (v.item() if hasattr(v, "item") else v) for k, v in s.items()},
                    "patch": patch, "bearing": int(fly["bearing"]),
                    "events": [{"name": e.event, "t": round(float(e.t), 1)} for e in ev.itertuples()],
                    "fuel_left": round(float(ev["fuel_left_kg"].iloc[-1])), "hover_s": round(float(fly["hover_s"])),
                    "fuel_start": round(descent_sim.PROP), "bad_directions": int(fly["bad_directions"])})
    return out


def export(area):
    folder = f"{OUT}/{area.id}"
    os.makedirs(folder, exist_ok=True)
    res = hm.run(area)
    if res is None:
        return None
    z = res["z"]
    h, w = (n // BASE_K * BASE_K for n in z.shape)
    small = z[:h, :w].reshape(h // BASE_K, BASE_K, w // BASE_K, BASE_K).mean((1, 3))
    base = pack(small, f"{folder}/terrain.bin")
    near, az, outside = surroundings(res, folder)
    lit = np.minimum(shade(small.astype(np.float32), 5 * BASE_K, az), outside[:small.shape[0], :small.shape[1]])
    Image.fromarray((lit * 255).astype(np.uint8)).save(f"{folder}/light.webp", quality=80)
    # Hazard picture. Red channel: 0 open, 90 steep ground, 180 steep crater. Green: risk + 1, 0 = no fit
    kind = np.zeros(z.shape, np.uint8)
    kind[res["slope"] >= hm.SLOPE_LIMIT], kind[res["steep"]] = 90, 180
    risk = np.where(np.isnan(res["risk"]), 0, np.clip(res["risk"], 0, 100) + 1).astype(np.uint8)
    img = np.stack([kind, risk, np.zeros_like(kind)], -1)[:h, :w][::BASE_K, ::BASE_K]
    Image.fromarray(img).save(f"{folder}/hazard.png", optimize=True)
    df = res["craters"]
    craters = [[round(c.x_m), round(c.y_m), round(c.diameter_m), int(c.type == "steep")]
               for c in df[df["type"] != "off map"].itertuples()]
    fits = np.isfinite(res["risk"]).mean()
    meta = {"id": area.id, "name": area.name, "left": res["left"], "top": res["top"], "pix": 5 * BASE_K,
            "size_km": [z.shape[1] * 5 / 1000, z.shape[0] * 5 / 1000], "terrain": base, "near": near,
            "sun": [az, SUN_EL],
            "low_m": round(float(z.min())), "high_m": round(float(z.max())),
            "room_pct": round(float(fits * 100), 2), "craters": craters,
            "sites": sites_json(res, area, folder), "ruled_out": res["ruled_out"][:1],
            "ruled_out_count": len(res["ruled_out"])}
    with open(f"{folder}/meta.json", "w") as f:
        json.dump(meta, f, separators=(",", ":"))
    size = sum(os.path.getsize(f"{folder}/{n}") for n in os.listdir(folder)) / 1e6
    print(f"{area.id}: {size:.1f} MB")
    best = meta["sites"][0]
    return {"id": area.id, "name": area.name, "size_km": meta["size_km"], "best_risk": best["risk"],
            "best_level": best["level"], "left": res["left"], "top": res["top"], "lat": best["lat"], "mb": round(size, 1)}


def pole_picture():
    """Shaded picture of the whole south pole, for the little map that shows where each area is."""
    path = f"{OUT}/pole.webp"
    if os.path.exists(path):
        return
    size, pix = 700, 2 * POLE_M / 700
    with rasterio.open(hm.DEM20) as src:
        win = rasterio.windows.from_bounds(-POLE_M, -POLE_M, POLE_M, POLE_M, src.transform)
        z = src.read(1, window=win, out_shape=(size, size), resampling=rasterio.enums.Resampling.average)
    gy, gx = np.gradient(z, pix)
    light = np.clip(0.42 + 1.1 * (gx + gy) / np.sqrt(2), 0.06, 1)      # lit from the upper left
    Image.fromarray((light * 255).astype(np.uint8)).save(path, quality=80)


def export_region():
    """The land around every area, for the long approach. Only needs doing once."""
    path = f"{OUT}/region.json"
    if os.path.exists(path):
        return
    with rasterio.open(hm.DEM20) as src:
        z = src.read(1, out_shape=(src.height // REGION_K, src.width // REGION_K),
                     resampling=rasterio.enums.Resampling.average)
        info = {"left": src.bounds.left, "top": src.bounds.top, "pix": 20 * REGION_K}
    with open(path, "w") as f:
        json.dump({**info, "terrain": pack(z, f"{OUT}/region.bin")}, f)


def add(area):
    """Map the hazards, fly the descents, and put the area in the page's dropdown."""
    os.makedirs(OUT, exist_ok=True)
    export_region()
    pole_picture()
    entry = export(area)
    index_file = f"{OUT}/index.json"
    index = {}
    if os.path.exists(index_file):
        with open(index_file) as f:
            index = {a["id"]: a for a in json.load(f)["areas"]}
    if entry:
        index[area.id] = entry
    areas = sorted(index.values(), key=lambda a: a["best_risk"])
    with open(index_file, "w") as f:
        json.dump({"weights": hm.WEIGHTS, "slope_limit": hm.SLOPE_LIMIT,
                   "clearance_m": hm.SAFE_CLEARANCE_M, "rough_m": hm.ROUGH_M, "zone_m": hm.ZONE_M, "spacing_m": hm.SPACING_M,
                   "moon_radius": R, "pole_m": POLE_M, "areas": areas}, f, separators=(",", ":"))
    print(len(areas), "areas on the page.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("areas", nargs="*")
    args = ap.parse_args()
    for area in [Area(a) for a in args.areas or all_areas()]:
        if os.path.exists(area.craters):
            add(area)
        else:
            print(f"Skipping {area.id}: run add_site.py on it first.")
    print("ALL DONE.")


if __name__ == "__main__":
    main()
