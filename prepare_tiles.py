"""Cut a south pole elevation map into tiles and draw catalog crater rims as answer keys.

Usage:
    python prepare_tiles.py                              (20 m regional map, the default)
    python prepare_tiles.py --dem data/OTHER.tif --out data/tiles_other

Output folder:
    tiles.npy   float16 (N, 256, 256)  elevation, normalized per tile (mean 0, spread 1)
    masks.npy   uint8   (N, 256, 256)  1 on catalog crater rims, 0 everywhere else
    index.csv   one row per tile: where it is, its center lat/lon, train/val/test split
    preview.png a few tiles with their rims drawn on top, to check the labels line up
"""
import argparse
import os
import time
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from projection import latlon_to_xy, xy_to_latlon

CATALOG_FILE = "data/lunar_crater_database_robbins_2018.csv"
TILE = 256               # tile size in pixels
MIN_D_KM = 1.0           # catalog is roughly complete above 1-2 km
MAX_D_KM = 50.0          # skip huge, worn-down basins
RING_HALF_WIDTH_PX = 1.5 # rim line is about 3 pixels thick
TEST_LON = (0, 60)       # tiles centered in these longitudes are only used for the final test
VAL_LON = (60, 90)       # used during training to pick the best model
# Site01 (left, bottom, right, top in meters). Tiles touching it are kept out of training,
# so the later test on the 5 m Site01 map is on ground the model has never seen.
SITE01 = (-19000, -20000, -3000, -4000)


def load_catalog(lat_limit):
    """Catalog craters south of lat_limit, sized for rim labels."""
    cat = pd.read_csv(CATALOG_FILE, usecols=["LAT_CIRC_IMG", "LON_CIRC_IMG", "DIAM_CIRC_IMG"])
    cat = cat[(cat["LAT_CIRC_IMG"] < lat_limit)
              & (cat["DIAM_CIRC_IMG"] >= MIN_D_KM)
              & (cat["DIAM_CIRC_IMG"] <= MAX_D_KM)]
    x, y = latlon_to_xy(cat["LAT_CIRC_IMG"].to_numpy(), cat["LON_CIRC_IMG"].to_numpy())
    return x, y, cat["DIAM_CIRC_IMG"].to_numpy() * 1000


def split_for(lon, x0, y0, x1, y1):
    if x0 < SITE01[2] and x1 > SITE01[0] and y0 < SITE01[3] and y1 > SITE01[1]:
        return "site01"
    if TEST_LON[0] <= lon < TEST_LON[1]:
        return "test"
    if VAL_LON[0] <= lon < VAL_LON[1]:
        return "val"
    return "train"


def draw_rims(row0, col0, cr, cc, rad):
    """Rings for every crater whose rim passes through this tile (pixel coords of the full map)."""
    mask = np.zeros((TILE, TILE), dtype=np.uint8)
    near = ((cr + rad > row0 - 2) & (cr - rad < row0 + TILE + 2)
            & (cc + rad > col0 - 2) & (cc - rad < col0 + TILE + 2))
    rr, cc_grid = np.ogrid[row0:row0 + TILE, col0:col0 + TILE]
    for r0, c0, r in zip(cr[near], cc[near], rad[near]):
        dist = np.sqrt((rr - r0) ** 2 + (cc_grid - c0) ** 2)
        mask[np.abs(dist - r) <= RING_HALF_WIDTH_PX] = 1
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dem", default="data/LDEM_80S_20MPP_ADJ.tiff")
    ap.add_argument("--out", default="data/tiles_20m")
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="stop after this long; run again to continue where it left off")
    args = ap.parse_args()
    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)

    with rasterio.open(args.dem) as src:
        pix = src.res[0]
        left, top = src.bounds.left, src.bounds.top
        rows, cols = src.height, src.width
        nodata = src.nodata

        # Most northern latitude anywhere on the map (its corners), so the catalog
        # filter keeps every crater that could appear.
        corners_lat, _ = xy_to_latlon(np.array([src.bounds.left, src.bounds.right]),
                                      np.array([src.bounds.top, src.bounds.bottom]))
        x, y, d_m = load_catalog(lat_limit=max(corners_lat.max(), -80) + 1)
        cc = (x - left) / pix - 0.5      # crater centers in full-map pixel coords
        cr = (top - y) / pix - 0.5
        rad = d_m / 2 / pix
        print(f"Map {cols} x {rows} px at {pix} m/px, {len(rad)} catalog craters to draw")

        n_max = (rows // TILE) * (cols // TILE)
        progress = f"{args.out}/progress.csv"
        resume = os.path.exists(progress)
        if resume:
            saved = pd.read_csv(progress)
            next_row = int(saved["next_row"].iloc[0])
            records = pd.read_csv(f"{args.out}/index.csv").drop(columns="i").to_dict("records")
        else:
            next_row, records = 0, []
        tiles = np.lib.format.open_memmap(f"{args.out}/tiles.npy", mode="r+" if resume else "w+",
                                          dtype=np.float16, shape=(n_max, TILE, TILE))
        masks = np.lib.format.open_memmap(f"{args.out}/masks.npy", mode="r+" if resume else "w+",
                                          dtype=np.uint8, shape=(n_max, TILE, TILE))
        for row0 in range(next_row, rows - TILE + 1, TILE):
            for col0 in range(0, cols - TILE + 1, TILE):
                z = src.read(1, window=Window(col0, row0, TILE, TILE)).astype(np.float32)
                bad = ~np.isfinite(z)
                if nodata is not None:
                    bad |= z == nodata
                if bad.any() or z.std() == 0:
                    continue  # off the edge of the data
                cx = left + (col0 + TILE / 2) * pix
                cy = top - (row0 + TILE / 2) * pix
                half = TILE / 2 * pix
                lat, lon = xy_to_latlon(cx, cy)
                i = len(records)
                tiles[i] = (z - z.mean()) / z.std()
                masks[i] = draw_rims(row0, col0, cr, cc, rad)
                records.append({"row0": row0, "col0": col0, "lat": round(float(lat), 4),
                                "lon": round(float(lon), 4), "split": split_for(lon, cx - half, cy - half, cx + half, cy + half),
                                "rim_px": int(masks[i].sum())})
            print(f"  rows done: {row0 + TILE}/{rows}, tiles kept: {len(records)}", flush=True)
            if args.max_seconds and time.time() - t_start > args.max_seconds:
                tiles.flush(); masks.flush()
                pd.DataFrame(records).to_csv(f"{args.out}/index.csv", index_label="i")
                pd.DataFrame({"next_row": [row0 + TILE]}).to_csv(progress, index=False)
                print("Paused. Run again to continue.")
                return

    tiles.flush(); masks.flush()
    index = pd.DataFrame(records)
    index.to_csv(f"{args.out}/index.csv", index_label="i")
    pd.DataFrame({"next_row": [rows]}).to_csv(progress, index=False)
    print(f"Kept {len(index)} tiles:", index["split"].value_counts().to_dict())
    print(f"Tiles with at least one rim: {(index['rim_px'] > 0).mean() * 100:.1f}%")
    save_preview(tiles, masks, index, f"{args.out}/preview.png")


def save_preview(tiles, masks, index, path, n=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    picks = index.sort_values("rim_px", ascending=False).head(50).sample(
        min(n, len(index)), random_state=0)["i"] if "i" in index else \
        index.sort_values("rim_px", ascending=False).head(50).sample(min(n, len(index)), random_state=0).index
    fig, axes = plt.subplots(2, len(picks), figsize=(3 * len(picks), 6))
    axes = np.array(axes).reshape(2, -1)
    for k, i in enumerate(picks):
        axes[0, k].imshow(tiles[i].astype(np.float32), cmap="gray")
        axes[0, k].set_title(f"tile {i}")
        axes[1, k].imshow(tiles[i].astype(np.float32), cmap="gray")
        rim = np.ma.masked_where(masks[i] == 0, masks[i])
        axes[1, k].imshow(rim, cmap="autumn", alpha=0.9)
        for ax in axes[:, k]:
            ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    print("Saved", path)


if __name__ == "__main__":
    main()
