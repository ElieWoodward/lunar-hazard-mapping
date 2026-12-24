"""Score the U-Net and the classical detector on the same held-out terrain.

Run:  python evaluate_ml.py
The models and score cutoff in ml_detect.py were chosen on the validation area only.
Prints recall (share of catalog craters found) and precision (share of detections >= 1 km
that match a catalog crater).
"""
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import find_objects, gaussian_filter, label
from ml_detect import CUTOFF, detect, load_final, match
from prepare_tiles import load_catalog

DEM = "data/LDEM_80S_20MPP_ADJ.tiff"
PIX = 20
# Box (left, right, bottom, top) in meters, inside the held-out longitudes 0-60
TEST_BOX = (20000, 140000, 85000, 245000)


def cut(box):
    left, right, bottom, top = box
    with rasterio.open(DEM) as src:
        win = Window(int((left - src.bounds.left) / PIX), int((src.bounds.top - top) / PIX),
                     int((right - left) / PIX), int((top - bottom) / PIX))
        return src.read(1, window=win)


def classical(z, pix, depth=-10):
    """Same method as crater_detect.py: 500 m blur, 10 m deep, round blobs only."""
    labeled, _ = label(z - gaussian_filter(z, 500 / pix) < depth)
    out = []
    for i, b in enumerate(find_objects(labeled)):
        area = (labeled[b] == i + 1).sum()
        h, w = b[0].stop - b[0].start, b[1].stop - b[1].start
        d = 2 * np.sqrt(area / np.pi) * pix
        if d >= 20 and min(h, w) / max(h, w) >= 0.7 and 0.6 <= area / (h * w) <= 0.9:
            out.append(((b[1].start + b[1].stop) / 2 * pix, (b[0].start + b[0].stop) / 2 * pix, d))
    return np.array(out).T


def score(det, box):
    x, y, d = load_catalog(-74)
    x, y = x - box[0], box[3] - y
    w, h = box[1] - box[0], box[3] - box[2]
    inside = ((d >= 1000) & (d <= 12000) & (x > d / 2) & (x < w - d / 2)
              & (y > d / 2) & (y < h - d / 2))
    found = match(det, (x[inside], y[inside], d[inside]))[0]
    near = (d <= 16000) & (x > -9e3) & (x < w + 9e3) & (y > -9e3) & (y < h + 9e3)
    real = match(det[:, det[2] >= 1000], (x[near], y[near], d[near]))[1]
    return found, d[inside], real


def main():
    models, device = load_final()
    z = cut(TEST_BOX)
    ml = np.array(detect(z, PIX, models, device))
    for name, det in [("U-Net (3 averaged)", ml[:3, ml[3] > CUTOFF]), ("Classical", classical(z, PIX))]:
        found, d, real = score(det, TEST_BOX)
        print(f"TEST {name}: recall {found.mean():.1%} ({found.sum()} of {len(found)}), "
              f"precision {real.mean():.1%}")
        for lo, hi in [(1, 2), (2, 3), (3, 5), (5, 12)]:
            m = (d >= lo * 1000) & (d < hi * 1000)
            print(f"   {lo}-{hi} km: {found[m].mean():.1%} of {m.sum()}")


if __name__ == "__main__":
    main()
