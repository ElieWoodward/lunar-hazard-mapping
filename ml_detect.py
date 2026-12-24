"""Find craters with the trained U-Net, and score detections against the Robbins catalog.

How it works:
  1. The U-Net marks which pixels look like crater rims.
  2. For many ring sizes, slide a ring over that rim map. Where a ring of the right size
     sits on a real rim, nearly every pixel under it lights up, so it gets a high score.
  3. Keep the best-scoring rings and drop near-duplicates.

Big craters are handled by shrinking the map (20, 40, 80, 160 m pixels) so they look the
same size to the network as the ones it trained on.
"""
import numpy as np
import torch
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.ndimage import maximum_filter
from unet import UNet

TILE = 256
# Final detector: three networks averaged. Chosen on the validation area, never on the test area.
MODELS = ["models/unet_best.pt", "models/3_zoomed_out_maps.pt", "models/4_balanced_loss.pt"]
CUTOFF = 0.17            # keep rings scoring above this
# Small craters (80-700 m) on 5 m maps, for detect_small(). Trained by small_craters.py.
SMALL_MODELS = ["models/small_a.pt", "models/small_b.pt"]
SMALL_CUTOFF = 0.42
RADII_PX = np.geomspace(20, 40, 7)[:-1]  # ring sizes tried at each map scale


def load_model(path="models/unet_best.pt"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    saved = torch.load(path, map_location=device)
    if "config" not in saved:  # the first model was saved without its settings
        saved = {"config": {}, "state": saved}
    model = UNet(**saved["config"]).to(device)
    model.load_state_dict(saved["state"])
    return model.eval(), device


def load_final():
    """The three networks behind the final detector."""
    loaded = [load_model(p) for p in MODELS]
    return [m for m, _ in loaded], loaded[0][1]


def shrink(z, k):
    """Average k x k blocks of pixels into one."""
    if k == 1:
        return z.astype(np.float32)
    h, w = z.shape[0] // k * k, z.shape[1] // k * k
    return z[:h, :w].reshape(h // k, k, w // k, k).mean((1, 3)).astype(np.float32)


def rim_map(z, model, device, stride=128, batch=16):
    """Rim probability for every pixel, blending overlapping tiles (tile centers count most)."""
    h, w = z.shape
    starts = lambda n: sorted(set(list(range(0, n - TILE, stride)) + [n - TILE]))
    spots = [(r, c) for r in starts(h) for c in starts(w)]
    ramp = np.minimum(np.arange(TILE) + 1, TILE - np.arange(TILE)).astype(np.float32)
    weight = np.outer(ramp, ramp)
    total, wsum = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    with torch.inference_mode():
        for s in range(0, len(spots), batch):
            group = spots[s:s + batch]
            x = np.stack([z[r:r + TILE, c:c + TILE] for r, c in group])
            x = (x - x.mean((1, 2), keepdims=True)) / (x.std((1, 2), keepdims=True) + 1e-6)
            p = torch.sigmoid(model(torch.from_numpy(x).unsqueeze(1).to(device)))[:, 0].cpu().numpy()
            for (r, c), q in zip(group, p):
                total[r:r + TILE, c:c + TILE] += q * weight
                wsum[r:r + TILE, c:c + TILE] += weight
    return total / wsum


def ring_kernel(r):
    """Average on the ring, minus the average just inside and just outside it."""
    n = int(np.ceil(r * 1.4)) + 1
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    d = np.hypot(yy, xx)
    on = np.abs(d - r) <= 1.5
    off = ((d > 0.6 * r) & (d < 0.8 * r)) | ((d > 1.2 * r) & (d < 1.4 * r))
    return (on / on.sum() - off / off.sum()).astype(np.float32), n


def find_rings(p, min_score=0.02):
    """Best ring centers and sizes (pixels) on one rim map."""
    h, w = p.shape
    pad = int(np.ceil(RADII_PX.max() * 1.4)) + 2
    q = np.pad(p, pad, mode="reflect")
    shape = [next_fast_len(n + 2 * pad, real=True) for n in q.shape]
    F = rfft2(q, shape, workers=-1)
    best, best_r = np.full((h, w), -1, np.float32), np.zeros((h, w), np.float32)
    for r in RADII_PX:
        k, n = ring_kernel(r)
        s = irfft2(F * rfft2(k, shape, workers=-1), shape, workers=-1)
        s = s[pad + n:pad + n + h, pad + n:pad + n + w]
        better = s > best
        best[better], best_r[better] = s[better], r
    peak = (best == maximum_filter(best, size=11)) & (best > min_score)
    rr, cc = np.nonzero(peak)
    return rr, cc, best_r[rr, cc], best[rr, cc]


def drop_duplicates(x, y, d, score):
    """Strongest first; skip any ring too similar to one already kept."""
    order = np.argsort(-score)
    x, y, d, score = x[order], y[order], d[order], score[order]
    keep = []
    for i in range(len(x)):
        if keep:
            k = np.array(keep)
            dist = np.hypot(x[k] - x[i], y[k] - y[i])
            big = np.maximum(d[k], d[i])
            if ((dist < big / 4) & (np.abs(np.log(d[k] / d[i])) < np.log(1.6))).any():
                continue
        keep.append(i)
    return x[keep], y[keep], d[keep], score[keep]


def detect(z, pix, model, device, shrinks=(1, 2, 4, 8), stride=128):
    """Craters in meters from the map's top-left corner: x (right), y (down), diameter, score.

    model can be one network or a list, in which case their rim maps are averaged.
    """
    models = model if isinstance(model, list) else [model]
    out = []
    for k in shrinks:
        small = shrink(z, k)
        if min(small.shape) < TILE:
            continue
        rr, cc, r, s = find_rings(
            np.mean([rim_map(small, net, device, stride) for net in models], axis=0))
        m = pix * k
        out.append(np.stack([(cc + 0.5) * m, (rr + 0.5) * m, 2 * r * m, s]))
    return drop_duplicates(*np.concatenate(out, axis=1))


def match(det, cat):
    """Strict rule from crater_detect.py: center within d/4 and size within 0.5x-2x."""
    dx, dy, dd = det
    hit_cat = np.zeros(len(cat[0]), bool)
    hit_det = np.zeros(len(dx), bool)
    for i, (cx, cy, d) in enumerate(zip(*cat)):
        ok = (np.hypot(dx - cx, dy - cy) <= d / 4) & (dd >= d / 2) & (dd <= d * 2)
        hit_cat[i] = ok.any()
        hit_det |= ok
    return hit_cat, hit_det


def detect_small(z, pix, nets, device, enlarge=(0.5, 1, 2, 4), core=640, margin=112):
    """Small craters: enlarge the map so they look the size the networks know.

    Works through the map in overlapping blocks to keep memory low. Same output as detect().
    On a 5 m map this covers craters from about 50 to 710 m wide.
    """
    out = []
    h, w = z.shape
    for r0 in range(0, h, core):
        for c0 in range(0, w, core):
            top, left = max(0, min(r0 - margin, h - core)), max(0, min(c0 - margin, w - core))
            part = z[top:r0 + core + margin, left:c0 + core + margin].astype(np.float32)
            for q in enlarge:
                if q <= 1:
                    big = shrink(part, round(1 / q))
                else:
                    t = torch.from_numpy(part - part.mean())[None, None]
                    big = torch.nn.functional.interpolate(t, scale_factor=q, mode="bicubic")[0, 0].numpy()
                if min(big.shape) < TILE:
                    continue
                rr, cc, r, s = find_rings(np.mean([rim_map(big, n, device) for n in nets], axis=0))
                y, x = (rr + 0.5) / q + top, (cc + 0.5) / q + left
                here = (y >= r0) & (y < r0 + core) & (x >= c0) & (x < c0 + core)
                out.append(np.stack([x * pix, y * pix, 2 * r / q * pix, s])[:, here])
    return np.array(drop_duplicates(*np.concatenate(out, axis=1)))
