"""Teach the networks small craters (75-800 m) using labels made on the 5 m Site01 map.

Run:         python small_craters.py
Quick test:  python small_craters.py --smoke

Labels (labels/site01_small_craters.csv): round dips found by geometry, then checked one by one
by eye (by Claude, an AI). "unsure" ones are ignored, so they count neither for nor against the network.

Site01 is split west to east so scoring is on ground the networks never practiced on:
    0-6.25 km training  |  6.25-8 km picks the settings  |  8-16 km final test
"""
import argparse
import os
import time
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from ml_detect import detect_small, load_model
from unet import UNet

DEM5 = "data/Site01_final_adj_5mpp_surf.tif"
LABELS = "labels/site01_small_craters.csv"
START = ["models/3_zoomed_out_maps.pt", "models/4_balanced_loss.pt"]
OUT = ["models/small_a.pt", "models/small_b.pt"]
PIX, TILE = 5, 256
TRAIN_END, VAL_END = 6250, 8000   # meters from the west edge
SCORE_D = (80, 700)               # crater sizes scored, in meters


def sample(z, lab, x_lo, x_hi, rng):
    """One random patch, enlarged 1-4x, with its rim mask and a map of pixels to ignore."""
    q = np.exp(rng.uniform(0, np.log(4)))
    n = TILE / q
    x0 = rng.uniform(x_lo / PIX, x_hi / PIX - n - 1)
    y0 = rng.uniform(0, z.shape[0] - n - 1)
    g = torch.from_numpy(z[int(y0):int(y0 + n) + 2, int(x0):int(x0 + n) + 2].copy())[None, None]
    g = g - g.mean()
    ys = (np.arange(TILE) + 0.5) / q - 0.5 + y0 - int(y0)
    xs = (np.arange(TILE) + 0.5) / q - 0.5 + x0 - int(x0)
    to_unit = lambda v, size: torch.from_numpy((2 * v / (size - 1) - 1).astype(np.float32))
    gy, gx = torch.meshgrid(to_unit(ys, g.shape[2]), to_unit(xs, g.shape[3]), indexing="ij")
    tile = F.grid_sample(g, torch.stack([gx, gy], -1)[None], mode="bicubic",
                         padding_mode="border", align_corners=True)[0, 0].numpy()
    mask = np.zeros((TILE, TILE), np.uint8)
    use = np.ones((TILE, TILE), np.uint8)
    yy, xx = np.ogrid[:TILE, :TILE]
    cx, cy = (lab["x_m"] / PIX - x0) * q - 0.5, (lab["y_m"] / PIX - y0) * q - 0.5
    r = lab["diameter_m"] / 2 / PIX * q
    near = (cx + r > -9) & (cx - r < TILE + 9) & (cy + r > -9) & (cy - r < TILE + 9)
    rings = []
    for a, b, c, ok in zip(cx[near], cy[near], r[near], lab["crater"][near]):
        dist = np.hypot(yy - b, xx - a)
        if ok and c >= 8:
            rings.append(np.abs(dist - c) <= 1.5)
        elif c >= 4:
            use[np.abs(dist - c) <= max(4, 0.35 * c)] = 0
    for ring in rings:
        mask[ring], use[ring] = 1, 1
    k = rng.integers(4)
    tile, mask, use = (np.rot90(a, k) for a in (tile, mask, use))
    if rng.random() < 0.5:
        tile, mask, use = (a[:, ::-1] for a in (tile, mask, use))
    return (tile - tile.mean()) / (tile.std() + 1e-6), mask, use


def batch(z, lab, lo, hi, rng, n, device):
    t, m, u = (np.stack(a).astype(np.float32) for a in zip(*[sample(z, lab, lo, hi, rng) for _ in range(n)]))
    return [torch.from_numpy(a).unsqueeze(1).to(device) for a in (t, m, u)]


def loss_fn(p, y, use):
    p = p.float()
    q = torch.sigmoid(p) * use
    bce = (F.binary_cross_entropy_with_logits(p, y, reduction="none") * use).sum() / use.sum()
    return bce + 1 - (2 * (q * y).sum() + 1) / (q.sum() + (y * use).sum() + 1)


def fine_tune(start, out, z, lab, device, steps):
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    model, _ = load_model(start)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)   # small steps: it already knows craters
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    vrng = np.random.default_rng(1)
    val = [batch(z, lab, TRAIN_END, VAL_END, vrng, 8, device) for _ in range(1 if steps < 50 else 16)]
    best, total, t0 = float("inf"), 0.0, time.time()
    check = max(1, steps // 20)
    for step in range(1, steps + 1):
        model.train()
        x, y, u = batch(z, lab, 0, TRAIN_END, rng, 16 if amp else 4, device)
        with torch.autocast(device, enabled=amp):
            p = model(x)
        loss = loss_fn(p, y, u)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        total += loss.item()
        if step % check == 0:
            model.eval()
            with torch.inference_mode():
                v = np.mean([loss_fn(model(a), b, c).item() for a, b, c in val])
            note = ""
            if v < best:
                best, note = v, "  <- saved best"
                torch.save({"config": model.config, "state": model.state_dict()}, out)
            print(f"  step {step:5d}  train {total / check:.4f}  val {v:.4f}  {time.time() - t0:.0f}s{note}", flush=True)
            total = 0.0


def score(det, lab, lo, hi, cutoff):
    """Recall and precision against the checked labels between x = lo and hi (meters)."""
    x, y, d, s = det
    keep = (s > cutoff) & (x >= lo) & (x < hi) & (d >= SCORE_D[0]) & (d <= SCORE_D[1])
    x, y, d = x[keep], y[keep], d[keep]
    lx, ly, ld, ok = lab["x_m"], lab["y_m"], lab["diameter_m"], lab["crater"]
    close = ((np.hypot(x[:, None] - lx, y[:, None] - ly) <= np.maximum(ld / 4, 10))
             & (d[:, None] >= ld / 2) & (d[:, None] <= ld * 2))
    real = close[:, ok].any(1)
    skip = ~real & close[:, ~ok].any(1)       # matches an "unsure" one: don't count it
    want = ok & (lx >= lo) & (lx < hi) & (ld >= SCORE_D[0]) & (ld <= SCORE_D[1])
    found = close[:, want].any(0)
    return found.mean(), real.sum() / max(1, (~skip).sum()), found.sum(), want.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with rasterio.open(DEM5) as src:
        z = src.read(1).astype(np.float32)
    df = pd.read_csv(LABELS)
    lab = {k: df[k].to_numpy() for k in ("x_m", "y_m", "diameter_m")}
    lab["crater"] = (df["status"] == "crater").to_numpy()
    print(f"{lab['crater'].sum()} labeled craters, {(~lab['crater']).sum()} unsure, on {device}")
    out = [o.replace("small_", "smoke_") for o in OUT] if args.smoke else OUT
    if not args.score_only:
        for start, o in zip(START, out):
            print("Teaching", start)
            fine_tune(start, o, z, lab, device, 4 if args.smoke else args.steps)

    first = 1000 if args.smoke else TRAIN_END // PIX
    z_part = z[:640, first:first + 960] if args.smoke else z[:, first:]
    if args.smoke:
        lab = {k: v[lab["y_m"] < 3200] for k, v in lab.items()}
    rows = []
    for name, paths in [("Before (no small-crater practice)", START), ("After", out)]:
        nets = [load_model(p)[0] for p in paths]
        det = detect_small(z_part, PIX, nets, device)
        det[0] += first * PIX
        best = max(((2 * r * p / (r + p + 1e-9), c) for c in np.arange(0.04, 0.6, 0.02)
                    for r, p, *_ in [score(det, lab, TRAIN_END, VAL_END, c)]))
        r, p, n, m = score(det, lab, VAL_END, 16000, best[1])
        print(f"{name}: cutoff {best[1]:.2f} | TEST east half: found {r:.1%} ({n} of {m}), correct {p:.1%}")
        rows.append({"name": name, "cutoff": best[1], "recall": r, "precision": p})
        if not args.smoke:
            np.save(f"models/site01_small_{'before' if paths is START else 'after'}.npy", det)
    if not args.smoke:
        pd.DataFrame(rows).to_csv("models/small_results.csv", index=False)
    print("DONE")


if __name__ == "__main__":
    main()
