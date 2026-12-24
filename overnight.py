"""Overnight experiments: try four changes to the U-Net and keep each one only if it helps.

Run:         python overnight.py
Quick test:  python overnight.py --smoke     (a few minutes, checks nothing crashes)

Experiments run in order, each starting from the best setup so far. The winner is chosen on
the validation area. The test area is never touched here.
Safe to stop: running it again skips experiments that already finished.
Results: models/overnight_results.csv, full log: models/overnight_log.txt
"""
import argparse
import ctypes
import json
import os
import sys
import time
import traceback
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from rasterio.windows import Window
from ml_detect import detect, load_model, match, shrink
from prepare_tiles import SITE01, load_catalog
from unet import UNet

DEM = "data/LDEM_80S_20MPP_ADJ.tiff"
TILE = 256
LR = 1e-3
# Validation boxes (left, right, bottom, top) in meters, inside longitudes 60-90
VAL_BOXES = [(120000, 220000, 4000, 66000), (225000, 300000, 4000, 125000)]
FIRST = {"base": 16, "features": False, "zoom": False, "loss": "weighted"}
EXPERIMENTS = [
    ("1_slope_relief", {"features": True}),
    ("2_bigger_network", {"base": 32}),
    ("3_zoomed_out_maps", {"zoom": True}),
    ("4_balanced_loss", {"loss": "dice"}),
]


def log(msg):
    print(msg, flush=True)
    with open(f"{OUT}/overnight_log.txt", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%H:%M:%S')}  {msg}\n")


def keep_awake():
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


# ---------- training data ----------
def split_for(x0, y0, x1, y1):
    """Longitudes 0-90 are the quarter where x > 0 and y > 0. Nothing touching it is trained on."""
    if x1 > 0 and y1 > 0:
        return "val" if x0 > 0 and y0 >= 0 and np.degrees(np.arctan2(x0, y1)) >= 60 else None
    if x0 < SITE01[2] and x1 > SITE01[0] and y0 < SITE01[3] and y1 > SITE01[1]:
        return None
    return "train"


def rims(row0, col0, cr, cc, rad):
    mask = np.zeros((TILE, TILE), np.uint8)
    near = ((cr + rad > row0 - 2) & (cr - rad < row0 + TILE + 2)
            & (cc + rad > col0 - 2) & (cc - rad < col0 + TILE + 2))
    rr, cg = np.ogrid[row0:row0 + TILE, col0:col0 + TILE]
    for r0, c0, r in zip(cr[near], cc[near], rad[near]):
        mask[np.abs(np.sqrt((rr - r0) ** 2 + (cg - c0) ** 2) - r) <= 1.5] = 1
    return mask


def build_tiles(folder, k):
    """Tiles from the map shrunk k times, at full precision."""
    done = f"{folder}/index_{k}.csv"
    if os.path.exists(done):
        return
    log(f"Cutting tiles at {20 * k} m per pixel...")
    x, y, d = load_catalog(-74)
    with rasterio.open(DEM) as src:
        pix, left, top, step = 20 * k, src.bounds.left, src.bounds.top, TILE * k
        n = (src.height // step) * (src.width // step)
        tiles = np.lib.format.open_memmap(f"{folder}/tiles_{k}.npy", "w+", np.float32, (n, TILE, TILE))
        masks = np.lib.format.open_memmap(f"{folder}/masks_{k}.npy", "w+", np.uint8, (n, TILE, TILE))
        rad = d / 2 / pix
        ok = rad >= 8
        cr, cc, rad = ((top - y) / pix - 0.5)[ok], ((x - left) / pix - 0.5)[ok], rad[ok]
        rec = []
        for r in range(src.height // step):
            for c in range(src.width // step):
                x0, y1 = left + c * step * 20, top - r * step * 20
                split = split_for(x0, y1 - step * 20, x0 + step * 20, y1)
                if split is None:
                    continue
                z = shrink(src.read(1, window=Window(c * step, r * step, step, step)), k)
                if not np.isfinite(z).all() or z.std() == 0:
                    continue
                i = len(rec)
                tiles[i] = (z - z.mean()) / z.std()
                masks[i] = rims(r * TILE, c * TILE, cr, cc, rad)
                rec.append((i, split, int(masks[i].sum())))
        tiles.flush(); masks.flush()
    pd.DataFrame(rec, columns=["i", "split", "rim_px"]).to_csv(done, index=False)


class Data:
    def __init__(self, folder, zoom, limit=None):
        self.t, self.m, self.ids, px = {}, {}, {"train": [], "val": []}, 0
        for k in ([1, 2, 4] if zoom else [1]):
            build_tiles(folder, k)
            self.t[k] = np.load(f"{folder}/tiles_{k}.npy", mmap_mode="r")
            self.m[k] = np.load(f"{folder}/masks_{k}.npy", mmap_mode="r")
            ix = pd.read_csv(f"{folder}/index_{k}.csv")
            for s in self.ids:
                self.ids[s] += [(k, i) for i in ix.loc[ix["split"] == s, "i"][:limit]]
            px += ix.loc[ix["split"] == "train", "rim_px"].mean()
        frac = px / len(self.t) / TILE ** 2
        self.pos_weight = (1 - frac) / frac

    def batches(self, split, size, device):
        ids = list(self.ids[split])
        if split == "train":
            np.random.shuffle(ids)
        for s in range(0, len(ids), size):
            b = ids[s:s + size]
            x = torch.from_numpy(np.stack([self.t[k][i] for k, i in b])).unsqueeze(1).to(device)
            y = torch.from_numpy(np.stack([self.m[k][i] for k, i in b])).unsqueeze(1).to(device).float()
            if split == "train":
                r = np.random.randint(4)
                x, y = torch.rot90(x, r, (2, 3)), torch.rot90(y, r, (2, 3))
                if np.random.rand() < 0.5:
                    x, y = x.flip(3), y.flip(3)
            yield x, y


# ---------- training ----------
def loss_for(cfg, pos_weight, device):
    if cfg["loss"] == "weighted":
        w = torch.tensor([pos_weight], device=device)
        return lambda p, y: F.binary_cross_entropy_with_logits(p.float(), y, pos_weight=w)

    def balanced(p, y):  # plain error + overlap (dice) between predicted and true rims
        p = p.float()
        q = torch.sigmoid(p)
        overlap = (2 * (q * y).sum() + 1) / (q.sum() + y.sum() + 1)
        return F.binary_cross_entropy_with_logits(p, y) + 1 - overlap
    return balanced


def train(name, cfg, data, device, epochs, batch):
    torch.manual_seed(0)
    np.random.seed(0)
    model = UNet(cfg["base"], cfg["features"]).to(device)
    loss_fn = loss_for(cfg, data.pos_weight, device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    log(f"{name}: {sum(p.numel() for p in model.parameters()):,} parameters, "
        f"{len(data.ids['train'])} training tiles, batch {batch}")
    best, path = float("inf"), f"{OUT}/{name}.pt"
    for epoch in range(1, epochs + 1):
        t0, avg = time.time(), {}
        for split in ("train", "val"):
            model.train(split == "train")
            total = n = 0
            with torch.set_grad_enabled(split == "train"):
                for x, y in data.batches(split, batch, device):
                    with torch.autocast(device, enabled=amp):
                        out = model(x)
                    loss = loss_fn(out, y)
                    if split == "train":
                        opt.zero_grad()
                        scaler.scale(loss).backward()
                        scaler.step(opt)
                        scaler.update()
                    total, n = total + loss.item() * len(x), n + len(x)
            avg[split] = total / max(n, 1)
        sched.step()
        if avg["val"] < best:
            best = avg["val"]
            torch.save({"config": model.config, "state": model.state_dict()}, path)
        log(f"  epoch {epoch:2d}  train {avg['train']:.4f}  val {avg['val']:.4f}  {time.time() - t0:.0f}s"
            + ("  <- saved best" if avg["val"] == best else ""))
    return path


# ---------- scoring ----------
def validate(path, boxes):
    """Best balance of recall and precision (F1) on the validation boxes."""
    model, device = load_model(path)
    x, y, d = load_catalog(-74)
    parts = []
    for left, right, bottom, top in boxes:
        with rasterio.open(DEM) as src:
            z = src.read(1, window=Window(int((left - src.bounds.left) / 20), int((src.bounds.top - top) / 20),
                                          (right - left) // 20, (top - bottom) // 20))
        det = np.array(detect(z, 20, model, device))
        cx, cy, w, h = x - left, top - y, right - left, top - bottom
        inside = ((d >= 1000) & (d <= 12000) & (cx > d / 2) & (cx < w - d / 2)
                  & (cy > d / 2) & (cy < h - d / 2))
        near = (d <= 16000) & (cx > -9e3) & (cx < w + 9e3) & (cy > -9e3) & (cy < h + 9e3)
        parts.append((det, (cx[inside], cy[inside], d[inside]), (cx[near], cy[near], d[near])))
    best = {"f1": 0.0, "recall": 0.0, "precision": 0.0, "cutoff": 0.0}
    for t in np.arange(0.02, 0.60, 0.02):
        found, real = [], []
        for det, cat, near in parts:
            use = det[:3, det[3] > t]
            found.append(match(use, cat)[0])
            real.append(match(use[:, use[2] >= 1000], near)[1])
        found, real = np.concatenate(found), np.concatenate(real)
        if len(real) < 20:
            break
        r, p = found.mean(), real.mean()
        f1 = 2 * r * p / (r + p) if r + p else 0
        if f1 > best["f1"]:
            best = {"f1": float(f1), "recall": float(r), "precision": float(p), "cutoff": float(t)}
    return best


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()
    OUT = "models/smoke" if args.smoke else "models"
    os.makedirs(OUT, exist_ok=True)
    # Tiles go outside the OneDrive folder so they don't get uploaded (about 5 GB)
    folder = os.path.join(os.environ.get("LOCALAPPDATA", "data"), "lunar_tiles")
    os.makedirs(folder, exist_ok=True)
    keep_awake()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs, limit = (1, 64) if args.smoke else (args.epochs, None)
    boxes = VAL_BOXES[:1] if args.smoke else VAL_BOXES
    log(f"Started on {device}. Tiles folder: {folder}")

    state_file = f"{OUT}/overnight_state.json"
    if os.path.exists(state_file) and not args.smoke:
        with open(state_file) as f:
            state = json.load(f)
    else:
        s = validate("models/unet_best.pt", boxes)
        state = {"cfg": FIRST, "f1": s["f1"], "best": "models/unet_best.pt", "cutoff": s["cutoff"],
                 "rows": [{"name": "0_current_model", **s, "kept": True, "minutes": 0}]}
        log(f"Current model on validation: F1 {s['f1']:.3f}, recall {s['recall']:.1%}, precision {s['precision']:.1%}")

    for name, change in EXPERIMENTS:
        if any(r["name"] == name for r in state["rows"]):
            continue
        cfg, t0 = {**state["cfg"], **change}, time.time()
        try:
            data = Data(folder, cfg["zoom"], limit)
            for batch in (16, 8, 4):
                try:
                    path = train(name, cfg, data, device, epochs, batch)
                    break
                except torch.cuda.OutOfMemoryError:
                    log(f"  out of GPU memory at batch {batch}, trying smaller")
                torch.cuda.empty_cache()
            else:
                raise RuntimeError("not enough GPU memory")
            s = validate(path, boxes)
        except Exception:
            log(f"{name} FAILED, moving on:\n{traceback.format_exc()}")
            continue
        kept = s["f1"] > state["f1"]
        if kept:
            state.update(cfg=cfg, f1=s["f1"], best=path, cutoff=s["cutoff"])
        state["rows"].append({"name": name, **s, "kept": kept, "minutes": round((time.time() - t0) / 60)})
        with open(state_file, "w") as f:
            json.dump(state, f, indent=1)
        pd.DataFrame(state["rows"]).to_csv(f"{OUT}/overnight_results.csv", index=False)
        log(f"{name}: F1 {s['f1']:.3f}, recall {s['recall']:.1%}, precision {s['precision']:.1%} -> "
            + ("KEPT" if kept else "not kept"))
    log(f"ALL DONE. Best model: {state['best']} (validation F1 {state['f1']:.3f})")


if __name__ == "__main__":
    main()
