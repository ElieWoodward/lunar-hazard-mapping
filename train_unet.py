"""Train the U-Net to draw crater rims, on the GPU.

Run:  python train_unet.py
Saves the best model (lowest validation loss) to models/unet_best.pt and a log to models/train_log.csv.
"""
import os
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from unet import UNet

TILES_DIR = "data/tiles_20m"
EPOCHS = 20
BATCH = 16
LR = 1e-3
SEED = 0


def load_split(name, index):
    ids = index.loc[index["split"] == name, "i"].to_numpy()
    return ids


def batches(ids, tiles, masks, batch, shuffle, augment, device):
    ids = np.random.permutation(ids) if shuffle else ids
    for s in range(0, len(ids), batch):
        b = np.sort(ids[s:s + batch])
        x = torch.from_numpy(tiles[b].astype(np.float32)).unsqueeze(1)
        y = torch.from_numpy(masks[b].astype(np.float32)).unsqueeze(1)
        if augment:  # craters look the same flipped or rotated, so this is free extra data
            k = np.random.randint(4)
            x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))
            if np.random.rand() < 0.5:
                x, y = x.flip(3), y.flip(3)
        yield x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def run_epoch(model, ids, tiles, masks, loss_fn, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total, n = 0.0, 0
    with torch.set_grad_enabled(training):
        for x, y in batches(ids, tiles, masks, BATCH, training, training, device):
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = loss_fn(model(x), y)
            if training:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total += loss.item() * len(x)
            n += len(x)
    return total / n


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Training on", torch.cuda.get_device_name(0) if device == "cuda" else "CPU (slow!)")

    index = pd.read_csv(f"{TILES_DIR}/index.csv")
    tiles = np.load(f"{TILES_DIR}/tiles.npy", mmap_mode="r")
    masks = np.load(f"{TILES_DIR}/masks.npy", mmap_mode="r")
    train_ids, val_ids = load_split("train", index), load_split("val", index)
    print(f"{len(train_ids)} training tiles, {len(val_ids)} validation tiles")

    # Rims cover only a few % of pixels. pos_weight makes missing a rim pixel cost
    # as much as all the easy "not a rim" pixels, so the model can't just say "no" everywhere.
    rim_frac = index.loc[index["split"] == "train", "rim_px"].sum() / (len(train_ids) * 256 * 256)
    pos_weight = torch.tensor([(1 - rim_frac) / rim_frac], device=device)
    print(f"Rim pixels: {rim_frac * 100:.2f}% of training pixels, pos_weight = {pos_weight.item():.1f}")

    model = UNet().to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    # Shrink the learning rate smoothly toward 0 by the end: big steps early, careful steps late.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    os.makedirs("models", exist_ok=True)
    best, log = float("inf"), []
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        train_loss = run_epoch(model, train_ids, tiles, masks, loss_fn, device, optimizer, scaler)
        val_loss = run_epoch(model, val_ids, tiles, masks, loss_fn, device)
        sched.step()
        saved = val_loss < best
        if saved:
            best = val_loss
            torch.save(model.state_dict(), "models/unet_best.pt")
        log.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        pd.DataFrame(log).to_csv("models/train_log.csv", index=False)
        print(f"epoch {epoch:2d}  train {train_loss:.4f}  val {val_loss:.4f}  "
              f"{time.time() - t0:.0f}s {'  <- saved best' if saved else ''}", flush=True)
    print("Done. Best validation loss:", round(best, 4))


if __name__ == "__main__":
    main()
