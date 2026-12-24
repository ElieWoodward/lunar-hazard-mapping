"""A small U-Net: shrinks the tile down to find big patterns, then grows it back to pixel size.

Padding uses 'reflect' (mirror the edge) instead of zeros, so tile borders don't look
like fake cliffs. That was the white-border problem in fake_craters.py.

With features=True the network also gets slope and local relief, worked out from the height
tile. Craters are much easier to see in those than in raw height.
"""
import torch
import torch.nn.functional as F
from torch import nn


def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, padding_mode="reflect"),
        nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, padding_mode="reflect"),
        nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


def standardize(x):
    return (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + 1e-6)


class UNet(nn.Module):
    def __init__(self, base=16, features=False):
        super().__init__()
        self.config = {"base": base, "features": features}
        t = torch.arange(-50, 51, dtype=torch.float32)
        g = torch.exp(-t ** 2 / (2 * 25 ** 2))  # 25 px blur = 500 m on the 20 m map
        self.register_buffer("blur", g / g.sum(), persistent=False)
        c = [base, base * 2, base * 4, base * 8]
        self.down1, self.down2, self.down3 = block(3 if features else 1, c[0]), block(c[0], c[1]), block(c[1], c[2])
        self.bottom = block(c[2], c[3])
        self.pool = nn.MaxPool2d(2)
        self.up3, self.dec3 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2), block(c[3], c[2])
        self.up2, self.dec2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2), block(c[2], c[1])
        self.up1, self.dec1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2), block(c[1], c[0])
        self.out = nn.Conv2d(c[0], 1, 1)

    def add_features(self, z):
        """Height -> height, slope, local relief (height minus a blurred copy)."""
        with torch.autocast(z.device.type, enabled=False):
            z = z.float()
            p = F.pad(z, (1, 1, 1, 1), mode="replicate")
            slope = torch.hypot(p[:, :, 1:-1, 2:] - p[:, :, 1:-1, :-2],
                                p[:, :, 2:, 1:-1] - p[:, :, :-2, 1:-1])
            q = F.pad(z, (50, 50, 50, 50), mode="reflect")
            q = F.conv2d(F.conv2d(q, self.blur.view(1, 1, 1, -1)), self.blur.view(1, 1, -1, 1))
            return torch.cat([z, standardize(slope), standardize(z - q)], 1)

    def forward(self, x):
        if self.config["features"]:
            x = self.add_features(x)
        d1 = self.down1(x)                     # 256 x 256
        d2 = self.down2(self.pool(d1))         # 128
        d3 = self.down3(self.pool(d2))         # 64
        b = self.bottom(self.pool(d3))         # 32
        u3 = self.dec3(torch.cat([self.up3(b), d3], 1))
        u2 = self.dec2(torch.cat([self.up2(u3), d2], 1))
        u1 = self.dec1(torch.cat([self.up1(u2), d1], 1))
        return self.out(u1)                    # one score per pixel: rim or not
