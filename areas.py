"""Where each landing area's map and results live.

An area is named after its map file: data/Site04_final_adj_5mpp_surf.tif is area "Site04".
Any 5 m south pole surface map from https://pgda.gsfc.nasa.gov/products/78 works.
"""
import glob
import os
import re
import rasterio
from projection import R

NAMES = {
    "Site01": "Connecting Ridge", "Site04": "Shackleton Rim", "Site06": "Nobile Rim 1",
    "Site07": "Peak near Shackleton", "Site11": "de Gerlache Rim", "Site20": "Leibnitz Beta Plateau",
    "Site20v2": "Leibnitz Beta Plateau v2", "Site23": "Malapert Massif", "Site42": "de Gerlache-Kocher Massif",
    "Haworth": "Haworth", "Shoemaker": "Shoemaker", "DM1": "Amundsen Rim", "DM2": "Nobile Rim 2",
    "SL2": "de Gerlache Rim 2", "SL3": "Connecting Ridge Extension", "NPA": "Cabeus Exterior Wall 1",
    "NPB": "Amundsen 1", "NPC": "Idel'son L Crater 1", "NPD": "Malapert Crater 1",
    "LM1": "Shackleton Rim B", "LM2": "Shoemaker Rim A", "LM3": "Shoemaker Rim B", "LM4": "Shoemaker Rim C",
    "LM5": "Shoemaker Rim D", "LM6": "Shoemaker Rim E", "LM7": "Faustini Rim A", "LM8": "Shoemaker Rim F",
}


class Area:
    def __init__(self, key):
        """key is an area name (Site04) or the path to its map."""
        if key.lower().endswith((".tif", ".tiff")):
            self.dem = key
            self.id = re.split(r"_(final|adj|5mpp|surf)", os.path.basename(key), maxsplit=1)[0]
        else:
            found = [f for f in maps() if Area(f).id.lower() == key.lower()]
            if not found:
                raise SystemExit(f"No surface map for {key} in data/. Found: {', '.join(all_areas())}")
            self.dem, self.id = found[0], Area(found[0]).id
        self.name = NAMES.get(self.id, self.id)
        low, label = self.id.lower(), re.sub(r"^Site(?=\d)", "Site ", self.id)
        self.label = label
        self.craters = f"results/{low}_craters.csv"
        self.sites = f"results/{low}_landing_sites.csv"
        self.figure = f"figures/{label} - Hazard Map.png"

    def descent_csv(self, n):
        return f"results/{self.id.lower()}_descent_{n}.csv"

    def check(self):
        """Stop early with a clear message if the map isn't the kind this code understands."""
        with rasterio.open(self.dem) as src:
            text = src.crs.to_wkt() if src.crs else ""
            ok = "Stereographic" in text and str(int(R)) in text and -90 in re_numbers(text)
            if not ok:
                raise SystemExit(f"{self.dem} isn't a lunar south polar stereographic map.")
            if abs(src.res[0] - 5) > 0.01 or abs(src.res[1] - 5) > 0.01:
                raise SystemExit(f"{self.dem} has {src.res[0]} m pixels. This code needs 5 m.")


def re_numbers(text):
    return {float(n) for n in re.findall(r"-?\d+\.?\d*", text)}


def maps():
    return sorted(glob.glob("data/*_surf.tif"))


def all_areas():
    return [Area(f).id for f in maps()]
