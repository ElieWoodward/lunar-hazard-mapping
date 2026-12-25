"""Add landing areas to the project: find craters, map the hazards, rank sites, fly the descents,
and put them on the 3D page.

Run:  python add_site.py Site04 Site23      (areas whose _surf.tif map is in data/)
      python add_site.py --all              (every map in data/ that isn't done yet)
      python add_site.py --all --craters-only   (just the GPU part)
"""
import argparse
import os
import time
import traceback
from areas import Area, all_areas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("areas", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--craters-only", action="store_true")
    ap.add_argument("--redetect", action="store_true")
    args = ap.parse_args()
    todo = [Area(a) for a in args.areas]
    if args.all:
        todo = [a for a in map(Area, all_areas()) if args.redetect or not os.path.exists(a.sites)]
    if not todo:
        raise SystemExit(f"Nothing to do. Maps in data/: {', '.join(all_areas())}")
    import hazard_map
    failed = []
    for i, area in enumerate(todo, 1):
        t0 = time.time()
        print(f"\n######## {i} of {len(todo)}: {area.id} ########", flush=True)
        try:
            if args.craters_only and os.path.exists(area.craters) and not args.redetect:
                print("Craters already found.")
                continue
            if args.craters_only or args.redetect:
                hazard_map.run(area, args.redetect)
            if not args.craters_only:
                import export_viewer
                export_viewer.add(area)
        except (Exception, SystemExit) as e:       # one bad map shouldn't stop the rest
            traceback.print_exc()
            failed.append(f"{area.id} ({e})")
        print(f"{area.id} took {(time.time() - t0) / 60:.1f} minutes", flush=True)
    print("\nALL DONE.", f"Failed: {'; '.join(failed)}" if failed else "No failures.")


if __name__ == "__main__":
    main()
