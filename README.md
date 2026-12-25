# lunar-hazard-mapping

Finds safe landing sites at the lunar south pole using NASA elevation data.

**[Open the 3D viewer](https://eliewoodward.github.io/lunar-hazard-mapping/)** to explore 26 landing areas and watch simulated descents in your browser.

![Best landing spot, Site01](<figures/Site 01 - Best Landing Spot.png>)

## What it does:
Landers, such as those SpaceX is building(Starships), need a large flat area, under 10 degrees, to land on. What the code I've written so far does, is it calculates the slope of the surrounding ground, finds where a landing zone fits, based on pixels being dubbed as "safe" or "unsafe", and then picks a pixel that is the furthest from all hazards, or "unsafe" pixels, making it the largest "safe" landing area on the map. 

## How it works:
The code works by first grabbing the elevation from a NASA .tif file and computing the slope using central differences. It marks all computed slopes under 10 degrees as safe pixels, doing it with all surrounding it, then uses erosion to detect different safe regions depending on radius, the uses the "safe" and "unsafe" computed pixels and distance transform to find the pixel furthest from any unsafe pixels, and marks it as the best landing zone. 

## Results

### Study area
Site01 (Connecting Ridge) covers 16 km × 16 km near Shackleton crater
(3200 × 3200 pixels at 5 m per pixel). Elevation ranges from −523.2 m
to 1959.5 m, a span of about 2.5 km.

### Slope validation
I computed slope from the elevation map using central differences and compared it to NASA's published slope map pixel by pixel. The average difference is 0.00067°. Excluding the one-pixel border, the largest difference is 0.011°. On the border the largest difference is 25.9°, because central differences need a neighbor on both sides and edge pixels only have one. The code treats edge pixels as unsafe for this reason.

### Landable area by zone size
A pixel counts as landable when every pixel within a circular landing
zone around it has a slope under 10°.

Under 10° slope (single pixel): 36.37% of the site.

| Zone width | Landable area |
|---|---|
| 20 m | 25.20% |
| 50 m | 14.11% |
| 100 m | 5.94% |
| 200 m | 1.11% |
| 400 m | 0.02% |

Landable area shrinks faster as the zone grows. About 42% of the landable area survives going from 50 m to 100 m, 19% from 100 m to 200 m, and only 2% from 200 m to 400 m. The largest flat patches at this site are a few hundred meters across.

### Best landing site by slope alone
Using slope alone, the safest point is 10.085 km across and 2.940 km down from the top-left corner of the tile, in the upper flat region of the map. The nearest slope steeper than 10° is about 267 m away.

![Best landing spot, Site01](<figures/Site 01 - Best Landing Spot.png>)

### Crater detection (classical baseline)
The detector finds craters as local depressions in the elevation map.
It subtracts a blurred copy of the map (500 m Gaussian blur) to remove
large-scale terrain, marks pixels more than 10 m below their
surroundings, groups touching pixels into blobs, and keeps blobs that
are at least 20 m across, round, and not cut off by the 1 km border.
This turned 555 candidate depressions into 108 detections.

I evaluated it against the 18 Robbins catalog craters inside the
evaluated area. A catalog crater counts as found only if a detection's
center is within a quarter of its diameter and the detection is between
half and double its size. An earlier, looser rule (any detection inside
the crater) gave 77.8% recall, but a density check showed large craters
were getting credit for unrelated small detections by chance.

Recall: 27.8% (5 of 18). By size, the detector found 4 of 6 craters
2 km or smaller and 1 of 12 craters larger than 2 km.

| Depth threshold | Candidates | Detections | Recall |
|---|---|---|---|
| -5 m | 590 | 125 | 22.2% |
| -10 m | 555 | 108 | 27.8% |
| -15 m | 530 | 110 | 27.8% |
| -20 m | 402 | 88 | 22.2% |

Changing the threshold moved recall by one crater, so the threshold is
not the limiting factor. For 9 of the 13 missed craters, no detection
was anywhere near the center. For the other 4, the only nearby
detections were small craters 30 to 100 m wide sitting inside the larger
crater. On this one site it looked like the method fails above about 2 km, but
that was a small-sample effect: on a much larger area it finds about 25%
of craters at every size (see the next section). Many detections are sub-kilometer
craters that the catalog does not include, so precision can't be
measured against the catalog and needs hand-labeled data.

![Classical detections vs catalog craters](<figures/Site 01 - Detected (cyan) vs Catalog (red).png>)

### Crater detection (machine learning)
A U-Net (a neural network that labels an image pixel by pixel) learned to mark crater rims on NASA's 20 m/pixel south pole map, using rims drawn from the Robbins catalog as the answer key. A second step slides rings of different sizes over the rim map and keeps the ones that fit.

Training used 10,000+ tiles. Longitudes 0-60° were kept for the final test and 60-90° for choosing settings, and tiles touching Site01 were left out too.

Both detectors were scored on the same test area with the same strict matching rule as above:

| Detector | Recall (of 1,019 catalog craters) | Precision |
|---|---|---|
| Classical | 24.9% | 72.2% |
| First U-Net | 50.0% | 60.9% |
| Three U-Nets averaged (final) | 49.8% | 74.3% |

Precision here is the share of detections 1 km or wider that match a catalog crater. The catalog misses some real craters, so true precision may be higher. Moving the detections to random positions drops recall to about 2%, so the matches aren't chance.

| Crater width | Classical recall | Final U-Net recall |
|---|---|---|
| 1-2 km | 25.1% | 39.9% |
| 2-3 km | 25.8% | 54.9% |
| 3-5 km | 22.5% | 69.0% |
| 5-12 km | 25.0% | 82.7% |

On Site01 the final detector found 9 of the 18 catalog craters, against 5 for the classical one.

I tested four changes to the first U-Net, one at a time, on the validation area. Adding slope and relief inputs didn't help. A bigger network and zoomed-out training maps each helped a little. A more balanced loss gave far fewer false detections, and averaging it with two of the other networks worked best.

![U-Net detections vs catalog, Site01](<figures/Site 01 - UNet vs Catalog.png>)

### Small craters
The catalog is only complete above about 1-2 km, but much smaller craters can still stop a landing. To train on those, 775 craters on Site01, about 50 to 780 m wide, were labeled. A geometric search found round dips, then Claude (an AI) reviewed the 890 clearest by eye and marked 105 as unsure. Unsure dips are ignored in training and scoring.

Two of the networks then practiced on the west side of Site01 (0-6.25 km). The next strip (6.25-8 km) set the score cutoff, and the east half (8-16 km) was used only for scoring:

| East half of Site01, craters 80-700 m | Recall (of 348 labeled craters) | Precision |
|---|---|---|
| Before small-crater practice | 53.4% | 71.2% |
| After | 87.4% | 85.9% |

| Crater width | Recall before | Recall after |
|---|---|---|
| 80-120 m | 66% | 66% |
| 120-200 m | 52% | 95% |
| 200-350 m | 62% | 92% |
| 350-700 m | 79% | 97% |

These numbers measure agreement with AI-reviewed labels, not independent ground truth, and craters the geometric search missed aren't counted. Of the 543 detections in the test half, 188 matched "unsure" dips and were left out of the precision score.

![Small-crater detections before and after](<figures/Site 01 - Small Crater Detections.png>)

![Small-crater labels, Site01](<figures/Site 01 - Small Crater Labels.png>)

### Hazard map and landing sites
`hazard_map.py` combines slope with 1,153 detected craters, then scores every place a 100 m wide landing zone fits.

Nothing can land on slopes of 10° or more, or anywhere in a steep crater under 1 km wide (average wall over 10°). Wider steep craters are allowed where the floor is flat enough, but they add risk.

The risk score runs from 0 (best) to 100: ground slope (up to 40), distance to blocked ground (30), craters in the zone (20), and bumpiness (10). Under 25 is Low and 25 to 50 is Medium.

| Site | Risk | Latitude | Longitude (east) | Average slope | Distance to blocked ground |
|---|---|---|---|---|---|
| 1 | 8.4 (Low) | -89.6293° | 232.628° | 1.3° | 225 m |
| 2 | 12.7 (Low) | -89.5661° | 244.677° | 2.0° | 200 m |
| 3 | 13.3 (Low) | -89.4668° | 202.214° | 1.7° | 185 m |
| 4 | 16.1 (Low) | -89.4525° | 236.772° | 2.6° | 188 m |
| 5 | 19.7 (Low) | -89.4522° | 213.559° | 1.4° | 136 m |

Sites have to be at least 3 km apart. With the first limit of 1 km, the five picks often landed on the same patch of ground, which isn't much of a choice.

Site 1 is about 120 m from the slope-only pick, which scores 22.8. The safest spot inside a big steep crater scores 39.3 (Medium). A 100 m zone fits on 5.84% of the map.

The weights are a judgment call, so the score is for comparing sites and isn't a chance of failure. Site 1 still came first in all 200 tests where each weight was randomly changed by up to double or half.

![Hazard map and top landing sites](<figures/Site 01 - Hazard Map.png>)

### Powered descent simulation
`descent_sim.py` flies a lander from 15 km up in lunar orbit down to a chosen site. It treats the lander as a point moving in a vertical plane around a round Moon, with gravity, thrust and fuel burn stepped forward in time using RK4.

I checked it by flying the Apollo 11 lunar module and comparing with NASA's flight plan:

| Check | Simulator | NASA plan | Difference |
|---|---|---|---|
| Height at 2:56 | 44,777 ft | 44,934 ft | -0.3% |
| Speed at 2:56 | 4,011 ft/s | 4,000 ft/s | +0.3% |
| Height at 4:18 | 38,667 ft | 39,201 ft | -1.4% |
| Speed at 4:18 | 3,086 ft/s | 3,065 ft/s | +0.7% |
| Throttle down | 387 s | 384 s | +0.7% |
| High gate | 512 s | 506 s | +1.1% |
| Distance flown | 260 nmi | 260 nmi | +0.2% |
| Total delta-v | 6,762 ft/s | 6,827 ft/s | -0.9% |
| Fuel used | 16,709 lb | 16,961 lb | -1.5% |

The starting orbit, engine data, and the height and speed targets at the two "gates" are NASA's numbers. The times, path between gates, distance, and fuel are the simulator's own results. On the real flight, throttle down came at 386 s.

Other checks: a circular orbit with the engine off stays at the same height for a full lap, the fuel used agrees with the rocket equation within 0.1%, and changing the time step from 1 s to 0.1 s changes RK4's fuel use by less than 1 kg.

At landing site 1, the Apollo lander touches down after 11:51 at 0.9 m/s with 583 kg of fuel left, enough to hover for about 139 s. Checked against NASA's elevation map, none of 72 possible arrival directions hits terrain.

![Descent to site 1](<figures/Site 01 - Descent to Site 1.png>)

### More landing areas
The same code runs on any 5 m map in NASA's south pole collection, and 26 of them are done. Best site risk ranges from 0.9 to 13.5, and every area has five sites, all Low risk except one Medium at Shackleton Rim. The scores don't include sunlight, so a low score doesn't mean a good place for a solar-powered base. The first two new ones:

| Area | Best risk | Latitude | Longitude (east) | Craters found |
|---|---|---|---|---|
| Shackleton Rim (Site04) | 9.6 (Low) | -89.6313° | 229.861° | 460 |
| Malapert Massif (Site23) | 13.5 (Low) | -86.3133° | 0.037° | 1,229 |

Shackleton Rim overlaps Site01 on a strip of about 5 by 10 km, so the crater detector saw that ground twice, in two separate runs. Of the craters 150 m or wider, 109 of Site01's 110 turned up in the Site04 run, and 105 of Site04's 106 turned up in the Site01 run. For craters 40-80 m wide only about two thirds matched. This checks that the detector is consistent, not that it is correct.

At Shackleton Rim, two of the best-scoring spots were on the floor of Shackleton crater, more than 3 km below the rim. All 72 arrival directions flew into the crater wall. Spots like that are now ruled out, and the ranking moves on to the next one. A steeper descent path might reach them, but the simulator doesn't try one.

### 3D viewer
`docs/` is a web page for exploring the results. Pick a landing area, see how each of its five sites was scored, and watch the simulated descent over the real terrain. Mission control view adds the hazard colors, crater circles and flight graphs. A blue line marks the edge of the selected area, and a small map shows where all 26 areas are around the south pole.

The terrain isn't stretched. The Sun is set 9° above the horizon, higher than it ever gets at the pole, and its direction is chosen to light the landing sites.

## Limitations
- The viewer's lander is a simple shape for scale, not a detailed model.
- The descent simulation is a perfect flight: no navigation errors, sensor noise, or steering delays, and all the fuel counts as usable. A real mission would need more margin.
- Boulders and other hazards under roughly 50 m don't show up in 5 m data.
- Craters under about 80 m haven't been scored, and a third of those between 80 and 120 m are missed.
- Small-crater detection has only been tested on one half of one site, against AI-reviewed labels.
- The risk score doesn't include sunlight, boulders, or radio contact with Earth.
- The crater detector misses about 60% of catalog craters between 1 and 2 km on the 20 m map.
- Map edges are excluded.

## Data
Elevation and slope maps come from NASA Goddard's Planetary Geodesy
Data Archive (PGDA), "South Pole Landing Site LOLA DEMs":
https://pgda.gsfc.nasa.gov/products/78
Crater catalog: Robbins Lunar Crater Database (USGS Astrogeology),

Files used (Site01: Connecting ridge):
- `Site01_final_adj_5mpp_surf.tif` - surface elevation (m)
- `Site01_final_adj_5mpp_slp.tif` - slope (degrees), used to validate my slope calculation
- `lunar_crater_database_robbins_2018.csv`

Training map for the U-Net, from PGDA "A New View of the Lunar South Pole from LOLA" (https://pgda.gsfc.nasa.gov/products/90):
- `LDEM_80S_20MPP_ADJ.tiff` - surface elevation at 20 m/pixel, 80°S to the pole (2.7 GB)

Both Site01 .tif's are 5 m/pixel GeoTIFFs in south polar stereographic coordinates, derived from Lunar Orbiter Laser Altimeter (LOLA) data aboard NASA's Lunar Reconnaissance Orbiter.

Citation:
Barker, M. K., et al. (2021). Improved LOLA elevation maps for south pole landing sites: Error estimates and their impact on illumination conditions. Planetary and Space Science, 203, 105119. https://doi.org/10.1016/j.pss.2020.105119

Robbins, S. J. (2019). A new global database of lunar impact craters (>1–2 km): 1. Crater locations and sizes, comparisons with published
databases, and global analysis. Journal of Geophysical Research:
Planets, 124, 871–892. https://doi.org/10.1029/2018JE005592

Apollo 11 data for the descent check:
- Flight plan: Bennett, F. V. (1972). Apollo Experience Report: Mission Planning for Lunar Module Descent and Ascent. NASA TN D-6846.
- Lander mass: NASA SP-4029, Apollo by the Numbers, Selected Mission Weights.
- Engine thrust and efficiency: Apollo 14 Mission Report, Supplement 5, Descent Propulsion System Final Flight Evaluation.
- Actual throttle-down time: Apollo 11 Mission Report, NASA SP-238.

## How to run
1. Install Python 3 and the required packages:
```
   python -m pip install -r requirements.txt
```
2. Download the files listed under Data and place them in
   a `data/` folder in the project root.
3. Run:
```
   python find_landing_site.py
```
   This prints the safe-area percentages and the best landing site, and opens a map of distance to the nearest hazard.
4. Run the classical crater detector:
```
   python crater_detect.py
```
   This prints a threshold sweep, recall against the catalog, and the
   reason for each missed crater, saves `detected_craters.csv`, and shows
   detections over the slope map.
5. Train the U-Nets. This needs an NVIDIA GPU and PyTorch installed with CUDA (pytorch.org/get-started/locally). On an RTX 3060, training took about 15 minutes for the first network and 2 hours for the experiments:
```
   python prepare_tiles.py
   python train_unet.py
   python overnight.py
```
6. Score the final detector against the classical one:
```
   python evaluate_ml.py
```
7. Teach the networks small craters:
```
   python small_craters.py
```
8. Build the hazard map and rank landing sites. The first run finds all the craters, which needs the GPU:
```
   python hazard_map.py
```
9. Fly the descent to a landing site (no GPU needed). Use `--site 2` and so on for the others:
```
   python descent_sim.py
```
10. Add another landing area. Put its `_surf.tif` map from https://pgda.gsfc.nasa.gov/products/78 in `data/`, then find its craters (needs the GPU), rank its sites, fly the descents and add it to the 3D viewer with one command. `--all` does every map in `data/` that isn't done yet:
```
   python add_site.py Site04
```
11. Open the 3D viewer in your browser:
```
   python view.py
```

## Roadmap
- Check a sample of the small-crater labels by hand
- Fly a Starship-type lander in the descent simulation, with its unknown numbers labeled as guesses
- Test landings with navigation and engine errors added
- Script to download the required data automatically

## Use of AI
I am using lots of AI for this project, Claude mainly. I am a very interested person, who wants to know all about this subject, and yet currently has very little knowledge. I am a fast and capable learner, and am at the very least taking notes on and understanding the code Claude writes for me as we go through the development process. For the terrain, landing site, and classical detector work, I went through it line by line, with Claude's explanation if necessary, understanding what each line does, and why it's there. I also did most of the math for those parts by hand, even though Claude just could, because I'm in Calculus II, and want to use what I've learned.

The machine learning phase works differently. Claude writes the code and runs the tests, I run the training on my GPU, and I decide what to try next. Claude also reviewed the small-crater labels, and helps write this README and the dev log.
