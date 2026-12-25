"""Fly a lander from lunar orbit down to a landing site, tracking height, speed and fuel.

Run:  python descent_sim.py --area Site01 --site 1
(flies the Apollo 11 lander to one of the landing sites picked by hazard_map.py)

The physics is a point mass moving in a vertical plane around a round Moon:
  - gravity gets weaker with height (GM / r^2)
  - moving sideways fast partly cancels gravity (v^2 / r), which is why an orbit stays up
  - the engine burns fuel at thrust / (Isp * g0), so the lander gets lighter as it goes
RK4 steps those equations forward in time. The guidance steers toward a height and speed
target for each phase, using the same formula Apollo's computer was built around.

Three phases, as on Apollo: braking (kill orbital speed), approach (pitch up, see the site),
landing (slow vertical descent). The gate targets come from NASA's Apollo 11 flight plan. How long
braking takes, the path in between, and the fuel used are what the simulator works out.
"""
import argparse
import os
from dataclasses import dataclass
import numpy as np
import pandas as pd

GM = 4.9048e12       # Moon's gravity strength, m^3/s^2 (same as orbit_speed.py)
R = 1737400.0        # Moon's radius, m
G0 = 9.80665         # converts engine efficiency (Isp) to exhaust speed
FT, LB, LBF = 0.3048, 0.45359237, 4.4482216


@dataclass
class Lander:
    name: str
    mass: float            # kg at engine start
    propellant: float      # kg usable at engine start
    full_thrust: float     # N, fixed full-power setting
    rated_thrust: float    # N, what throttle percentages refer to
    throttle: tuple        # (lowest, highest) throttle setting below full power
    isp: tuple             # ((throttle, seconds), ...)

    def isp_at(self, thrust):
        t, s = zip(*self.isp)
        return np.interp(thrust / self.rated_thrust, t, s)


# Mass: after descent orbit insertion, NASA SP-4029. Engine: Apollo 14 descent engine flight report.
# Propellant: 18,260.5 lb loaded (TN D-6846) minus the 268 lb used by the orbit insertion burn.
APOLLO = Lander("Apollo 11 lunar module", 33401.6 * LB, (18260.5 - 268) * LB, 9802 * LBF, 10500 * LBF,
                (0.10, 0.60), ((0.352, 298.2), (0.572, 303.2), (0.934, 304.1)))

START = {"h": 48814 * FT, "vx": 5560 * FT, "vy": -4 * FT}       # ignition
HIGH_GATE = {"h": 7515 * FT, "vx": 506 * FT, "vy": -145 * FT}
LOW_GATE = {"h": 512 * FT, "vx": 55 * FT, "vy": -16 * FT}
TRIM_S = 26                    # low-power start while the engine lines up
THROTTLE_DOWN_VX = 1456 * FT   # planned switch from full power to 57%
APPROACH_S, LANDING_S = 100, 95
SOFT = {"h": 6.0, "vx": 0.0, "vy": -0.9}     # then hold this speed to the ground


# ---------- physics ----------
def rates(s, thrust, ux, uy, isp):
    """s = height, distance flown over the ground, sideways speed, vertical speed, mass."""
    h, _, vx, vy, m = s
    r = R + SITE_H + h
    return np.array([vy, vx * (R + SITE_H) / r,
                     thrust * ux / m - vx * vy / r,
                     thrust * uy / m - GM / r ** 2 + vx ** 2 / r,
                     -thrust / (isp * G0)])


def rk4(s, dt, *a):
    k1 = rates(s, *a)
    k2 = rates(s + dt / 2 * k1, *a)
    k3 = rates(s + dt / 2 * k2, *a)
    k4 = rates(s + dt * k3, *a)
    return s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def euler(s, dt, *a):
    return s + dt * rates(s, *a)


_regional = {}
SITE_H = 0.0     # landing site height above the Moon's average radius, set in main()


# ---------- guidance ----------
def steer(err_h, vy, vy_goal, t_go, a_goal=0.0):
    """Acceleration that reaches a height and speed at the same moment, t_go seconds from now."""
    return 12 * err_h / t_go ** 2 - 6 * (vy + vy_goal) / t_go + a_goal


def limit(lander, want):
    lo, hi = (lander.rated_thrust * t for t in lander.throttle)
    return np.clip(want, lo, hi)


def fly(lander, dt=0.1, step=rk4, start=START):
    s = np.array([start["h"], 0.0, start["vx"], start["vy"], lander.mass])
    t, phase, t_phase, log = 0.0, "ignition", 0.0, []
    events = [("Engine start", 0.0, *s)]
    empty = lander.mass - lander.propellant
    while s[0] > 0 and t < 2000 and s[4] > empty:
        h, x, vx, vy, m = s
        r = R + SITE_H + h
        fall = GM / r ** 2 - vx ** 2 / r           # what the engine must hold up right now
        if phase == "ignition":
            thrust, ux, uy = 0.1 * lander.rated_thrust, -1.0, 0.0
            if t >= TRIM_S - 1e-9:
                phase, t_phase = "braking", t
                events.append(("Full power", t, *s))
        if phase == "braking":
            slow = vx <= THROTTLE_DOWN_VX
            thrust = 0.57 * lander.rated_thrust if slow else lander.full_thrust
            if slow and not any(e[0] == "Throttle down" for e in events):
                events.append(("Throttle down", t, *s))
            # Time left: fuel burned gets the lander lighter, so use the rocket equation
            ve = lander.isp_at(thrust) * G0
            def burn_time(dv, mass, f):
                return mass * ve / f * (1 - np.exp(-dv / ve))
            if slow:
                t_go = burn_time(vx - HIGH_GATE["vx"], m, thrust)
            else:
                first = burn_time(vx - THROTTLE_DOWN_VX, m, thrust)
                t_go = first + burn_time(THROTTLE_DOWN_VX - HIGH_GATE["vx"], m - first * thrust / ve,
                                         0.57 * lander.rated_thrust)
            t_go = max(1.08 * t_go, 4.0)            # a bit longer: some thrust goes to holding height
            ay = steer(HIGH_GATE["h"] - h, vy, HIGH_GATE["vy"], t_go) + fall
            uy = np.clip(ay * m / thrust, -0.3, 0.9)
            ux = -np.sqrt(1 - uy ** 2)
            if vx <= HIGH_GATE["vx"]:
                phase, t_phase = "approach", t
                events.append(("High gate", t, *s))
        if phase in ("approach", "landing"):
            goal, length = (LOW_GATE, APPROACH_S) if phase == "approach" else (SOFT, LANDING_S)
            t_go = length - (t - t_phase)
            if phase == "approach" and t_go <= 2 or phase == "landing" and t_go <= 3:
                if phase == "approach":
                    events.append(("Low gate", t, *s))
                    phase, t_phase = "landing", t
                    goal, t_go = SOFT, LANDING_S
                else:
                    phase = "touchdown"
            if phase != "touchdown":
                ay = steer(goal["h"] - h, vy, goal["vy"], t_go) + fall
                ax = -2 * (vx - goal["vx"]) / t_go * (1 if vx > goal["vx"] else 0.5)
        if phase == "touchdown":
            ay, ax = fall + (SOFT["vy"] - vy) / 1.5, -vx / 1.5
        if phase in ("approach", "landing", "touchdown"):
            want = m * np.hypot(ax, ay)
            thrust = limit(lander, want)
            ux, uy = ax * m / want, ay * m / want
        isp = lander.isp_at(thrust)
        log.append((t, *s, thrust, np.degrees(np.arctan2(-ux, uy)), phase))
        s = step(s, dt, thrust, ux, uy, isp)
        t += dt
    events.append(("Touchdown" if s[0] <= 0 else "OUT OF FUEL", t, *s))
    path = pd.DataFrame(log, columns=["t", "h", "x", "vx", "vy", "mass", "thrust", "tilt_deg", "phase"])
    ev = pd.DataFrame(events, columns=["event", "t", "h", "x", "vx", "vy", "mass"])
    return path, ev


# ---------- the real ground under the flight path ----------
def track(lat, lon, bearing_deg, dist):
    """Latitude and longitude of points dist meters from the site along a compass bearing."""
    a, b, c = np.radians(lat), np.radians(bearing_deg), np.asarray(dist) / R
    lat2 = np.arcsin(np.sin(a) * np.cos(c) + np.cos(a) * np.sin(c) * np.cos(b))
    dlon = np.arctan2(np.sin(b) * np.sin(c) * np.cos(a), np.cos(c) - np.sin(a) * np.sin(lat2))
    return np.degrees(lat2), (lon + np.degrees(dlon)) % 360


def best_approach(path, lat, lon):
    """Try 72 directions and keep the one that stays highest above the terrain, for its height."""
    import rasterio
    from projection import latlon_to_xy
    if not _regional:                            # slow to read, so keep it for the next landing
        with rasterio.open("data/LDEM_80S_20MPP_ADJ.tiff") as src:
            k = 4                                # 80 m steps are plenty for this
            _regional.update(z=src.read(1, out_shape=(src.height // k, src.width // k)),
                             left=src.bounds.left, top=src.bounds.top, pix=20 * k)
    z, left, top, pix = (_regional[n] for n in ("z", "left", "top", "pix"))
    to_go = path["x"].iloc[-1] - path["x"].to_numpy()
    use = (to_go > 300) & (to_go < 280000)
    out = []
    for bearing in range(0, 360, 5):
        la, lo = track(lat, lon, bearing, to_go[use])
        x, y = latlon_to_xy(la, lo)
        col, row = np.floor((x - left) / pix).astype(int), np.floor((top - y) / pix).astype(int)
        on_map = (row >= 0) & (row < z.shape[0]) & (col >= 0) & (col < z.shape[1])
        ground = np.full(len(x), np.nan)         # off the map we don't know the ground height
        ground[on_map] = z[row[on_map], col[on_map]] - SITE_H
        gap = path["h"].to_numpy()[use] - ground
        i = np.nanargmin(gap)
        out.append((np.nanmin(gap / path["h"].to_numpy()[use]), bearing, gap[i], to_go[use][i], ground))
    best = max(out, key=lambda o: o[0])
    bad = sum(o[2] <= 0 for o in out)
    return best, to_go[use], bad


# ---------- checks ----------
def checks(lander, path, ev):
    """Tests with known answers, so we aren't just trusting the code."""
    # 1. With the engine off in a 100 km circular orbit, nothing should change
    r = R + 100e3
    s = np.array([100e3 - SITE_H, 0, np.sqrt(GM / r), 0.0, lander.mass])
    print(f"Circular orbit speed at 100 km: {s[2]:.1f} m/s (orbit_speed.py says 1633.8)")
    h0 = s[0]
    for _ in range(int(2 * np.pi * r / s[2])):
        s = rk4(s, 1.0, 0.0, 0.0, 1.0, 300.0)
    print(f"Height drift after one full orbit with the engine off: {abs(s[0] - h0):.6f} m")
    # 2. Fuel used should satisfy the rocket equation for the total push delivered
    dt = path["t"].iloc[1]
    dv = (path["thrust"] / path["mass"]).sum() * dt
    isp = path["thrust"].sum() / (path["thrust"] / path["thrust"].map(lander.isp_at)).sum()
    m1 = ev["mass"].iloc[-1]
    print(f"Delta-v: {dv:.0f} m/s added up step by step, {isp * G0 * np.log(lander.mass / m1):.0f} m/s "
          "from the rocket equation")
    # 3. Smaller time steps shouldn't change the answer
    for name, step in (("Euler", euler), ("RK4", rk4)):
        got = [lander.mass - fly(lander, d, step)[1]["mass"].iloc[-1] for d in (1.0, 0.5, 0.1)]
        print(f"{name} fuel used with 1, 0.5 and 0.1 s steps: " + ", ".join(f"{g:.1f}" for g in got) + " kg")
    return dv


def compare(lander, path, ev, dv):
    """Our flight against NASA's Apollo 11 plan (TN D-6846) and the real flight."""
    at = lambda t: path.iloc[(path["t"] - t).abs().argmin()]
    e = ev.set_index("event")
    fuel = (lander.mass - ev["mass"].iloc[-1]) / LB
    rows = [("Height at 2:56 (ft)", at(176).h / FT, 44934), ("Speed at 2:56 (ft/s)", at(176).vx / FT, 4000),
            ("Height at 4:18 (ft)", at(258).h / FT, 39201), ("Speed at 4:18 (ft/s)", at(258).vx / FT, 3065),
            ("Throttle down (s)", e.loc["Throttle down", "t"], 384),
            ("High gate (s)", e.loc["High gate", "t"], 506),
            ("Distance flown (nautical miles)", ev["x"].iloc[-1] / 1852, 260),
            ("Total delta-v (ft/s)", dv / FT, 6827), ("Fuel used (lb)", fuel, 16960.9)]
    t = pd.DataFrame(rows, columns=["check", "simulator", "nasa_plan"])
    t["difference_pct"] = ((t["simulator"] / t["nasa_plan"] - 1) * 100).round(1)
    t["simulator"] = t["simulator"].round(0)
    return t


def clock(t):
    return f"{int(t // 60)}:{int(t % 60):02d}"


def draw(path, ev, to_go, ground, bearing, name, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    left_km = (path["x"].iloc[-1] - path["x"]) / 1000
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))
    a = ax[0, 0]
    a.fill_between(to_go / 1000, ground / 1000, -8, color="0.75", label="Moon surface (NASA map)")
    a.plot(left_km, path["h"] / 1000, color="#1f5fa8", lw=2, label="Lander")
    a.set(xlim=(500, 0), ylim=(-6, 16), xlabel="Distance to landing site (km)",
          ylabel="Height above site (km)", title=f"Whole descent, arriving from bearing {bearing}°")
    b = ax[0, 1]
    b.fill_between(to_go / 1000, ground, -900, color="0.75")
    b.plot(left_km, path["h"], color="#1f5fa8", lw=2)
    b.set(xlim=(12, 0), ylim=(-600, 3500), xlabel="Distance to landing site (km)",
          ylabel="Height above site (m)", title="Last 12 km")
    for e in ev.itertuples():
        km = (path["x"].iloc[-1] - e.x) / 1000
        if e.event in ("Engine start", "Throttle down"):
            a.plot(km, e.h / 1000, "o", color="#b5452c")
            a.annotate(f"{e.event} {clock(e.t)}", (km, e.h / 1000),
                       (6, -18) if km > 100 else (-10, -14), textcoords="offset points",
                       ha="left" if km > 100 else "right")
        if e.event in ("High gate", "Low gate", "Touchdown"):
            b.plot(km, e.h, "o", color="#b5452c")
            b.annotate(f"{e.event} {clock(e.t)}", (km, e.h), 
                       {"High gate": (8, 14), "Low gate": (-14, 26), "Touchdown": (-12, -30)}[e.event],
                       textcoords="offset points", ha="right" if km < 1 else "left")
    a.legend(loc="lower left")
    c = ax[1, 0]
    c.plot(path["t"] / 60, path["vx"], color="#1f5fa8", lw=2, label="Sideways")
    c.plot(path["t"] / 60, -path["vy"], color="#d98a1f", lw=2, label="Downward")
    c.set(xlabel="Minutes since engine start", ylabel="Speed (m/s)", title="Speed")
    c.legend()
    d = ax[1, 1]
    fuel = path["mass"] - (path["mass"].iloc[0] - PROP)
    d.plot(path["t"] / 60, fuel, color="#2f7d5b", lw=2)
    d.set(xlabel="Minutes since engine start", ylabel="Fuel left (kg)", title="Fuel", ylim=(0, None))
    for q in ax.flat:
        q.grid(alpha=0.25)
    fig.suptitle(name, fontsize=14)
    plt.tight_layout()
    plt.savefig(out, dpi=85)
    print("Saved", out)
    plt.close(fig)


def apollo_check():
    """Fly Apollo 11's own landing and compare with NASA's plan."""
    global SITE_H
    SITE_H = 0.0
    print("== Checking against Apollo 11 ==")
    path, ev = fly(APOLLO)
    dv = checks(APOLLO, path, ev)
    table = compare(APOLLO, path, ev, dv)
    print(table.to_string(index=False))
    table.to_csv("results/apollo_check.csv", index=False)


def blocked_directions(lat, lon, elevation_m, lander=APOLLO):
    """How many of the 72 directions would fly into terrain on the way to this spot."""
    global SITE_H
    SITE_H = float(elevation_m)
    path, _ = fly(lander)
    return best_approach(path, lat, lon)[2]


def land(area, n, lander=APOLLO, plot=True):
    """Fly to landing site n of an area. Returns everything the 3D viewer needs."""
    global SITE_H, PROP
    site = pd.read_csv(area.sites).set_index("site").loc[n]
    PROP = lander.propellant
    print(f"\n== {area.id} site {n}: {-site.lat:.4f} S, {site.lon_east:.3f} E ==")
    SITE_H = float(site.elevation_m)
    path, ev = fly(lander)
    show = ev.assign(time=ev["t"].map(clock), fuel_left_kg=ev["mass"] - (lander.mass - PROP),
                     km_to_go=(ev["x"].iloc[-1] - ev["x"]) / 1000)
    print(show[["event", "time", "h", "km_to_go", "vx", "vy", "fuel_left_kg"]].round(1).to_string(index=False))
    left = show["fuel_left_kg"].iloc[-1]
    hover = left / (ev["mass"].iloc[-1] * GM / (R + SITE_H) ** 2 / (lander.isp_at(ev["mass"].iloc[-1] * 1.62) * G0))
    print(f"Fuel left at touchdown: {left:.0f} kg, about {hover:.0f} s of hovering")
    (ratio, bearing, gap, where, ground), to_go, bad = best_approach(path, site.lat, site.lon_east)
    print(f"Best direction to arrive from: bearing {bearing} deg. Tightest spot: {gap:.0f} m above the ground, "
          f"{where / 1000:.1f} km out. {bad} of 72 directions would hit terrain.")
    path.round(3).iloc[::10].to_csv(area.descent_csv(n), index=False)
    if plot:
        draw(path, ev, to_go, ground, bearing, f"{lander.name} to {area.name}, site {n}",
             f"figures/{area.label} - Descent to Site {n}.png")
    return {"path": path, "events": show, "bearing": bearing, "hover_s": hover, "min_gap_m": gap,
            "bad_directions": bad, "site": site}


def main():
    from areas import Area
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="Site01")
    ap.add_argument("--site", type=int, default=1, help="which of the area's ranked landing sites")
    args = ap.parse_args()
    apollo_check()
    land(Area(args.area), args.site)


if __name__ == "__main__":
    main()
