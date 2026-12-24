import numpy as np

R = 1737400  # Moon radius in meters (same sphere NASA's maps use)


def latlon_to_xy(lat, lon):
    """Polar stereographic (south pole): latitude/longitude in degrees -> x/y in meters."""
    psi = 90 + lat                     # angle from the south pole
    psi_rad = np.radians(psi)
    rho = 2 * R * np.tan(psi_rad / 2)  # distance from the pole on the flat map
    lon_rad = np.radians(lon)
    x = rho * np.sin(lon_rad)
    y = rho * np.cos(lon_rad)
    return x, y


def xy_to_latlon(x, y):
    """The reverse: x/y in meters -> latitude/longitude in degrees (longitude 0-360 east)."""
    rho = np.sqrt(x**2 + y**2)
    psi = np.degrees(2 * np.arctan(rho / (2 * R)))
    lat = psi - 90
    lon = np.degrees(np.arctan2(x, y)) % 360
    return lat, lon


if __name__ == "__main__":
    print(latlon_to_xy(-90, 0))    # about (0, 0)
    print(latlon_to_xy(-89, 0))    # about (0, 30324)
    print(latlon_to_xy(-89, 90))   # about (30324, 0)
    print(xy_to_latlon(*latlon_to_xy(-85.3, 212.7)))  # should give back (-85.3, 212.7)
