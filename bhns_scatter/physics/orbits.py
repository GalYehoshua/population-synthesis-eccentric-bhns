"""Orbital geometry helpers."""

import numpy as np


def mutual_inclination(i1, lan1, i2, lan2):
    """Mutual inclination (rad) of two orbits given inclinations and longitudes of ascending node."""
    cos_i = np.cos(i1) * np.cos(i2) + np.sin(i1) * np.sin(i2) * np.cos(lan1 - lan2)
    return float(np.arccos(np.clip(cos_i, -1.0, 1.0)))
