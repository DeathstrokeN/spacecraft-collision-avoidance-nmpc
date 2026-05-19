from __future__ import annotations
import numpy as np

def debris_position(t):
    return np.array([-90.0 + 0.8 * t, 15.0 - 0.55 * t], dtype=float)
