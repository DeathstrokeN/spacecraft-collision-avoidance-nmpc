from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np

def load_config(path="configs/default_config.json"):
    return json.loads(Path(path).read_text())

class RelativeOrbitalDynamics:
    def __init__(self, cfg):
        self.mu = cfg["mu"]
        self.Rc = cfg["Rc"]
        self.n = math.sqrt(self.mu / self.Rc**3)
        self.Isp = cfg["Isp"]
        self.g0 = cfg["g0"]
        self.dt = cfg["dt"]

    def f(self, x, u):
        rx, ry, vx, vy, m = x
        ux, uy = u
        r = math.sqrt((self.Rc + rx)**2 + ry**2)
        ax = 2.0 * self.n * vy + self.n**2 * (self.Rc + rx) - self.mu * (self.Rc + rx) / r**3 + ux / max(m, 1.0)
        ay = -2.0 * self.n * vx + self.n**2 * ry - self.mu * ry / r**3 + uy / max(m, 1.0)
        mdot = -math.sqrt(ux * ux + uy * uy) / (self.Isp * self.g0)
        return np.array([vx, vy, ax, ay, mdot], dtype=float)

    def step(self, x, u):
        dt = self.dt
        f = lambda s: self.f(s, u)
        k1 = f(x)
        k2 = f(x + 0.5 * dt * k1)
        k3 = f(x + 0.5 * dt * k2)
        k4 = f(x + dt * k3)
        return x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    def rollout(self, x0, U):
        X = np.zeros((len(U) + 1, len(x0)))
        X[0] = x0
        x = x0.copy()
        for i, u in enumerate(U):
            x = self.step(x, u)
            X[i + 1] = x
        return X
