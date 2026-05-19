from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from .scenario import debris_position

class SpacecraftNMPC:
    def __init__(self, dyn, cfg):
        self.dyn = dyn
        self.N = cfg["horizon"]
        self.dt = cfg["dt"]
        self.u_max = cfg["u_max"]
        self.target = np.array(cfg["target_state"], dtype=float)
        self.Q = np.diag(cfg["Q_diag"])
        self.R = np.diag(cfg["R_diag"])
        self.Rd = np.diag(cfg["Rd_diag"])
        self.terminal_weight = cfg["terminal_weight"]
        self.koz_a = cfg["koz_a"]
        self.koz_b = cfg["koz_b"]
        self.debris_safe_radius = cfg["debris_safe_radius"]
        self.dry_mass = cfg["dry_mass"]

    def cost(self, Uvec, x0, t0, u_prev):
        U = Uvec.reshape(self.N, 2)
        X = self.dyn.rollout(x0, U)
        J = 0.0
        up = u_prev
        for k in range(self.N):
            e = X[k] - self.target
            uk = U[k]
            du = uk - up
            J += e @ self.Q @ e + uk @ self.R @ uk + du @ self.Rd @ du
            up = uk
        eN = X[-1] - self.target
        J += eN @ (self.terminal_weight * self.Q) @ eN
        return float(J)

    def constraints(self, x0, t0, Uvec):
        U = Uvec.reshape(self.N, 2)
        X = self.dyn.rollout(x0, U)
        vals = np.zeros(3 * self.N)
        idx = 0
        for k in range(1, self.N + 1):
            x = X[k]
            vals[idx] = (x[0] / self.koz_a)**2 + (x[1] / self.koz_b)**2 - 1.0
            idx += 1
            dp = debris_position(t0 + (k - 1) * self.dt)
            vals[idx] = (x[0] - dp[0])**2 + (x[1] - dp[1])**2 - self.debris_safe_radius**2
            idx += 1
            vals[idx] = x[4] - self.dry_mass
            idx += 1
        return vals

    def solve(self, x0, t0, u_prev, U0=None):
        if U0 is None:
            U0 = np.zeros((self.N, 2))
        res = minimize(
            self.cost,
            U0.ravel(),
            args=(x0, t0, u_prev),
            method="SLSQP",
            bounds=[(-self.u_max, self.u_max)] * (2 * self.N),
            constraints=[{"type": "ineq", "fun": lambda Uvec: self.constraints(x0, t0, Uvec)}],
            options={"maxiter": 50, "ftol": 2e-3, "disp": False},
        )
        U = res.x.reshape(self.N, 2)
        return res, U
