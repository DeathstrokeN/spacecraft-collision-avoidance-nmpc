from __future__ import annotations
import json
from pathlib import Path
import numpy as np

from .dynamics import load_config, RelativeOrbitalDynamics
from .nmpc import SpacecraftNMPC
from .scenario import debris_position

def run_simulation():
    cfg = load_config()
    dyn = RelativeOrbitalDynamics(cfg)
    ctl = SpacecraftNMPC(dyn, cfg)

    x = np.array(cfg["initial_state"], dtype=float)
    u_prev = np.zeros(2)
    U0 = np.zeros((cfg["horizon"], 2))

    states = [x.copy()]
    inputs = []
    horizons = []
    solve_info = []

    for k in range(cfg["sim_steps"]):
        t0 = k * cfg["dt"]
        res, U = ctl.solve(x, t0, u_prev, U0)
        Xpred = dyn.rollout(x, U)
        horizons.append(Xpred[:, :2].copy())

        uk = U[0]
        inputs.append(uk.copy())
        solve_info.append({"step": k, "success": bool(res.success), "iterations": int(res.nit), "objective": float(res.fun)})

        x = dyn.step(x, uk)
        states.append(x.copy())

        u_prev = uk
        U0 = np.vstack([U[1:], U[-1]])

    states = np.array(states)
    inputs = np.array(inputs)

    min_debris_distance = float(min(np.linalg.norm(states[i, :2] - debris_position(i * cfg["dt"])) for i in range(len(inputs))))
    fuel_used = float(states[0, 4] - states[-1, 4])
    terminal_position_error = float(np.linalg.norm(states[-1, :2] - np.array(cfg["target_state"][:2])))
    max_thrust = float(np.max(np.linalg.norm(inputs, axis=1)))
    avg_solver_iterations = float(np.mean([s["iterations"] for s in solve_info]))

    metrics = {
        "min_debris_distance_m": min_debris_distance,
        "fuel_used_kg": fuel_used,
        "terminal_position_error_m": terminal_position_error,
        "max_thrust_N": max_thrust,
        "average_solver_iterations": avg_solver_iterations,
    }

    return {
        "config": cfg,
        "states": states,
        "inputs": inputs,
        "horizons": horizons,
        "solve_info": solve_info,
        "metrics": metrics,
    }
