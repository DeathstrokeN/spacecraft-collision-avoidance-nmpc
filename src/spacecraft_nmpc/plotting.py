from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from .scenario import debris_position

def make_plots(sim_data, out_dir="results"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg = sim_data["config"]
    states = sim_data["states"]
    inputs = sim_data["inputs"]
    horizons = sim_data["horizons"]
    metrics = sim_data["metrics"]
    dt = cfg["dt"]

    times = np.arange(len(states)) * dt
    utimes = np.arange(len(inputs)) * dt

    # Path plot
    plt.figure(figsize=(8, 6))
    a, b = cfg["koz_a"], cfg["koz_b"]
    th = np.linspace(0, 2*np.pi, 200)
    plt.plot(a * np.cos(th), b * np.sin(th), "k--", label="Keep-out zone")

    debris_hist_t = np.arange(len(states)) * dt
    debris_hist = np.array([debris_position(t) for t in debris_hist_t])
    plt.plot(debris_hist[:, 0], debris_hist[:, 1], color="tab:red", linewidth=1.5, label="Debris path")
    plt.scatter(debris_hist[:, 0], debris_hist[:, 1], s=12, color="tab:red", alpha=0.6)

    plt.plot(states[:, 0], states[:, 1], color="tab:purple", linewidth=2.2, label="Executed path")
    plt.scatter(states[0, 0], states[0, 1], color="tab:green", s=70, label="Start")
    plt.scatter(cfg["target_state"][0], cfg["target_state"][1], color="tab:blue", s=70, label="Target")

    for i, H in enumerate(horizons):
        plt.plot(H[:, 0], H[:, 1], color="tab:pink", alpha=0.45, linewidth=1.0)

    plt.grid(True)
    plt.axis("equal")
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title("Predictive evasive maneuver with nonlinear NMPC")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "trajectory.png", dpi=180)
    plt.close()

    # Thrust history
    thrust_mag = np.linalg.norm(inputs, axis=1)
    plt.figure(figsize=(8, 4))
    plt.step(utimes, inputs[:, 0], where="post", label="u_x")
    plt.step(utimes, inputs[:, 1], where="post", label="u_y")
    plt.plot(utimes, thrust_mag, linewidth=2, label="||u||")
    plt.grid(True)
    plt.xlabel("time [s]")
    plt.ylabel("force [N]")
    plt.title("Micro-thruster commands")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "thrust_commands.png", dpi=180)
    plt.close()

    # Velocity history
    plt.figure(figsize=(8, 4))
    plt.plot(times, states[:, 2], label="v_x")
    plt.plot(times, states[:, 3], label="v_y")
    plt.grid(True)
    plt.xlabel("time [s]")
    plt.ylabel("velocity [m/s]")
    plt.title("Relative velocity history")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "velocities.png", dpi=180)
    plt.close()

    # Mass and fuel
    plt.figure(figsize=(8, 4))
    plt.plot(times, states[:, 4], label="spacecraft mass")
    plt.grid(True)
    plt.xlabel("time [s]")
    plt.ylabel("mass [kg]")
    plt.title("Mass depletion")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "mass_history.png", dpi=180)
    plt.close()

    # Solver objective history
    obj = [s["objective"] for s in sim_data["solve_info"]]
    plt.figure(figsize=(8, 4))
    plt.plot(np.arange(len(obj)), obj, marker="o")
    plt.grid(True)
    plt.xlabel("NMPC step")
    plt.ylabel("objective")
    plt.title("Receding-horizon objective evolution")
    plt.tight_layout()
    plt.savefig(out / "objective_history.png", dpi=180)
    plt.close()

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
