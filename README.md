# Spacecraft NMPC for Predictive Evasive Maneuvers

This repository implements a realistic nonlinear predictive control project for spacecraft relative motion and collision avoidance.

The goal is to compute fuel-aware evasive maneuvers for a deputy spacecraft moving in the local orbital frame of a chief vehicle, while respecting mission safety constraints:
- a **keep-out zone** around the chief
- **moving debris** with a safety radius
- **thruster saturation**
- **propellant consumption**

The model is not a toy double-integrator.  
I use a **nonlinear planar relative orbital model in the LVLH frame** around a chief spacecraft on a circular orbit. The deputy state is

```text
x = [x, y, vx, vy, m]
```

where:
- `x, y` are radial and along-track relative coordinates
- `vx, vy` are relative velocities
- `m` is the current mass

The control input is

```text
u = [ux, uy]
```

with `ux, uy` the commanded micro-thruster forces in the LVLH frame.

## Dynamics

The nonlinear relative equations used in this repository are

```text
x_dot  = vx
y_dot  = vy
vx_dot = 2 n vy + n^2 (Rc + x) - mu (Rc + x) / r^3 + ux / m
vy_dot = -2 n vx + n^2 y       - mu y / r^3       + uy / m
m_dot  = -||u|| / (Isp g0)
```

with

```text
r = sqrt((Rc + x)^2 + y^2)
n = sqrt(mu / Rc^3)
```

This formulation retains the rotating-frame coupling and nonlinear gravity terms, while remaining compact enough for NMPC prototyping.

## NMPC formulation

At each guidance step, the controller solves a finite-horizon constrained optimization problem:

```text
min  sum tracking_error + control_effort + control_rate + terminal_error
```

subject to:
- the nonlinear spacecraft dynamics
- force bounds
- keep-out zone exclusion
- debris avoidance constraints
- minimum remaining mass

The optimization is implemented by **direct single shooting** and solved with **SciPy SLSQP**.

## Scenario

The deputy starts outside the chief keep-out region and must move toward a safe terminal hold point.  
A moving debris object crosses the nominal corridor, so the NMPC must anticipate the risk and generate a feasible evasive trajectory rather than reacting too late.

The safety constraints are:
- **elliptical keep-out zone** around the chief
- **circular exclusion zone** around a moving debris object

## Repository structure

```bash
spacecraft_nmpc_evasive_maneuver/
├── README.md
├── requirements.txt
├── configs/default_config.json
├── scripts/run_demo.py
├── src/spacecraft_nmpc/
│   ├── dynamics.py
│   ├── scenario.py
│   ├── nmpc.py
│   ├── simulate.py
│   └── plotting.py
└── results/
```

## Run

```bash
python scripts/run_demo.py
```

## Bundled results

The repository already includes generated demo figures:
- executed path
- predicted horizons
- thrust histories
- velocity histories
- mass and fuel usage
- summary metrics

## Notes

This is a realistic **portfolio / research prototype**:
- nonlinear orbital model
- receding-horizon constrained optimization
- moving obstacle handling
- mass depletion
- warm-started NMPC loop

It is not yet a flight-certified GNC stack, but it is a meaningful engineering-grade prototype and a good basis for future upgrades such as:
- full 3D relative motion
- attitude-coupled thrust pointing
- chance constraints
- state estimation layer
- CasADi / acados backend
