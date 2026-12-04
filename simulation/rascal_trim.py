"""Find a steady airborne state for the upstream Rascal electric propulsion."""

import math

import numpy as np


_INTEGRATORS = tuple(f"simulation/integrator/{kind}/{axis}"
                     for kind in ("rate", "position") for axis in ("rotational", "translational"))
_ACCELERATIONS = ("udot-ft_sec2", "vdot-ft_sec2", "wdot-ft_sec2",
                  "pdot-rad_sec2", "qdot-rad_sec2", "rdot-rad_sec2")


def trim_rascal(fdm, timestep_s: float) -> None:
    """Trim by evaluating JSBSim forces at a fixed pose with a settled propeller."""
    modes = [fdm[key] for key in _INTEGRATORS]
    # JSBSim's built-in trim uses a 0.5 s propulsion step. The light propeller
    # oscillates numerically at that step, so settle it at 2 ms instead.
    fdm.set_dt(0.002)
    for key in _INTEGRATORS:
        fdm[key] = 0  # No integration for rigid-body position or rates.

    def accelerations(variables):
        alpha, beta, throttle, elevator, aileron, rudder = variables
        fdm["ic/alpha-deg"] = math.degrees(alpha)
        fdm["ic/beta-deg"] = math.degrees(beta)
        fdm["ic/gamma-deg"] = 0
        if not fdm.run_ic():
            raise RuntimeError("JSBSim could not initialize the Rascal trim pose")
        fdm["fcs/throttle-cmd-norm[0]"] = throttle
        fdm["fcs/elevator-cmd-norm"] = elevator
        fdm["fcs/aileron-cmd-norm"] = aileron
        fdm["fcs/rudder-cmd-norm"] = rudder
        for _ in range(400):
            if not fdm.run():
                raise RuntimeError("JSBSim stopped while settling the Rascal propeller")
        return np.array([fdm[f"accelerations/{name}"] for name in _ACCELERATIONS])

    guess = np.array([0.06, 0.0, 0.25, -0.15, 0.0, 0.0])
    increments = np.eye(6) * 0.001
    bounds = ([-0.24, -0.15, 0.01, -0.9, -0.9, -0.9], [0.36, 0.15, 0.95, 0.9, 0.9, 0.9])
    try:
        for _ in range(12):
            residual = accelerations(guess)
            if not np.isfinite(residual).all():
                raise RuntimeError("the Rascal trim produced non-finite accelerations")
            if np.max(np.abs(residual)) < 0.005:
                break
            jacobian = np.column_stack([(accelerations(guess + step) - residual) / 0.001 for step in increments])
            guess = np.clip(guess + np.linalg.solve(jacobian, -residual), *bounds)
        else:
            raise RuntimeError("the Rascal could not be trimmed at the requested initial airspeed")
    except np.linalg.LinAlgError as exc:
        raise RuntimeError("the Rascal trim was singular at the requested initial conditions") from exc
    finally:
        for key, mode in zip(_INTEGRATORS, modes):
            fdm[key] = mode
        fdm.set_dt(timestep_s)

    if not fdm.run_ic():
        raise RuntimeError("JSBSim could not apply the trimmed Rascal pose")
    fdm.set_sim_time(0.0)
