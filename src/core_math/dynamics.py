"""Nonlinear two-tank plant dynamics.

Physical basis: mass balance per tank with Torricelli outflow through a
sharp-edged orifice, Q_out = a * sqrt(2 * g * h).
"""

from dataclasses import dataclass

import numpy as np
import yaml


@dataclass
class TankParams:
    A1: float          # cross-sectional area, tank 1 [m^2]
    A2: float          # cross-sectional area, tank 2 [m^2]
    a1: float          # orifice area, tank 1 -> tank 2 [m^2]
    a2: float          # orifice area, tank 2 -> reservoir [m^2]
    g: float = 9.81    # gravitational acceleration [m/s^2]

    @classmethod
    def from_yaml(cls, path: str) -> "TankParams":
        with open(path) as f:
            raw = yaml.safe_load(f)["tank"]
        return cls(**raw)


def plant_dynamics(t: float, state: np.ndarray, qin: float, params: TankParams) -> np.ndarray:
    """Right-hand side of the two-tank ODEs, for scipy.integrate.solve_ivp.

    state = [h1, h2]. Levels are clipped at zero so a fault or a solver
    overshoot never drives sqrt() to a negative argument.
    """
    h1, h2 = state
    h1 = max(h1, 0.0)
    h2 = max(h2, 0.0)

    q1 = params.a1 * np.sqrt(2 * params.g * h1)   # Tank 1 -> Tank 2
    q2 = params.a2 * np.sqrt(2 * params.g * h2)   # Tank 2 -> reservoir

    dh1 = (qin - q1) / params.A1
    dh2 = (q1 - q2) / params.A2
    return np.array([dh1, dh2])


def steady_state(h2_target: float, params: TankParams) -> tuple[float, float, float]:
    """Nominal operating point (h10, h20, qin0) for a desired Tank 2 level.

    Derived by setting dh1/dt = dh2/dt = 0 in plant_dynamics.
    """
    h20 = h2_target
    h10 = (params.a2 / params.a1) ** 2 * h20
    qin0 = params.a2 * np.sqrt(2 * params.g * h20)
    return h10, h20, qin0