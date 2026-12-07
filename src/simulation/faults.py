"""Fault models for the two-tank plant.

Three fault kinds, each acting on a physically distinct mechanism:
  - pump_degradation : scales commanded inflow before it reaches the plant
  - blockage_a1/a2   : shrinks an existing orifice's area
  - leak_tank1/tank2 : opens a new, unintended outflow path

Each fault has a severity profile s(t) in [0, magnitude], either an
abrupt step at onset_time or an incipient ramp over ramp_duration.
"""

from dataclasses import dataclass, field

import numpy as np

from src.core_math.dynamics import TankParams


@dataclass
class FaultEvent:
    kind: str               # "pump_degradation" | "blockage_a1" | "blockage_a2" | "leak_tank1" | "leak_tank2"
    onset_time: float
    magnitude: float        # fraction in [0,1] for degradation/blockage; orifice area [m^2] for a leak
    onset_type: str = "abrupt"   # "abrupt" | "incipient"
    ramp_duration: float = 0.0   # only used when onset_type == "incipient"


def fault_severity(fault: FaultEvent, t: float) -> float:
    if t < fault.onset_time:
        return 0.0
    if fault.onset_type == "abrupt" or fault.ramp_duration <= 0:
        return fault.magnitude

    elapsed = t - fault.onset_time
    if elapsed >= fault.ramp_duration:
        return fault.magnitude
    return fault.magnitude * (elapsed / fault.ramp_duration)


def plant_dynamics_with_faults(
    t: float,
    state: np.ndarray,
    qin_cmd: float,
    params: TankParams,
    faults: list[FaultEvent] = field(default_factory=list),
) -> np.ndarray:
    """Same physics as plant_dynamics, with active faults applied at time t."""
    h1, h2 = state
    h1 = max(h1, 0.0)
    h2 = max(h2, 0.0)

    a1_eff, a2_eff = params.a1, params.a2
    qin_eff = qin_cmd
    leak1_area, leak2_area = 0.0, 0.0

    for fault in faults:
        s = fault_severity(fault, t)
        if s == 0.0:
            continue
        if fault.kind == "pump_degradation":
            qin_eff *= (1.0 - s)
        elif fault.kind == "blockage_a1":
            a1_eff *= (1.0 - s)
        elif fault.kind == "blockage_a2":
            a2_eff *= (1.0 - s)
        elif fault.kind == "leak_tank1":
            leak1_area = s
        elif fault.kind == "leak_tank2":
            leak2_area = s
        else:
            raise ValueError(f"unknown fault kind: {fault.kind}")

    q1 = a1_eff * np.sqrt(2 * params.g * h1)
    q2 = a2_eff * np.sqrt(2 * params.g * h2)
    leak1 = leak1_area * np.sqrt(2 * params.g * h1)
    leak2 = leak2_area * np.sqrt(2 * params.g * h2)

    dh1 = (qin_eff - q1 - leak1) / params.A1
    dh2 = (q1 - q2 - leak2) / params.A2
    return np.array([dh1, dh2])