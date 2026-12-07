"""Stratified Latin Hypercube dataset generation.

Categorical dimensions (fault kind, controller currently running, fault
onset type) are stratified explicitly so every combination is represented;
continuous dimensions (setpoint, fault magnitude, decision time, sensor
noise variance) are sampled via Latin Hypercube Sampling within each
stratum for efficient, well-spread coverage.

fault_severity_unit (the raw [0,1] LHS coordinate for fault magnitude) is
logged on every record -- it's what Step 10's out-of-distribution split
thresholds on, since it's comparable across fault kinds even though
degradation/blockage magnitude and leak orifice area have different units.
"""

import itertools
import json

import numpy as np
from scipy.stats import qmc

from src.core_math.dynamics import TankParams, steady_state
from src.core_math.linearization import get_linearized_matrices
from src.controllers.baselines import simc_pi_tuning, bryson_weights, design_lqr, PIController
from src.simulation.faults import FaultEvent
from src.simulation.simulator import TwoTankSimulator
from src.controllers.oracle import select_action
from src.controllers.justification import diagnose_symptoms, generate_justification

FAULT_KINDS = ["none", "pump_degradation", "blockage_a1", "blockage_a2", "leak_tank1", "leak_tank2"]
CONTROLLERS = ["pi", "lqr"]
ONSET_TYPES = ["abrupt", "incipient"]

SETPOINT_RANGE = (0.08, 0.25)           # m
MAGNITUDE_RANGE = (0.1, 0.7)            # fraction, for degradation/blockage
LEAK_AREA_FRACTION_RANGE = (0.1, 1.0)   # fraction of nominal a2, for leaks
DECISION_TIME_RANGE = (5.0, 200.0)      # seconds elapsed since fault onset
LOG_NOISE_VAR_RANGE = (-9.0, -6.0)      # log10(sensor noise variance)


def build_strata() -> list[dict]:
    strata = []
    for controller in CONTROLLERS:
        strata.append({"fault_kind": "none", "controller": controller, "onset_type": "abrupt"})
        for kind, onset in itertools.product(FAULT_KINDS[1:], ONSET_TYPES):
            strata.append({"fault_kind": kind, "controller": controller, "onset_type": onset})
    return strata


def sample_continuous(n: int, seed: int) -> np.ndarray:
    """4 continuous dims via LHS: setpoint, magnitude_unit, decision_time, log_noise_var."""
    sampler = qmc.LatinHypercube(d=4, seed=seed)
    unit_samples = sampler.random(n)
    lower = np.array([SETPOINT_RANGE[0], 0.0, DECISION_TIME_RANGE[0], LOG_NOISE_VAR_RANGE[0]])
    upper = np.array([SETPOINT_RANGE[1], 1.0, DECISION_TIME_RANGE[1], LOG_NOISE_VAR_RANGE[1]])
    return qmc.scale(unit_samples, lower, upper)


def compute_fault_magnitude(kind: str, magnitude_unit: float, params: TankParams) -> float:
    if kind in ("pump_degradation", "blockage_a1", "blockage_a2"):
        return MAGNITUDE_RANGE[0] + magnitude_unit * (MAGNITUDE_RANGE[1] - MAGNITUDE_RANGE[0])
    if kind in ("leak_tank1", "leak_tank2"):
        frac = LEAK_AREA_FRACTION_RANGE[0] + magnitude_unit * (LEAK_AREA_FRACTION_RANGE[1] - LEAK_AREA_FRACTION_RANGE[0])
        return frac * params.a2
    return 0.0


def build_fault(kind: str, magnitude_unit: float, onset_type: str, params: TankParams) -> list[FaultEvent]:
    if kind == "none":
        return []
    magnitude = compute_fault_magnitude(kind, magnitude_unit, params)
    ramp = 30.0 if onset_type == "incipient" else 0.0
    return [FaultEvent(kind=kind, onset_time=0.0, magnitude=magnitude, onset_type=onset_type, ramp_duration=ramp)]


def generate_record(stratum: dict, continuous: np.ndarray, params: TankParams, qin_max: float, dt: float, sample_id: int) -> dict:
    setpoint, magnitude_unit, decision_time, log_noise_var = continuous
    noise_variance = 10 ** log_noise_var

    h10, h20, qin0 = steady_state(setpoint, params)
    A, B = get_linearized_matrices(params, h10, h20)
    pi_nominal = simc_pi_tuning(A, B, lam=15.0)
    Q, R = bryson_weights(np.array([0.05, 0.05]), np.array([qin_max]))
    lqr_K_nominal = design_lqr(A, B, Q, R)["K"]

    faults = build_fault(stratum["fault_kind"], magnitude_unit, stratum["onset_type"], params)
    fault_magnitude = compute_fault_magnitude(stratum["fault_kind"], magnitude_unit, params)

    sim = TwoTankSimulator(params, dt=dt, noise_variance=noise_variance)
    sim.reset(initial_state=[h10, h20])

    if stratum["controller"] == "pi":
        controller = PIController(pi_nominal, dt, u_min=-qin0, u_max=qin_max - qin0)

    n_steps = int(round(decision_time / dt))
    for _ in range(n_steps):
        meas = sim.measure_state()
        if stratum["controller"] == "pi":
            error = setpoint - meas[1]
            delta_u = controller.step(error)
            u = float(np.clip(qin0 + delta_u, 0.0, qin_max))
        else:
            delta_x = meas - np.array([h10, h20])
            delta_u = -lqr_K_nominal @ delta_x
            u = float(np.clip(qin0 + delta_u[0], 0.0, qin_max))
        sim.step(u, active_faults=faults)

    symptoms = diagnose_symptoms(sim.history, setpoint=setpoint, qin_max=qin_max, window=20)
    current_x = np.array([sim.history["h1_meas"][-1], sim.history["h2_meas"][-1]])

    oracle_result = select_action(
        params=params, faults=faults, x0=current_x, dt=dt, horizon=100.0,
        nominal_setpoint=setpoint, pi_nominal=pi_nominal,
        lqr_K_nominal=lqr_K_nominal, qin_max=qin_max,
    )
    justification = generate_justification(symptoms, oracle_result)

    return {
        "sample_id": sample_id,
        "setpoint": setpoint,
        "fault_kind": stratum["fault_kind"],
        "fault_onset_type": stratum["onset_type"],
        "fault_severity_unit": magnitude_unit if stratum["fault_kind"] != "none" else 0.0,
        "fault_magnitude": fault_magnitude,
        "controller_running": stratum["controller"],
        "decision_time": decision_time,
        "noise_variance": noise_variance,
        "measured_h1": float(current_x[0]),
        "measured_h2": float(current_x[1]),
        "symptoms": symptoms,
        "chosen_action": oracle_result["chosen_action"].name,
        "cost": oracle_result["cost"],
        "all_feasible": oracle_result["all_feasible"],
        "justification": justification,
    }


def generate_dataset(n_per_stratum: int, params: TankParams, qin_max: float, dt: float, seed: int, output_path: str) -> None:
    strata = build_strata()
    records = []
    sample_id = 0

    for i, stratum in enumerate(strata):
        continuous = sample_continuous(n_per_stratum, seed=seed + i)
        for row in continuous:
            records.append(generate_record(stratum, row, params, qin_max, dt, sample_id))
            sample_id += 1

    with open(output_path, "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")

    print(f"Generated {len(records)} records across {len(strata)} strata -> {output_path}")


if __name__ == "__main__":
    params = TankParams.from_yaml("configs/system_params.yaml")
    generate_dataset(
        n_per_stratum=10, params=params, qin_max=0.0004, dt=0.1,
        seed=42, output_path="data/raw/dataset.jsonl",
    )