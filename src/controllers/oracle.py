"""Supervisory oracle: a receding-horizon search over a bounded menu of
discrete supervisory actions, using the project's own TwoTankSimulator so
there is exactly one plant-integration implementation in the codebase.
"""

from dataclasses import dataclass

import numpy as np

from src.core_math.dynamics import TankParams, steady_state
from src.controllers.baselines import PIController, SimcParams
from src.simulation.faults import FaultEvent
from src.simulation.simulator import TwoTankSimulator


@dataclass
class SupervisoryAction:
    name: str
    controller: str       # "pi" | "lqr"
    gain_scale: float = 1.0
    setpoint_scale: float = 1.0


ACTION_MENU: list[SupervisoryAction] = [
    SupervisoryAction("maintain_pi", controller="pi"),
    SupervisoryAction("maintain_lqr", controller="lqr"),
    SupervisoryAction("aggressive_pi", controller="pi", gain_scale=1.5),
    SupervisoryAction("conservative_pi", controller="pi", gain_scale=0.5),
    SupervisoryAction("derate_setpoint", controller="lqr", setpoint_scale=0.8),
]


def rollout_action(
    action: SupervisoryAction,
    params: TankParams,
    faults: list[FaultEvent],
    x0: np.ndarray,
    dt: float,
    horizon: float,
    nominal_setpoint: float,
    pi_nominal: SimcParams,
    lqr_K_nominal: np.ndarray,
    qin_max: float,
    qin_min: float = 0.0,
) -> dict:
    # Zero measurement noise here deliberately: the oracle plans forward from
    # the current state *estimate*, and shouldn't compound a second layer of
    # simulated sensor noise on top of it.
    sim = TwoTankSimulator(params, dt=dt, noise_variance=0.0)
    sim.reset(initial_state=list(x0))

    setpoint = nominal_setpoint * action.setpoint_scale
    h10, h20, qin0 = steady_state(setpoint, params)

    if action.controller == "pi":
        simc = SimcParams(Kc=pi_nominal.Kc * action.gain_scale, tau_I=pi_nominal.tau_I)
        controller = PIController(simc, dt, u_min=-qin0, u_max=qin_max - qin0)
    else:
        K = lqr_K_nominal * action.gain_scale

    overflowed = False
    n_steps = int(round(horizon / dt))
    for _ in range(n_steps):
        meas = sim.measure_state()

        if action.controller == "pi":
            error = setpoint - meas[1]
            delta_u = controller.step(error)
            u = float(np.clip(qin0 + delta_u, qin_min, qin_max))
        else:
            delta_x = meas - np.array([h10, h20])
            delta_u = -K @ delta_x
            u = float(np.clip(qin0 + delta_u[0], qin_min, qin_max))

        _, done = sim.step(u, active_faults=faults)
        overflowed = overflowed or done

    return {"history": sim.history, "overflowed": overflowed}


def rollout_cost(
    action: SupervisoryAction,
    params: TankParams,
    faults: list[FaultEvent],
    x0: np.ndarray,
    dt: float,
    horizon: float,
    nominal_setpoint: float,
    pi_nominal: SimcParams,
    lqr_K_nominal: np.ndarray,
    qin_max: float,
    lam: float = 0.01,
) -> tuple[float, bool, dict]:
    rollout = rollout_action(
        action, params, faults, x0, dt, horizon,
        nominal_setpoint, pi_nominal, lqr_K_nominal, qin_max,
    )
    h = rollout["history"]
    t = np.array(h["t"])
    h1 = np.array(h["h1_true"])
    h2 = np.array(h["h2_true"])
    qin = np.array(h["q_in"])

    # Scored against the TRUE nominal setpoint, never the derated one --
    # otherwise derate_setpoint could win by definition rather than by merit.
    error = nominal_setpoint - h2[1:]
    cost = float(np.trapezoid(error ** 2, t[1:]) + lam * np.trapezoid(qin ** 2, t[1:]))

    feasible = bool(not rollout["overflowed"] and np.all(h1 >= -1e-6) and np.all(h2 >= -1e-6))
    return cost, feasible, rollout


def select_action(
    params: TankParams,
    faults: list[FaultEvent],
    x0: np.ndarray,
    dt: float,
    horizon: float,
    nominal_setpoint: float,
    pi_nominal: SimcParams,
    lqr_K_nominal: np.ndarray,
    qin_max: float,
    action_menu: list[SupervisoryAction] = ACTION_MENU,
) -> dict:
    scored = [
        (action,) + rollout_cost(
            action, params, faults, x0, dt, horizon,
            nominal_setpoint, pi_nominal, lqr_K_nominal, qin_max,
        )
        for action in action_menu
    ]

    feasible_scored = [s for s in scored if s[2]]
    pool = feasible_scored if feasible_scored else scored
    best_action, best_cost, best_feasible, best_rollout = min(pool, key=lambda s: s[1])

    return {
        "chosen_action": best_action,
        "cost": best_cost,
        "all_feasible": bool(feasible_scored),
        "rollout": best_rollout,
        "all_candidates": scored,   # kept for later CoT justification generation
    }

# =======================================================================
# PHASE 4 ARCHITECTURE: CONTINUOUS ORACLE & OPTIMALITY GAP CALIBRATION
# =======================================================================

def solve_continuous_oracle(
    params: TankParams, faults: list[FaultEvent], x0: np.ndarray, t0: float, 
    horizon: float, dt_ctrl: float, nominal_setpoint: float, 
    qin_max: float, h_max: float, lam: float = 0.01
) -> dict:
    """
    [PHASE 4 DEFERRAL] 
    Will solve for the actual optimal continuous control trajectory u(t) over the 
    horizon using scipy.optimize.minimize or do-mpc. 
    
    Objective: minimize Integral(e^2 + lambda * u^2) dt 
    Subject to: u in [0, qin_max], h1, h2 in [0, h_max]
    
    This acts as the absolute mathematical ceiling (unconstrained oracle).
    """
    raise NotImplementedError(
        "Continuous Oracle implementation deferred to Phase 4 to unblock POC."
    )

def compute_optimality_gap(slm_cost: float, continuous_oracle_cost: float) -> dict:
    """
    Calculates the relative regret (Optimality Gap) of an agent compared to the
    unconstrained continuous optimal control trajectory.
    
    Allows us to make the claim: "The bounded, safety-filterable SLM sacrifices 
    only X% additional cost versus the fully unconstrained oracle, in exchange 
    for a verifiably safe, interpretable action space."
    """
    if continuous_oracle_cost <= 0:
        raise ValueError("Continuous oracle cost must be > 0 for relative gap.")
        
    absolute_gap = slm_cost - continuous_oracle_cost
    relative_gap = absolute_gap / continuous_oracle_cost
    
    return {
        "absolute_gap": float(absolute_gap),
        "relative_gap_pct": float(relative_gap * 100.0)
    }