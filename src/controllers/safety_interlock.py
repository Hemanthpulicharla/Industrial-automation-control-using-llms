"""Safety interlock: the deterministic gate between the SLM's raw output
and the plant. Every proposed action is parse-checked, then feasibility-
checked via a short rollout, before being allowed through. Anything that
fails either check is overridden by the oracle's own best feasible action,
and the incident is logged.
"""

import json

import numpy as np

from src.controllers.oracle import ACTION_MENU, SupervisoryAction, rollout_cost, select_action


def parse_slm_output(raw_output: str) -> dict | None:
    try:
        obj = json.loads(raw_output)
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict) and "action" in obj:
        return obj
    return None


def apply_safety_interlock(
    raw_slm_output: str,
    params,
    faults,
    x0: np.ndarray,
    dt: float,
    horizon: float,
    nominal_setpoint: float,
    pi_nominal,
    lqr_K_nominal: np.ndarray,
    qin_max: float,
    action_menu: list[SupervisoryAction] = ACTION_MENU,
) -> dict:
    action_by_name = {a.name: a for a in action_menu}
    parsed = parse_slm_output(raw_slm_output)
    log = {"raw_output": raw_slm_output, "parsed_ok": parsed is not None, "overridden": False}

    if parsed is None or parsed.get("action") not in action_by_name:
        log["override_reason"] = "unparseable_or_unknown_action"
        log["overridden"] = True
        fallback = select_action(
            params, faults, x0, dt, horizon, nominal_setpoint,
            pi_nominal, lqr_K_nominal, qin_max, action_menu,
        )
        return {
            "action": fallback["chosen_action"].name,
            "reasoning": (parsed or {}).get("reasoning", ""),
            "log": log,
        }

    proposed_action = action_by_name[parsed["action"]]
    _, feasible, _ = rollout_cost(
        proposed_action, params, faults, x0, dt, horizon,
        nominal_setpoint, pi_nominal, lqr_K_nominal, qin_max,
    )

    if not feasible:
        log["override_reason"] = "infeasible_action"
        log["overridden"] = True
        fallback = select_action(
            params, faults, x0, dt, horizon, nominal_setpoint,
            pi_nominal, lqr_K_nominal, qin_max, action_menu,
        )
        return {
            "action": fallback["chosen_action"].name,
            "reasoning": parsed.get("reasoning", ""),
            "log": log,
        }

    return {"action": proposed_action.name, "reasoning": parsed.get("reasoning", ""), "log": log}