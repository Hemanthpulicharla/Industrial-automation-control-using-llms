"""Chain-of-thought justification generation for oracle decisions.

Deliberately NOT LLM-generated: every justification is built from
measurable quantities in the rollout history plus the oracle's own cost
comparison, so each training label is traceable and auditable rather than
plausible-sounding free text.
"""

import numpy as np

from src.controllers.oracle import SupervisoryAction

ACTION_DESCRIPTIONS: dict[str, str] = {
    "maintain_pi": "continue tracking with the nominal PI controller",
    "maintain_lqr": "continue tracking with the nominal LQR controller",
    "aggressive_pi": "switch to a more aggressive PI gain to close the growing error faster",
    "conservative_pi": "switch to a more conservative PI gain to avoid actuator saturation and overshoot",
    "derate_setpoint": "accept a reduced, actuator-feasible setpoint rather than continue chasing an unreachable target",
}


def diagnose_symptoms(history: dict, setpoint: float, qin_max: float, window: int = 20) -> dict:
    t = np.array(history["t"])
    h1 = np.array(history["h1_meas"])
    h2 = np.array(history["h2_meas"])
    qin = np.array(history["q_in"])

    n = min(window, len(qin))
    if n == 0:
        return {"error": setpoint - h2[-1], "error_trend": 0.0, "actuator_saturation_frac": 0.0, "h1_rising": False}

    recent_t = t[-n:]
    recent_qin = qin[-n:]
    recent_error = setpoint - h2[-n:]

    error_trend = float(np.polyfit(recent_t, recent_error, 1)[0]) if n >= 2 else 0.0
    saturation_frac = float(np.mean(np.isclose(recent_qin, qin_max, atol=1e-9)))
    h1_rising = bool(n >= 2 and (h1[-1] - h1[-n]) > 0.01)

    return {
        "error": float(setpoint - h2[-1]),
        "error_trend": error_trend,
        "actuator_saturation_frac": saturation_frac,
        "h1_rising": h1_rising,
    }


def generate_justification(symptoms: dict, selection_result: dict) -> str:
    chosen: SupervisoryAction = selection_result["chosen_action"]
    candidates = selection_result["all_candidates"]

    others = [c for c in candidates if c[0].name != chosen.name]
    runner_up = min(others, key=lambda c: c[1]) if others else None

    observations = []
    if symptoms["actuator_saturation_frac"] > 0.5:
        observations.append(
            f"the pump command was saturated for {symptoms['actuator_saturation_frac']*100:.0f}% "
            "of the recent window despite the tracking error not closing"
        )
    if symptoms["error_trend"] > 0:
        observations.append(
            f"the Tank 2 tracking error is widening (trend {symptoms['error_trend']:.2e} m/s) rather than converging"
        )
    elif symptoms["error_trend"] < 0:
        observations.append("the tracking error is narrowing under the current strategy")
    if symptoms["h1_rising"]:
        observations.append("Tank 1 level is rising faster than the nominal trajectory, consistent with restricted outflow")

    observation_text = "; ".join(observations) if observations else "no unusual deviation from nominal tracking behavior was observed"

    if runner_up is not None:
        margin_pct = (runner_up[1] - selection_result["cost"]) / max(runner_up[1], 1e-9) * 100
        comparison = (
            f"Action '{chosen.name}' is projected to reduce cumulative cost by {margin_pct:.1f}% "
            f"over the next-best option ('{runner_up[0].name}')."
        )
    else:
        comparison = f"Action '{chosen.name}' was the only feasible option evaluated."

    action_desc = ACTION_DESCRIPTIONS.get(chosen.name, f"apply action '{chosen.name}'")

    return f"Observation: {observation_text}. {comparison} Action: {action_desc}."