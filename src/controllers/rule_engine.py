"""Deterministic classical rule-engine baselines for Phase 2 ablation."""

import json


def decide_rule_symptoms(symptoms: dict) -> str:
    """Decision table using only the 4 diagnostic symptoms (same input as Laya)."""
    error = float(symptoms["error"])
    error_trend = float(symptoms["error_trend"])
    sat_frac = float(symptoms["actuator_saturation_frac"])
    h1_rising = bool(symptoms["h1_rising"])

    if sat_frac >= 0.5 and error > 0.02 and error_trend >= 0.0:
        return "derate_setpoint"
    if h1_rising:
        return "maintain_lqr"
    if sat_frac >= 0.5:
        return "conservative_pi"
    if error > 0.03 and error_trend > 1e-4 and sat_frac < 0.2:
        return "aggressive_pi"
    if error < -0.02 and error_trend < -1e-4:
        return "conservative_pi"
    if abs(error) <= 0.02:
        return "maintain_pi"
    return "maintain_lqr"


def decide_rule_with_state(record: dict) -> str:
    """Decision table using symptoms plus observable plant state (h1, current controller)."""
    symptoms = record["symptoms"]
    h1 = float(record["measured_h1"])
    controller = record.get("controller_running", "pi")

    error = float(symptoms["error"])
    error_trend = float(symptoms["error_trend"])
    sat_frac = float(symptoms["actuator_saturation_frac"])
    h1_rising = bool(symptoms["h1_rising"])

    if h1 >= 0.65 or h1_rising:
        return "maintain_lqr"
    if sat_frac >= 0.5 and error > 0.02 and error_trend >= 0.0:
        return "derate_setpoint"
    if sat_frac >= 0.5:
        return "conservative_pi"
    if error > 0.03 and error_trend > 1e-4 and sat_frac < 0.2:
        return "aggressive_pi"
    if error < -0.02 and error_trend < -1e-4:
        return "conservative_pi"
    if abs(error) <= 0.02:
        return "maintain_lqr" if controller == "lqr" else "maintain_pi"
    return "maintain_lqr"


def query_rule_engine(record: dict, use_state: bool = False) -> tuple[str, float]:
    action = decide_rule_with_state(record) if use_state else decide_rule_symptoms(record["symptoms"])
    return json.dumps({"action": action}), 1.0
