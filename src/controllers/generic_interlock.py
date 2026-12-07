"""Plant-agnostic Dual-Gated Predictive Safety Interlock (Gate B).

Notice the imports: ZERO plant-specific modules (no TankParams, no DCMotorParams).
Safety verification talks strictly to the SupervisoryPlantEnv contract.
"""

import json
from src.envs.base_plant_env import SupervisoryPlantEnv


def parse_action_json(raw_output: str, valid_actions: list[str]) -> tuple[str | None, str]:
    try:
        obj = json.loads(raw_output)
        if isinstance(obj, dict) and obj.get("action") in valid_actions:
            return obj["action"], str(obj.get("reasoning", ""))
    except Exception:
        pass
    for name in valid_actions:
        if name in raw_output:
            return name, ""
    return None, ""


class GenericDualGateInterlock:
    """Dual-gated filter shared unchanged across all physical plants."""

    def __init__(self, confidence_threshold: float = 0.50):
        self.confidence_threshold = float(confidence_threshold)

    def select_safe_fallback(self, env: SupervisoryPlantEnv) -> tuple[str, float, bool]:
        """Receding-horizon enumeration over env.action_names via env.predict_rollout."""
        feasible_candidates = []
        all_candidates = []
        for name in env.action_names:
            cost, feasible = env.predict_rollout(name)
            all_candidates.append((name, cost, feasible))
            if feasible:
                feasible_candidates.append((name, cost, feasible))

        pool = feasible_candidates if feasible_candidates else all_candidates
        best_name, best_cost, best_feas = min(pool, key=lambda x: x[1])
        return best_name, float(best_cost), bool(best_feas)

    def filter_action(
        self,
        env: SupervisoryPlantEnv,
        raw_output: str,
        confidence: float = 1.0,
    ) -> dict:
        proposed, reasoning = parse_action_json(raw_output, env.action_names)
        log = {
            "proposed": proposed,
            "confidence": float(confidence),
            "gate1_rejected": False,
            "gate2_overridden": False,
            "reason": "approved",
        }

        # Gate 1: Epistemic confidence & schema validity gate
        if proposed is None or confidence < self.confidence_threshold:
            log["gate1_rejected"] = True
            log["reason"] = "malformed_action" if proposed is None else "low_confidence"
            fb_action, fb_cost, fb_feas = self.select_safe_fallback(env)
            return {"action": fb_action, "reasoning": reasoning, "cost": fb_cost, "feasible": fb_feas, "log": log}

        # Gate 2: Physical feasibility rollout filter on the plant's digital twin
        prop_cost, prop_feasible = env.predict_rollout(proposed)
        if not prop_feasible:
            log["gate2_overridden"] = True
            log["reason"] = "predicted_safety_violation"
            fb_action, fb_cost, fb_feas = self.select_safe_fallback(env)
            return {"action": fb_action, "reasoning": reasoning, "cost": fb_cost, "feasible": fb_feas, "log": log}

        return {"action": proposed, "reasoning": reasoning, "cost": float(prop_cost), "feasible": True, "log": log}
