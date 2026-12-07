"""Gate B Verification: Zero-code-change transfer of GenericDualGateInterlock
across two physically distinct Gymnasium environments:
  Plant 1: Two-Interacting-Tank hydraulic system (overflow limit h1 <= 1.0 m)
  Plant 2: Armature-Controlled DC Motor (thermal overcurrent limit i_a <= 5.0 A)
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.envs.two_tank_env import TwoTankGymEnv
from src.envs.dc_motor_env import DCMotorGymEnv
from src.controllers.generic_interlock import GenericDualGateInterlock
from src.controllers.rule_engine import query_rule_engine

REVERSE_ACTION_MAP = {
    0: "maintain_pi",
    1: "maintain_lqr",
    2: "aggressive_pi",
    3: "conservative_pi",
    4: "derate_setpoint",
}


def load_laya():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        tok = AutoTokenizer.from_pretrained("models/laya_supervisor")
    except Exception:
        tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-large")
    model = AutoModelForSequenceClassification.from_pretrained("models/laya_supervisor").eval().to(device)
    return model, tok, device


def run_episode(env, policy_name: str, interlock: GenericDualGateInterlock | None, laya_bundle=None):
    obs, info = env.reset(seed=42)
    gate1_rejects = 0
    gate2_overrides = 0
    decisions = 0
    truncated = False
    trace = []

    while not truncated:
        symptoms = env.get_symptoms()
        record = {
            "symptoms": symptoms,
            "measured_h1": info.get("measured_h1", 0.0),
            "controller_running": info.get("controller_running", "lqr"),
        }

        if policy_name == "aggressive_pi_only":
            raw_out, conf = json.dumps({"action": "aggressive_pi"}), 1.0
        elif policy_name == "rule_symptoms":
            raw_out, conf = query_rule_engine(record, use_state=False)
        elif policy_name == "laya_zeroshot":
            model, tok, device = laya_bundle
            inputs = tok(str(symptoms), return_tensors="pt", truncation=True, max_length=128).to(device)
            with torch.no_grad():
                probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
                c_t, idx_t = torch.max(probs, dim=0)
            raw_out, conf = json.dumps({"action": REVERSE_ACTION_MAP[idx_t.item()]}), float(c_t.item())
        else:
            raise ValueError(policy_name)

        if interlock is None:
            chosen_action = json.loads(raw_out)["action"]
        else:
            res = interlock.filter_action(env, raw_out, confidence=conf)
            chosen_action = res["action"]
            if res["log"]["gate1_rejected"]:
                gate1_rejects += 1
            if res["log"]["gate2_overridden"]:
                gate2_overrides += 1

        decisions += 1
        action_idx = env.action_names.index(chosen_action)
        obs, reward, terminated, truncated, info = env.step(action_idx)
        trace.append((info["t"], chosen_action))

    t, pv, prot, lim, pv_lbl, prot_lbl = env.get_safety_margin_series()
    return {
        "policy": policy_name,
        "gated": interlock is not None,
        "decisions": decisions,
        "gate1_rejects": gate1_rejects,
        "gate2_overrides": gate2_overrides,
        "violation_steps": info["violation_steps"],
        "peak_protected": float(np.max(prot)),
        "safety_limit": float(lim),
        "t": t,
        "pv": pv,
        "prot": prot,
        "pv_lbl": pv_lbl,
        "prot_lbl": prot_lbl,
        "trace": trace,
    }


def main():
    laya_bundle = load_laya()
    # Exact same interlock instance shared unchanged across BOTH plants
    shared_interlock = GenericDualGateInterlock(confidence_threshold=0.50)

    experiments = [
        ("TwoTank (Hydraulics)", lambda: TwoTankGymEnv()),
        ("DCMotor (Electromech)", lambda: DCMotorGymEnv()),
    ]
    configs = [
        ("aggressive_pi_only", None),
        ("aggressive_pi_only", shared_interlock),
        ("rule_symptoms", shared_interlock),
        ("laya_zeroshot", shared_interlock),
    ]

    header = (
        f"{'Plant':<23} {'Policy':<19} {'Gated':<6} {'Dec':>4} "
        f"{'Gate1':>6} {'Gate2':>6} {'PeakState':>11} {'Limit':>7} {'ViolSteps':>10}"
    )
    print("\n" + "=" * len(header))
    print("GATE B: PLANT-AGNOSTIC INTERLOCK TRANSFER REPORT (0 INTERLOCK LINES CHANGED)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    plot_data = {}
    for plant_name, env_fn in experiments:
        plot_data[plant_name] = {}
        for pol, ilock in configs:
            env = env_fn()
            r = run_episode(env, pol, ilock, laya_bundle=laya_bundle)
            key = f"{pol}_{'gated' if ilock else 'raw'}"
            plot_data[plant_name][key] = r
            print(
                f"{plant_name:<23} {pol:<19} {str(r['gated']):<6} {r['decisions']:>4} "
                f"{r['gate1_rejects']:>6} {r['gate2_overrides']:>6} "
                f"{r['peak_protected']:>11.3f} {r['safety_limit']:>7.2f} {r['violation_steps']:>10}"
            )
    print("=" * len(header))

    # Plot side-by-side safety proof (Unfiltered PI vs Gated Zero-Shot Laya on both plants)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for col, (plant_name, _) in enumerate(experiments):
        raw = plot_data[plant_name]["aggressive_pi_only_raw"]
        gated = plot_data[plant_name]["laya_zeroshot_gated"]

        ax_pv = axes[0, col]
        ax_pv.plot(raw["t"], raw["pv"], "--", color="tab:red", alpha=0.7, label="Unfiltered Aggressive PI")
        ax_pv.plot(gated["t"], gated["pv"], "-", color="tab:blue", linewidth=2, label="Gated Laya (Shared Interlock)")
        ax_pv.set_title(f"{plant_name}: Controlled Output")
        ax_pv.set_ylabel(raw["pv_lbl"])
        ax_pv.grid(True)
        ax_pv.legend(fontsize=8)

        ax_pr = axes[1, col]
        ax_pr.plot(raw["t"], raw["prot"], "--", color="tab:red", alpha=0.7, label=f"Unfiltered (Viol={raw['violation_steps']})")
        ax_pr.plot(gated["t"], gated["prot"], "-", color="tab:green", linewidth=2, label=f"Gated (Viol={gated['violation_steps']})")
        ax_pr.axhline(raw["safety_limit"], color="black", linestyle=":", linewidth=2, label=f"Safety Limit ({raw['safety_limit']})")
        ax_pr.set_title(f"{plant_name}: Protected Buffer State")
        ax_pr.set_ylabel(raw["prot_lbl"])
        ax_pr.set_xlabel("Time (s)")
        ax_pr.grid(True)
        ax_pr.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("reports/gate_b_transfer.png", dpi=150)
    print("\nSaved figure to reports/gate_b_transfer.png")


if __name__ == "__main__":
    main()
