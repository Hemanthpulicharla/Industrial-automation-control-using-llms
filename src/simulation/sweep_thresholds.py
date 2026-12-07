import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.core_math.dynamics import TankParams, steady_state
from src.core_math.linearization import get_linearized_matrices
from src.controllers.baselines import simc_pi_tuning, bryson_weights, design_lqr
from src.controllers.safety_interlock import apply_safety_interlock
from src.controllers.oracle import ACTION_MENU, rollout_cost
from src.simulation.faults import FaultEvent

REVERSE_ACTION_MAP = {0: "maintain_pi", 1: "maintain_lqr", 2: "aggressive_pi", 3: "conservative_pi", 4: "derate_setpoint"}

def run_threshold_sweep(test_file="data/processed/id_test.jsonl"):
    print(f"=== SWEEPING EPISTEMIC THRESHOLDS ON {test_file} ===")
    
    # 1. Load fine-tuned Laya model
    tokenizer = AutoTokenizer.from_pretrained("models/laya_supervisor")
    model = AutoModelForSequenceClassification.from_pretrained("models/laya_supervisor")
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    params = TankParams.from_yaml("configs/system_params.yaml")
    thresholds = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85]
    
    with open(test_file, 'r') as f:
        records = [json.loads(line) for line in f]

    results = []

    for T in thresholds:
        epistemic_count = 0
        physical_count = 0
        gap_sum = 0.0

        for r in records:
            x0 = np.array([r["measured_h1"], r["measured_h2"]])
            setpoint, oracle_cost = r["setpoint"], r["cost"]
            
            # Setup Baselines
            h10, h20, qin0 = steady_state(setpoint, params)
            A, B = get_linearized_matrices(params, h10, h20)
            pi_nominal = simc_pi_tuning(A, B, lam=15.0)
            Q, R = bryson_weights(np.array([0.05, 0.05]), np.array([0.0004]))
            lqr_K = design_lqr(A, B, Q, R)["K"]

            faults = [FaultEvent(kind=r["fault_kind"], onset_time=0.0, magnitude=r.get("magnitude", 0.4), onset_type=r["fault_onset_type"])] if r["fault_kind"] != "none" else []

            # Model forward pass
            inputs = tokenizer(str(r["symptoms"]), return_tensors="pt", truncation=True, max_length=128).to(device)
            with torch.no_grad():
                probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
                conf, idx = torch.max(probs, dim=0)
            
            pred_action = REVERSE_ACTION_MAP[idx.item()]
            conf_val = conf.item()

            # Gate 1: Epistemic Gate
            if conf_val < T:
                epistemic_count += 1
                final_action = r["chosen_action"]  # Fallback to oracle
            else:
                # Gate 2: Physical Gate
                raw_json = json.dumps({"action": pred_action})
                safe_dec = apply_safety_interlock(
                    raw_json, params, faults, x0, 0.1, 100.0,
                    setpoint, pi_nominal, lqr_K, 0.0004, ACTION_MENU
                )
                if safe_dec["log"]["overridden"]:
                    physical_count += 1
                final_action = safe_dec["action"]

            # Calculate cost & gap
            action_obj = next(a for a in ACTION_MENU if a.name == final_action)
            cost, _, _ = rollout_cost(action_obj, params, faults, x0, 0.1, 100.0, setpoint, pi_nominal, lqr_K, 0.0004)
            gap_sum += (cost - oracle_cost) / max(oracle_cost, 1e-9)

        n = len(records)
        epistemic_rate = (epistemic_count / n) * 100
        physical_rate = (physical_count / n) * 100
        mean_gap = (gap_sum / n) * 100

        results.append({
            "T": T,
            "epistemic_rate": epistemic_rate,
            "physical_rate": physical_rate,
            "total_override_rate": epistemic_rate + physical_rate,
            "mean_gap": mean_gap
        })
        print(f"T={T*100:.0f}% | Epistemic Rej: {epistemic_rate:5.1f}% | Physical Rej: {physical_rate:5.1f}% | Gap: {mean_gap:8.1f}%")

    # Plot the Sensitivity Curve
    T_vals = [res["T"] * 100 for res in results]
    ep_rates = [res["epistemic_rate"] for res in results]
    phys_rates = [res["physical_rate"] for res in results]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(T_vals, ep_rates, 'b-o', label='Epistemic Overrides (% Rejected by Gate 1)')
    ax1.plot(T_vals, phys_rates, 'r-s', label='Physical Overrides (% Caught by Gate 2)')
    ax1.set_xlabel('Confidence Threshold T (%)')
    ax1.set_ylabel('Override Rate (%)')
    ax1.grid(True)
    ax1.legend(loc='center left')

    plt.title('Dual-Gate Sensitivity Analysis across Confidence Threshold T')
    plt.tight_layout()
    plt.savefig('threshold_sensitivity_curve.png')
    print("\nSaved 'threshold_sensitivity_curve.png'!")

if __name__ == "__main__":
    run_threshold_sweep()
