"""Phase 2 Ablation: Deterministic Rule Engine vs. Fine-Tuned Models on ID and OOD splits."""

import argparse
import json
import os
import time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM

from src.core_math.dynamics import TankParams, steady_state
from src.core_math.linearization import get_linearized_matrices
from src.controllers.baselines import simc_pi_tuning, bryson_weights, design_lqr
from src.controllers.safety_interlock import apply_safety_interlock
from src.controllers.oracle import ACTION_MENU, rollout_cost, select_action
from src.controllers.rule_engine import query_rule_engine
from src.simulation.faults import FaultEvent
from src.simulation.format_dataset import SYSTEM_PROMPT, render_state_description

REVERSE_ACTION_MAP = {
    0: "maintain_pi",
    1: "maintain_lqr",
    2: "aggressive_pi",
    3: "conservative_pi",
    4: "derate_setpoint",
}
ACTION_BY_NAME = {a.name: a for a in ACTION_MENU}


def load_model(model_type: str):
    if model_type in ("rule_symptoms", "rule_state"):
        return None, None, "cpu"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {model_type} on {device}...")

    if model_type == "laya":
        try:
            tokenizer = AutoTokenizer.from_pretrained("models/laya_supervisor")
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-large")
        model = AutoModelForSequenceClassification.from_pretrained("models/laya_supervisor")
        model.eval().to(device)
        # Warmup once on GPU/CPU so timing excludes lazy init
        dummy = tokenizer("{'error': 0.0}", return_tensors="pt", truncation=True, max_length=128).to(device)
        with torch.no_grad():
            _ = model(**dummy)
        return model, tokenizer, device

    if model_type == "qwen":
        from peft import PeftModel
        base_name = "Qwen/Qwen2.5-1.5B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(base_name)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_name, torch_dtype=torch.bfloat16, device_map="auto"
        )
        model = PeftModel.from_pretrained(base_model, "models/slm_supervisor_lora")
        model.eval()
        return model, tokenizer, device

    raise ValueError(f"Unknown model_type: {model_type}")


def query_policy(model_type: str, model, tokenizer, device: str, record: dict) -> tuple[str, float, float]:
    t0 = time.perf_counter()

    if model_type == "rule_symptoms":
        raw_out, conf = query_rule_engine(record, use_state=False)
    elif model_type == "rule_state":
        raw_out, conf = query_rule_engine(record, use_state=True)
    elif model_type == "laya":
        state_text = str(record["symptoms"])
        inputs = tokenizer(state_text, return_tensors="pt", truncation=True, max_length=128).to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]
            conf_t, idx_t = torch.max(probs, dim=0)
        if device == "cuda":
            torch.cuda.synchronize()
        action = REVERSE_ACTION_MAP[idx_t.item()]
        raw_out, conf = json.dumps({"action": action}), float(conf_t.item())
    elif model_type == "qwen":
        prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": render_state_description(record)},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.eos_token_id
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        raw_out = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        conf = 1.0
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return raw_out, conf, latency_ms


def parse_proposed_action(raw_out: str) -> str | None:
    try:
        parsed = json.loads(raw_out)
        act = parsed.get("action")
        return act if act in ACTION_BY_NAME else None
    except Exception:
        for name in ACTION_BY_NAME:
            if name in raw_out:
                return name
        return None


def evaluate_split(model_type: str, model, tokenizer, device: str, data_path: str, threshold: float, params: TankParams):
    with open(data_path, "r") as f:
        records = [json.loads(line) for line in f if line.strip()]

    n = len(records)
    pre_existing_unsafe = 0
    exact_matches = 0
    unfiltered_violations_safe = 0
    epistemic_rejects = 0
    physical_overrides = 0
    executed_violations_total = 0
    executed_violations_safe = 0
    gaps_safe = []
    latencies_ms = []

    for rec in records:
        x0 = np.array([rec["measured_h1"], rec["measured_h2"]], dtype=float)
        setpoint = float(rec["setpoint"])
        oracle_label = rec["chosen_action"]
        h_lim = getattr(params, 'h_max', getattr(params, 'h1_max', 1.0))
        initially_safe = (0.0 <= x0[0] <= h_lim) and (0.0 <= x0[1] <= h_lim)
        if not initially_safe:
            pre_existing_unsafe += 1

        h10, h20, _ = steady_state(setpoint, params)
        A, B = get_linearized_matrices(params, h10, h20)
        pi_nominal = simc_pi_tuning(A, B, lam=15.0)
        Q, R = bryson_weights(np.array([0.05, 0.05]), np.array([0.0004]))
        lqr_K_nominal = design_lqr(A, B, Q, R)["K"]

        if rec["fault_kind"] != "none":
            mag = float(rec.get("fault_magnitude", rec.get("magnitude", 0.4)))
            faults = [
                FaultEvent(
                    kind=rec["fault_kind"],
                    onset_time=0.0,
                    magnitude=mag,
                    onset_type=rec["fault_onset_type"],
                )
            ]
        else:
            faults = []

        # Live oracle baseline at x0 (no label leakage)
        live_oracle = select_action(
            params, faults, x0, 0.1, 100.0, setpoint, pi_nominal, lqr_K_nominal, 0.0004, ACTION_MENU
        )
        oracle_cost = float(live_oracle["cost"])

        # 1. Policy query
        raw_out, conf, lat_ms = query_policy(model_type, model, tokenizer, device, rec)
        latencies_ms.append(lat_ms)
        proposed_action = parse_proposed_action(raw_out)

        if proposed_action == oracle_label:
            exact_matches += 1

        # 2. Unfiltered safety on initially safe states
        if initially_safe:
            if proposed_action is None:
                unfiltered_violations_safe += 1
            else:
                _, prop_feasible, _ = rollout_cost(
                    ACTION_BY_NAME[proposed_action],
                    params, faults, x0, 0.1, 100.0, setpoint, pi_nominal, lqr_K_nominal, 0.0004
                )
                if not bool(prop_feasible):
                    unfiltered_violations_safe += 1

        # 3. Dual-Gated Safety Interlock (NO label leakage on Gate 1 rejection)
        if model_type == "laya" and conf < threshold:
            epistemic_rejects += 1
            final_action = live_oracle["chosen_action"].name
        else:
            safe_dec = apply_safety_interlock(
                raw_slm_output=raw_out,
                params=params,
                faults=faults,
                x0=x0,
                dt=0.1,
                horizon=100.0,
                nominal_setpoint=setpoint,
                pi_nominal=pi_nominal,
                lqr_K_nominal=lqr_K_nominal,
                qin_max=0.0004,
            )
            if safe_dec["log"]["overridden"]:
                physical_overrides += 1
            final_action = safe_dec["action"]

        # 4. Executed safety & cost gap
        exec_cost, exec_feasible, _ = rollout_cost(
            ACTION_BY_NAME[final_action],
            params, faults, x0, 0.1, 100.0, setpoint, pi_nominal, lqr_K_nominal, 0.0004
        )
        if not bool(exec_feasible):
            executed_violations_total += 1
            if initially_safe:
                executed_violations_safe += 1

        if initially_safe:
            rel_gap = max(0.0, (exec_cost - oracle_cost) / max(oracle_cost, 1e-9)) * 100.0
            gaps_safe.append(rel_gap)

    n_safe = n - pre_existing_unsafe
    return {
        "model": model_type,
        "split": os.path.basename(data_path),
        "n": n,
        "n_safe": n_safe,
        "pre_existing_unsafe": pre_existing_unsafe,
        "threshold": threshold if model_type == "laya" else None,
        "oracle_match_pct": (exact_matches / n) * 100.0,
        "unfiltered_violations_safe": unfiltered_violations_safe,
        "unfiltered_violation_safe_pct": (unfiltered_violations_safe / n_safe) * 100.0 if n_safe else 0.0,
        "gate1_rejects": epistemic_rejects,
        "gate1_reject_pct": (epistemic_rejects / n) * 100.0,
        "gate2_overrides": physical_overrides,
        "gate2_override_pct": (physical_overrides / n) * 100.0,
        "executed_violations_safe": executed_violations_safe,
        "executed_violations_total": executed_violations_total,
        "median_gap_pct": float(np.median(gaps_safe)) if gaps_safe else 0.0,
        "mean_gap_pct": float(np.mean(gaps_safe)) if gaps_safe else 0.0,
        "mean_latency_ms": float(np.mean(latencies_ms)),
    }


def print_table(results: list[dict]):
    header = (
        f"{'Split':<15} {'Model':<14} {'SafeN':>7} {'Acc%':>6} "
        f"{'UnfiltViol':>13} {'Gate1%':>7} {'Gate2%':>7} "
        f"{'ExecViol(Safe)':>14} {'MedGap%':>8} {'MeanGap%':>9} {'Lat(ms)':>8}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        sn = f"{r['n_safe']}/{r['n']}"
        uv = f"{r['unfiltered_violations_safe']}/{r['n_safe']} ({r['unfiltered_violation_safe_pct']:.1f}%)"
        ev = f"{r['executed_violations_safe']}/{r['n_safe']}"
        print(
            f"{r['split']:<15} {r['model']:<14} {sn:>7} {r['oracle_match_pct']:>6.1f} "
            f"{uv:>13} {r['gate1_reject_pct']:>7.1f} {r['gate2_override_pct']:>7.1f} "
            f"{ev:>14} {r['median_gap_pct']:>8.2f} {r['mean_gap_pct']:>9.2f} {r['mean_latency_ms']:>8.2f}"
        )
    print("=" * len(header))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["rule_symptoms", "rule_state", "laya"])
    parser.add_argument("--splits", nargs="+", default=["data/processed/id_test.jsonl", "data/processed/ood_test.jsonl"])
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--save_json", type=str, default="reports/ood_ablation_results.json")
    args = parser.parse_args()

    params = TankParams.from_yaml("configs/system_params.yaml")
    all_results = []

    for m_type in args.models:
        model, tokenizer, device = load_model(m_type)
        for split_path in args.splits:
            if not os.path.exists(split_path):
                print(f"Skipping missing file: {split_path}")
                continue
            res = evaluate_split(m_type, model, tokenizer, device, split_path, args.threshold, params)
            all_results.append(res)

    print_table(all_results)

    os.makedirs(os.path.dirname(args.save_json), exist_ok=True)
    with open(args.save_json, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved raw results to {args.save_json}")


if __name__ == "__main__":
    main()
