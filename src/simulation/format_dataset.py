"""Format raw oracle records into chat-style instruction pairs for SLM
fine-tuning, with a split that keeps high-severity faults out of training
entirely (reserved for the Step 10 out-of-distribution generalization test).
"""

import json
import random
from collections import defaultdict

SYSTEM_PROMPT = """You are a supervisory decision layer for a two-tank liquid level control system.
Given the current measured state and diagnostic symptoms, choose exactly ONE action
from the following fixed menu, and provide a brief control-theory-grounded justification.

Available actions:
- maintain_pi: continue tracking with the nominal PI controller
- maintain_lqr: continue tracking with the nominal LQR controller
- aggressive_pi: switch to a more aggressive PI gain to close a growing error faster
- conservative_pi: switch to a more conservative PI gain to avoid saturation/overshoot
- derate_setpoint: accept a reduced, actuator-feasible setpoint rather than chase an unreachable target

Respond ONLY with a JSON object of the form:
{"action": "<one of the five action names above>", "reasoning": "<brief justification>"}"""


def render_state_description(record: dict) -> str:
    s = record["symptoms"]
    lines = [
        f"Setpoint: {record['setpoint']:.4f} m (Tank 2 target level)",
        f"Measured Tank 1 level: {record['measured_h1']:.4f} m",
        f"Measured Tank 2 level: {record['measured_h2']:.4f} m",
        f"Controller currently active: {record['controller_running'].upper()}",
        f"Tracking error: {s['error']:.4e} m",
        f"Error trend (last window): {s['error_trend']:.4e} m/s",
        f"Actuator saturation fraction (last window): {s['actuator_saturation_frac'] * 100:.1f}%",
        f"Tank 1 rising faster than nominal: {s['h1_rising']}",
    ]
    return "\n".join(lines)


def to_chat_record(record: dict) -> dict:
    assistant_obj = {"action": record["chosen_action"], "reasoning": record["justification"]}
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": render_state_description(record)},
            {"role": "assistant", "content": json.dumps(assistant_obj)},
        ]
    }


def split_dataset(records: list[dict], ood_threshold: float = 0.7, seed: int = 42) -> dict:
    rng = random.Random(seed)

    ood_test = [r for r in records if r["fault_kind"] != "none" and r["fault_severity_unit"] >= ood_threshold]
    pool = [r for r in records if not (r["fault_kind"] != "none" and r["fault_severity_unit"] >= ood_threshold)]

    by_kind = defaultdict(list)
    for r in pool:
        by_kind[r["fault_kind"]].append(r)

    train, val, id_test = [], [], []
    for group in by_kind.values():
        rng.shuffle(group)
        n = len(group)
        n_val = max(1, int(0.1 * n))
        n_test = max(1, int(0.1 * n))
        val.extend(group[:n_val])
        id_test.extend(group[n_val:n_val + n_test])
        train.extend(group[n_val + n_test:])

    return {"train": train, "val": val, "id_test": id_test, "ood_test": ood_test}


def format_and_split(input_path: str, output_dir: str, ood_threshold: float = 0.7, seed: int = 42) -> None:
    with open(input_path) as f:
        records = [json.loads(line) for line in f]

    splits = split_dataset(records, ood_threshold=ood_threshold, seed=seed)

    for name in ("train", "val"):
        with open(f"{output_dir}/{name}.jsonl", "w") as f:
            for r in splits[name]:
                f.write(json.dumps(to_chat_record(r)) + "\n")

    # Test sets keep raw fields (chosen_action, cost, symptoms) as ground
    # truth for evaluation -- the eval script rebuilds the prompt itself.
    for name in ("id_test", "ood_test"):
        with open(f"{output_dir}/{name}.jsonl", "w") as f:
            for r in splits[name]:
                f.write(json.dumps(r) + "\n")

    for name, split in splits.items():
        print(f"{name}: {len(split)} records")


if __name__ == "__main__":
    format_and_split("data/raw/dataset.jsonl", "data/processed")