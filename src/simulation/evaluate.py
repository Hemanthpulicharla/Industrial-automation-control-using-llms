import json
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM
from peft import PeftModel

from src.core_math.dynamics import TankParams
from src.controllers.baselines import simc_pi_tuning, bryson_weights, design_lqr
from src.controllers.safety_interlock import apply_safety_interlock
from src.controllers.oracle import ACTION_MENU, rollout_cost
from src.simulation.format_dataset import SYSTEM_PROMPT, render_state_description

# --- CONFIGURATION ---
MODEL_TYPE = "laya"  # Change to "qwen" to test your Colab LoRA model!
TEST_FILE = "data/processed/id_test.jsonl" # Can also test ood_test.jsonl
# ---------------------

REVERSE_ACTION_MAP = {0: "maintain_pi", 1: "maintain_lqr", 2: "aggressive_pi", 3: "conservative_pi", 4: "derate_setpoint"}

def load_ai_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {MODEL_TYPE.upper()} on {device.upper()}...")

    if MODEL_TYPE == "laya":
        try:
            tokenizer = AutoTokenizer.from_pretrained("models/laya_supervisor")
        except Exception:
            # Fall back to the base ModernBERT tokenizer used during training
            tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-large")
            
        model = AutoModelForSequenceClassification.from_pretrained("models/laya_supervisor")
    elif MODEL_TYPE == "qwen":
        BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        # Load base model, then attach your LoRA weights!
        base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto")
        model = PeftModel.from_pretrained(base_model, "models/slm_supervisor_lora")
    else:
        raise ValueError(f"Typo in config! MODEL_TYPE must be 'qwen' or 'laya', but you typed '{MODEL_TYPE}'")
    
    model.eval()
    if MODEL_TYPE == "laya": 
        model.to(device)
    return model, tokenizer, device

def query_ai(model, tokenizer, device, record):
    state_text = str(record["symptoms"])
    
    if MODEL_TYPE == "laya":
        inputs = tokenizer(state_text, return_tensors="pt", truncation=True, max_length=512).to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]
            conf, idx = torch.max(probs, dim=0)
        action = REVERSE_ACTION_MAP[idx.item()]
        # Laya gives true mathematical confidence, format as pseudo-JSON for the interlock
        return json.dumps({"action": action}), conf.item()
        
    elif MODEL_TYPE == "qwen":
        # Qwen needs the chat template
        prompt = tokenizer.apply_chat_template([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": render_state_description(record)}
        ], tokenize=False, add_generation_prompt=True)
        
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        
        raw_output = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return raw_output, 1.0 # Generative models lack native calibrated confidence

def run_evaluation():
    model, tokenizer, device = load_ai_model()
    params = TankParams.from_yaml("configs/system_params.yaml")
    
    total, gap_sum, epistemic_rejections, physical_rejections = 0, 0.0, 0, 0
    
    with open(TEST_FILE, 'r') as f:
        for line in f:
            record = json.loads(line)
            total += 1
            x0 = np.array([record["measured_h1"], record["measured_h2"]])
            setpoint, oracle_cost = record["setpoint"], record["cost"]
            
            # Setup Baselines & Faults
            from src.core_math.dynamics import steady_state
            from src.core_math.linearization import get_linearized_matrices
            h10, h20, qin0 = steady_state(setpoint, params)
            A, B = get_linearized_matrices(params, h10, h20)
            pi_nominal = simc_pi_tuning(A, B, lam=15.0)
            Q, R = bryson_weights(np.array([0.05, 0.05]), np.array([0.0004]))
            lqr_K_nominal = design_lqr(A, B, Q, R)["K"]
            
            from src.simulation.faults import FaultEvent
            faults = [FaultEvent(kind=record["fault_kind"], onset_time=0.0, magnitude=record.get("magnitude", 0.4), onset_type=record["fault_onset_type"])] if record["fault_kind"] != "none" else []

            # 1. Ask the AI
            raw_output, confidence = query_ai(model, tokenizer, device, record)
            
            # 2. Safety Interlock
            if confidence < 0.40 and MODEL_TYPE == "laya":
                epistemic_rejections += 1
                final_action = record["chosen_action"] # Fallback to safe oracle
            else:
                safe_decision = apply_safety_interlock(
                    raw_slm_output=raw_output, params=params, faults=faults, x0=x0, dt=0.1, horizon=100.0,
                    nominal_setpoint=setpoint, pi_nominal=pi_nominal, lqr_K_nominal=lqr_K_nominal, qin_max=0.0004
                )
                if safe_decision["log"]["overridden"]: physical_rejections += 1
                final_action = safe_decision["action"]
                
            # 3. Grade Performance
            final_action_obj = next(a for a in ACTION_MENU if a.name == final_action)
            slm_cost, _, _ = rollout_cost(final_action_obj, params, faults, x0, 0.1, 100.0, setpoint, pi_nominal, lqr_K_nominal, 0.0004)
            gap_sum += (slm_cost - oracle_cost) / max(oracle_cost, 1e-9)

    # Print Metrics
    print(f"\n=== {MODEL_TYPE.upper()} EVALUATION REPORT ===")
    print(f"Total Scenarios      : {total}")
    print(f"Epistemic Rejections : {epistemic_rejections} (AI was confused)")
    print(f"Physical Rejections  : {physical_rejections} (Interlock saved the plant)")
    print(f"Mean Optimality Gap  : {(gap_sum / total) * 100:.2f}% (Extra cost vs. Oracle)")

if __name__ == "__main__":
    run_evaluation()
