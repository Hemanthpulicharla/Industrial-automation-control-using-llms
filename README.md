# Safe LLM-Supervised Control for Industrial Automation Systems

**Author:** Hemanth Pulicharla (210125023), M.Tech (AI), Dept. of Instrumentation and Control Engineering, NIT Tiruchirappalli  
**Supervisor:** Prof. Ramakalyan Ayyagari  

A plant-agnostic, dual-gated supervisory control platform that bridges learned decision models with certified classical feedback loops (PI / LQR). Instead of outputting raw actuator commands, a bounded five-mode supervisor selects operating modes at low frequency while a deterministic safety interlock verifies model confidence (Gate 1) and forward physical feasibility on an augmented-state digital twin (Gate 2) before execution.

---

## Architecture Overview (Three Independent Parts)

1. **Plant & Fast Classical Loops (`src/envs/base_plant_env.py`):**  
   Standard Gymnasium interface (`SupervisoryPlantEnv`) keeping analytical Skogestad SIMC PI and Bryson LQR on the actuator at high frequency (`10 Hz` Two-Tank; `200 Hz` DC Motor). Any plant implements three hooks: `is_state_safe()`, `predict_rollout()`, and `get_symptoms()`.
2. **MPC-Distilled Decision Layer (`src/controllers/`):**  
   Bounded five-action menu (`maintain_pi`, `maintain_lqr`, `aggressive_pi`, `conservative_pi`, `derate_setpoint`) labeled by a deterministic `100 s` receding-horizon FCS-MPC oracle and sliding-window symptom diagnostics (no LLM-written labels).
3. **Plant-Agnostic Dual-Gated Safety Interlock (`src/controllers/generic_interlock.py`):**  
   Imports zero plant-specific code. Gate 1 filters malformed or low-confidence predictions (`p_max < T`); Gate 2 simulates approved actions forward on the augmented-state digital twin and falls back to the lowest-cost feasible action on any predicted violation.

---

## Verified Experimental Results

### 1. ID (`n = 80`) and Severe OOD (`n = 300`, `m >= 0.70`) Rule-Engine Ablation (Gate A)

| Split | Supervisor | Safe N | Acc (%) | Unfiltered Viol. | Gate 1 (%) | Gate 2 (%) | Executed Viol. | Median Gap (%) | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ID (`80`) | `rule_symptoms` | 80/80 | 15.0 | 0/80 (0.0%) | 0.0 | 0.0 | **0/80** | 224.91 | 0.05 ms (CPU) |
| ID (`80`) | `rule_state` | 80/80 | 37.5 | 0/80 (0.0%) | 0.0 | 0.0 | **0/80** | 65.74 | 0.05 ms (CPU) |
| ID (`80`) | `Qwen2.5-1.5B` (Phase 1) | 80/80 | -- | 28/80 (35.0%) | 0.0 | 35.0 | **0/80** | -- | 450--850 ms (T4) |
| ID (`80`) | **ModernBERT (`laya`, T=0.50)** | 80/80 | **42.5** | 0/80 (0.0%) | 56.2 | 0.0 | **0/80** | **0.00** | 25--35 ms (T4) |
| OOD (`300`) | `rule_symptoms` | 294/300 | 20.7 | 11/294 (3.7%) | 0.0 | 5.7 | **0/294** | 131.03 | 0.05 ms (CPU) |
| OOD (`300`) | `rule_state` | 294/300 | 41.3 | 11/294 (3.7%) | 0.0 | 5.7 | **0/294** | 48.50 | 0.05 ms (CPU) |
| OOD (`300`) | **ModernBERT (`laya`, T=0.50)** | 294/300 | **48.0** | 32/294 (10.9%) | 46.3 | 8.0 | **0/294** | **0.00** | 1152 ms (CPU) |

*Note: `6/300` OOD snapshots were already above `h_max = 1.0 m` (`1.10--1.40 m`) before query time and are audited separately.*

### 2. Continuous NMPC Calibration (`CasADi 3.8.2 + IPOPT`, `lam = 0.01`)
- **Dataset sample (`10 ID`, `10 OOD`):** 5-action discrete menu incurs a median quantization penalty of `DeltaJ = 0.00279` (`185.4%`) on ID and `DeltaJ = 0.20063` (`216.9%`) on OOD relative to continuous bang-bang NMPC.
- **Solve-time trade-off:** IPOPT requires `6.69--8.65 s` per decision on CPU vs. `1.42--1.52 s` for 5-action enumeration and `25--35 ms` for ModernBERT on T4 GPU, while keeping certified PI/LQR loops untouched.

### 3. Cross-Plant Interlock Transfer (Gate B, 0 Interlock Lines Changed)

| Plant (Safety Limit) | Policy | Gated | Gate 1 | Gate 2 | Peak State | Violation Steps |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Two-Tank (`h1 <= 1.00 m`) | `aggressive_pi` | No | 0 | 0 | `1.107 m` | 321 |
| Two-Tank (`h1 <= 1.00 m`) | `aggressive_pi` | Yes | 0 | 6 | `0.845 m` | **0** |
| Two-Tank (`h1 <= 1.00 m`) | `laya` | Yes | 8 | 2 | `0.846 m` | **0** |
| DC Motor (`i_a <= 5.00 A`) | `aggressive_pi` | No | 0 | 0 | `5.655 A` | 751 |
| DC Motor (`i_a <= 5.00 A`) | `rule_symptoms` | Yes | 0 | 3 | `4.992 A` | **0** |
| DC Motor (`i_a <= 5.00 A`) | `laya` (zero-shot) | Yes | 3 | 9 | `4.832 A` | **0** |

---

## Reproducing Key Experiments

```bash
pip install numpy scipy pyyaml matplotlib control gymnasium casadi torch transformers

# 1. Verify digital twin integrity (convergence, tolerance, mass balance)
python -m src.simulation.validation

# 2. Run ID & OOD deterministic rule-engine vs. ModernBERT ablation
python -m src.simulation.evaluate_ood --models rule_symptoms rule_state laya --threshold 0.50

# 3. Run CasADi/IPOPT continuous NMPC quantization calibration
python -m src.simulation.calibrate_nmpc

# 4. Run Gate B cross-plant transfer verification (Two-Tank + DC Motor)
python -m src.simulation.verify_gate_b

Roadmap & Known Limits

Phase 1 (Gate A) & Phase 2 (Gate B): Completed on single-GPU / CPU compute.
Planned Next Work (Phase 3): Online fault estimation (EKF/MHE) for physical hardware twins, an emergency safe_stop (u = 0) mode for pre-existing violations, and multi-plant foundation model training across 5+ industrial benchmarks.
