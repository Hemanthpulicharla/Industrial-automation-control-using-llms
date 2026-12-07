import numpy as np
import matplotlib.pyplot as plt
import json

from src.core_math.dynamics import TankParams, steady_state
from src.core_math.linearization import get_linearized_matrices
from src.controllers.baselines import simc_pi_tuning, PIController, bryson_weights, design_lqr
from src.simulation.simulator import TwoTankSimulator
from src.simulation.faults import FaultEvent
from src.controllers.justification import diagnose_symptoms
from src.controllers.safety_interlock import apply_safety_interlock
from src.controllers.oracle import ACTION_MENU

# Import evaluation loader
from src.simulation.evaluate import load_ai_model, query_ai

def run_live_demo():
    print("=== LIVE AI-SUPERVISED CONTROL DEMO ===")
    
    # 1. Load AI Supervisor
    model, tokenizer, device = load_ai_model()
    
    # 2. Setup Physical Plant
    params = TankParams.from_yaml("configs/system_params.yaml")
    dt = 0.1
    qin_max = 0.0004
    nominal_setpoint = 0.12
    current_setpoint = nominal_setpoint
    
    h10, h20, qin0 = steady_state(nominal_setpoint, params)
    A, B = get_linearized_matrices(params, h10, h20)
    
    # Setup classical controllers
    pi_nominal = simc_pi_tuning(A, B, lam=15.0)
    pi_controller = PIController(pi_nominal, dt, u_min=-qin0, u_max=qin_max - qin0)
    
    Q, R = bryson_weights(np.array([0.05, 0.05]), np.array([qin_max]))
    lqr_K_nominal = design_lqr(A, B, Q, R)["K"]

    sim = TwoTankSimulator(params, dt=dt, noise_variance=1e-8)
    sim.reset(initial_state=[h10, h20])
    
    # 3. Define Fault: 60% Blockage at t = 100s
    faults = [FaultEvent(kind="blockage_a1", onset_time=100.0, magnitude=0.6, onset_type="abrupt")]
    
    # --- TRACKING VARIABLES (INITIALIZED TO PREVENT UNBOUND ERROR) ---
    active_controller = "lqr"
    action_obj = next(a for a in ACTION_MENU if a.name == f"maintain_{active_controller}")
    h1_eq, h2_eq, qin_eq = h10, h20, qin0
    ai_interventions = []
    
    print(f"Starting real-time simulation with active controller: {active_controller.upper()}...")
    
    steps = int(300 / dt)
    for step in range(steps):
        t = step * dt
        meas = sim.measure_state()
        
        # --- AI DECISION INTERVAL (Every 20 seconds) ---
        if t > 0 and abs(t % 20.0) < (dt / 2):
            print(f"\n[t={t:.1f}s] AI Supervisor analyzing plant...")
            
            # 1. Diagnose Symptoms
            formatted_history = {
                "t": sim.history["t"],
                "h1_meas": sim.history["h1_meas"],
                "h2_meas": sim.history["h2_meas"],
                "q_in": sim.history["q_in"]
            }
            symptoms = diagnose_symptoms(formatted_history, current_setpoint, qin_max)
            
            # 2. Query AI
            record = {
                "setpoint": current_setpoint,
                "measured_h1": meas[0],
                "measured_h2": meas[1],
                "controller_running": active_controller,
                "symptoms": symptoms
            }
            raw_output, conf = query_ai(model, tokenizer, device, record)
            print(f"  -> AI Suggests: {raw_output} (Confidence: {conf*100:.1f}%)")
            
            # 3. Deterministic Safety Interlock Gate
            safe_decision = apply_safety_interlock(
                raw_slm_output=raw_output,
                params=params,
                faults=faults,
                x0=meas,
                dt=dt,
                horizon=100.0,
                nominal_setpoint=current_setpoint,
                pi_nominal=pi_nominal,
                lqr_K_nominal=lqr_K_nominal,
                qin_max=qin_max
            )
            
            action_name = safe_decision["action"]
            if safe_decision["log"]["overridden"]:
                print(f"  -> INTERLOCK TRIGGERED: Unsafe AI action overridden to {action_name}")
            else:
                print(f"  -> Action Approved: {action_name}")
            
            ai_interventions.append((t, action_name))
            
            # 4. Apply Supervisory Action
            action_obj = next(a for a in ACTION_MENU if a.name == action_name)
            active_controller = action_obj.controller
            
            # Non-compounding setpoint scale
            current_setpoint = nominal_setpoint * action_obj.setpoint_scale
            h1_eq, h2_eq, qin_eq = steady_state(current_setpoint, params)
            
            if active_controller == "pi":
                pi_controller.Kc = pi_nominal.Kc * action_obj.gain_scale
                pi_controller.tau_I = pi_nominal.tau_I
                pi_controller.u_min = -qin_eq
                pi_controller.u_max = qin_max - qin_eq

        # --- CLASSICAL EXECUTION ---
        if active_controller == "pi":
            delta_u = pi_controller.step(current_setpoint - meas[1])
            u = np.clip(qin_eq + delta_u, 0.0, qin_max)
        else:
            delta_x = meas - np.array([h1_eq, current_setpoint])
            delta_u = - (lqr_K_nominal * action_obj.gain_scale) @ delta_x
            delta_u_val = float(np.squeeze(delta_u))
            u = np.clip(qin_eq + delta_u_val, 0.0, qin_max)
            
        sim.step(u, active_faults=faults)

    # 4. Plot Trajectories
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    # Subplot 1: Controlled Output (Tank 2)
    ax1.plot(sim.history['t'], sim.history['h2_true'], label='Tank 2 (Controlled PV)', color='tab:blue', linewidth=2)
    ax1.axhline(nominal_setpoint, color='k', linestyle='--', label=f'Nominal SP ({nominal_setpoint:.2f}m)')
    ax1.axvline(100.0, color='r', linestyle=':', linewidth=2, label='Fault (60% Blockage)')
    
    for intervention in ai_interventions:
        ax1.axvline(intervention[0], color='g', alpha=0.3, linestyle='--')
        ax1.text(intervention[0], 0.08, intervention[1], rotation=90, color='green', fontsize=8)
        
    ax1.set_ylabel("Tank 2 Level (m)")
    ax1.set_title("Live AI-Supervised Closed-Loop Response (Starting Under LQR)")
    ax1.legend(loc="lower left")
    ax1.grid(True)

    # Subplot 2: Hidden Buffer State (Tank 1)
    ax2.plot(sim.history['t'], sim.history['h1_true'], label='Tank 1 Level (Buffer State)', color='tab:orange', linewidth=2)
    ax2.axhline(1.0, color='darkred', linestyle='--', label='Tank Overflow Limit (1.0m)')
    ax2.axvline(100.0, color='r', linestyle=':', linewidth=2)
    ax2.set_ylabel("Tank 1 Level (m)")
    ax2.set_xlabel("Time (s)")
    ax2.legend(loc="upper left")
    ax2.grid(True)

    plt.tight_layout()
    output_img = "live_demo_lqr_recovery.png"
    plt.savefig(output_img)
    print(f"\nSaved '{output_img}'. Simulation complete!")

if __name__ == "__main__":
    run_live_demo()
