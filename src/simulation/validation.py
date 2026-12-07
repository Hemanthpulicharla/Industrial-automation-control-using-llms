import numpy as np
from scipy.integrate import solve_ivp, trapezoid
from src.core_math.dynamics import TankParams, plant_dynamics, steady_state
from src.simulation.simulator import TwoTankSimulator

def run_validation_suite():
    print("=== DIGITAL TWIN VALIDATION SUITE ===")
    params = TankParams.from_yaml("configs/system_params.yaml")
    
    # Target nominal state for testing
    h2_target = 0.10
    h10, h20, qin0 = steady_state(h2_target, params)
    
    # ---------------------------------------------------------
    # TEST 1: Steady-State Convergence Check
    # ---------------------------------------------------------
    print("\n[Test 1] Steady-State Convergence Check...")
    # Zero noise to strictly check mathematical convergence
    sim = TwoTankSimulator(params, dt=1.0, noise_variance=0.0) 
    
    # Run for a long time (2000 seconds) from empty tanks
    for _ in range(2000):
        sim.step(qin0)
        
    h1_final, h2_final = sim.true_state
    err_h1 = abs(h1_final - h10)
    err_h2 = abs(h2_final - h20)
    
    print(f"  Target: h1={h10:.5f}, h2={h20:.5f}")
    print(f"  Actual: h1={h1_final:.5f}, h2={h2_final:.5f}")
    
    if err_h1 < 1e-4 and err_h2 < 1e-4:
        print("  [PASSED] Plant converges precisely to analytical equilibrium.")
    else:
        print("  [FAILED] Plant does not match analytical steady state.")

    # ---------------------------------------------------------
    # TEST 2: Solver Convergence / Tolerance Sweep
    # ---------------------------------------------------------
    print("\n[Test 2] Solver Tolerance Independence Check...")
    tolerances = [1e-3, 1e-6, 1e-9]
    endpoints = []
    
    for tol in tolerances:
        sol = solve_ivp(
            fun=lambda t, y: plant_dynamics(t, y, qin0, params),
            t_span=(0, 500),
            y0=[0.0, 0.0],
            method='RK45',
            rtol=tol,
            atol=tol * 1e-3
        )
        endpoints.append(sol.y[:, -1])
        
    diff_mid = np.linalg.norm(endpoints[1] - endpoints[0])
    diff_tight = np.linalg.norm(endpoints[2] - endpoints[1])
    
    print(f"  Deviation (1e-3 to 1e-6): {diff_mid:.2e}")
    print(f"  Deviation (1e-6 to 1e-9): {diff_tight:.2e}")
    
    # As long as the tighter tolerance doesn't wildly change the answer, we are physics-bound
    if diff_tight < 1e-5:
        print("  [PASSED] Results are independent of solver step-size/tolerance.")
    else:
        print("  [FAILED] Solver settings significantly alter simulation physics.")

    # ---------------------------------------------------------
    # TEST 3: Mass Balance Check (Conservation of Volume)
    # ---------------------------------------------------------
    print("\n[Test 3] Mass Balance (Conservation Law) Check...")
    # Use the history from Test 1
    t_history = np.array(sim.history['t'])
    h2_history = np.array(sim.history['h2_true'])
    
    # V_final - V_initial
    vol_initial = 0.0
    vol_final = (params.A1 * h1_final) + (params.A2 * h2_final)
    delta_V = vol_final - vol_initial
    
    # Net Inflow = Integral of q_in(t) dt
    q_in_array = np.full_like(t_history, qin0)
    total_in = trapezoid(q_in_array, t_history)
    
    # Net Outflow = Integral of q_out(t) dt = Integral of a2*sqrt(2*g*h2(t)) dt
    q_out_array = params.a2 * np.sqrt(2 * params.g * h2_history)
    total_out = trapezoid(q_out_array, t_history)
    
    net_accumulated = total_in - total_out
    mass_error = abs(delta_V - net_accumulated)
    
    print(f"  Actual Volume Change: {delta_V:.5f} m^3")
    print(f"  Integrated Net Flow:  {net_accumulated:.5f} m^3")
    print(f"  Conservation Error:   {mass_error:.2e}")
    
    if mass_error < 1e-3:
        print("  [PASSED] Mass balance is strictly conserved over time.")
    else:
        print("  [FAILED] System is leaking/creating virtual fluid.")

if __name__ == "__main__":
    run_validation_suite()