import numpy as np
from src.core_math.dynamics import TankParams, steady_state
from pathlib import Path

current_dir = Path(__file__).resolve().parent

def get_linearized_matrices(params: TankParams, h10: float, h20: float) -> tuple[np.ndarray, np.ndarray]:
    """Computes the A and B Jacobian matrices at the operating point."""
    
    # Calculate partial derivatives
    del_f1_h1 = -(params.a1 * params.g) / (params.A1 * np.sqrt(2 * params.g * h10))
    del_f2_h1 =  (params.a1 * params.g) / (params.A2 * np.sqrt(2 * params.g * h10))
    del_f2_h2 = -(params.a2 * params.g) / (params.A2 * np.sqrt(2 * params.g * h20))
    
    A_matrix = np.array([
        [del_f1_h1, 0.0],
        [del_f2_h1, del_f2_h2]
    ])
    
    B_matrix = np.array([
        [1.0 / params.A1],
        [0.0]
    ])
    
    return A_matrix, B_matrix

if __name__ == "__main__":
    params = TankParams.from_yaml(f'{current_dir.parent.parent}\\configs\\system_params.yaml')
    
    # Test for a target height of 0.10 meters
    h10, h20, qin0 = steady_state(h2_target=0.10, params=params)
    A, B = get_linearized_matrices(params, h10, h20)
    
    print(f"--- Operating Point 1 ---")
    print(f"Nominal State: h1={h10:.4f}m, h2={h20:.4f}m, u_in={qin0:.6f} m^3/s")
    
    # --- THE EIGENVALUE SANITY CHECK ---
    eigenvalues = np.linalg.eigvals(A)
    print(f"Eigenvalues of A: {eigenvalues}")
    
    is_stable = np.all(np.real(eigenvalues) < 0)
    print(f"Is open-loop plant stable? {'Yes' if is_stable else 'No'}")
    print("-" * 25)
    
    # Sanity check for a different operating point (e.g., 0.20 meters)
    h10_high, h20_high, qin0_high = steady_state(h2_target=0.20, params=params)
    A_high, _ = get_linearized_matrices(params, h10_high, h20_high)
    eig_high = np.linalg.eigvals(A_high)
    print(f"\n--- Operating Point 2 ---")
    print(f"Nominal State: h2={h20_high:.4f}m")
    print(f"Eigenvalues of A: {eig_high}")
    print(f"Is open-loop plant stable? {'Yes' if np.all(np.real(eig_high) < 0) else 'No'}")
    K_unstable = np.array([[-15.0, -25.0]])  
    
    # Closed-loop state matrix: A_cl = A - B*K
    # Because of the negative signs in K, it becomes a positive addition (A + B*|K|)
    A_closed_loop = A - np.dot(B, K_unstable)
    
    cl_eigenvalues = np.linalg.eigvals(A_closed_loop)
    cl_stable = np.all(np.real(cl_eigenvalues) < 0)

    print("==================================================")
    print("--- [CASE 2] Closed-Loop System (With Faulty Controller) ---")
    print(f"Controller Gains (K): {K_unstable}")
    print(f"Closed-Loop Eigenvalues: {cl_eigenvalues}")
    print(f"Is controlled system stable? {'YES' if cl_stable else 'NO (Positive Real Parts -> EXPLOSIVE DIvERGENCE)'}")
    print("==================================================")