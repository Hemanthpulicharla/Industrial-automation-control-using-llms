"""
Rigorous baseline controllers for the two-tank plant.
- PI controller tuned via Skogestad's SIMC method.
- LQR controller tuned via Bryson's rule.
"""

from dataclasses import dataclass
import numpy as np
import control

# ==========================================
# SIMC PI CONTROLLER
# ==========================================

@dataclass
class SimcParams:
    Kc: float       # proportional gain
    tau_I: float    # integral time [s]

def simc_pi_tuning(A: np.ndarray, B: np.ndarray, lam: float) -> SimcParams:
    """Derive PI gains from the linearized (A, B) model and a chosen
    closed-loop time constant lam.
    """
    assert abs(A[0, 1]) < 1e-12, "expected lower-triangular A for this plant"

    tau_a = -1.0 / A[0, 0]
    tau_b = -1.0 / A[1, 1]
    tau1, tau2 = max(tau_a, tau_b), min(tau_a, tau_b)

    Km = A[1, 0] * B[0, 0] / (A[0, 0] * A[1, 1])

    theta_eff = tau2 / 2.0
    Kc = tau1 / (Km * (lam + theta_eff))
    tau_I = min(tau1, 4.0 * (lam + theta_eff))
    return SimcParams(Kc=Kc, tau_I=tau_I)

class PIController:
    """Discrete PI controller with integrator clamping anti-windup."""
    def __init__(self, simc: SimcParams, dt: float, u_min: float = 0.0, u_max: float = 1.0):
        self.Kc = simc.Kc
        self.tau_I = simc.tau_I
        self.dt = dt
        self.u_min = u_min
        self.u_max = u_max
        self.integral = 0.0

    def step(self, error: float) -> float:
        trial_integral = self.integral + error * self.dt
        u_unclamped = self.Kc * (error + trial_integral / self.tau_I)
        u = np.clip(u_unclamped, self.u_min, self.u_max)

        if u == u_unclamped:       # not saturated: accept the integral update
            self.integral = trial_integral
        return float(u)

    def reset(self) -> None:
        self.integral = 0.0


# ==========================================
# BRYSON'S LQR CONTROLLER
# ==========================================

def bryson_weights(x_max: np.ndarray, u_max: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weights chosen via Bryson's rule: Q_ii = 1 / x_i_max^2, R_jj = 1 / u_j_max^2."""
    Q = np.diag(1.0 / np.asarray(x_max) ** 2)
    R = np.diag(1.0 / np.asarray(u_max) ** 2)
    return Q, R

def design_lqr(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray) -> dict:
    """Return the LQR gain K and closed-loop eigenvalues for A - B K."""
    K, S, closed_loop_poles = control.lqr(A, B, Q, R)
    is_stable = bool(np.all(np.real(closed_loop_poles) < 0))
    return {
        "K": np.asarray(K),
        "riccati_solution": np.asarray(S),
        "closed_loop_poles": closed_loop_poles,
        "stable": is_stable,
    }