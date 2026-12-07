import numpy as np
from scipy.integrate import solve_ivp
from src.core_math.dynamics import TankParams
from src.simulation.faults import FaultEvent, plant_dynamics_with_faults

class TwoTankSimulator:
    def __init__(self, params: TankParams, dt: float = 0.1, noise_variance: float = 1e-6):
        """
        Discrete-time simulator wrapping the continuous-time ODEs.
        Mimics a real-world digital control loop (PLC/Microcontroller).
        """
        self.params = params
        self.dt = dt
        self.noise_std = np.sqrt(noise_variance)
        
        self.reset()

    def reset(self, initial_state: list[float] = [0.0, 0.0]):
        """Resets the simulation to time t=0."""
        self.t = 0.0
        self.true_state = np.array(initial_state, dtype=float)
        
        # History logs for plotting and LLM dataset generation
        self.history = {
            't': [self.t],
            'h1_true': [self.true_state[0]],
            'h2_true': [self.true_state[1]],
            'h1_meas': [self.measure_state()[0]],
            'h2_meas': [self.measure_state()[1]],
            'q_in': []  # Will lag by 1 index since input drives the *next* state
        }

    def measure_state(self) -> np.ndarray:
        """
        Simulates noisy sensor readings. 
        The controller/LLM should only ever see this, not the true state.
        """
        noise = np.random.normal(0, self.noise_std, size=2)
        measured = self.true_state + noise
        return np.maximum(measured, 0.0)  # Sensors shouldn't read negative fluid

    def step(self, qin: float, active_faults: list[FaultEvent] = None) -> tuple[np.ndarray, bool]:
        """
        Advances the plant by one time step dt holding qin constant (Zero-Order Hold).
        Now includes fault injection mapping!
        """
        if active_faults is None:
            active_faults = []
            
        # 1. Integrate ODEs from t to t + dt using the FAULT-AWARE dynamics
        sol = solve_ivp(
            fun=lambda t, y: plant_dynamics_with_faults(t, y, qin, self.params, active_faults),
            t_span=(self.t, self.t + self.dt),
            y0=self.true_state,
            method='RK45',
        )
        
        if not sol.success:
            raise RuntimeError(f"ODE Solver failed at t={self.t}: {sol.message}")

        # 2. Update time and true state
        self.t += self.dt
        self.true_state = sol.y[:, -1]
        
        # 3. Get noisy measurement
        meas_state = self.measure_state()

        # 4. Log data
        self.history['t'].append(self.t)
        self.history['h1_true'].append(self.true_state[0])
        self.history['h2_true'].append(self.true_state[1])
        self.history['h1_meas'].append(meas_state[0])
        self.history['h2_meas'].append(meas_state[1])
        self.history['q_in'].append(qin)

        # 5. Check for physical bounds (Overflow condition)
        # Let's say the tanks are 1.0 meters tall
        done = bool(np.any(self.true_state > 1.0))

        return meas_state, done