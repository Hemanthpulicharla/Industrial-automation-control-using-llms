"""Plant 2 Gymnasium environment: Armature-Controlled DC Motor (Gate B).

First-principles coupled electromechanics:
    di_a/dt   = (V_a - R_a * i_a - K_e * omega) / L_a
    domega/dt = (K_t * i_a - b * omega - tau_L(t)) / J

Fault dichotomy (exact analog of Tank 1 overflow under blockage):
    Under a mechanical load-torque jam (tau_L spike), a blind SISO speed PI
    controller winds up voltage V_a and drives armature current i_a above
    the thermal burnout limit (I_max = 5.0 A). Full-state LQR / derating
    protects armature current while maintaining bounded safe operation.
"""

from dataclasses import dataclass
import gymnasium as gym
import numpy as np
from scipy.linalg import solve_continuous_are

from src.envs.base_plant_env import SupervisoryPlantEnv, STANDARD_ACTION_NAMES


@dataclass
class DCMotorParams:
    Ra: float = 1.0       # Armature resistance [Ohm]
    La: float = 0.05      # Armature inductance [H]
    J: float = 0.02       # Rotor inertia [kg m^2]
    b: float = 0.005      # Viscous friction [N m s/rad]
    Kt: float = 0.15      # Torque constant [N m/A]
    Ke: float = 0.15      # Back-EMF constant [V s/rad]
    V_max: float = 24.0   # Supply voltage ceiling [V]
    I_max: float = 5.0    # Thermal winding overcurrent limit [A]
    omega_max: float = 250.0  # Overspeed ceiling [rad/s]
    tau_load_nom: float = 0.05  # Nominal mechanical load torque [N m]


ACTION_SPECS = {
    "maintain_pi":     {"controller": "pi",  "gain_scale": 1.0, "sp_scale": 1.0},
    "maintain_lqr":    {"controller": "lqr", "gain_scale": 1.0, "sp_scale": 1.0},
    "aggressive_pi":   {"controller": "pi",  "gain_scale": 1.5, "sp_scale": 1.0},
    "conservative_pi": {"controller": "pi",  "gain_scale": 0.5, "sp_scale": 1.0},
    "derate_setpoint": {"controller": "lqr", "gain_scale": 1.0, "sp_scale": 0.8},
}


def motor_steady_state(omega_ref: float, params: DCMotorParams, tau_load: float | None = None) -> tuple[float, float, float]:
    tl = params.tau_load_nom if tau_load is None else tau_load
    ia0 = (params.b * omega_ref + tl) / params.Kt
    va0 = params.Ra * ia0 + params.Ke * omega_ref
    return ia0, omega_ref, va0


def motor_dynamics(state: np.ndarray, Va: float, tau_load: float, p: DCMotorParams) -> np.ndarray:
    ia, omega = state
    dia = (Va - p.Ra * ia - p.Ke * omega) / p.La
    domega = (p.Kt * ia - p.b * omega - tau_load) / p.J
    return np.array([dia, domega], dtype=float)


def rk4_step(state: np.ndarray, Va: float, tau_load: float, dt: float, p: DCMotorParams) -> np.ndarray:
    k1 = motor_dynamics(state, Va, tau_load, p)
    k2 = motor_dynamics(state + 0.5 * dt * k1, Va, tau_load, p)
    k3 = motor_dynamics(state + 0.5 * dt * k2, Va, tau_load, p)
    k4 = motor_dynamics(state + dt * k3, Va, tau_load, p)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


class DCMotorGymEnv(SupervisoryPlantEnv):
    """Armature-controlled DC Motor implementing the identical SupervisoryPlantEnv contract."""

    def __init__(
        self,
        params: DCMotorParams | None = None,
        nominal_speed: float = 80.0,
        dt: float = 0.005,
        supervisory_period: float = 0.5,
        episode_duration: float = 6.0,
        rollout_horizon: float = 3.0,
        fault_onset_time: float = 2.0,
        fault_load_torque: float = 0.36,
        noise_std: tuple[float, float] = (0.01, 0.05),
        initial_controller: str = "lqr",
    ):
        super().__init__(STANDARD_ACTION_NAMES)
        self.params = params or DCMotorParams()
        self.nominal_speed = float(nominal_speed)
        self.current_speed_sp = float(nominal_speed)
        self.dt = float(dt)
        self.supervisory_period = float(supervisory_period)
        self.episode_duration = float(episode_duration)
        self.rollout_horizon = float(rollout_horizon)
        self.fault_onset_time = float(fault_onset_time)
        self.fault_load_torque = float(fault_load_torque)
        self.noise_std = noise_std
        self.initial_controller = initial_controller

        self.observation_space = gym.spaces.Box(
            low=np.array([-15.0, -50.0], dtype=np.float32),
            high=np.array([15.0, 300.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Classical controllers: PI for speed + Bryson LQR for [i_a, omega]
        p = self.params
        self.ia0, self.w0, self.va0 = motor_steady_state(self.nominal_speed, p)
        A = np.array([
            [-p.Ra / p.La, -p.Ke / p.La],
            [p.Kt / p.J,   -p.b / p.J],
        ])
        B = np.array([[1.0 / p.La], [0.0]])
        Q = np.diag([1.0 / (0.8 ** 2), 1.0 / (10.0 ** 2)])   # Bryson: tight current protection
        R = np.array([[1.0 / (p.V_max ** 2)]])
        P = solve_continuous_are(A, B, Q, R)
        self.lqr_K = (np.linalg.inv(R) @ B.T @ P).reshape(2)

        # Nominal speed PI gains (V per rad/s)
        self.pi_Kc = 0.45
        self.pi_Ki = 1.60

        self.state = np.array([self.ia0, self.w0], dtype=float)
        self.pi_integral = 0.0
        self.active_controller = initial_controller
        self.t = 0.0
        self.violation_steps = 0
        self.rng = np.random.default_rng(42)
        self.history = {}

    def _active_torque(self, t_abs: float) -> float:
        return self.fault_load_torque if t_abs >= self.fault_onset_time else self.params.tau_load_nom

    def _measure(self) -> np.ndarray:
        return self.state + np.array([
            self.rng.normal(0.0, self.noise_std[0]),
            self.rng.normal(0.0, self.noise_std[1]),
        ])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = np.array([self.ia0, self.w0], dtype=float)
        self.current_speed_sp = self.nominal_speed
        self.pi_integral = 0.0
        self.active_controller = self.initial_controller
        self.t = 0.0
        self.violation_steps = 0
        self.history = {
            "t": [0.0],
            "ia_true": [float(self.state[0])],
            "omega_true": [float(self.state[1])],
            "ia_meas": [float(self.state[0])],
            "omega_meas": [float(self.state[1])],
            "Va": [float(self.va0)],
        }
        return self.state.astype(np.float32), {"t": 0.0, "safe": True}

    def is_state_safe(self, state: np.ndarray) -> bool:
        ia, omega = float(state[0]), float(state[1])
        return bool(-self.params.I_max <= ia <= self.params.I_max and 0.0 <= omega <= self.params.omega_max)

    def _compute_voltage(self, meas: np.ndarray, action_name: str, pi_int: float) -> tuple[float, float]:
        spec = ACTION_SPECS[action_name]
        sp = self.nominal_speed * spec["sp_scale"]
        ia_eq, w_eq, va_eq = motor_steady_state(sp, self.params)

        if spec["controller"] == "pi":
            err = sp - meas[1]
            Kc = self.pi_Kc * spec["gain_scale"]
            Ki = self.pi_Ki * spec["gain_scale"]
            raw_du = Kc * err + Ki * pi_int
            u = float(np.clip(va_eq + raw_du, 0.0, self.params.V_max))
            # Anti-windup clamping
            if 0.0 < (va_eq + raw_du) < self.params.V_max:
                pi_int = pi_int + err * self.dt
            return u, pi_int
        else:
            dx = meas - np.array([ia_eq, w_eq])
            du = float(-(self.lqr_K * spec["gain_scale"]) @ dx)
            u = float(np.clip(va_eq + du, 0.0, self.params.V_max))
            return u, pi_int

    def predict_rollout(self, action_name: str) -> tuple[float, bool]:
        x = self.state.copy()
        pi_int = float(self.pi_integral)
        n_steps = int(round(self.rollout_horizon / self.dt))
        feasible = self.is_state_safe(x)
        cost = 0.0

        for k in range(n_steps):
            t_sim = self.t + k * self.dt
            u, pi_int = self._compute_voltage(x, action_name, pi_int)
            x = rk4_step(x, u, self._active_torque(t_sim), self.dt, self.params)
            if not self.is_state_safe(x):
                feasible = False
            # Always penalize against nominal speed setpoint + small control weight
            norm_err = (self.nominal_speed - x[1]) / self.nominal_speed
            norm_u = u / self.params.V_max
            cost += (norm_err ** 2 + 0.01 * (norm_u ** 2)) * self.dt

        return float(cost), bool(feasible)

    def get_symptoms(self, window: int = 20) -> dict:
        t = np.asarray(self.history["t"])
        ia = np.asarray(self.history["ia_meas"])
        w = np.asarray(self.history["omega_meas"])
        va = np.asarray(self.history["Va"])
        n = min(window, len(va))

        # Normalized error so tank-trained policies see compatible magnitudes
        err_series = (self.current_speed_sp - w[-n:]) / self.nominal_speed
        err_trend = float(np.polyfit(t[-n:], err_series, 1)[0]) if n >= 2 else 0.0
        sat_frac = float(np.mean(np.isclose(va[-n:], self.params.V_max, atol=1e-3)))
        ia_rising = bool(n >= 2 and (ia[-1] - ia[-n]) > 0.25)

        return {
            "error": float(err_series[-1]),
            "error_trend": err_trend,
            "actuator_saturation_frac": sat_frac,
            "h1_rising": ia_rising,  # Protected buffer state rising (analogous to Tank 1)
        }

    def step(self, action_idx: int):
        action_name = self.action_names[int(action_idx)]
        spec = ACTION_SPECS[action_name]
        self.active_controller = spec["controller"]
        self.current_speed_sp = self.nominal_speed * spec["sp_scale"]

        n_fast = int(round(self.supervisory_period / self.dt))
        interval_cost = 0.0
        interval_safe = True

        for _ in range(n_fast):
            meas = self._measure()
            u, self.pi_integral = self._compute_voltage(meas, action_name, self.pi_integral)
            self.state = rk4_step(self.state, u, self._active_torque(self.t), self.dt, self.params)
            self.t += self.dt

            if not self.is_state_safe(self.state):
                interval_safe = False
                self.violation_steps += 1

            norm_err = (self.nominal_speed - self.state[1]) / self.nominal_speed
            interval_cost += (norm_err ** 2) * self.dt

            m_next = self._measure()
            self.history["t"].append(self.t)
            self.history["ia_true"].append(float(self.state[0]))
            self.history["omega_true"].append(float(self.state[1]))
            self.history["ia_meas"].append(float(m_next[0]))
            self.history["omega_meas"].append(float(m_next[1]))
            self.history["Va"].append(u)

        obs = self._measure().astype(np.float32)
        truncated = self.t >= (self.episode_duration - 1e-6)
        info = {
            "t": self.t,
            "action": action_name,
            "interval_safe": interval_safe,
            "violation_steps": self.violation_steps,
            "symptoms": self.get_symptoms(),
            "controller_running": self.active_controller,
            "measured_h1": float(obs[0] / self.params.I_max),  # Normalized protected state
            "measured_h2": float(obs[1] / self.nominal_speed),
            "setpoint": self.current_speed_sp,
        }
        return obs, -float(interval_cost), False, truncated, info

    def get_safety_margin_series(self):
        return (
            np.asarray(self.history["t"]),
            np.asarray(self.history["omega_true"]),
            np.asarray(self.history["ia_true"]),
            self.params.I_max,
            "Rotor Speed omega (rad/s)",
            "Armature Current i_a (A)",
        )
