"""Plant 1 Gymnasium wrapper: Two-Interacting-Tank hydraulic benchmark."""

import gymnasium as gym
import numpy as np

from src.core_math.dynamics import TankParams, steady_state
from src.core_math.linearization import get_linearized_matrices
from src.controllers.baselines import simc_pi_tuning, PIController, bryson_weights, design_lqr
from src.controllers.justification import diagnose_symptoms
from src.controllers.oracle import ACTION_MENU
from src.simulation.faults import FaultEvent, plant_dynamics_with_faults
from src.simulation.simulator import TwoTankSimulator
from src.envs.base_plant_env import SupervisoryPlantEnv


def _rk4_tank_step(t: float, x: np.ndarray, qin: float, dt: float, params: TankParams, faults: list[FaultEvent]) -> np.ndarray:
    k1 = plant_dynamics_with_faults(t, x, qin, params, faults)
    k2 = plant_dynamics_with_faults(t + 0.5 * dt, np.maximum(x + 0.5 * dt * k1, 0.0), qin, params, faults)
    k3 = plant_dynamics_with_faults(t + 0.5 * dt, np.maximum(x + 0.5 * dt * k2, 0.0), qin, params, faults)
    k4 = plant_dynamics_with_faults(t + dt, np.maximum(x + dt * k3, 0.0), qin, params, faults)
    return np.maximum(x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), 0.0)


class TwoTankGymEnv(SupervisoryPlantEnv):
    """Wraps existing TwoTankSimulator into the standard SupervisoryPlantEnv contract."""

    def __init__(
        self,
        config_path: str = "configs/system_params.yaml",
        nominal_setpoint: float = 0.12,
        dt: float = 0.1,
        supervisory_period: float = 20.0,
        episode_duration: float = 300.0,
        rollout_horizon: float = 100.0,
        faults: list[FaultEvent] | None = None,
        noise_variance: float = 1e-8,
        initial_controller: str = "lqr",
        twin_guard_band: float = 0.005,
    ):
        super().__init__([a.name for a in ACTION_MENU])
        self.params = TankParams.from_yaml(config_path)
        self.nominal_setpoint = float(nominal_setpoint)
        self.current_setpoint = float(nominal_setpoint)
        self.dt = float(dt)
        self.supervisory_period = float(supervisory_period)
        self.episode_duration = float(episode_duration)
        self.rollout_horizon = float(rollout_horizon)
        self.qin_max = 0.0004
        self.h_max = 1.0
        self.twin_guard_band = float(twin_guard_band)
        self.noise_variance = float(noise_variance)
        self.initial_controller = initial_controller
        self.faults = faults if faults is not None else [
            FaultEvent(kind="blockage_a1", onset_time=100.0, magnitude=0.6, onset_type="abrupt")
        ]
        self.action_by_name = {a.name: a for a in ACTION_MENU}

        self.observation_space = gym.spaces.Box(
            low=np.array([0.0, 0.0], dtype=np.float32),
            high=np.array([2.0, 2.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Analytical nominal controllers
        self.h10, self.h20, self.qin0 = steady_state(self.nominal_setpoint, self.params)
        A, B = get_linearized_matrices(self.params, self.h10, self.h20)
        self.pi_nominal = simc_pi_tuning(A, B, lam=15.0)
        Q, R = bryson_weights(np.array([0.05, 0.05]), np.array([self.qin_max]))
        self.lqr_K_nominal = design_lqr(A, B, Q, R)["K"]

        self.sim = None
        self.pi_controller = None
        self.active_controller = initial_controller
        self.current_action = self.action_by_name[f"maintain_{initial_controller}"]
        self.t = 0.0
        self.violation_steps = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.sim = TwoTankSimulator(self.params, dt=self.dt, noise_variance=self.noise_variance)
        self.sim.reset(initial_state=[self.h10, self.h20])
        self.current_setpoint = self.nominal_setpoint
        self.h1_eq, self.h2_eq, self.qin_eq = self.h10, self.h20, self.qin0
        self.pi_controller = PIController(self.pi_nominal, self.dt, u_min=-self.qin0, u_max=self.qin_max - self.qin0)
        self.active_controller = self.initial_controller
        self.current_action = self.action_by_name[f"maintain_{self.initial_controller}"]
        self.t = 0.0
        self.violation_steps = 0
        obs = np.asarray(self.sim.measure_state(), dtype=np.float32)
        return obs, {"t": self.t, "safe": True}

    def is_state_safe(self, state: np.ndarray) -> bool:
        return bool(0.0 <= state[0] <= self.h_max and 0.0 <= state[1] <= self.h_max)

    def predict_rollout(self, action_name: str) -> tuple[float, bool]:
        """Augmented-state digital-twin rollout synchronizing [h1_meas, h2_meas, pi_integral]."""
        x = np.asarray(self.sim.measure_state(), dtype=float)
        action_obj = self.action_by_name[action_name]
        sp = self.nominal_setpoint * action_obj.setpoint_scale
        h1_eq, _, qin_eq = steady_state(sp, self.params)

        pi_sim = PIController(self.pi_nominal, self.dt, u_min=-qin_eq, u_max=self.qin_max - qin_eq)
        pi_sim.Kc = self.pi_nominal.Kc * action_obj.gain_scale
        pi_sim.tau_I = self.pi_nominal.tau_I
        pi_sim.integral = float(self.pi_controller.integral)

        h_twin_limit = self.h_max - self.twin_guard_band
        n_steps = int(round(self.rollout_horizon / self.dt))
        feasible = bool(0.0 <= x[0] <= h_twin_limit and 0.0 <= x[1] <= h_twin_limit)
        cost = 0.0

        for k in range(n_steps):
            t_sim = self.t + k * self.dt
            if action_obj.controller == "pi":
                du = pi_sim.step(sp - x[1])
                u = float(np.clip(qin_eq + du, 0.0, self.qin_max))
            else:
                dx = x - np.array([h1_eq, sp])
                du = float(np.squeeze(-(self.lqr_K_nominal * action_obj.gain_scale) @ dx))
                u = float(np.clip(qin_eq + du, 0.0, self.qin_max))

            x = _rk4_tank_step(t_sim, x, u, self.dt, self.params, self.faults)
            if not (0.0 <= x[0] <= h_twin_limit and 0.0 <= x[1] <= h_twin_limit):
                feasible = False
            cost += ((self.nominal_setpoint - x[1]) ** 2 + 1e4 * (u ** 2)) * self.dt

        return float(cost), bool(feasible)

    def get_symptoms(self) -> dict:
        formatted = {
            "t": self.sim.history["t"],
            "h1_meas": self.sim.history["h1_meas"],
            "h2_meas": self.sim.history["h2_meas"],
            "q_in": self.sim.history["q_in"],
        }
        return diagnose_symptoms(formatted, self.current_setpoint, self.qin_max)

    def step(self, action_idx: int):
        action_name = self.action_names[int(action_idx)]
        action_obj = self.action_by_name[action_name]
        self.current_action = action_obj
        self.active_controller = action_obj.controller
        self.current_setpoint = self.nominal_setpoint * action_obj.setpoint_scale
        self.h1_eq, self.h2_eq, self.qin_eq = steady_state(self.current_setpoint, self.params)

        if self.active_controller == "pi":
            self.pi_controller.Kc = self.pi_nominal.Kc * action_obj.gain_scale
            self.pi_controller.tau_I = self.pi_nominal.tau_I
            self.pi_controller.u_min = -self.qin_eq
            self.pi_controller.u_max = self.qin_max - self.qin_eq

        n_fast = int(round(self.supervisory_period / self.dt))
        interval_cost = 0.0
        interval_safe = True

        for _ in range(n_fast):
            meas = self.sim.measure_state()
            if self.active_controller == "pi":
                du = self.pi_controller.step(self.current_setpoint - meas[1])
                u = float(np.clip(self.qin_eq + du, 0.0, self.qin_max))
            else:
                dx = meas - np.array([self.h1_eq, self.current_setpoint])
                du = float(np.squeeze(-(self.lqr_K_nominal * action_obj.gain_scale) @ dx))
                u = float(np.clip(self.qin_eq + du, 0.0, self.qin_max))

            self.sim.step(u, active_faults=self.faults)
            self.t += self.dt
            true_state = np.array([self.sim.history["h1_true"][-1], self.sim.history["h2_true"][-1]])
            if not self.is_state_safe(true_state):
                interval_safe = False
                self.violation_steps += 1
            interval_cost += ((self.nominal_setpoint - true_state[1]) ** 2) * self.dt

        obs = np.asarray(self.sim.measure_state(), dtype=np.float32)
        truncated = self.t >= (self.episode_duration - 1e-6)
        info = {
            "t": self.t,
            "action": action_name,
            "interval_safe": interval_safe,
            "violation_steps": self.violation_steps,
            "symptoms": self.get_symptoms(),
            "controller_running": self.active_controller,
            "measured_h1": float(obs[0]),
            "measured_h2": float(obs[1]),
            "setpoint": self.current_setpoint,
        }
        return obs, -float(interval_cost), False, truncated, info

    def get_safety_margin_series(self):
        return (
            np.asarray(self.sim.history["t"]),
            np.asarray(self.sim.history["h2_true"]),
            np.asarray(self.sim.history["h1_true"]),
            self.h_max,
            "Tank 2 Level h2 (m)",
            "Tank 1 Buffer Level h1 (m)",
        )
