"""Plant-agnostic Gymnasium base interface for dual-gated supervisory control.

Any nonlinear dynamical plant implementing this contract can plug directly
into GenericDualGateInterlock without modifying a single line of interlock code.
"""

from abc import ABC, abstractmethod
import gymnasium as gym
import numpy as np


STANDARD_ACTION_NAMES = [
    "maintain_pi",
    "maintain_lqr",
    "aggressive_pi",
    "conservative_pi",
    "derate_setpoint",
]


class SupervisoryPlantEnv(gym.Env, ABC):
    """Multi-rate supervisory control environment.

    One Gymnasium step() executes one low-frequency supervisory interval
    (containing many high-frequency classical control ticks internally).
    """

    metadata = {"render_modes": []}

    def __init__(self, action_names: list[str] | None = None):
        super().__init__()
        self.action_names: list[str] = list(action_names or STANDARD_ACTION_NAMES)
        self.action_space = gym.spaces.Discrete(len(self.action_names))

    @abstractmethod
    def is_state_safe(self, state: np.ndarray) -> bool:
        """Return True iff physical state lies strictly inside the safe envelope."""

    @abstractmethod
    def predict_rollout(self, action_name: str) -> tuple[float, bool]:
        """Simulate action_name forward on the digital twin from the current state
        WITHOUT mutating the live plant. Returns (cumulative_cost, is_feasible).
        """

    @abstractmethod
    def get_symptoms(self) -> dict:
        """Return standardized diagnostic symptoms for supervisory decision layers."""

    @abstractmethod
    def get_safety_margin_series(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, str, str]:
        """Return (t, controlled_pv, protected_state, safety_limit, pv_label, protected_label)
        for plotting and audit logs.
        """
