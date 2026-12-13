"""Finite-season lost-sales inventory with independent stochastic demand.

State (remaining periods, stock), stock 0..capacity; actions order 0..capacity
units, clipped to available space. Demand 0,1,2 has probabilities 1/4,1/2,1/4.
Profit per period: 3 per sale minus 1 per ordered unit and 0.25 per leftover
unit. Unsold inventory has no salvage value. The season ends naturally after
H periods, with zero subsequent reward. Actual S=H*(capacity+1)+1, H is
inferred from the requested state_dim. Reference: Puterman (1994), chapter 4,
finite-horizon dynamic programming; original illustrative inventory instance.
"""

import numpy as np
from scipy.sparse import csr_matrix

from mdpforge.core.mdp import MDP

METADATA = {
    "category": "asset_management",
    "description": "Finite-season inventory with cumulative operating profit.",
    "reference": "Puterman (1994), Markov Decision Processes, chapter 4 (framework).",
    "sizes": {
        "tiny": {"requested_state_dim": 31, "parameters": {"capacity": 4}},
        "small": {"requested_state_dim": 501, "parameters": {"capacity": 9}},
        "medium": {"requested_state_dim": 5001, "parameters": {"capacity": 9}},
        "large": {"requested_state_dim": 50001, "parameters": {"capacity": 9}},
    },
}
TEST_PARAMETERS = {"state_dim": 10, "capacity": 2}


class Model(MDP):
    """Maximize operating profit over a finite selling season."""

    supported_criteria = frozenset({"total"})

    def __init__(self, state_dim: int = 501, capacity: int = 9):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if type(state_dim) is not int or state_dim < capacity + 2:
            raise ValueError("state_dim must allow at least one full period")
        self.capacity = capacity
        self.horizon = (state_dim - 1) // (capacity + 1)
        super().__init__(self.horizon * (capacity + 1) + 1, capacity + 1)
        self.requested_state_dim = state_dim
        self.name = (
            f"{self.state_dim}_{self.action_dim}_seasonalinventory_total_{capacity}"
        )
        self.terminal_states = (self.state_dim - 1,)

    def _build_model(self):
        width = self.capacity + 1
        terminal = self.terminal_states[0]
        states = np.arange(terminal)
        remaining = states // width + 1
        stock = states % width
        demand = np.arange(3)
        probabilities = np.array([0.25, 0.5, 0.25])
        self.transition_matrix = []
        self.reward_matrix = np.zeros((self.state_dim, self.action_dim))
        for action in range(self.action_dim):
            available = np.minimum(stock + action, self.capacity)
            ordered = available - stock
            sold = np.minimum(available[:, None], demand)
            leftover = available[:, None] - sold
            next_states = np.where(
                remaining[:, None] == 1,
                terminal,
                (remaining[:, None] - 2) * width + leftover,
            )
            profit = 3.0 * sold - ordered[:, None] - 0.25 * leftover
            self.reward_matrix[:-1, action] = profit @ probabilities
            transition = csr_matrix(
                (
                    np.append(np.tile(probabilities, terminal), 1.0),
                    (
                        np.append(np.repeat(states, 3), terminal),
                        np.append(next_states.ravel(), terminal),
                    ),
                ),
                shape=(self.state_dim, self.state_dim),
            )
            self.transition_matrix.append(transition)
