"""Original sequential-block stochastic shortest path benchmark.

States are consecutive equal-size blocks and a final absorbing goal. Action
0 costs 1 and exits its block with probability p; action 1 costs 2 and exits
with probability min(4*p,1). Exit goes to the first state of the next block.
Otherwise action 0 follows a ring; action 1 follows a ring (dense=0) or samples
uniformly within its block (dense=1). Terminal reward is zero; rewards are
negative costs. Every policy is proper, with E[steps] <= number_of_blocks/p.
Exact value: minus remaining blocks times min(1/p,2/min(4*p,1)).
The state target is rounded down to whole blocks plus the goal.
"""

import numpy as np
from scipy.sparse import csr_matrix

from mdpforge.core.mdp import MDP

METADATA = {
    "category": "abstract",
    "description": "Cyclic SSP with independently adjustable block size, density and exit probability.",
    "reference": None,
    "sizes": {
        "tiny": {"requested_state_dim": 21, "parameters": {"block_size": 4}},
        "small": {"requested_state_dim": 1001, "parameters": {"block_size": 10}},
        "medium": {"requested_state_dim": 10001, "parameters": {"block_size": 10}},
        "large": {"requested_state_dim": 100001, "parameters": {"block_size": 10}},
    },
}
TEST_PARAMETERS = {"state_dim": 7, "block_size": 3, "exit_probability": 0.1, "dense": 1}


class Model(MDP):
    """Traverse a chain of cyclic blocks with two exit mechanisms."""

    supported_criteria = frozenset({"total"})

    def __init__(
        self,
        state_dim: int = 1001,
        block_size: int = 10,
        exit_probability: float = 0.1,
        dense: int = 0,
    ):
        if type(block_size) is not int or block_size < 2:
            raise ValueError("block_size must be an integer of at least 2")
        if type(state_dim) is not int or state_dim < block_size + 1:
            raise ValueError("state_dim must allow a full block and a terminal")
        if type(exit_probability) not in (int, float) or not 0 < exit_probability < 1:
            raise ValueError("exit_probability must be in (0, 1)")
        if type(dense) is not int or dense not in (0, 1):
            raise ValueError("dense must be 0 or 1")
        self.block_size = block_size
        self.n_blocks = (state_dim - 1) // block_size
        self.exit_probability = float(exit_probability)
        self.dense = dense
        super().__init__(self.n_blocks * block_size + 1, 2)
        self.requested_state_dim = state_dim
        self.name = f"{self.state_dim}_2_blockssp_total_{block_size}_{self.exit_probability}_{dense}"
        self.terminal_states = (self.state_dim - 1,)

    def _build_model(self):
        terminal = self.terminal_states[0]
        states = np.arange(terminal)
        block_start = (states // self.block_size) * self.block_size
        next_block = block_start + self.block_size
        ring = block_start + (states + 1) % self.block_size
        self.transition_matrix = []
        for action, p in enumerate(
            (self.exit_probability, min(4 * self.exit_probability, 1.0))
        ):
            if action == 1 and self.dense:
                rows = np.repeat(states, self.block_size)
                cols = (block_start[:, None] + np.arange(self.block_size)).ravel()
                values = np.full(rows.size, (1 - p) / self.block_size)
            else:
                rows, cols = states, ring
                values = np.full(terminal, 1 - p)
            matrix = csr_matrix(
                (
                    np.concatenate((values, np.full(terminal, p), [1.0])),
                    (
                        np.concatenate((rows, states, [terminal])),
                        np.concatenate((cols, next_block, [terminal])),
                    ),
                ),
                shape=(self.state_dim, self.state_dim),
            )
            matrix.eliminate_zeros()
            self.transition_matrix.append(matrix)
        self.reward_matrix = np.tile([-1.0, -2.0], (self.state_dim, 1))
        self.reward_matrix[-1] = 0.0
