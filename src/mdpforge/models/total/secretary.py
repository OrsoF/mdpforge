"""Classical secretary problem with uniformly random candidate ranks.

State (t, record) observes the relative rank of candidate t (1 <= t <= N).
Reject advances to t+1, a record with probability 1/(t+1); accept stops
with expected reward t/N if the current candidate is a record, else zero.
Rejecting the final candidate ends with zero reward. The initial state is 0.
All policies terminate within N decisions. state_dim determines N by rounding
an even requested dimension down; the actual dimension is 2*N.
Reference: Ferguson (1989), Who Solved the Secretary Problem?, Statistical
Science 4(3), 282–289. This is a relative-rank tabular formulation.
"""

import numpy as np
from scipy.sparse import csr_matrix

from mdpforge.core.mdp import MDP

METADATA = {
    "category": "asset_management",
    "description": "Finite-horizon optimal stopping with relative ranks.",
    "reference": "Ferguson (1989), Who Solved the Secretary Problem?",
    "sizes": {
        "tiny": {"requested_state_dim": 20, "parameters": {}},
        "small": {"requested_state_dim": 200, "parameters": {}},
        "medium": {"requested_state_dim": 2000, "parameters": {}},
        "large": {"requested_state_dim": 20000, "parameters": {}},
    },
}
TEST_PARAMETERS = {"state_dim": 10}


class Model(MDP):
    """Select the best of N candidates in random order."""

    supported_criteria = frozenset({"total"})

    def __init__(self, state_dim: int = 200):
        if type(state_dim) is not int or state_dim < 4:
            raise ValueError("state_dim must be an integer of at least 4")
        self.n_candidates = state_dim // 2
        super().__init__(2 * self.n_candidates, 2)
        self.requested_state_dim = state_dim
        self.name = f"{self.state_dim}_2_secretary_total"
        self.terminal_states = (self.state_dim - 1,)

    def _build_model(self):
        n = self.n_candidates
        terminal = self.terminal_states[0]
        states = np.arange(self.state_dim)
        nonterminal = states[:-1]
        # t=1 is record-only; thereafter record is the first of each pair.
        t = (nonterminal + 3) // 2
        record = (nonterminal % 2 == 1) | (nonterminal == 0)
        advance = t < n
        rows = nonterminal[advance]
        next_t = t[advance] + 1
        next_record = 2 * next_t - 3
        p = 1.0 / next_t
        ending = states[(states >= 2 * n - 3)]
        reject = csr_matrix(
            (
                np.concatenate((p, 1 - p, np.ones(ending.size))),
                (
                    np.concatenate((rows, rows, ending)),
                    np.concatenate(
                        (next_record, next_record + 1, np.full(ending.size, terminal))
                    ),
                ),
            ),
            shape=(self.state_dim, self.state_dim),
        )
        accept = csr_matrix(
            (np.ones(self.state_dim), (states, np.full(self.state_dim, terminal))),
            shape=reject.shape,
        )
        self.transition_matrix = [reject, accept]
        self.reward_matrix = np.zeros((self.state_dim, 2))
        self.reward_matrix[:-1, 1] = np.where(record, t / n, 0.0)
