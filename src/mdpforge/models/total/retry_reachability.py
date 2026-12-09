"""Original reachability benchmark with optional indefinite waiting.

States 0..L-1 are sequential stages; L is success, L+1 failure. Wait stays
at the same stage for zero reward. Try advances with probability p, fails
with q, and otherwise retries. The only reward is 1 on entering success,
represented by its conditional expected value p on the final try action.
All policies have finite total reward in [0,1], although waiting forever
is improper. Optimal value at stage i is (p/(p+q))**(L-i). For p>0, the
always-try policy is proper. No artificial deadline is imposed.
"""

import numpy as np
from scipy.sparse import csr_matrix, eye

from mdpforge.core.mdp import MDP

METADATA = {
    "category": "abstract",
    "description": "Reachability with zero-reward improper policies and controllable retry probabilities.",
    "reference": None,
    "sizes": {
        "tiny": {
            "requested_state_dim": 12,
            "parameters": {"failure_probability": 0.02},
        },
        "small": {
            "requested_state_dim": 102,
            "parameters": {"failure_probability": 0.002},
        },
        "medium": {
            "requested_state_dim": 1002,
            "parameters": {"failure_probability": 0.0002},
        },
        "large": {
            "requested_state_dim": 10002,
            "parameters": {"failure_probability": 2e-05},
        },
    },
}
TEST_PARAMETERS = {
    "state_dim": 5,
    "advance_probability": 0.2,
    "failure_probability": 0.1,
}


class Model(MDP):
    """Maximize the probability of completing all stages before failure."""

    supported_criteria = frozenset({"total"})

    def __init__(
        self,
        state_dim: int = 102,
        advance_probability: float = 0.2,
        failure_probability: float = 0.0,
    ):
        if type(state_dim) is not int or state_dim < 3:
            raise ValueError("state_dim must be an integer of at least 3")
        if (
            type(advance_probability) not in (int, float)
            or not 0 < advance_probability <= 1
        ):
            raise ValueError("advance_probability must be in (0, 1]")
        if (
            type(failure_probability) not in (int, float)
            or not 0 <= failure_probability <= 1 - advance_probability
        ):
            raise ValueError(
                "failure_probability must be in [0, 1 - advance_probability]"
            )
        self.advance_probability = float(advance_probability)
        self.failure_probability = float(failure_probability)
        super().__init__(state_dim, 2)
        self.name = f"{state_dim}_2_retryreachability_total_{self.advance_probability}_{self.failure_probability}"
        self.terminal_states = (state_dim - 2, state_dim - 1)

    def _build_model(self):
        success, failure = self.terminal_states
        states = np.arange(success)
        p, q = self.advance_probability, self.failure_probability
        try_transition = csr_matrix(
            (
                np.concatenate(
                    (
                        np.full(success, 1 - p - q),
                        np.full(success, p),
                        np.full(success, q),
                        [1.0, 1.0],
                    )
                ),
                (
                    np.concatenate((states, states, states, [success, failure])),
                    np.concatenate(
                        (
                            states,
                            states + 1,
                            np.full(success, failure),
                            [success, failure],
                        )
                    ),
                ),
            ),
            shape=(self.state_dim, self.state_dim),
        )
        try_transition.eliminate_zeros()
        self.transition_matrix = [eye(self.state_dim, format="csr"), try_transition]
        self.reward_matrix = np.zeros((self.state_dim, 2))
        self.reward_matrix[success - 1, 1] = p
