# Method reference: "Topological Value Iteration Algorithms", Peng Dai,
# Mausam, Daniel S. Weld, and Judy Goldsmith, Journal of Artificial
# Intelligence Research, 2011, Algorithm 2.

"""Topological Value Iteration for undiscounted total reward.

Dai, Mausam, Weld and Goldsmith, JAIR 42 (2011). SCCs are resolved in
successor-first topological order, with local Gauss-Seidel updates.
"""

from __future__ import annotations

from mdpforge.solvers.total._ssp_topology import (
    SSPBase,
    solve_topologically,
    validate_extra,
)

METADATA = {
    "display_name": "Topological VI · mdpforge",
    "family": "vi",
    "backend": "mdpforge",
    "description": "SCC-ordered VI for SSP costs and bounded terminal-entry rewards.",
}


class Solver(SSPBase):
    def __init__(
        self, model, final_precision=1e-3, *, local_sweeps=1000, max_iterations=100_000
    ):
        super().__init__(
            model,
            final_precision,
            max_iterations=max_iterations,
            bounded_rewards=True,
        )
        validate_extra("local_sweeps", local_sweeps)
        self.local_sweeps = local_sweeps

    def run(self):
        answer = solve_topologically(
            self.problem,
            self.problem.upper.copy(),
            max_iterations=self.max_iterations,
            local_sweeps=self.local_sweeps,
        )
        return self.finish(answer)
