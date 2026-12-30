# Method reference: "Progressive State Space Disaggregation for Infinite
# Horizon Dynamic Programming", Orso Forghieri, Hind Castel, Emmanuel Hyon,
# and Erwan Le Pennec, International Conference on Automated Planning and
# Scheduling (ICAPS), 2024.

"""Total-reward QVI with progressive state aggregation and a VI fallback."""

import numpy as np

from mdpforge.core.operators import bellman_operator, q_optimal_bellman_operator
from mdpforge.core.solve_result import SolveResult
from mdpforge.solvers.total._aggregation import (
    full_value_iteration,
    refine_partition,
    terminal_partition,
)
from mdpforge.solvers.total._common import check_options
from mdpforge.utils.projected_bellman import projected_optimal_q_bellman_operator
from mdpforge.utils.solver_options import validate_aggregation_options

METADATA = {
    "display_name": "Total Aggregated QVI · mdpforge",
    "family": "experimental",
    "backend": "mdpforge",
}


class Solver:
    """Refine state-action values with a separate zero-valued terminal region."""

    def __init__(
        self,
        model,
        final_precision=1e-3,
        *,
        bellman_iterations=100,
        max_projected_iter=10,
        switch_to_vi_ratio=0.5,
        max_agg_iter=100_000,
        max_eval_iter=100_000,
        verbose: bool = False,
    ):
        """Configure undiscounted Q-value aggregation.

        final_precision: finite float > 0; full Bellman-residual tolerance.
        bellman_iterations: int > 0; full-state Q backups per batch.
        max_projected_iter: int > 0; projected Q backups per batch.
        max_agg_iter: int > 0; aggregation batch budget.
        max_eval_iter: int > 0; full-state VI budget.
        switch_to_vi_ratio: float in (0, 1]; region fraction triggering VI.
        verbose: bool; print aggregation progress and the reason for switching to VI.
        """
        validate_aggregation_options(
            final_precision=final_precision,
            bellman_iterations=bellman_iterations,
            max_projected_iter=max_projected_iter,
            max_agg_iter=max_agg_iter,
            max_eval_iter=max_eval_iter,
            switch_to_vi_ratio=switch_to_vi_ratio,
        )
        terminal = check_options(model, final_precision, max_agg_iter)
        self.model = model
        self.final_precision = final_precision
        self.bellman_iterations = bellman_iterations
        self.max_projected_iter = max_projected_iter
        self.max_agg_iter = max_agg_iter
        self.max_eval_iter = max_eval_iter
        self.switch_to_vi_ratio = switch_to_vi_ratio
        self.verbose = verbose
        self.partition = terminal_partition(model, terminal)
        self.name = __name__.rsplit(".", 1)[-1]

    def run(self):
        """Start at zero and stop when the full Bellman residual is small."""
        partition = self.partition
        contracted_q = np.zeros((partition.n_regions, self.model.action_dim))
        if self.verbose:
            self._print_header()
        for iteration in range(1, self.max_agg_iter + 1):
            n_regions = partition.n_regions
            if n_regions > self.switch_to_vi_ratio * self.model.state_dim:
                if self.verbose:
                    self._print_switch(n_regions, "Region threshold exceeded")
                return full_value_iteration(
                    self.model,
                    (partition.phi @ contracted_q).max(axis=1),
                    self.final_precision,
                    self.max_eval_iter,
                )

            transition, reward = partition.compute_agg_trans_reward_q()
            for projected in range(1, self.max_projected_iter + 1):
                next_q = projected_optimal_q_bellman_operator(
                    self.model, 1.0, contracted_q, transition, reward
                )
                if not np.isfinite(next_q).all():
                    raise RuntimeError("AGGQVI stopped: non-finite values")
                variation = np.max(np.abs(next_q - contracted_q))
                contracted_q = next_q
                if variation <= self.final_precision / 2:
                    break

            q_value = partition.phi @ contracted_q
            for _ in range(self.bellman_iterations):
                q_value = q_optimal_bellman_operator(self.model, q_value, 1.0)
            value = q_value.max(axis=1)
            greedy_q = bellman_operator(self.model, value, 1.0)
            if not np.isfinite(greedy_q).all():
                raise RuntimeError("AGGQVI stopped: non-finite values")
            residual = np.max(np.abs(greedy_q.max(axis=1) - value))
            if self.verbose:
                self._print_iteration(
                    iteration, n_regions, projected, variation, residual
                )
            if residual <= self.final_precision:
                if self.verbose:
                    print(
                        f"Converged | Iteration {iteration} | {n_regions:,} regions "
                        f"| Residual: {residual:.2e}"
                    )
                return SolveResult(
                    value, greedy_q.argmax(axis=1), validation_method="residual"
                )

            if not refine_partition(partition, q_value, self.final_precision):
                if self.verbose:
                    self._print_switch(n_regions, "No further refinement")
                return full_value_iteration(
                    self.model,
                    value,
                    self.final_precision,
                    self.max_eval_iter,
                )
            contracted_q = partition.weights @ q_value
        raise RuntimeError("AGGQVI stopped: max_agg_iter reached")

    def _print_header(self):
        threshold = int(self.switch_to_vi_ratio * self.model.state_dim)
        print("AGGQVI | Total reward")
        print(
            f"States: {self.model.state_dim:,} | Actions: {self.model.action_dim:,} "
            f"| Precision: {self.final_precision:.2e}"
        )
        print(
            f"Switch to VI above {threshold:,} regions ({self.switch_to_vi_ratio:.2%})"
        )

    def _print_iteration(self, iteration, n_regions, projected, variation, residual):
        if iteration == 1:
            header = (
                f"{'Iter':>6} {'Regions':>12} {'Ratio':>9} {'Projected':>11} "
                f"{'Variation':>12} {'Residual':>12}"
            )
            print(header)
            print("-" * len(header))
        ratio = n_regions / self.model.state_dim
        print(
            f"{iteration:6} {n_regions:12,} {ratio:9.2%} {projected:11} "
            f"{variation:12.2e} {residual:12.2e}"
        )

    def _print_switch(self, n_regions, reason):
        ratio = n_regions / self.model.state_dim
        print(f"Switching to VI | {n_regions:,} regions ({ratio:.2%}) | {reason}")
