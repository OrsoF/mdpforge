"""Measurements and provenance of one finite discounted MDP benchmark run."""

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from mdpforge.utils.analysis import (
    _aggregate_rows,
    _performance_ratios,
    _result_dashboard,
    _scaling_statistics,
)
from mdpforge.utils.catalogue import _recorded_model_recipes
from mdpforge.utils.persistence import BENCHMARKS_PATH

_FIELD_TYPES = {
    "state_dim": int,
    "requested_state_dim": lambda value: int(value) if value else None,
    "action_dim": int,
    "repeat": int,
    "seed": int,
    "discount": lambda value: float(value) if value else None,
    "epsilon": float,
    "runtime": float,
    "validation_runtime": float,
    "residual": float,
    "error_bound": float,
}
_REQUIRED_FIELDS = {"model", "solver", "status", "runtime", "discount", "epsilon"}


def _filter_names(value, field):
    """Normalize an optional name or sequence of names to a set."""
    if value is None:
        return None
    values = [value] if isinstance(value, str) else value
    if (
        not isinstance(values, Sequence)
        or not values
        or any(not isinstance(name, str) or not name.strip() for name in values)
    ):
        raise ValueError(f"{field} must be a string or nonempty sequence of strings")
    return set(values)


@dataclass
class BenchmarkResult:
    """A run's rows and captured experiment metadata, independent of Benchmark.

    rows: trial dictionaries, with numerical values and technical solver IDs.
    experiment: captured manifest, or None for a CSV without a companion manifest.
    """

    rows: list[dict]
    experiment: dict | None = None

    def filter(
        self,
        *,
        solver: str | Sequence[str] | None = None,
        model: str | Sequence[str] | None = None,
        solver_family: str | Sequence[str] | None = None,
        model_category: str | Sequence[str] | None = None,
    ) -> "BenchmarkResult":
        """Return a result containing the matching models and solvers.

        Each filter accepts a string, a nonempty sequence of strings, or None.
        solver: registered solver IDs.
        model: instance names or catalogue IDs recorded by the manifest.
        solver_family: families from the solver metadata, such as "vi".
        model_category: task categories, such as "navigation".
        Filters combine with AND and names within a filter combine with OR.
        Missing metadata excludes an item from metadata filters. A selection
        with no matching trials yields an empty result.
        """
        solver = _filter_names(solver, "solver")
        model = _filter_names(model, "model")
        solver_family = _filter_names(solver_family, "solver_family")
        model_category = _filter_names(model_category, "model_category")
        experiment = self.experiment or {}
        models = experiment.get("models", {})
        solvers = experiment.get("solvers", {})

        model_names = models.keys() | {row["model"] for row in self.rows}
        if model is not None or model_category is not None:
            recipes = dict(
                _recorded_model_recipes(
                    models, resolve_categories=model_category is not None
                )
            )
            selected = set()
            for name in model_names:
                recipe, category = recipes.get(name, (None, None))
                if model is not None and name not in model and recipe not in model:
                    continue
                if model_category is None or category in model_category:
                    selected.add(name)
            model_names = selected

        solver_names = solvers.keys() | {row["solver"] for row in self.rows}
        if solver is not None:
            solver_names &= solver
        if solver_family is not None:
            solver_names = {
                name
                for name in solver_names
                if (solvers.get(name, {}).get("metadata") or {}).get("family")
                in solver_family
            }

        rows = [
            row.copy()
            for row in self.rows
            if row["model"] in model_names and row["solver"] in solver_names
        ]
        if self.experiment is not None:
            experiment = {
                **experiment,
                "models": {
                    name: models[name] for name in models if name in model_names
                },
                "solvers": {
                    name: solvers[name] for name in solvers if name in solver_names
                },
            }
            study = experiment.get("study")
            if (model is not None or model_category is not None) and (
                study and study.get("type") == "scaling"
            ):
                experiment["study"] = {
                    **study,
                    "selected_models": [
                        name for name in study["models"] if name in model_names
                    ],
                }
        else:
            experiment = None
        return BenchmarkResult(rows=rows, experiment=experiment)

    def to_dataframe(self):
        """Return raw trials as a pandas DataFrame (pandas optional)."""
        import pandas as pd

        return pd.DataFrame(self.rows)

    def summary(self):
        """Return per-model/solver trial counts and eligible median runtimes."""
        import pandas as pd

        models, solvers, aggregated = _aggregate_rows(self.rows, self.experiment)
        return pd.DataFrame(
            [aggregated[model, solver] for model in models for solver in solvers]
        )

    def dashboard(self, *, reference: str | None = None):
        """Return an HTML dashboard with solver comparisons and plots.

        reference: registered solver ID; None uses the first solver in the rows.
        Holm is applied separately across opponents for each statistical test.
        """
        return _result_dashboard(self, reference=reference)

    def solver_summary(self, *, reference=None):
        """Compare model coverage, runtime, and speedup against a fixed solver.

        reference: registered solver ID; None uses the first solver in the rows.
        Geometric speedups use only MDPs solved by both solvers; n_compared
        records the number of such MDPs. All models count toward failure rates.
        """
        import pandas as pd

        models, solvers, aggregated, ratios = _performance_ratios(
            self.rows, self.experiment
        )
        reference = solvers[0] if reference is None else reference
        if reference not in solvers:
            raise ValueError(f"Unknown reference solver: {reference!r}")
        reference_times = np.array(
            [aggregated[model, reference]["median_runtime"] for model in models]
        )
        records = []
        for j, solver in enumerate(solvers):
            values = ratios[:, j]
            runtimes = np.array(
                [aggregated[model, solver]["median_runtime"] for model in models]
            )
            successful = np.isfinite(runtimes)
            paired = np.isfinite(reference_times) & successful
            records.append(
                {
                    "solver": solver,
                    "models_solved": int(successful.sum()),
                    "n_models": len(models),
                    "n_failed": int((~successful).sum()),
                    "success_rate": float(successful.mean()),
                    "fastest_rate": float((values <= 1).mean()),
                    "within_2x": float((values <= 2).mean()),
                    "median_ratio": float(np.median(values[successful]))
                    if successful.any()
                    else np.nan,
                    "median_runtime": float(np.median(runtimes[successful]))
                    if successful.any()
                    else np.nan,
                    "n_compared": int(paired.sum()),
                    "geomean_speedup": float(
                        np.exp(
                            np.mean(
                                np.log(reference_times[paired])
                                - np.log(runtimes[paired])
                            )
                        )
                    )
                    if paired.any()
                    else np.nan,
                }
            )
        return pd.DataFrame(records)

    def paired_sign_test(self, *, reference: str, tolerance=0.05):
        """Return model outcome counts and exact two-sided p-values per opponent.

        reference: registered solver ID whose wins and losses are counted.
        tolerance: finite nonnegative fraction of the faster validated median.
        Two recorded failures count as a tie. Missing outcomes and ties are
        excluded from the test. Raw p-values are NaN without decisive outcomes.
        """
        from mdpforge.utils.tournament import _paired_sign_test

        return _paired_sign_test(
            self.rows, self.experiment, reference=reference, tolerance=tolerance
        )

    def paired_wilcoxon_test(self, *, reference: str, require_validation=True):
        """Test paired log-speedups against a fixed solver using two-sided Wilcoxon.

        reference: registered solver ID whose median runtime is the denominator.
        require_validation: True requires every repeat to pass its validation check.
        Equal runtimes are excluded from the test. Raw p-values are NaN without
        any nonzero difference.
        """
        from mdpforge.utils.tournament import _paired_wilcoxon_test

        return _paired_wilcoxon_test(
            self.rows,
            self.experiment,
            reference=reference,
            require_validation=require_validation,
        )

    def scaling_summary(self, *, reference=None):
        """Summarize instance runtimes and paired speedups by actual state dimension.

        reference: solver ID; None uses the first solver in the results.
        Each MDP contributes its median successful trial runtime, only if all
        expected repeats succeeded. The quantiles aggregate eligible instances.
        """
        import pandas as pd

        return pd.DataFrame(
            _scaling_statistics(self.rows, self.experiment, reference=reference)
        )

    def plot_scaling(
        self, *, x="state_dim", metric="runtime", reference=None, ax=None, show=True
    ):
        """Plot scaling of median runtime or paired geometric speedup.

        x: "state_dim", "action_dim" (median actions) or "nnz" (median nonzeros).
        metric: "runtime" (seconds) or "speedup" (reference / solver).
        reference: solver ID; None uses the first solver in the results.
        ax: Matplotlib axes, or None to create a figure.
        show: True displays the figure; False only returns (figure, axes).
        """
        from mdpforge.utils.analysis import plot_scaling

        return plot_scaling(
            self.rows,
            self.experiment,
            x=x,
            metric=metric,
            reference=reference,
            ax=ax,
            show=show,
        )

    def plot_performance_profile(self, *, max_factor=20, ax=None, show=True):
        """Plot each solver's share of models completed within a runtime factor.

        max_factor: None for an automatic limit, or a finite float greater than one.
        ax: Matplotlib axes, or None to create a figure.
        show: True displays the figure; False only returns (figure, axes).
        """
        from mdpforge.utils.analysis import plot_performance_profile

        return plot_performance_profile(
            self.rows,
            self.experiment,
            max_factor=max_factor,
            ax=ax,
            show=show,
        )

    def plot_speedup(self, *, solver: str, require_validation=True, ax=None, show=True):
        """Plot paired model speedups and their geometric mean for each competitor.

        solver: registered solver ID whose median runtime is the denominator.
        require_validation: True requires every repeat to pass its validation check.
        ax: Matplotlib axes, or None to create a figure.
        show: True displays the figure; False only returns (figure, axes).
        """
        from mdpforge.utils.analysis import plot_speedup

        return plot_speedup(
            self.rows,
            self.experiment,
            solver=solver,
            require_validation=require_validation,
            ax=ax,
            show=show,
        )

    def plot_runtime_distribution(self, *, solver_labels=None, ax=None, show=True):
        """Plot the share of all models below each eligible median runtime.

        solver_labels: optional mapping of solver IDs to display names.
        ax: Matplotlib axes, or None to create a figure.
        show: True displays the figure; False returns (figure, axes).
        """
        from mdpforge.utils.analysis import plot_runtime_distribution

        return plot_runtime_distribution(
            self.rows, self.experiment, solver_labels=solver_labels, ax=ax, show=show
        )

    def plot_average_rank(
        self, *, confidence=0.95, n_bootstrap=2000, seed=0, ax=None, show=True
    ):
        """Plot mean ranks from validated trial medians with paired bootstrap intervals.

        confidence: float between 0 and 1, exclusive; confidence level.
        n_bootstrap: integer of at least 2; number of model resamples.
        seed: nonnegative integer for the local bootstrap generator.
        ax: Matplotlib axes, or None to create a figure.
        show: True displays the figure; False returns (figure, axes) without displaying.
        """
        from mdpforge.utils.analysis import plot_average_rank

        return plot_average_rank(
            self.rows,
            self.experiment,
            confidence=confidence,
            n_bootstrap=n_bootstrap,
            seed=seed,
            ax=ax,
            show=show,
        )

    def plot_pairwise_wins(self, *, tolerance=0.05, ax=None, cax=None, show=True):
        """Plot each row solver's win rate against each column solver.

        tolerance: nonnegative finite fraction; draws allow this runtime gap
            relative to the faster validated median.
        ax: Matplotlib axes, or None to create a figure.
        cax: Matplotlib colorbar axes, or None to allocate them automatically.
        show: True displays the figure; False returns (figure, axes) without displaying.
        """
        from mdpforge.utils.tournament import plot_pairwise_wins

        return plot_pairwise_wins(
            self.rows, self.experiment, tolerance=tolerance, ax=ax, cax=cax, show=show
        )

    def plot_elo(
        self,
        *,
        tolerance=0.05,
        confidence=0.95,
        n_bootstrap=500,
        seed=0,
        ax=None,
        show=True,
    ):
        """Plot Davidson Bradley-Terry strengths on an Elo scale centered at 1500.

        tolerance: nonnegative finite fraction; draws allow this runtime gap
            relative to the faster validated median.
        confidence: float between 0 and 1, exclusive; confidence level.
        n_bootstrap: integer of at least 2; number of model resamples.
        seed: nonnegative integer for the local bootstrap generator.
        ax: Matplotlib axes, or None to create a figure.
        show: True displays the figure; False returns (figure, axes) without displaying.
        """
        from mdpforge.utils.tournament import plot_elo

        return plot_elo(
            self.rows,
            self.experiment,
            tolerance=tolerance,
            confidence=confidence,
            n_bootstrap=n_bootstrap,
            seed=seed,
            ax=ax,
            show=show,
        )

    def plot_status(self, *, solver_labels=None, ax=None, show=True):
        """Plot trial execution counts and recorded validation counts separately.

        solver_labels: optional mapping of solver IDs to display names.
        ax: one axes per panel, or None to create execution/validation panels.
        show: True displays the figure; False returns (figure, axes array).
        Results without validation fields have only an execution panel.
        """
        from mdpforge.utils.analysis import plot_status

        return plot_status(
            self.rows, self.experiment, solver_labels=solver_labels, ax=ax, show=show
        )

    def plot_heat(
        self, *, reference=None, metric="speedup", ax=None, cax=None, show=True
    ):
        """Plot eligible medians or speedups; failed or missing trials mark FAIL.

        reference: registered solver ID; None uses the first solver in the rows.
        metric: "speedup" or "runtime" (seconds).
        ax: Matplotlib axes, or None to create a figure.
        cax: Matplotlib colorbar axes, or None to allocate them automatically.
        show: True displays the figure; False only returns (figure, axes).

        Rows are grouped by family (VI, PI, MPI, LP), method, backend and variant.
        Labels come from the recorded manifest; missing labels fall back to IDs.
        Plotting never imports models or solver backends.
        """
        from mdpforge.utils.analysis import plot_heat

        return plot_heat(
            self.rows,
            self.experiment,
            reference=reference,
            metric=metric,
            ax=ax,
            cax=cax,
            show=show,
        )

    def export_csv(self, path=None):
        """Save trial rows and their companion manifest; return the CSV Path.

        path: explicit CSV destination. None saves to artifacts/benchmark/
            bench_<UTC date and time>.csv, without overwriting a previous export.
        A result loaded without a manifest exports only its CSV.
        """
        if not self.rows:
            raise ValueError("No benchmark measurements to export")
        automatic = path is None
        if automatic:
            stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S_%f")
            path = BENCHMARKS_PATH / f"bench_{stamp}.csv"
            suffix = 1
            while path.exists() or path.with_suffix(".experiment.json").exists():
                path = BENCHMARKS_PATH / f"bench_{stamp}_{suffix}.csv"
                suffix += 1
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.experiment is None and path.with_suffix(".experiment.json").exists():
            raise ValueError("Cannot replace a CSV with an unrelated existing manifest")
        mode = "x" if automatic else "w"
        with path.open(mode, encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.rows[0].keys())
            writer.writeheader()
            writer.writerows(self.rows)
        if self.experiment is not None:
            payload = self.experiment | {"results_file": path.name}
            text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
            path.with_suffix(".experiment.json").write_text(
                text + "\n", encoding="utf-8"
            )
        return path

    @classmethod
    def from_csv(cls, path=None):
        """Load one run and its companion manifest, if present.

        path: CSV to load. None selects the most recently modified CSV in
            artifacts/benchmark/; ties are resolved by filename.
        Integer/float fields are restored, including NaN for failed trials.
        Missing exports raise FileNotFoundError.
        Invalid or mixed-run CSVs raise ValueError.
        """
        if path is None:
            candidates = [
                item for item in BENCHMARKS_PATH.glob("*.csv") if item.is_file()
            ]
            if not candidates:
                raise FileNotFoundError(f"No benchmark CSV found in {BENCHMARKS_PATH}")
            path = max(
                candidates, key=lambda item: (item.stat().st_mtime_ns, item.name)
            )
        path = Path(path)
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            missing = _REQUIRED_FIELDS - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{path}: missing CSV columns: {sorted(missing)}")
            rows = []
            for number, row in enumerate(reader, 2):
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"{path}: invalid CSV row {number}")
                try:
                    for field, convert in _FIELD_TYPES.items():
                        if field in row:
                            row[field] = convert(row[field])
                except ValueError as exc:
                    raise ValueError(
                        f"{path}: invalid number in CSV row {number}"
                    ) from exc
                rows.append(row)
        if not rows:
            raise ValueError(f"{path}: no benchmark measurements")
        experiment_ids = {row.get("experiment_id") for row in rows}
        settings = {
            (row.get("criterion", "discounted"), row["discount"], row["epsilon"])
            for row in rows
        }
        if len(experiment_ids) > 1 or len(settings) > 1:
            raise ValueError(f"{path}: CSV contains multiple benchmark runs")
        manifest_path = path.with_suffix(".experiment.json")
        experiment = None
        if manifest_path.exists():
            experiment = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(experiment, dict):
                raise ValueError(f"{manifest_path}: experiment manifest must be a dict")
            if experiment_ids != {None} and experiment_ids != {
                experiment.get("experiment_id")
            }:
                raise ValueError(
                    f"{path}: CSV and experiment manifest IDs do not match"
                )
        return cls(rows=rows, experiment=experiment)
