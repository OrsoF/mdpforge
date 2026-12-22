"""Benchmark finite MDP solvers under a selected reward criterion."""

import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import product
from time import perf_counter

import numpy as np

from mdpforge.core.benchmark_result import BenchmarkResult
from mdpforge.core.mdp import MDP, _validate_criterion
from mdpforge.core.solve_result import SolveResult
from mdpforge.core.validation import (
    average_bellman_residual,
    validate_discounted_result,
)
from mdpforge.models import discounted, total
from mdpforge.solvers import average as average_solvers
from mdpforge.solvers import discounted as discounted_solvers
from mdpforge.solvers import total as total_solvers
from mdpforge.solvers.discounted import is_catalogue_solver
from mdpforge.utils.catalogue import (
    _available_solvers,
    _load_model,
    _load_solver,
    _select_models,
)
from mdpforge.utils.experiment import (
    _check_solver_options,
    _isolated_solver_trial,
    _solver_trial,
    capture_experiment,
)

_MODEL_CATALOGUES = {"discounted": discounted, "total": total, "average": discounted}
_SOLVER_CATALOGUES = {
    "discounted": discounted_solvers,
    "total": total_solvers,
    "average": average_solvers,
}


def _same_options(left, right):
    """Compare explicit options conservatively, including initial-value arrays."""
    if left.keys() != right.keys():
        return False
    for key, value in left.items():
        other = right[key]
        if value is other:
            continue
        try:
            if isinstance(value, np.ndarray) and isinstance(other, np.ndarray):
                equal = value.dtype == other.dtype and np.array_equal(
                    value, other, equal_nan=True
                )
            else:
                equal = value == other
            if not isinstance(equal, (bool, np.bool_)) or not equal:
                return False
        except (TypeError, ValueError):
            return False
    return True


def _solver_configurations(options, param_grid):
    """Expand a grid of solver options in the order provided."""
    if param_grid is None:
        param_grid = {}
    elif not isinstance(param_grid, Mapping) or not param_grid:
        raise ValueError("param_grid must be a nonempty mapping of solver options")

    reserved = {
        "model",
        "transitions",
        "rewards",
        "discount",
        "precision",
        "final_precision",
    } & (options.keys() | param_grid.keys())
    if reserved:
        raise ValueError(f"Solver parameters controlled by run(): {sorted(reserved)}")

    overlap = options.keys() & param_grid.keys()
    if overlap:
        raise ValueError(
            f"Solver options also supplied in param_grid: {sorted(overlap)}"
        )
    for name, candidates in param_grid.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("param_grid option names must be nonempty strings")
        if (
            not isinstance(candidates, Sequence)
            or isinstance(candidates, (str, bytes, bytearray))
            or not candidates
        ):
            raise ValueError(f"param_grid[{name!r}] must be a nonempty sequence")

    return tuple(
        options | dict(zip(param_grid, values, strict=True))
        for values in product(*param_grid.values())
    )


class Benchmark:
    """Compare catalogue, matrix-defined or already-built finite MDPs.

    Models must expose ``name``, ``state_dim``, ``action_dim``,
    ``transition_matrix`` and ``reward_matrix``. Solver functions accept
    ``(transitions, rewards, discount, precision)`` and return a value vector
    or a ``SolveResult``.
    Solver classes accept ``(model, discount)`` for discounted or ``(model)``
    for total and average, with optional ``final_precision``; ``run()`` returns
    a ``SolveResult``. Total and average functions accept ``(model, precision)``.

    Runtime includes function execution or class construction and ``run()``,
    but excludes model copying and experiment bookkeeping.
    """

    def __init__(self, criterion="discounted"):
        _validate_criterion(criterion)
        self.criterion = criterion
        self._mdps: list[MDP] = []
        self._solvers = {}  # unique key -> (solver class/function, options)
        self._custom_validation_methods: dict[str, str] = {}
        self._solver_mdp_pairs: dict[str, dict[str, None]] | None = None

    def display(self) -> None:
        """Print the current benchmark configuration and pairs per repeat."""
        model_count = len(self._mdps)
        solver_count = len(self._solvers)
        pair_count = (
            model_count * solver_count
            if self._solver_mdp_pairs is None
            else sum(map(len, self._solver_mdp_pairs.values()))
        )
        lines = [
            f"{type(self).__name__} ({self.criterion})",
            f"Model/solver pairs per repeat = {pair_count}",
            "",
            f"Models ({model_count})",
        ]
        for model in self._mdps:
            lines.append(
                f"  {model.name} (states={model.state_dim}, actions={model.action_dim})"
            )
        if not self._mdps:
            lines.append("  No models registered.")

        lines.extend(["", f"Solvers ({solver_count})"])
        for name, (_, options) in self._solvers.items():
            option_text = ", ".join(
                f"{key}={value!r}" for key, value in options.items()
            )
            lines.append(f"  {name} ({option_text})" if options else f"  {name}")
        if not self._solvers:
            lines.append("  No solvers registered.")

        print("\n".join(lines))
        print()

    def reset(self, *, models=True, solvers=True):
        """Reset registrations; previously returned BenchmarkResult objects are kept.

        models: True removes all registered MDPs; False keeps them.
        solvers: True removes all solvers; False keeps them and their options.

        Reset both to restore the default of running all combinations.
        """
        if models:
            self._mdps.clear()
        if solvers:
            self._solvers.clear()
            self._custom_validation_methods.clear()
        if models and solvers:
            self._solver_mdp_pairs = None
        elif (models or solvers) and self._solver_mdp_pairs is not None:
            self._solver_mdp_pairs.clear()
        return self

    def add_mdp(
        self,
        model: MDP | str | Sequence[str] | None = None,
        *,
        size: str | None = None,
        category: str | None = None,
        verbose=False,
        **model_options: object,
    ):
        """Add catalogue or already-built MDPs by name, object, or metadata filters.

        Args:
            model: Catalogue ID(s) or built MDP.
            size: "tiny", "small", "medium", or "large".
            category: Filter by "abstract", "navigation", "distributed_systems",
                "service_operations", "asset_management", or "games_and_puzzles".
                None leaves the category unfiltered.
            verbose: Whether to print loading progress.
            **model_options: Constructor options for one catalogue ID, without size.

        Returns:
            self: Current instance for chaining.

        Notes:
            Filters use AND and apply only to catalogue models.
            Model names must be unique. Groups skip unavailable models and
            duplicates. Explicit IDs must match filters.
            Use `add_all_mdps()` to select the entire catalogue.
        """
        if model_options:
            if not isinstance(model, str):
                raise ValueError("Model options require a single catalogue name.")
            if size is not None:
                raise ValueError("Model options cannot be combined with size.")
        named_group = isinstance(model, Sequence) and not isinstance(model, str)
        if named_group and (
            not model
            or any(not isinstance(name, str) or not name.strip() for name in model)
        ):
            raise ValueError("model must be a nonempty sequence of catalogue names.")
        if named_group or size is not None or category is not None or model_options:
            if model is not None and not isinstance(model, str) and not named_group:
                raise ValueError(
                    "Catalogue selections cannot be combined with built objects."
                )
            if isinstance(model, str) and not model.strip():
                raise ValueError("Each MDP must have a nonempty string 'name'.")
            names = None
            if model is not None:
                names = list(dict.fromkeys(model)) if named_group else [model]
            for entry in _select_models(
                names, size=size, category=category, catalogue=self._model_catalogue()
            ):
                preset = entry["sizes"][size] if size is not None else None
                self._add_catalogue_model(
                    entry,
                    preset=preset,
                    model_options=model_options,
                    grouped=named_group or model is None,
                    verbose=verbose,
                )
            return self
        if model is None:
            raise ValueError(
                "Provide a model or at least one size/category filter; "
                "use add_all_mdps() to add the entire catalogue."
            )
        if isinstance(model, str):
            if not model.strip():
                raise ValueError("Each MDP must have a nonempty string 'name'.")
            catalogue = {
                entry["name"]: entry for entry in self._model_catalogue().list_models()
            }
            if model in catalogue:
                return self._add_catalogue_model(catalogue[model], verbose=verbose)
            raise ValueError(
                f"Unknown model {model!r}. Use add_custom_mdp() for matrices. "
                "Available models: " + ", ".join(sorted(catalogue))
            )
        name = getattr(model, "name", None)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Each MDP must have a nonempty string 'name'.")
        supported = getattr(model, "supported_criteria", frozenset({"discounted"}))
        accepted = (
            {"discounted", "average"}
            if self.criterion == "average"
            else {self.criterion}
        )
        if not accepted.intersection(supported):
            raise ValueError(
                f"MDP {name!r} does not support criterion {self.criterion!r}"
            )
        if any(existing.name == name for existing in self._mdps):
            raise ValueError(f"An MDP named {name!r} is already registered.")
        self._mdps.append(model)
        if verbose:
            print(f"Added MDP {name!r}", flush=True)
        return self

    def add_custom_mdp(
        self, name: str, transitions, reward, *, terminal_states=None, verbose=False
    ):
        """Build and add an MDP from supplied transition and reward matrices.

        name: Unique nonempty name outside the catalogue.
        transitions: One (S, S) transition matrix per action.
        reward: Reward matrix (S, A).
        terminal_states: Terminal indices for criterion="total"; otherwise None.
        verbose: True prints construction and registration progress; False is silent.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Each MDP must have a nonempty string 'name'.")
        catalogue_names = {
            entry["name"] for entry in self._model_catalogue().list_models()
        }
        if name in catalogue_names:
            raise ValueError(
                f"Catalogue model {name!r} uses its generator; "
                "choose a custom name when supplying matrices."
            )
        if verbose:
            print(f"Creating MDP {name!r} from matrices...", flush=True)
        model = MDP.from_matrices(
            name,
            transitions,
            reward,
            criterion=self.criterion,
            terminal_states=terminal_states,
        )
        return self.add_mdp(model, verbose=verbose)

    def remove_model(self, model_name: str):
        """Remove a registered model by name and return self.

        model_name: exact registered name or unique catalogue ID.
        """
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a nonempty string")
        matches = [
            index for index, model in enumerate(self._mdps) if model.name == model_name
        ]
        if not matches:
            module_name = f"{self._model_catalogue().__name__}.{model_name}"
            matches = [
                index
                for index, model in enumerate(self._mdps)
                if type(model).__module__ == module_name
            ]
        if len(matches) == 1:
            model = self._mdps.pop(matches[0])
            if self._solver_mdp_pairs is not None:
                self._solver_mdp_pairs.pop(model.name, None)
            return self
        if matches:
            raise ValueError(
                f"Multiple models from {model_name!r} are registered; "
                "use the exact model.name."
            )
        raise ValueError(f"Model {model_name!r} is not registered.")

    def _add_catalogue_model(
        self, entry, *, preset=None, model_options=None, grouped=False, verbose=False
    ):
        """Build a recipe; groups skip duplicates and missing dependencies."""
        name = entry["name"]
        if verbose:
            start = perf_counter()
            print(f"Loading/building model {name!r}...", flush=True)
        model = _load_model(
            entry,
            preset=preset,
            model_options=model_options,
            registered=self._mdps,
            grouped=grouped,
            verbose=verbose,
            catalogue=self._model_catalogue(),
        )
        if model is not None:
            self.add_mdp(model)
            if verbose:
                print(
                    f"Added MDP {model.name!r} "
                    f"({model.state_dim} states, {model.action_dim} actions) "
                    f"in {perf_counter() - start:.3f} s",
                    flush=True,
                )
        return self

    def add_all_mdps(
        self,
        *,
        size: str | None = "small",
        start: int = 0,
        limit: int | None = None,
        verbose: int = 0,
    ):
        """Add catalogue MDPs for an optional size preset; return self.

        size: "tiny", "small", "medium" or "large"; None uses recipe defaults.
        start: Nonnegative index of the first recipe in the filtered catalogue.
        limit: Exclusive nonnegative end index, or None through the end.
        verbose: 0 (False) is silent, 1 (True) updates one line, 2 prints details.
        Unavailable sizes, duplicates and missing dependencies are skipped.
        """
        if type(start) is not int or start < 0:
            raise ValueError("start must be a nonnegative integer")
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("limit must be a nonnegative integer or None")
        if not isinstance(verbose, int) or verbose not in (0, 1, 2):
            raise ValueError("verbose must be 0 (False), 1 (True), or 2")
        entries = self._model_catalogue().list_models(size=size, available=True)
        entries = entries[start:limit]
        total = len(entries)
        initial_count = len(self._mdps)
        progress_width = 0
        if verbose == 2:
            print(f"Loading {total} catalogue MDPs (size={size!r})", flush=True)
        for completed, entry in enumerate(entries):
            if verbose:
                started_at = perf_counter()
                message = (
                    f"{completed}/{total} ({100 * completed // total}%)"
                    f" | loading {entry['name']!r}..."
                )
                if verbose == 1:
                    progress_width = max(progress_width, len(message))
                    print(f"\r{message:<{progress_width}}", end="", flush=True)
                else:
                    print(message, flush=True)
            previous_count = len(self._mdps)
            preset = entry["sizes"][size] if size is not None else None
            try:
                self._add_catalogue_model(
                    entry, preset=preset, grouped=True, verbose=verbose == 2
                )
            except Exception:
                if verbose == 1:
                    print()
                raise
            if verbose:
                status = "added" if len(self._mdps) > previous_count else "skipped"
                done = completed + 1
                message = (
                    f"{done}/{total} ({100 * done // total}%)"
                    f" | {status} {entry['name']!r}"
                    f" in {perf_counter() - started_at:.3f} s"
                )
                if verbose == 1:
                    progress_width = max(progress_width, len(message))
                    print(f"\r{message:<{progress_width}}", end="", flush=True)
                else:
                    print(message, flush=True)
        if verbose:
            added = len(self._mdps) - initial_count
            message = (
                f"Finished loading catalogue MDPs | {added} added,"
                f" {total - added} skipped"
            )
            if verbose == 1:
                print(f"\r{message:<{progress_width}}", flush=True)
            else:
                print(message, flush=True)
        return self

    def add_default_mdps(self, *, verbose=False):
        """Add the selected criterion's default small models; return self."""
        if self.criterion == "total":
            return self.add_mdp("progress_chain", size="small", verbose=verbose)
        return self.add_mdp(
            ("rooms", "mountain", "garnet"), size="small", verbose=verbose
        )

    def add_diverse_mdps(self, size: str):
        """Add the 12 JAIR models for discounted or average reward; return self.

        size: "tiny", "small", "medium" or "large" for all 12 models.
        """
        if self.criterion == "total":
            raise ValueError(
                "The JAIR model selection supports only 'discounted' and 'average'"
            )
        if size not in ("tiny", "small", "medium", "large"):
            raise ValueError("size must be 'tiny', 'small', 'medium' or 'large'")
        return self.add_mdp(
            (
                "rooms",
                "frozen",
                "mountain",
                "cartpole",
                "layered",
                "block",
                "watts_strogatz",
                "garnet",
                "access_control",
                "queue_network",
                "tandem",
                "traffic_control",
            ),
            size=size,
        )

    def select_mdps_random(
        self, n: int, *, size: str | None = "small", seed: int | None = 0, verbose=False
    ):
        """Add a random sample of catalogue recipes and return self.

        n: positive integer, at most the number of available recipes for size.
        size: "tiny", "small", "medium" or "large"; None uses recipe defaults.
        seed: integer for repeatable sampling; None uses system randomness.
        verbose: True prints model-loading progress; False keeps additions quiet.
        Existing models and missing dependencies are skipped without replacement.
        """
        if type(n) is not int or n < 1:
            raise ValueError("n must be a positive integer")
        if seed is not None and type(seed) is not int:
            raise ValueError("seed must be an integer or None")
        entries = self._model_catalogue().list_models(size=size, available=True)
        if n > len(entries):
            raise ValueError(
                f"Requested {n} models, but only {len(entries)} catalogue recipes "
                f"are available for size={size!r}"
            )
        for entry in random.Random(seed).sample(entries, n):
            preset = entry["sizes"][size] if size is not None else None
            self._add_catalogue_model(
                entry, preset=preset, grouped=True, verbose=verbose
            )
        return self

    def _model_catalogue(self):
        """Return the model catalogue selected by this benchmark."""
        return _MODEL_CATALOGUES[self.criterion]

    def _solver_catalogue(self):
        """Return the solver catalogue selected by this benchmark."""
        return _SOLVER_CATALOGUES[self.criterion]

    def add_solver_mdp(
        self,
        solver: str,
        mdp: str,
        *,
        size: str | None = None,
        solver_options: Mapping[str, object] | None = None,
    ):
        """Register a pair and restrict run() to the explicitly registered pairs.

        solver: Catalogue solver ID.
        mdp: Catalogue model ID.
        size: "tiny", "small", "medium", "large", or None for model defaults.
        solver_options: Mapping of constructor options, or None for defaults.
        """
        if not isinstance(solver, str) or not solver.strip():
            raise ValueError("solver must be a nonempty catalogue ID")
        if not isinstance(mdp, str) or not mdp.strip():
            raise ValueError("mdp must be a nonempty catalogue ID")
        if solver_options is not None and (
            not isinstance(solver_options, Mapping)
            or any(
                not isinstance(key, str) or not key.strip() for key in solver_options
            )
        ):
            raise ValueError("solver_options must map option names to values")

        (options,) = _solver_configurations(dict(solver_options or {}), None)
        constructor = self._load_catalogue_solver(solver)
        registry = self._solvers.copy()
        solver_name = self._register_solver(
            solver, constructor, options, registry=registry, skip_existing=True
        )

        catalogue = self._model_catalogue()
        (entry,) = _select_models([mdp], size=size, catalogue=catalogue)
        model = _load_model(
            entry,
            preset=entry["sizes"][size] if size is not None else None,
            registered=self._mdps,
            reuse_existing=True,
            catalogue=catalogue,
        )
        if not any(existing is model for existing in self._mdps):
            self.add_mdp(model)
        self._solvers[solver_name] = registry[solver_name]
        if self._solver_mdp_pairs is None:
            self._solver_mdp_pairs = {}
        self._solver_mdp_pairs.setdefault(model.name, {})[solver_name] = None
        return self

    def add_solver(
        self,
        solver_name: str | None = None,
        *,
        solve_function=None,
        validation_method="residual",
        family=None,
        backend=None,
        param_grid=None,
        **options,
    ):
        """Add solvers by name, metadata filters, or custom implementation.

        Args:
            solver_name: Solver ID from `list_solvers()` or custom name.
                If None, select solvers using metadata filters.
            solve_function: Custom solver function or class.
                Requires `solver_name` and excludes metadata filters.
            validation_method: Custom certificate: "residual" (default, Bellman
                residual), "span" (span and offset), "policy" (value and policy),
                or "bounds" (value interval). Policy and bounds require a
                SolveResult carrying the policy or lower/upper values.
            family: Algorithm family ("vi", "pi", "mpi", "lp", "experimental").
            backend: Implementation library (e.g., "mdpforge", "mdptoolbox").
            param_grid: None or a nonempty mapping of option names to nonempty
                sequences of candidates. Register every combination in grid order.
            **options: Fixed solver arguments, distinct from the grid options.

        Returns:
            self: Current instance for method chaining.

        Notes:
            Filters accept strings, non-empty sequences, or None.
            Multiple filters use AND; values within a filter use OR.
        """
        if not isinstance(validation_method, str) or validation_method not in (
            "residual",
            "span",
            "policy",
            "bounds",
        ):
            raise ValueError(f"Unsupported validation_method: {validation_method!r}")
        if self.criterion in ("total", "average") and validation_method != "residual":
            raise ValueError(
                f"{self.criterion}-reward validation supports only 'residual'"
            )
        custom = solve_function is not None
        if not custom and validation_method != "residual":
            raise ValueError(
                "validation_method is only configurable for custom solvers"
            )
        filters = {
            "family": family,
            "backend": backend,
        }
        filtered = any(value is not None for value in filters.values())
        grouped = solver_name is None and filtered
        if not grouped and (
            not isinstance(solver_name, str) or not solver_name.strip()
        ):
            raise ValueError("A solver must have a nonempty string name.")
        if filtered and solve_function is not None:
            raise ValueError(
                "Metadata filters cannot accompany a custom solve_function"
            )
        configurations = _solver_configurations(options, param_grid)
        if grouped:
            return self._add_solver_group(
                self._solver_catalogue().list_solvers(**filters),
                configurations,
                skip_existing=param_grid is None,
            )
        if solve_function is None:
            solve_function = self._load_catalogue_solver(solver_name, **filters)
        registry = self._solvers if param_grid is None else self._solvers.copy()
        registered_names = [
            self._register_solver(
                solver_name,
                solve_function,
                configuration,
                registry=registry,
                allow_variants=param_grid is not None,
            )
            for configuration in configurations
        ]
        if param_grid is not None:
            self._solvers.update(registry)
        if custom:
            self._custom_validation_methods.update(
                dict.fromkeys(registered_names, validation_method)
            )
        return self

    def _load_catalogue_solver(self, name, *, family=None, backend=None):
        """Resolve one solver from the catalogue for this criterion."""
        catalogue = self._solver_catalogue()
        entries = {entry["name"]: entry for entry in catalogue.list_solvers()}
        if name not in entries:
            raise ValueError(
                f"Unknown solver {name!r}. Available solvers: "
                + ", ".join(sorted(entries))
            )
        if (family is not None or backend is not None) and name not in {
            entry["name"]
            for entry in catalogue.list_solvers(family=family, backend=backend)
        }:
            raise ValueError(
                f"Solver {name!r} does not match the requested metadata filters"
            )
        return _load_solver(name, backend=entries[name]["backend"], catalogue=catalogue)

    def _register_solver(
        self,
        name,
        constructor,
        options,
        *,
        registry=None,
        skip_existing=False,
        allow_variants=False,
    ):
        """Assign a unique key and register one solver configuration."""
        if not callable(constructor):
            raise TypeError("solve_function must be a callable function or class.")
        _check_solver_options(name, constructor, options, self.criterion)
        if registry is None:
            registry = self._solvers
        auto_name = allow_variants or (
            is_catalogue_solver(constructor)
            and name == constructor.__module__.rsplit(".", 1)[-1]
        )
        if auto_name or skip_existing:
            for registered_name, (existing, previous_options) in registry.items():
                if existing is constructor and _same_options(previous_options, options):
                    if skip_existing:
                        return registered_name
                    raise ValueError(
                        f"A solver named {registered_name!r} is already registered."
                    )
        if auto_name:
            base_name = name
            index = 2
            while name in registry:
                name = f"{base_name}_{index}"
                index += 1
        elif name in registry:
            raise ValueError(f"A solver named {name!r} is already registered.")
        registry[name] = (constructor, options.copy())
        return name

    def remove_solver(self, solver_name: str):
        """Remove a registered solver by label and return self.

        solver_name: registered ID, including the numeric suffix for a configuration.
        """
        if not isinstance(solver_name, str) or not solver_name.strip():
            raise ValueError("A solver must have a nonempty string name.")
        if solver_name not in self._solvers:
            raise ValueError(f"Solver {solver_name!r} is not registered.")
        del self._solvers[solver_name]
        self._custom_validation_methods.pop(solver_name, None)
        if self._solver_mdp_pairs is not None:
            for solver_names in self._solver_mdp_pairs.values():
                solver_names.pop(solver_name, None)
        return self

    def _add_solver_group(self, entries, configurations, *, skip_existing=True):
        """Check the entire selection before committing new registrations."""
        registry = self._solvers.copy()
        for name, constructor in _available_solvers(
            entries, catalogue=self._solver_catalogue()
        ):
            for options in configurations:
                self._register_solver(
                    name,
                    constructor,
                    options,
                    registry=registry,
                    skip_existing=skip_existing,
                )
        self._solvers.update(registry)
        return self

    def add_default_solvers(self):
        """Add the selected criterion's default solvers; return self."""
        if self.criterion == "total":
            names = ("marmote_vi", "mdpforge_mpi")
        elif self.criterion == "average":
            raise ValueError("No default average-reward solvers are registered")
        else:
            names = ("mdpforge_vi", "mdpforge_mpi")
        registry = self._solvers.copy()
        for name in names:
            constructor = _load_solver(name, catalogue=self._solver_catalogue())
            if any(existing is constructor for existing, _ in registry.values()):
                continue
            if name in registry:
                raise ValueError(f"Solver {name!r} has a different implementation")
            self._register_solver(name, constructor, {}, registry=registry)
        self._solvers.update(registry)
        return self

    def add_all_solvers(self):
        """Add all catalogue solvers, preserving existing entries."""
        entries = (
            entry
            for entry in self._solver_catalogue().list_solvers()
            if entry["name"] not in self._solvers
        )
        return self._add_solver_group(entries, ({},))

    def run(
        self,
        discount=None,
        precision=1e-3,
        *,
        repeats=3,
        seed=0,
        verbose: int = 0,
        timeout=60,
        validate=True,
    ) -> BenchmarkResult:
        """Run the selected MDP/solver pairs and return an independent BenchmarkResult.

        Use the pairs from add_solver_mdp() when provided. Otherwise, each
        registered solver runs on each registered MDP.

        ``precision`` is passed to each solver. All failures are recorded rather
        than interrupting the remaining comparisons.

        ``validate``: True checks each result (default); False skips these checks.
        Validation runs outside solver timing and releases the result before the
        next trial.
        Validation status, errors and runtime are recorded separately;
        ``success`` always means execution completed, not certified accuracy.
        ``validation_status`` is ``not_run``, ``passed`` or ``failed``;
        ``error_bound`` is available only for passed discounted certificates.
        Total reward checks the Bellman residual; average reward checks its
        gain-centered residual or span. ``residual`` records these diagnostics
        without certifying relative value error.

        ``verbose``: 0 (False) is silent, 1 (True) updates one progress line after
        each trial and ends with a summary, and 2 prints per-trial runtime and
        failure details.

        Each solver receives an independent copy of its MDP. Seeds are paired
        across solvers and MDPs for each repeat. Global NumPy and Python RNG
        states are restored; solvers using private RNGs must seed those
        generators themselves.

        ``timeout`` is an optional positive wall-clock limit in seconds per
        trial. It uses a fresh spawn process and covers child startup, model
        copying, solver construction/execution and result serialization, after
        dispatch from the parent. Parent input serialization is outside this
        limit. Process cleanup can take up to two
        extra seconds. Timed-out or crashed trials have no solver runtime (NaN).
        Validation runs in the parent and is outside the timeout.

        With a timeout, models, solvers and options must be pickleable; custom
        functions/classes must be importable from a module. In scripts, protect
        the benchmark call with ``if __name__ == "__main__":``. Only the dedicated
        worker is terminated, not any descendant processes started by a custom solver.

        The result's ``experiment`` captures settings, versions and
        machine information before solver timing. Each row includes its ID.
        """
        if self.criterion == "discounted":
            if discount is None or not np.isfinite(discount) or not 0 < discount < 1:
                raise ValueError("discount must be strictly between 0 and 1")
        elif discount is not None:
            raise ValueError("discount is used only with criterion='discounted'")
        if not np.isfinite(precision) or precision <= 0:
            raise ValueError("precision must be finite and positive")
        if type(repeats) is not int or repeats < 1:
            raise ValueError("repeats must be a positive integer")
        if type(seed) is not int or not 0 <= seed < 2**32 - repeats:
            raise ValueError("seed must allow valid NumPy seeds for every repeat")
        if not isinstance(verbose, int) or verbose not in (0, 1, 2):
            raise ValueError("verbose must be 0 (False), 1 (True), or 2")
        if type(validate) is not bool:
            raise ValueError("validate must be a bool")
        if timeout is not None and (
            isinstance(timeout, (bool, np.bool_))
            or not isinstance(timeout, (int, float, np.integer, np.floating))
            or not np.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be finite and positive, or None")
        if not self._mdps:
            raise ValueError("No MDP registered; call add_mdp() first")
        if not self._solvers:
            raise ValueError("No solver registered; call add_solver() first")

        models = self._mdps
        solvers = self._solvers
        if self._solver_mdp_pairs is None:
            solvers_by_model = dict.fromkeys((model.name for model in models), solvers)
        else:
            solvers_by_model = {
                model_name: {name: solvers[name] for name in solver_names}
                for model_name, solver_names in self._solver_mdp_pairs.items()
                if solver_names
            }
            if not solvers_by_model:
                raise ValueError("No pair registered; call add_solver_mdp() first")
            models = [model for model in models if model.name in solvers_by_model]
            solvers = {
                name: configuration
                for model_solvers in solvers_by_model.values()
                for name, configuration in model_solvers.items()
            }

        rows = []
        numpy_state, random_state = np.random.get_state(), random.getstate()
        progress_line_open = False
        try:
            if verbose == 1:
                total_trials = sum(map(len, solvers_by_model.values())) * repeats
                execution_counts = Counter()
                validation_counts = Counter()
                validation_mode = "enabled" if validate else "disabled"
                message = (
                    f"Benchmark starting | {total_trials} trials"
                    f" | validation {validation_mode}"
                )
                progress_width = len(message)
                print(message, end="", flush=True)
                progress_line_open = True
            experiment = capture_experiment(
                models,
                solvers,
                discount,
                precision,
                repeats,
                seed,
                timeout=timeout,
                validate=validate,
                validation_methods={
                    name: method
                    for name, method in self._custom_validation_methods.items()
                    if name in solvers
                },
                criterion=self.criterion,
            )
            if self._solver_mdp_pairs is not None:
                experiment["expected_repeats"] = {
                    name: dict.fromkeys(model_solvers, repeats)
                    for name, model_solvers in solvers_by_model.items()
                }
            for model in models:
                model_solvers = solvers_by_model[model.name]
                for solver_name, (constructor, kwargs) in model_solvers.items():
                    for repeat in range(repeats):
                        if verbose:
                            trial_label = (
                                f"{model.name} / {solver_name} [{repeat + 1}/{repeats}]"
                            )
                        if verbose == 2:
                            print(f"{trial_label}: ", end="", flush=True)
                        runtime = np.nan
                        result = None
                        validation_method = self._custom_validation_methods.get(
                            solver_name,
                            "residual" if self.criterion == "average" else "unknown",
                        )
                        validation_status, validation_error = "not_run", ""
                        validation_runtime, error_bound, residual = (
                            np.nan,
                            np.nan,
                            np.nan,
                        )
                        status, error = "error", ""
                        try:
                            args = (
                                model,
                                constructor,
                                kwargs,
                                discount,
                                precision,
                                seed + repeat,
                                solver_name,
                                self.criterion,
                            )
                            if timeout is None:
                                result, runtime, status, error = _solver_trial(*args)
                            else:
                                result, runtime, status, error = _isolated_solver_trial(
                                    *args[:-1], timeout, criterion=self.criterion
                                )
                            if status == "success":
                                if solver_name in self._custom_validation_methods:
                                    if isinstance(result, SolveResult):
                                        result = replace(
                                            result, validation_method=validation_method
                                        )
                                elif self.criterion != "average":
                                    validation_method = getattr(
                                        result, "validation_method", "unknown"
                                    )
                        except Exception as exc:
                            status = "error"
                            error = f"{type(exc).__name__}: {exc}"
                        if validate and status == "success":
                            validation_start = perf_counter()
                            try:
                                if self.criterion == "average":
                                    residual = average_bellman_residual(model, result)
                                    if residual > precision:
                                        raise ValueError(
                                            "average-reward validation failed: "
                                            f"residual {residual:g} exceeds "
                                            f"precision {precision:g}"
                                        )
                                elif self.criterion == "total":
                                    from mdpforge.core.validation import (
                                        validate_total_result,
                                    )

                                    residual = validate_total_result(
                                        model, result, precision=precision
                                    )
                                else:
                                    error_bound = validate_discounted_result(
                                        model,
                                        result,
                                        discount=discount,
                                        precision=precision,
                                    )
                                validation_status = "passed"
                            except Exception as exc:
                                validation_status = "failed"
                                validation_error = f"{type(exc).__name__}: {exc}"
                            finally:
                                validation_runtime = perf_counter() - validation_start
                        del result
                        rows.append(
                            {
                                "experiment_id": experiment["experiment_id"],
                                "model": model.name,
                                "state_dim": model.state_dim,
                                "requested_state_dim": getattr(
                                    model, "requested_state_dim", None
                                ),
                                "action_dim": model.action_dim,
                                "solver": solver_name,
                                "repeat": repeat + 1,
                                "seed": seed + repeat,
                                "criterion": self.criterion,
                                "discount": discount,
                                "epsilon": precision,  # Keep the original CSV schema.
                                "runtime": runtime,
                                "validation_method": validation_method,
                                "validation_status": validation_status,
                                "validation_error": validation_error,
                                "validation_runtime": validation_runtime,
                                "residual": residual,
                                "error_bound": error_bound,
                                "status": status,
                                "error": error,
                            }
                        )
                        if verbose == 2:
                            message = status
                            if np.isfinite(runtime):
                                message += f" ({runtime:.3f} s)"
                            if error:
                                message += f" — {error}"
                            if validate:
                                message += f"; validation {validation_status}"
                            if validation_error:
                                message += f" — {validation_error}"
                            print(message, flush=True)
                        elif verbose == 1:
                            execution_counts[status] += 1
                            validation_counts[validation_status] += 1
                            failure_message = None
                            if status != "success":
                                failure_message = (
                                    f"Execution {status} | {trial_label} | {error}"
                                )
                            elif validation_status == "failed":
                                failure_message = (
                                    f"Validation failed | {trial_label}"
                                    f" | {validation_error}"
                                )
                            if failure_message is not None:
                                print(f"\n{failure_message}", flush=True)
                                progress_line_open = False
                            completed = len(rows)
                            if completed < total_trials:
                                percent = 100 * completed // total_trials
                                message = (
                                    f"{percent:3d}% | {completed}/{total_trials} trials"
                                    f" | {execution_counts['timeout']} timeouts"
                                )
                                if validate:
                                    message += (
                                        f" | {validation_counts['failed']}"
                                        " validation failures"
                                    )
                                progress_width = max(progress_width, len(message))
                                prefix = "\r" if progress_line_open else ""
                                print(
                                    f"{prefix}{message:<{progress_width}}",
                                    end="",
                                    flush=True,
                                )
                                progress_line_open = True
            if verbose == 1:
                message = (
                    f"100% | Benchmark finished | {total_trials} trials"
                    f" | execution: {execution_counts['success']} succeeded,"
                    f" {execution_counts['timeout']} timed out,"
                    f" {execution_counts['error']} errors"
                )
                if validate:
                    message += (
                        f" | validation: {validation_counts['passed']} passed,"
                        f" {validation_counts['failed']} failed,"
                        f" {validation_counts['not_run']} not run"
                    )
                progress_width = max(progress_width, len(message))
                prefix = "\r" if progress_line_open else ""
                print(f"{prefix}{message:<{progress_width}}", flush=True)
                progress_line_open = False
        finally:
            np.random.set_state(numpy_state)
            random.setstate(random_state)
            if progress_line_open:
                print()
        return BenchmarkResult(rows=rows, experiment=experiment)
