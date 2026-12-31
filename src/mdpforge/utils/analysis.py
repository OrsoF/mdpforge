"""Aggregate and plot benchmark measurements with optional Matplotlib."""

from collections import Counter
from html import escape
from io import StringIO

import numpy as np

from mdpforge.utils.catalogue import _recorded_model_recipes


def holm_adjust(p_values):
    """Return Holm-adjusted p-values in the original order.

    p_values: one-dimensional probabilities in [0, 1], one per comparison.
    NaNs stay NaN and still count toward the size of the comparison family.
    """
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or np.any((values < 0) | (values > 1)):
        raise ValueError("p_values must be a one-dimensional sequence in [0, 1] or NaN")

    tested = np.flatnonzero(~np.isnan(values))
    order = tested[np.argsort(values[tested])]
    ranked = values[order] * (values.size - np.arange(order.size))
    adjusted = np.full_like(values, np.nan)
    adjusted[order] = np.minimum(np.maximum.accumulate(ranked), 1.0)
    return adjusted


class _DashboardHTML(str):
    """An HTML string with a rich display representation."""

    def _repr_html_(self):
        return str(self)


_DASHBOARD_STYLE = """
<style>
.mdpforge-dashboard {
    color: var(--vscode-editor-foreground, var(--jp-ui-font-color1, inherit));
    max-width: 72rem;
}
.mdpforge-dashboard h2 { margin: 0 0 1rem; }
.mdpforge-dashboard h3 { margin: 0 0 .6rem; }
.mdpforge-dashboard .comparison { overflow-x: auto; }
.mdpforge-dashboard .comparison table {
    width: 100%;
    margin: 0;
    font-variant-numeric: tabular-nums;
}
.mdpforge-dashboard .comparison :is(th, td) {
    padding: .55rem .75rem;
    text-align: left;
}
.mdpforge-dashboard .comparison td:first-child {
    font-size: 1.2em;
    font-weight: 650;
    white-space: nowrap;
}
.mdpforge-dashboard .trial-summary {
    display: flex;
    flex-wrap: wrap;
    gap: .5rem 1.5rem;
    margin: 0 0 1rem;
    padding: .65rem .85rem;
    border-radius: .4rem;
    background: var(--vscode-editor-inactiveSelectionBackground,
                    var(--jp-layout-color2, color-mix(in srgb, currentColor 7%, transparent)));
}
.mdpforge-dashboard details {
    border-top: 1px solid var(--vscode-widget-border, var(--jp-border-color2, currentColor));
    padding: .65rem 0;
}
.mdpforge-dashboard summary { cursor: pointer; font-weight: 600; }
.mdpforge-dashboard svg {
    display: block;
    max-width: 100%;
    height: auto;
    margin: .65rem 0;
}
</style>
"""


def _requires_validation(rows, experiment):
    """Use the recorded validation mode or infer it from recorded checks."""
    validate = (experiment or {}).get("settings", {}).get("validate")
    if validate is not None:
        return validate
    return any(row.get("validation_status") in ("passed", "failed") for row in rows)


def _rank_solvers_by_model(models, solvers, aggregated):
    """Order eligible solver records for each MDP by median runtime."""
    rankings = {}
    for model in models:
        candidates = (aggregated[model, solver] for solver in solvers)
        rankings[model] = sorted(
            (record for record in candidates if record["complete"]),
            key=lambda record: record["median_runtime"],
        )
    return rankings


def _solver_description(name, experiment):
    """Format the registered solver ID and its explicitly supplied options."""
    options = (experiment or {}).get("solvers", {}).get(name, {}).get("options", {})
    if not options:
        return name
    option_text = ", ".join(f"{key}={value!r}" for key, value in options.items())
    return f"{name} ({option_text})"


def _result_ranking(result, *, reference, require_validation, gap_to_best=False):
    """Return the dashboard ranking and the selected reference solver."""
    import pandas as pd

    models, solvers, aggregated = _aggregate_rows(
        result.rows, result.experiment, require_validation=require_validation
    )
    reference = solvers[0] if reference is None else reference
    if reference not in solvers:
        raise ValueError(f"Unknown reference solver: {reference!r}")

    rankings = _rank_solvers_by_model(models, solvers, aggregated)
    limit = 5 if len(rankings) == 1 else 1
    median_column = "Median time (ms)"
    gap_column = "Gap to best" if gap_to_best else "Gap to second"
    speedup_column = f"Speedup vs {reference}"
    records = []
    for model, ranked in rankings.items():
        if not ranked:
            records.append(
                {
                    median_column: np.nan,
                    "MDP": model,
                    "Solver": "No eligible solver",
                    gap_column: np.nan,
                    speedup_column: np.nan,
                }
            )
            continue

        reference_time = aggregated[model, reference]["median_runtime"]
        best_time = ranked[0]["median_runtime"]
        for index, record in enumerate(ranked[:limit]):
            runtime = record["median_runtime"]
            if gap_to_best:
                gap = (runtime - best_time) / best_time
            elif index == 0 and len(ranked) > 1:
                gap = (ranked[1]["median_runtime"] - best_time) / best_time
            else:
                gap = np.nan
            records.append(
                {
                    median_column: 1000 * runtime,
                    "MDP": model,
                    "Solver": _solver_description(record["solver"], result.experiment),
                    gap_column: gap,
                    speedup_column: reference_time / runtime,
                }
            )

    return pd.DataFrame(records), reference


def _dashboard_rankings(ranking, *, reference, n_models):
    """Render the ranking table as HTML."""
    heading = "Top configurations" if n_models == 1 else "Best solver per MDP"
    speedup_column = f"Speedup vs {reference}"
    table = ranking.to_html(
        index=False,
        border=0,
        na_rep="—",
        float_format="{:.4g}".format,
        formatters={"Gap to second": "{:.1%}".format, speedup_column: "{:.3g}×".format},
    )
    return f'<h3>{heading}</h3><div class="comparison">{table}</div>'


def _dashboard_status(result, *, require_validation):
    """Summarize execution and validation, with details for exceptional trials."""
    try:
        _, _, execution, validation = _trial_status_counts(
            result.rows, result.experiment
        )
    except ValueError as error:
        return f"<p>Trial status unavailable. {escape(str(error))}</p>", False

    completed = sum(counts["success"] for counts in execution.values())
    total = sum(sum(counts.values()) for counts in execution.values())
    experiment = result.experiment or {}
    settings = experiment.get("settings", {})
    expected = (
        settings.get("repeats") is not None
        or experiment.get("expected_repeats") is not None
    )
    denominator = "expected" if expected else "recorded"
    execution_summary = (
        f"<strong>{completed}/{total}</strong> {denominator} trials completed"
    )
    passed = sum(counts["passed"] for counts in (validation or {}).values())
    if settings.get("validate") is False:
        validation_summary = "Validation disabled"
    elif validation is None:
        validation_summary = "Validation status unavailable"
    elif not completed:
        validation_summary = "No completed trials to validate"
    else:
        validation_summary = (
            f"<strong>{passed}/{completed}</strong> completed trials passed validation"
        )

    summary = (
        '<div class="trial-summary">'
        f"<span>{execution_summary}</span><span>{validation_summary}</span></div>"
    )
    return summary, completed < total or (require_validation and passed < completed)


def _dashboard_svg(fig, label):
    """Render a transparent SVG with labels that inherit the notebook's text color."""
    from matplotlib.text import Annotation, Text

    ink = "#010203"
    for label_artist in fig.findobj(match=Text):
        if not isinstance(label_artist, Annotation):
            label_artist.set_color(ink)
    for ax in fig.axes:
        ax.tick_params(which="both", color=ink)
        for spine in ax.spines.values():
            spine.set_color(ink)
        for line in [*ax.get_xgridlines(), *ax.get_ygridlines()]:
            line.set_color(ink)
            line.set_alpha(0.2)

    with StringIO() as buffer:
        fig.savefig(buffer, format="svg", transparent=True, bbox_inches="tight")
        svg = buffer.getvalue()
    svg = svg[svg.index("<svg") :].replace(ink, "currentColor")
    return svg.replace("<svg ", f'<svg role="img" aria-label="{escape(label)}" ', 1)


def _dashboard_plots(result, *, reference, require_validation, n_models, show_status):
    """Render supporting plots, folding status details and solver ratings."""
    import matplotlib.pyplot as plt

    data = (result.rows, result.experiment)
    plots = []
    if show_status:
        plots.append(("Trial status details", result.plot_status, (), {}, True))
    if require_validation:
        plots.append(("Elo ratings", result.plot_elo, (), {}, True))
    if n_models > 1:
        plots.append(
            (
                "Performance profile",
                plot_performance_profile,
                data,
                {"max_factor": None, "require_validation": require_validation},
                False,
            )
        )
    study = (result.experiment or {}).get("study") or {}
    if study.get("type") == "scaling":
        plots.append(
            (
                "Solver scalability",
                plot_scaling,
                data,
                {"reference": reference, "require_validation": require_validation},
                False,
            )
        )

    sections = []
    with plt.ioff():
        for label, plot, args, options, collapsed in plots:
            try:
                fig, _ = plot(*args, **options, show=False)
            except (ValueError, RuntimeError) as error:
                content = f"<p>{escape(label)} unavailable. {escape(str(error))}</p>"
            else:
                try:
                    content = _dashboard_svg(fig, label)
                finally:
                    plt.close(fig)
            if collapsed:
                content = (
                    f"<details><summary>{escape(label)}</summary>{content}</details>"
                )
            sections.append(content)
    return "".join(sections)


def _result_dashboard(result, *, reference):
    """Render model rankings and their supporting plots as HTML."""
    sections = [
        _DASHBOARD_STYLE,
        '<section class="mdpforge-dashboard">',
        "<h2>Benchmark dashboard</h2>",
    ]
    if not result.rows:
        sections.append("<p>No benchmark trials to summarize.</p>")
        return _DashboardHTML("".join([*sections, "</section>"]))

    require_validation = _requires_validation(result.rows, result.experiment)
    ranking, reference = _result_ranking(
        result, reference=reference, require_validation=require_validation
    )
    n_models = ranking["MDP"].nunique()

    status, show_status = _dashboard_status(
        result, require_validation=require_validation
    )
    sections.append(status)
    sections.append(
        _dashboard_rankings(ranking, reference=reference, n_models=n_models)
    )
    if require_validation:
        sections.append("<p>Rankings require all repeats to pass validation.</p>")
    sections.append(
        _dashboard_plots(
            result,
            reference=reference,
            require_validation=require_validation,
            n_models=n_models,
            show_status=show_status,
        )
    )
    sections.append("</section>")
    return _DashboardHTML("".join(sections))


def _settings_key(row):
    """Return the trial settings that must agree for a runtime comparison."""
    return row.get("criterion", "discounted"), row.get("discount"), row.get("epsilon")


def _aggregate_rows(rows, experiment=None, *, require_validation=False):
    """Aggregate complete trial sets, optionally requiring validation to pass."""
    if not rows:
        raise ValueError("No benchmark measurements available")
    models = list(dict.fromkeys(row["model"] for row in rows))
    solvers = list(dict.fromkeys(row["solver"] for row in rows))
    settings = {_settings_key(row) for row in rows}
    if len(settings) > 1:
        raise ValueError(
            "Cannot compare different criterion, discount or precision settings"
        )
    if len({row.get("experiment_id") for row in rows}) > 1:
        raise ValueError("Cannot compare multiple benchmark runs")

    grouped = {}
    by_model = {model: [] for model in models}
    for row in rows:
        grouped.setdefault((row["model"], row["solver"]), []).append(row)
        by_model[row["model"]].append(row)

    experiment = experiment or {}
    repeat_plan = experiment.get("expected_repeats")
    recorded_repeats = experiment.get("settings", {}).get("repeats")
    if recorded_repeats is not None and (
        type(recorded_repeats) is not int or recorded_repeats < 1
    ):
        raise ValueError("Manifest repeats must be a positive integer")

    aggregated = {}
    for model in models:
        model_rows = by_model[model]
        repeat_fields = {"repeat" in row for row in model_rows}
        if len(repeat_fields) > 1:
            raise ValueError(f"Inconsistent repeat fields for model {model!r}")
        has_repeats = True in repeat_fields
        if repeat_plan is not None:
            expected = None
        elif recorded_repeats is not None:
            expected = set(range(1, recorded_repeats + 1))
        elif has_repeats:
            # Legacy CSVs cannot prove that all intended repeats were recorded.
            expected = {row["repeat"] for row in model_rows}
        else:
            expected = max(len(grouped.get((model, solver), ())) for solver in solvers)

        for solver in solvers:
            group = grouped.get((model, solver), [])
            if repeat_plan is not None:
                count = repeat_plan.get(model, {}).get(solver, 0)
                actual = {row["repeat"] for row in group}
                present = len(group) == len(actual) == count and all(
                    1 <= repeat <= count for repeat in actual
                )
            elif has_repeats:
                actual = [row["repeat"] for row in group]
                present = len(actual) == len(set(actual)) and set(actual) == expected
            else:
                present = len(group) == (
                    len(expected) if isinstance(expected, set) else expected
                )
            valid = all(
                row["status"] == "success"
                and np.isfinite(row["runtime"])
                and row["runtime"] > 0
                and (not require_validation or row.get("validation_status") == "passed")
                for row in group
            )
            complete = bool(group) and present and valid
            aggregated[model, solver] = {
                "model": model,
                "solver": solver,
                "n_success": sum(row["status"] == "success" for row in group),
                "n_trials": len(group),
                "median_runtime": (
                    float(np.median([row["runtime"] for row in group]))
                    if complete
                    else np.nan
                ),
                "complete": complete,
            }
    return models, solvers, aggregated


def _performance_ratios(rows, experiment=None, *, require_validation=False):
    """Return per-model ratios to the fastest eligible median runtime."""
    models, solvers, aggregated = _aggregate_rows(
        rows, experiment, require_validation=require_validation
    )
    ratios = np.full((len(models), len(solvers)), np.inf)
    for i, model in enumerate(models):
        runtimes = np.array(
            [aggregated[model, solver]["median_runtime"] for solver in solvers]
        )
        eligible = np.isfinite(runtimes)
        if eligible.any():
            ratios[i, eligible] = runtimes[eligible] / runtimes[eligible].min()
    return models, solvers, aggregated, ratios


def _scaling_statistics(rows, experiment, *, reference=None, require_validation=False):
    """Aggregate paired instance medians by actual state dimension."""
    study = (experiment or {}).get("study")
    if not isinstance(study, dict) or study.get("type") != "scaling":
        raise ValueError("Scaling analysis requires a scaling experiment manifest")
    instances = study.get("models", {})
    sizes = study.get("sizes", [])
    if not instances or not sizes:
        raise ValueError("Scaling manifest has no registered models or sizes")

    observed, solvers, cells = _aggregate_rows(
        rows, experiment, require_validation=require_validation
    )
    selected_models = set(study.get("selected_models", instances))
    if set(observed) - selected_models or selected_models - instances.keys():
        raise ValueError(
            "Benchmark contains models not registered in the scaling study"
        )
    reference = solvers[0] if reference is None else reference
    if reference not in solvers:
        raise ValueError(f"Unknown reference solver: {reference!r}")

    by_size = {size: [] for size in sizes}
    requested_sizes = study.get("requested_state_dims", sizes)
    by_request = {size: [] for size in requested_sizes}
    model_metadata = experiment.get("models", {})
    for model, entry in instances.items():
        size = entry["state_dim"]
        if size not in by_size:
            raise ValueError(f"Unexpected state dimension {size} for {model!r}")
        if model in selected_models:
            metadata = model_metadata.get(model, {})
            if (
                metadata.get("state_dim") != size
                or "action_dim" not in metadata
                or "nnz" not in metadata
            ):
                raise ValueError(
                    f"Missing state_dim, action_dim or nnz metadata for {model!r}"
                )
        requested = entry.get("requested_state_dim", size)
        if requested not in by_request:
            raise ValueError(f"Unexpected requested state dimension {requested}")
        by_request[requested].append(model)
        by_size[size].append(model)
    if any(len(names) != study.get("instances") for names in by_request.values()):
        raise ValueError("Scaling manifest has an inconsistent instance count")
    if any(not names for names in by_size.values()):
        raise ValueError("Scaling manifest has an actual size without instances")

    def runtime(model, solver):
        return cells.get((model, solver), {}).get("median_runtime", np.nan)

    records = []
    for size in sorted(by_size):
        names = [name for name in by_size[size] if name in selected_models]
        if not names:
            continue
        action_dims = [model_metadata[name]["action_dim"] for name in names]
        nnz = [model_metadata[name]["nnz"] for name in names]
        for solver in solvers:
            times = np.array([runtime(name, solver) for name in names], dtype=float)
            ref_times = np.array(
                [runtime(name, reference) for name in names], dtype=float
            )
            succeeded = np.isfinite(times)
            paired = succeeded & np.isfinite(ref_times)
            valid = times[succeeded]
            records.append(
                {
                    "state_dim": size,
                    "action_dim": float(np.median(action_dims)),
                    "nnz": float(np.median(nnz)),
                    "solver": solver,
                    "n_instances": len(names),
                    "n_success": int(succeeded.sum()),
                    "n_failed": int((~succeeded).sum()),
                    "success_rate": float(succeeded.mean()),
                    "median_runtime": float(np.median(valid)) if valid.size else np.nan,
                    "q25_runtime": float(np.quantile(valid, 0.25))
                    if valid.size
                    else np.nan,
                    "q75_runtime": float(np.quantile(valid, 0.75))
                    if valid.size
                    else np.nan,
                    "n_compared": int(paired.sum()),
                    "geomean_speedup": float(
                        np.exp(
                            np.mean(np.log(ref_times[paired]) - np.log(times[paired]))
                        )
                    )
                    if paired.any()
                    else np.nan,
                }
            )
    return records


def _ordered_solver_labels(solver_names, experiment):
    """Order registered solver IDs and resolve their captured display names."""
    records = (experiment or {}).get("solvers", {})
    metadata = {name: record.get("metadata") or {} for name, record in records.items()}
    solver_labels = {
        name: fields.get("display_name") or name for name, fields in metadata.items()
    }

    def solver_order(name):
        fields = metadata.get(name, {})
        family = {"vi": 0, "pi": 1, "mpi": 2, "lp": 3, "experimental": 4}.get(
            fields.get("family"), 5
        )
        if family == 5:
            return (family, "", "", ())
        parts = solver_labels[name].split(" · ")
        return (
            family,
            parts[0].casefold(),
            (fields.get("backend") or "").casefold(),
            tuple(part.casefold() for part in parts[2:]),
        )

    solver_names = sorted(solver_names, key=solver_order)
    labels = [solver_labels.get(name, name) for name in solver_names]
    counts = Counter(labels)
    seen = Counter()
    for index, label in enumerate(labels):
        if counts[label] > 1:
            seen[label] += 1
            labels[index] = f"{label} [{seen[label]}]"
    return solver_names, labels


def plot_heat(
    results,
    experiment=None,
    *,
    reference=None,
    metric="speedup",
    ax=None,
    cax=None,
    show=True,
):
    """Plot median runtimes or speedups, marking incomplete pairs as FAIL.

    Model/solver names are derived from the measurements.
    Display labels and family/method/backend/variant sorting use the manifest.
    Without a manifest, technical IDs and their original order are preserved.
    Duplicate display labels are numbered [1], [2], etc.
    Abbreviations in catalogue labels are explained beneath the plot.
    """
    if not results:
        raise ValueError("No results available; call run() before plot_heat()")
    if metric not in {"speedup", "runtime"}:
        raise ValueError("metric must be 'speedup' or 'runtime'")
    model_names, solver_names, aggregated = _aggregate_rows(results, experiment)
    reference = solver_names[0] if reference is None else reference
    if metric == "speedup" and reference not in solver_names:
        raise ValueError(f"Unknown reference solver: {reference!r}")
    solver_names, labels = _ordered_solver_labels(solver_names, experiment)

    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    times = np.array(
        [
            [aggregated[model, solver]["median_runtime"] for model in model_names]
            for solver in solver_names
        ]
    )
    failures = np.array(
        [
            [not aggregated[model, solver]["complete"] for model in model_names]
            for solver in solver_names
        ]
    )

    if metric == "speedup":
        ref_times = times[solver_names.index(reference)]
        with np.errstate(divide="ignore", invalid="ignore"):
            values = ref_times[np.newaxis, :] / times
            colors = np.log2(values)
        colors[~np.isfinite(colors)] = np.nan
        finite = np.abs(colors[np.isfinite(colors)])
        limit = max(1.0, float(finite.max())) if finite.size else 1.0
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        cmap = plt.get_cmap("RdYlGn").copy()
        color_label = f"log₂ speedup vs {labels[solver_names.index(reference)]}"
    else:
        values = times
        colors = times
        norm = None
        cmap = plt.get_cmap("viridis_r").copy()
        color_label = "Runtime (s)"

    cmap.set_bad("#e5e7eb")
    if ax is None:
        fig, ax = plt.subplots(
            figsize=(
                max(6, 1.4 * len(model_names) + 2),
                max(3, 0.55 * len(solver_names) + 2),
            )
        )
    else:
        fig = ax.figure
    im = ax.imshow(np.ma.masked_invalid(colors), cmap=cmap, norm=norm, aspect="auto")
    model_metadata = (experiment or {}).get("models", {})
    model_labels = [
        model_metadata.get(name, {}).get("display_name", name) for name in model_names
    ]
    ax.set_xticks(range(len(model_names)), model_labels, rotation=35, ha="right")
    ax.set_yticks(range(len(solver_names)), labels)
    ax.set_xlabel("MDP")
    ax.set_ylabel("Solver")
    settings = results[0]
    if settings.get("criterion", "discounted") == "total":
        ax.set_title(f"Total reward runtime — ε={settings['epsilon']:g}")
    else:
        ax.set_title(
            f"Runtime at fixed precision — γ={settings['discount']:g}, "
            f"ε={settings['epsilon']:g}"
        )
    for i in range(len(solver_names)):
        for j in range(len(model_names)):
            if failures[i, j]:
                label = "FAIL"
            elif not np.isfinite(values[i, j]):
                label = "N/A"
            elif metric == "speedup":
                label = f"{values[i, j]:.2f}×"
            else:
                label = f"{values[i, j]:.3g} s"
            ax.text(j, i, label, ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, cax=cax, label=color_label)
    notes = []
    for marker, explanation in (
        (" · GS", "GS = Gauss-Seidel"),
        (" · SOR", "SOR = successive over-relaxation"),
        (" · V₀=0", "V₀=0 = zero initialization"),
        ("QVI", "QVI = Q-value iteration"),
    ):
        if any(marker in label for label in labels):
            notes.append(explanation)
    layout_rect = (0, 0, 1, 1)
    if notes:
        lines = ["; ".join(notes[i : i + 2]) for i in range(0, len(notes), 2)]
        if cax is None:
            fig.text(0.5, 0.01, "\n".join(lines), ha="center", va="bottom", fontsize=8)
            layout_rect = (0, 0.05 * len(lines), 1, 1)
        else:
            ax.set_xlabel("MDP\n" + "\n".join(lines))
    if fig.get_layout_engine() is None:
        fig.tight_layout(rect=layout_rect)
    if show:
        plt.show()
    return fig, ax


def plot_performance_profile(
    results,
    experiment=None,
    *,
    max_factor=100,
    require_validation=False,
    ax=None,
    show=True,
) -> tuple:
    """Plot model-weighted Dolan-Moré runtime performance profiles.

    max_factor: None for an automatic limit, or a finite float greater than one.
    require_validation: True requires all repeats to pass validation.
    ax: Matplotlib axes, or None to create a figure.
    show: True displays the figure; False only returns (figure, axes).
    """
    automatic_limit = max_factor is None
    if not automatic_limit and (
        isinstance(max_factor, (bool, np.bool_))
        or not isinstance(max_factor, (int, float, np.integer, np.floating))
        or not np.isfinite(max_factor)
        or max_factor <= 1
    ):
        raise ValueError("max_factor must be finite and greater than one")
    models, solvers, _, ratios = _performance_ratios(
        results, experiment, require_validation=require_validation
    )
    if automatic_limit:
        last_factor = np.max(ratios, where=np.isfinite(ratios), initial=1.0)
        max_factor = max(1.05, 1 + 1.15 * (last_factor - 1))
    ordered, labels = _ordered_solver_labels(solvers, experiment)

    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter

    ink, muted, grid = "#142c40", "#526879", "#dae4ec"
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.edgecolor": grid,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#f8fafc",
        "axes.facecolor": "#ffffff",
        "savefig.facecolor": "#f8fafc",
        "svg.fonttype": "none",
    }
    palettes = {"mdptoolbox": "Blues", "marmote": "Greens", "mdpsolver": "Oranges"}
    records = (experiment or {}).get("solvers", {})
    backends = {}
    groups = {}
    for solver in ordered:
        metadata = records.get(solver, {}).get("metadata") or {}
        backend = metadata.get("backend") or solver.split("_", 1)[0]
        backends[solver] = backend
        groups.setdefault(backend, []).append(solver)
    fallback_palettes = ("Purples", "Reds", "viridis", "cividis")
    for backend in groups:
        if backend not in palettes:
            palettes[backend] = fallback_palettes[0]
            fallback_palettes = fallback_palettes[1:] + fallback_palettes[:1]
    styles = ["-", "--", "-.", ":"]

    with plt.rc_context(style):
        own_axes = ax is None
        if own_axes:
            fig, ax = plt.subplots(figsize=(9, 5.2))
        else:
            fig = ax.figure
        for solver, label in zip(ordered, labels):
            backend = backends[solver]
            group = groups[backend]
            index = group.index(solver)
            palette = plt.get_cmap(palettes[backend])
            values = ratios[:, solvers.index(solver)]
            finite = values[np.isfinite(values) & (values <= max_factor)]
            factors = np.unique(np.r_[1.0, finite, max_factor])
            fractions = (values[:, None] <= factors[None, :]).mean(axis=0)
            ax.step(
                factors,
                fractions,
                where="post",
                linewidth=2,
                label=label,
                color=palette(0.45 + 0.5 * index / max(1, len(group) - 1)),
                linestyle=styles[index % len(styles)],
            )

        ax.set_facecolor("#ffffff")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=muted, labelsize=10)
        if automatic_limit and max_factor < 2:
            ax.set_xscale("linear")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        else:
            ax.set_xscale("log", base=2)
        if not automatic_limit:
            ticks = [
                factor
                for factor in (1, 2, 4, 8, 16, 32, 64, 100)
                if factor <= max_factor
            ]
            ax.set_xticks(ticks)
        ax.set_xlim(1, max_factor)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda factor, _: f"{factor:g}×"))
        ax.set_ylim(0, 1.04)
        ax.set_xlabel("Runtime / fastest eligible median", color=ink)
        ax.set_ylabel("Share of all benchmark models", color=ink)
        ax.set_title(
            "How often is a solver close to the fastest?",
            loc="left",
            fontsize=16,
            fontweight="bold",
            color=ink,
            pad=16,
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(color=grid, alpha=0.65)
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1),
            borderaxespad=0,
            frameon=False,
            fontsize=9,
        )
        if own_axes:
            fig.text(
                0.02,
                0.02,
                f"{len(models)} models · {len(solvers)} solvers · equal model weights\n"
                "Failed / missing pairs stay in the denominator",
                fontsize=9,
                color=muted,
            )
            fig.tight_layout(rect=(0, 0.09, 1, 1))
    if show:
        plt.show()
    return fig, ax


def _paired_speedups(results, experiment, *, reference, require_validation):
    """Return per-model runtime ratios against a registered reference solver."""
    if type(require_validation) is not bool:
        raise ValueError("require_validation must be True or False")
    models, solvers, aggregated = _aggregate_rows(
        results, experiment, require_validation=require_validation
    )
    model_records = (experiment or {}).get("models", {})
    models = list(dict.fromkeys([*model_records, *models]))
    solvers = list(dict.fromkeys([*(experiment or {}).get("solvers", {}), *solvers]))
    if reference not in solvers:
        raise ValueError(f"Unknown solver: {reference!r}")
    if len(solvers) < 2:
        raise ValueError("Paired speedups need at least two solvers")

    times = np.array(
        [
            [
                aggregated.get((model, name), {}).get("median_runtime", np.nan)
                for model in models
            ]
            for name in solvers
        ]
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        speedups = times / times[solvers.index(reference)]
    speedups[~np.isfinite(speedups) | (speedups <= 0)] = np.nan
    return models, dict(zip(solvers, speedups))


def plot_speedup(
    results, experiment=None, *, solver, require_validation=True, ax=None, show=True
):
    """Plot competitor-to-target runtime ratios for models with eligible medians."""
    models, ratios = _paired_speedups(
        results, experiment, reference=solver, require_validation=require_validation
    )
    ordered, labels = _ordered_solver_labels(ratios, experiment)
    target_index = ordered.index(solver)
    target_label = labels.pop(target_index)
    ordered.pop(target_index)
    speedups = np.array([ratios[name] for name in ordered])
    paired = np.isfinite(speedups)
    counts = paired.sum(axis=1)

    model_records = (experiment or {}).get("models", {})
    recipes = dict(_recorded_model_recipes(model_records, resolve_categories=True))
    categories = np.array(
        [recipes.get(model, (None, None))[1] or "uncategorized" for model in models]
    )
    positions = np.arange(len(labels))
    point_positions = np.full_like(speedups, np.nan)
    means = np.full(len(labels), np.nan)
    for index, mask in enumerate(paired):
        count = counts[index]
        if count:
            offsets = np.linspace(-0.23, 0.10, count) if count > 1 else 0
            point_positions[index, mask] = positions[index] + offsets
            means[index] = np.exp(np.log(speedups[index, mask]).mean())

    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, max(3.4, 0.56 * len(labels) + 2.0)))
    else:
        fig = ax.figure

    palette = plt.get_cmap("tab10").colors
    visible_categories = 0
    for index, category in enumerate(sorted(set(categories))):
        mask = paired & (categories == category)
        if mask.any():
            color = (
                "#64748b"
                if category == "uncategorized"
                else palette[index % len(palette)]
            )
            ax.scatter(
                speedups[mask],
                point_positions[mask],
                color=color,
                s=30,
                alpha=0.85,
                label=category.replace("_", " ").capitalize(),
                zorder=3,
            )
            visible_categories += 1
    has_pairs = counts > 0
    if has_pairs.any():
        ax.scatter(
            means[has_pairs],
            positions[has_pairs] + 0.28,
            marker="D",
            color="#334155",
            s=35,
            label="Geometric mean",
            zorder=4,
        )
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.19),
            ncols=min(4, visible_categories + 1),
            columnspacing=1.3,
            handletextpad=0.5,
            frameon=False,
        )

    ax.set_xscale("log")
    ax.axvline(1, color="#64748b", linestyle="--", linewidth=1)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
    ax.set_yticks(
        positions,
        [f"{label}  (n={count}/{len(models)})" for label, count in zip(labels, counts)],
    )
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlabel(f"Competitor runtime / {target_label} runtime")
    ax.set_title(f"Relative runtime performance of {target_label}", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.25)
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    if show:
        plt.show()
    return fig, ax


def plot_runtime_distribution(
    results, experiment=None, *, solver_labels=None, ax=None, show=True
):
    """Plot model-weighted cumulative eligible median runtimes in seconds.

    solver_labels: optional mapping of solver IDs to display names.
    ax: Matplotlib axes, or None to create a figure.
    show: True displays the figure; False returns (figure, axes).
    Failed and missing pairs remain in the denominator, without imputed times.
    """
    models, solvers, aggregated = _aggregate_rows(results, experiment)
    models = list(dict.fromkeys([*(experiment or {}).get("models", {}), *models]))
    solvers = list(dict.fromkeys([*(experiment or {}).get("solvers", {}), *solvers]))
    ordered, labels = _ordered_solver_labels(solvers, experiment)
    labels = [
        (solver_labels or {}).get(solver, label)
        for solver, label in zip(ordered, labels)
    ]
    times = {
        solver: np.array(
            [
                aggregated.get((model, solver), {}).get("median_runtime", np.nan)
                for model in models
            ]
        )
        for solver in ordered
    }
    eligible = np.concatenate(
        [values[np.isfinite(values)] for values in times.values()]
    )
    lower, upper = (
        (eligible.min() / 2, eligible.max() * 2) if eligible.size else (1e-3, 1)
    )

    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 5.2))
    else:
        fig = ax.figure
    palette = plt.get_cmap("tab10")
    styles = ("-", "--", "-.", ":")
    for index, (solver, label) in enumerate(zip(ordered, labels)):
        values = np.sort(times[solver][np.isfinite(times[solver])])
        thresholds = np.unique(np.r_[lower, values, upper])
        fractions = np.searchsorted(values, thresholds, side="right") / len(models)
        ax.step(
            thresholds,
            fractions,
            where="post",
            label=label,
            linewidth=2,
            color=palette(index % 10),
            linestyle=styles[(index // 10) % len(styles)],
        )
    ax.set_xscale("log")
    ax.set_xlim(lower, upper)
    ax.set_ylim(0, 1.04)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Median solver runtime threshold (s)")
    ax.set_ylabel("Share of all benchmark models")
    ax.set_title(
        f"Runtime distribution — {len(models)} models\n"
        "All repeats must complete; failed / missing pairs stay in the denominator"
    )
    if not eligible.size:
        ax.text(
            0.5,
            0.5,
            "No eligible median runtimes",
            transform=ax.transAxes,
            ha="center",
            va="center",
        )
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    if show:
        plt.show()
    return fig, ax


def _average_ranks(results, experiment):
    """Rank validated runtime medians, with ineligible solvers tied at the bottom."""
    from scipy.stats import rankdata

    models, solvers, aggregated = _aggregate_rows(
        results, experiment, require_validation=True
    )
    models = list(dict.fromkeys([*(experiment or {}).get("models", {}), *models]))
    solvers = list(dict.fromkeys([*(experiment or {}).get("solvers", {}), *solvers]))
    ordered, labels = _ordered_solver_labels(solvers, experiment)
    times = np.array(
        [
            [
                aggregated.get((model, solver), {}).get("median_runtime", np.nan)
                for solver in ordered
            ]
            for model in models
        ]
    )
    eligible = np.isfinite(times)
    ranked_models = eligible.any(axis=1)
    if not ranked_models.any():
        raise ValueError(
            "Average rank needs at least one model/solver pair with all repeats "
            "passing validation. Use results from Benchmark.run(validate=True)."
        )
    times = np.where(eligible, times, np.inf)[ranked_models]
    return labels, rankdata(times, method="average", axis=1), len(models)


def _bootstrap_rank_intervals(ranks, confidence, n_bootstrap, seed):
    """Estimate rank intervals by resampling whole models."""
    rng = np.random.default_rng(seed)
    n_models, n_solvers = ranks.shape
    samples = np.empty((n_bootstrap, n_solvers))
    for sample in samples:
        indices = rng.integers(n_models, size=n_models)
        sample[:] = ranks[indices].mean(axis=0)

    tail = (1 - confidence) / 2
    return np.quantile(samples, [tail, 1 - tail], axis=0)


def plot_average_rank(
    results,
    experiment=None,
    *,
    confidence=0.95,
    n_bootstrap=2000,
    seed=0,
    ax=None,
    show=True,
):
    """Plot average ranks across eligible models with paired bootstrap intervals."""
    if not isinstance(confidence, (float, np.floating)) or not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one, exclusive")
    if type(n_bootstrap) is not int or n_bootstrap < 2:
        raise ValueError("n_bootstrap must be an integer of at least two")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    labels, ranks, n_models = _average_ranks(results, experiment)
    averages = ranks.mean(axis=0)
    order = np.argsort(averages, kind="stable")
    averages = averages[order]
    ranks = ranks[:, order]
    n_ranked, n_solvers = ranks.shape
    positions = np.arange(n_solvers)

    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, max(3.4, 0.36 * n_solvers + 2.2)))
    else:
        fig = ax.figure

    subtitle = f"{n_ranked} of {n_models} models ranked"
    if n_ranked >= 2:
        lower, upper = _bootstrap_rank_intervals(ranks, confidence, n_bootstrap, seed)
        ax.hlines(
            positions,
            lower,
            upper,
            color="#94a3b8",
            linewidth=2,
            label=f"{100 * confidence:g}% bootstrap CI",
        )
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22), frameon=False)
    else:
        subtitle += " · Bootstrap requires at least two models"

    ax.scatter(averages, positions, color="#475569", zorder=3)
    ax.set_yticks(
        positions, [f"{labels[i]}  ({rank:.2f})" for i, rank in zip(order, averages)]
    )
    ax.set_ylim(n_solvers - 0.5, -0.5)
    ax.set_xlim(0.8, n_solvers + 0.2)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    ax.set_xlabel("Average rank (1 is best)")
    ax.set_title(f"Average solver rank\n{subtitle}", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    if show:
        plt.show()
    return fig, ax


def _trial_status_counts(results, experiment):
    """Count recorded trial statuses and missing slots known from the manifest."""
    experiment = experiment or {}
    models, solvers, _ = _aggregate_rows(results, experiment)
    models = list(dict.fromkeys([*experiment.get("models", {}), *models]))
    solvers = list(dict.fromkeys([*experiment.get("solvers", {}), *solvers]))
    ordered, labels = _ordered_solver_labels(solvers, experiment)
    repeats = experiment.get("settings", {}).get("repeats")
    repeat_plan = experiment.get("expected_repeats")
    has_validation = any("validation_status" in row for row in results)
    execution = {solver: Counter() for solver in ordered}
    validation = {solver: Counter() for solver in ordered}
    grouped = {}
    for row in results:
        solver = row["solver"]
        status = row["status"]
        execution_status = (
            status if status in {"success", "timeout", "error"} else "other"
        )
        execution[solver][execution_status] += 1
        grouped.setdefault((row["model"], solver), []).append(row)
        if status == "success":
            certificate = row.get("validation_status", "unavailable")
            if certificate not in {"passed", "failed", "not_run", "unavailable"}:
                certificate = "other"
            validation[solver][certificate] += 1
    if repeats is not None or repeat_plan is not None:
        for model in models:
            for solver in ordered:
                count = (
                    repeats
                    if repeat_plan is None
                    else repeat_plan.get(model, {}).get(solver, 0)
                )
                group = grouped.get((model, solver), [])
                if len(group) > count:
                    raise ValueError(f"Too many trials for {model!r} / {solver!r}")
                repeat_ids = [row["repeat"] for row in group if "repeat" in row]
                if repeat_ids and (
                    len(repeat_ids) != len(group)
                    or len(set(repeat_ids)) != len(repeat_ids)
                    or not set(repeat_ids) <= set(range(1, count + 1))
                ):
                    raise ValueError(f"Invalid repeats for {model!r} / {solver!r}")
                execution[solver]["missing"] += count - len(group)
    return ordered, labels, execution, validation if has_validation else None


def _plot_status_bars(ax, solvers, labels, counts, categories, title):
    """Draw trial counts as stacked proportions with explicit denominators."""
    from matplotlib.ticker import PercentFormatter

    totals = np.array([sum(counts[solver].values()) for solver in solvers])
    left = np.zeros(len(solvers))
    for status, caption, color in categories:
        values = np.array([counts[solver][status] for solver in solvers])
        widths = np.divide(values, totals, out=np.zeros(len(solvers)), where=totals > 0)
        bars = ax.barh(
            range(len(solvers)), widths, left=left, label=caption, color=color
        )
        ax.bar_label(
            bars,
            labels=[str(value) if value else "" for value in values],
            label_type="center",
            fontsize=8,
        )
        left += widths
    for index, total in enumerate(totals):
        ax.text(
            1.02,
            index,
            f"n={total}",
            va="center",
            fontsize=9,
            transform=ax.get_yaxis_transform(),
        )
    ax.set_yticks(range(len(solvers)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title(title)
    ax.set_xlabel("Share of trials (counts inside bars)")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)


def plot_status(results, experiment=None, *, solver_labels=None, ax=None, show=True):
    """Plot execution trials and validation among completed trials separately.

    solver_labels: optional mapping of solver IDs to display names.
    ax: one axes per panel, or None to create the required panels.
    show: True displays the figure; False returns (figure, axes array).
    Missing trials are counted only when the manifest records expected repeats.
    Legacy results without validation fields have only an execution panel.
    """
    solvers, labels, execution, validation = _trial_status_counts(results, experiment)
    labels = [
        (solver_labels or {}).get(solver, label)
        for solver, label in zip(solvers, labels)
    ]
    panels = 1 + (validation is not None)

    import matplotlib.pyplot as plt

    if ax is None:
        fig, axes = plt.subplots(
            1,
            panels,
            figsize=(9 * panels, max(4, 0.45 * len(solvers) + 2.5)),
            squeeze=False,
        )
        axes = axes.ravel()
    else:
        axes = np.asarray(ax, dtype=object).reshape(-1)
        if len(axes) != panels:
            raise ValueError(f"Expected {panels} axes, got {len(axes)}")
        fig = axes[0].figure
        if any(axis.figure is not fig for axis in axes):
            raise ValueError("All axes must belong to the same figure")
    execution_categories = [
        ("success", "Completed", "#59a14f"),
        ("timeout", "Timeout", "#f28e2b"),
        ("error", "Error", "#e15759"),
        ("missing", "Missing", "#bab0ac"),
        ("other", "Other status", "#b07aa1"),
    ]
    execution_categories = [
        entry
        for entry in execution_categories
        if entry[0] in {"success", "timeout", "error"}
        or any(counts[entry[0]] for counts in execution.values())
    ]
    experiment = experiment or {}
    known_repeats = (
        experiment.get("settings", {}).get("repeats") is not None
        or experiment.get("expected_repeats") is not None
    )
    _plot_status_bars(
        axes[0],
        solvers,
        labels,
        execution,
        execution_categories,
        "Execution — expected trials"
        if known_repeats
        else "Execution — recorded trials (missing trials unknown)",
    )
    if validation is not None:
        validation_categories = [
            ("passed", "Passed", "#59a14f"),
            ("failed", "Failed", "#e15759"),
            ("not_run", "Not run", "#bab0ac"),
            ("unavailable", "Unavailable", "#76b7b2"),
            ("other", "Other status", "#b07aa1"),
        ]
        validation_categories = [
            entry
            for entry in validation_categories
            if entry[0] in {"passed", "failed", "not_run"}
            or any(counts[entry[0]] for counts in validation.values())
        ]
        _plot_status_bars(
            axes[1],
            solvers,
            labels,
            validation,
            validation_categories,
            "Validation — completed trials only",
        )
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    if show:
        plt.show()
    return fig, axes


def plot_scaling(
    results,
    experiment=None,
    *,
    x="state_dim",
    metric="runtime",
    reference=None,
    require_validation=False,
    ax=None,
    show=True,
):
    """Plot median instance runtimes or paired speedups for one size sweep.

    x: "state_dim", "action_dim" (median actions) or "nnz" (median nonzeros).
    metric: "runtime" (seconds) or "speedup" (geometric reference/solver).
    reference: solver ID; None uses the first solver in the measurements.
    require_validation: True requires all repeats to pass validation.
    ax: Matplotlib axes, or None to create a figure.
    show: True displays the figure; False returns (figure, axes) without showing.
    """
    if x not in {"state_dim", "action_dim", "nnz"}:
        raise ValueError("x must be 'state_dim', 'action_dim' or 'nnz'")
    if metric not in {"runtime", "speedup"}:
        raise ValueError("metric must be 'runtime' or 'speedup'")
    stats = _scaling_statistics(
        results, experiment, reference=reference, require_validation=require_validation
    )
    solver_names = list(dict.fromkeys(row["solver"] for row in stats))
    names, labels = _ordered_solver_labels(solver_names, experiment)

    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.figure
    field = "median_runtime" if metric == "runtime" else "geomean_speedup"
    for solver, label in zip(names, labels):
        records = sorted(
            (row for row in stats if row["solver"] == solver),
            key=lambda row: row[x],
        )
        xs = np.array([row[x] for row in records], dtype=float)
        ys = np.array([row[field] for row in records], dtype=float)
        (line,) = ax.plot(xs, ys, marker="o", label=label)
        for row in records:
            available = row["n_success"] if metric == "runtime" else row["n_compared"]
            if available < row["n_instances"]:
                caption = f"{available}/{row['n_instances']}"
                if np.isfinite(row[field]):
                    ax.annotate(
                        caption,
                        (row[x], row[field]),
                        xytext=(4, 6),
                        textcoords="offset points",
                        fontsize=8,
                        color=line.get_color(),
                    )
                else:
                    # Keep fully failed sizes visible even with logarithmic y.
                    ax.plot(
                        row[x],
                        0.04,
                        marker="x",
                        linestyle="None",
                        color=line.get_color(),
                        transform=ax.get_xaxis_transform(),
                    )
                    ax.annotate(
                        caption,
                        (row[x], 0.04),
                        xycoords=ax.get_xaxis_transform(),
                        xytext=(4, 4),
                        textcoords="offset points",
                        color=line.get_color(),
                        fontsize=8,
                    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(
        {
            "state_dim": "States",
            "action_dim": "Actions",
            "nnz": "Transition nonzeros (nnz)",
        }[x]
    )
    if metric == "runtime":
        ax.set_ylabel("Median runtime per completed instance (s)")
    else:
        ax.set_ylabel("Paired geometric speedup vs reference")
        ax.axhline(1, linestyle="--", linewidth=1, color="0.5")
    ax.set_title("Solver scalability")
    ax.grid(alpha=0.3)
    ax.legend()
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    if show:
        plt.show()
    return fig, ax
