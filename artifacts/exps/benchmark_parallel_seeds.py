"""Compare sequential and parallel seed trials through the public Benchmark API."""

import argparse
import csv
import importlib
import math
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from mdpforge import Benchmark

MODES = ("sequential", "parallel")


def trial_key(row):
    return row["model"], row["solver"], row["seed"]


def run(benchmark, args, mode, *, validate):
    """Run the same isolated trials with only seed concurrency changed."""
    parallel = mode == "parallel"
    result = benchmark.run(
        args.discount,
        args.precision,
        repeats=args.repeats,
        seed=args.seed,
        timeout=args.timeout,
        validate=validate,
        parallel_seeds=parallel,
    )
    settings = result.experiment["settings"]
    if settings["execution_mode"] != "spawn" or settings["seed_workers"] != (
        args.repeats if parallel else 1
    ):
        raise RuntimeError(f"Benchmark did not use the requested mode: {mode}")
    return result


def paired_trials(results, repeats):
    """Require one row per model, solver and seed in each mode."""
    indexed = {}
    for mode, result in results.items():
        rows = {trial_key(row): row for row in result.rows}
        expected = {
            (model, solver, seed)
            for model in result.experiment["models"]
            for solver in result.experiment["solvers"]
            for seed in result.experiment["settings"]["trial_seeds"]
        }
        if len(rows) != len(result.rows) or rows.keys() != expected or len(
            result.experiment["settings"]["trial_seeds"]
        ) != repeats:
            raise RuntimeError(f"Missing, unexpected or duplicate trial rows in {mode}")
        indexed[mode] = rows
    sequential, parallel = (indexed[mode] for mode in MODES)
    if sequential.keys() != parallel.keys():
        raise RuntimeError("The two modes did not run the same trials")
    for key, baseline in sequential.items():
        yield key, baseline, parallel[key]


def changed_outcome(sequential, parallel):
    return any(
        sequential[field] != parallel[field]
        for field in ("status", "validation_status", "validation_method")
    )


def capture_solutions(benchmark, args, mode, directory):
    """Capture certified values and policies from the parent validation call."""
    benchmark_module = importlib.import_module("mdpforge.core.benchmark")
    validate_result = benchmark_module.validate_result
    snapshots = []
    capture_errors = []

    def capture(model, result, **options):
        bound = validate_result(model, result, **options)
        path = directory / f"{mode}_{len(snapshots)}.npz"
        arrays = {"value": result.value}
        if result.policy is not None:
            arrays["policy"] = result.policy
        try:
            np.savez(path, **arrays)
        except OSError as exc:
            capture_errors.append(str(exc))
        snapshots.append((model.name, path))
        return bound

    with patch.object(benchmark_module, "validate_result", capture):
        result = run(benchmark, args, mode, validate=True)
    if capture_errors:
        raise OSError(f"Could not save a solution snapshot: {capture_errors[0]}")
    passed = [row for row in result.rows if row["validation_status"] == "passed"]
    paths = {}
    for row, (model, path) in zip(passed, snapshots, strict=True):
        if row["model"] != model:
            raise RuntimeError("Validation order does not match benchmark rows")
        paths[trial_key(row)] = path
    return result, paths


def compare_solutions(results, paths, args):
    """Compare actual values, policies and benchmark outcomes for each seed."""
    for key, sequential, parallel in paired_trials(results, args.repeats):
        row = {
            "model": key[0],
            "solver": key[1],
            "seed": key[2],
            "sequential_status": sequential["status"],
            "parallel_status": parallel["status"],
            "sequential_validation": sequential["validation_status"],
            "parallel_validation": parallel["validation_status"],
            "sequential_error_bound": sequential["error_bound"],
            "parallel_error_bound": parallel["error_bound"],
            "outcome_changed": changed_outcome(sequential, parallel),
            "value_tolerance": args.value_tolerance,
            "value_max_abs_delta": None,
            "value_over_tolerance": None,
            "policy_changed_states": None,
            "policy_availability_changed": None,
        }
        if key in paths["sequential"] and key in paths["parallel"]:
            with (
                np.load(paths["sequential"][key]) as baseline,
                np.load(paths["parallel"][key]) as concurrent,
            ):
                left_value = np.asarray(baseline["value"], dtype=float)
                right_value = np.asarray(concurrent["value"], dtype=float)
                delta = float(np.max(np.abs(left_value - right_value)))
                has_baseline = "policy" in baseline
                has_concurrent = "policy" in concurrent
                row["value_max_abs_delta"] = delta
                row["value_over_tolerance"] = delta > args.value_tolerance
                row["policy_availability_changed"] = has_baseline != has_concurrent
                if has_baseline and has_concurrent:
                    row["policy_changed_states"] = int(
                        np.count_nonzero(baseline["policy"] != concurrent["policy"])
                    )
        yield row


def measure_block(benchmark, args, output, block):
    """Measure uninstrumented Benchmark.run calls in alternating order."""
    order = MODES if block % 2 else MODES[::-1]
    results, wall_times = {}, {}
    for mode in order:
        start = perf_counter()
        result = run(benchmark, args, mode, validate=args.validate_timing)
        wall_times[mode] = perf_counter() - start
        result.export_csv(output / f"timing_{block:02d}_{mode}.csv")
        results[mode] = result

    runtimes = defaultdict(list)
    changes = defaultdict(int)
    eligible = 0
    for (model, solver, _), sequential, parallel in paired_trials(results, args.repeats):
        pairs = runtimes[model, solver]
        changes[model, solver] += changed_outcome(sequential, parallel)
        if all(
            row["status"] == "success"
            and (not args.validate_timing or row["validation_status"] == "passed")
            and math.isfinite(row["runtime"])
            and row["runtime"] > 0
            for row in (sequential, parallel)
        ):
            pairs.append((sequential["runtime"], parallel["runtime"]))
            eligible += 1

    rows = []
    for (model, solver), pairs in runtimes.items():
        rows.append({
            "block": block,
            "first_mode": order[0],
            "scope": "solver",
            "model": model,
            "solver": solver,
            "eligible_pairs": len(pairs),
            "expected_pairs": args.repeats,
            "changed_outcomes": changes[model, solver],
            "sequential_seconds": median(a for a, _ in pairs) if pairs else None,
            "parallel_seconds": median(b for _, b in pairs) if pairs else None,
            "parallel_over_sequential": (
                median(b / a for a, b in pairs) if len(pairs) == args.repeats else None
            ),
        })
    expected = len(results["sequential"].rows)
    rows.append({
        "block": block,
        "first_mode": order[0],
        "scope": "benchmark_wall",
        "model": "",
        "solver": "",
        "eligible_pairs": eligible,
        "expected_pairs": expected,
        "changed_outcomes": sum(changes.values()),
        "sequential_seconds": wall_times["sequential"],
        "parallel_seconds": wall_times["parallel"],
        "parallel_over_sequential": (
            wall_times["parallel"] / wall_times["sequential"]
            if eligible == expected else None
        ),
    })
    return rows


def median_interval(values):
    """Return a conservative 95% sign interval across independent blocks."""
    values = sorted(values)
    tail = 0
    interval = (None, None)
    for index in range(len(values) // 2):
        tail += math.comb(len(values), index)
        # Both binomial tails together must have probability at most 5%.
        if 40 * tail > 2 ** len(values):
            break
        interval = values[index], values[-index - 1]
    return interval


def summarize_timing(rows, margin):
    """Assess each runtime ratio against the predefined practical margin."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["scope"], row["model"], row["solver"]].append(row)
    for (scope, model, solver), group in groups.items():
        ratios = [row["parallel_over_sequential"] for row in group]
        complete = [ratio for ratio in ratios if ratio is not None]
        low, high = (
            median_interval(complete) if len(complete) == len(group) else (None, None)
        )
        verdict = "inconclusive"
        if low is not None:
            if low >= 1 - margin and high <= 1 + margin:
                verdict = "within_margin"
            elif low > 1 + margin:
                verdict = "slower"
            elif high < 1 - margin:
                verdict = "faster"
        yield {
            "scope": scope,
            "model": model,
            "solver": solver,
            "complete_blocks": len(complete),
            "blocks": len(group),
            "eligible_pairs": sum(row["eligible_pairs"] for row in group),
            "expected_pairs": sum(row["expected_pairs"] for row in group),
            "changed_outcomes": sum(row["changed_outcomes"] for row in group),
            "median_parallel_over_sequential": median(complete) if complete else None,
            "interval_95_low": low,
            "interval_95_high": high,
            "relative_margin": margin,
            "verdict": verdict,
        }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["rooms", "garnet"])
    parser.add_argument("--solvers", nargs="+", default=["mdpforge_vi", "mdpforge_mpi"])
    parser.add_argument("--size", choices=("tiny", "small", "medium", "large"), default="small")
    parser.add_argument("--repeats", type=int, default=5, help="Seeds per model and solver")
    parser.add_argument(
        "--blocks", type=int, default=8,
        help="Paired timing runs (at least 6 for a 95%% interval)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--discount", type=float, default=0.9)
    parser.add_argument("--precision", type=float, default=1e-3)
    parser.add_argument("--value-tolerance", type=float, default=1e-9)
    parser.add_argument("--runtime-margin", type=float, default=0.05)
    parser.add_argument("--validate-timing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path, help="New output directory")
    args = parser.parse_args()
    if args.repeats < 2 or args.blocks < 1 or not 0 <= args.seed < 2**32 - args.repeats:
        parser.error("Use at least two repeats, at least one block and a valid seed range")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Parallel seed execution requires a finite positive timeout")
    if not 0 < args.discount < 1 or not math.isfinite(args.precision) or args.precision <= 0:
        parser.error("Use 0 < discount < 1 and a finite positive precision")
    if not math.isfinite(args.value_tolerance) or args.value_tolerance < 0:
        parser.error("Use a finite, nonnegative value tolerance")
    if not 0 < args.runtime_margin < 1:
        parser.error("Use 0 < runtime margin < 1")
    return args


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    benchmark = Benchmark()
    for name in args.models:
        benchmark.add_mdp(name, size=args.size)
    for name in args.solvers:
        benchmark.add_solver(name)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output or Path(__file__).resolve().parents[1] / "tmp" / f"parallel_seeds_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    print(f"Results: {output.resolve()}", flush=True)

    timing = []
    for block in range(1, args.blocks + 1):
        print(f"Timing block {block}/{args.blocks}", flush=True)
        timing.extend(measure_block(benchmark, args, output, block))
    write_csv(output / "timing_blocks.csv", timing)
    write_csv(output / "timing_summary.csv", list(summarize_timing(timing, args.runtime_margin)))

    print("Comparing certified solutions", flush=True)
    results, paths = {}, {}
    with TemporaryDirectory(dir=output) as scratch:
        for mode in MODES:
            result, paths[mode] = capture_solutions(benchmark, args, mode, Path(scratch))
            result.export_csv(output / f"science_{mode}.csv")
            results[mode] = result
        science = list(compare_solutions(results, paths, args))
    write_csv(output / "scientific_pairs.csv", science)
    compared = [row for row in science if row["value_max_abs_delta"] is not None]
    changed_policies = sum(
        bool(row["policy_changed_states"] or row["policy_availability_changed"])
        for row in compared
    )
    print(f"Certified in both modes: {len(compared)}/{len(science)}")
    print(f"Changed outcomes: {sum(row['outcome_changed'] for row in science)}")
    print(
        f"Value differences above {args.value_tolerance:g}: "
        f"{sum(row['value_over_tolerance'] for row in compared)}"
    )
    print(f"Changed policies: {changed_policies}")


if __name__ == "__main__":
    main()
