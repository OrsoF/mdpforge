<h1 align="center">MDPForge</h1>

<p align="center"><strong>Solver benchmarks for finite Markov decision processes in Python.</strong></p>

<p align="center">
  <a href="https://github.com/OrsoF/mdpforge/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/OrsoF/mdpforge/ci.yml?branch=main&amp;label=Tests" alt="Tests"></a>
  <a href="https://github.com/OrsoF/mdpforge/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/OrsoF/mdpforge/ci.yml?branch=main&amp;label=Code%20Quality" alt="Code Quality"></a>
  <a href="https://github.com/OrsoF/mdpforge/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/Python_versions-3.11%2B-blue" alt="Python versions: 3.11 or later"></a>
  <a href="https://github.com/OrsoF/mdpforge/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-008c87" alt="MIT license"></a>
</p>

MDPForge lets you build finite Markov decision processes (MDPs) from a model catalogue or your own transition and reward matrices. Compare built-in solvers and optional backends, then save the trial results and settings needed to repeat an experiment.

<p align="center">
  <a href="#quick-start">Quick start</a> · <a href="#comparing-solution-quality">Solution quality</a> · <a href="#visualizations">Visualizations</a> · <a href="#models-and-solvers">Models &amp; solvers</a> · <a href="#examples-and-documentation">Documentation</a> · <a href="#citation">Citation</a>
</p>

## Quick start

With **Python 3.11+**, install MDPForge from GitHub:

```sh
python -m pip install "git+https://github.com/OrsoF/mdpforge.git"
```

Compare value iteration (VI) and modified policy iteration (MPI) on a small Rooms instance:

```python
from mdpforge import Benchmark

if __name__ == "__main__":
    bench = Benchmark()
    bench.add_mdp("rooms", size="tiny")
    bench.add_solver("mdpforge_vi")
    bench.add_solver("mdpforge_mpi")

    result = bench.run(discount=0.9, precision=1e-3, repeats=3, seed=0, validate=True)
    result.export_csv("results.csv")
    result.plot_performance_profile()
```

Run the example as a Python script. The `__main__` guard lets benchmark worker processes import the script safely. Keep `results.csv` and `results.experiment.json` together to reopen the run with `BenchmarkResult.from_csv("results.csv")`.

## Comparing solution quality

`validate=True` is the default. Checks run after solver timing and report `validation_status` separately from execution `status`. Discounted checks can bound value or policy error. The total-reward check covers absorbing models with acyclic nonterminal transitions. Average reward has a Bellman residual check. See the [validation guide](https://github.com/OrsoF/mdpforge/blob/main/docs/solvers.md#precision-stopping-and-validation) for the limits of each check.

## Visualizations

![Runtime performance profiles of nine solvers on 126 discounted models.](https://raw.githubusercontent.com/OrsoF/mdpforge/main/artifacts/figures/benchmark_performance_profile.png)

The saved November 27, 2026 run compares nine MDPForge solvers on 126 discounted models. The runtime profile uses the median when all three repeats finish successfully. Validation outcomes are recorded separately. See the [trial CSV](https://github.com/OrsoF/mdpforge/blob/main/artifacts/benchmark/bench_2026-11-27_11-44-47_465801.csv), the [experiment manifest](https://github.com/OrsoF/mdpforge/blob/main/artifacts/benchmark/bench_2026-11-27_11-44-47_465801.experiment.json) and the [visual gallery](https://github.com/OrsoF/mdpforge/blob/main/notebooks/visualize_results.ipynb) to reproduce the plot.

## Models and solvers

Use `list_models()` and `list_solvers()` to browse the discounted catalogues. `Benchmark()` uses discounted reward by default. Use `criterion="total"` for finite total reward or `criterion="average"` for average reward.

- [Model catalogue](https://github.com/OrsoF/mdpforge/blob/main/docs/models.md) for model families, sizes and sources.
- [Solver catalogue](https://github.com/OrsoF/mdpforge/blob/main/docs/solvers.md) for methods, backends and supported reward criteria.

## Examples and documentation

From a checkout, install notebook dependencies with `python -m pip install -e ".[notebooks]"`, then start `python -m jupyterlab`.

### Demo notebooks

- [Compare VI, PI and MPI](https://github.com/OrsoF/mdpforge/blob/main/notebooks/compare_vi_pi_mpi.ipynb) on three small models and reopen the saved results.
- [Measure how runtime changes with model size](https://github.com/OrsoF/mdpforge/blob/main/notebooks/benchmark_scaling.ipynb) using `ScalingBenchmark`.
- [Visualize saved benchmark results](https://github.com/OrsoF/mdpforge/blob/main/notebooks/visualize_results.ipynb) with performance profiles and other plots.

### Research notebooks

- [Benchmark external solver libraries](https://github.com/OrsoF/mdpforge/blob/main/notebooks/benchmark_industrial_solvers.ipynb) across backends and model sizes.

### API documentation

- [Benchmark API](https://github.com/OrsoF/mdpforge/blob/main/src/mdpforge/core/benchmark.py) · [Results API](https://github.com/OrsoF/mdpforge/blob/main/src/mdpforge/core/benchmark_result.py) · [Scaling API](https://github.com/OrsoF/mdpforge/blob/main/src/mdpforge/core/scaling_benchmark.py)

## Citation

If you use MDPForge in your research, please cite the software. The BibTeX entry is also available in [CITATION.bib](CITATION.bib).

```bibtex
@software{Forghieri_MDPForge_2026,
  author = {Forghieri, Orso},
  title = {{MDPForge: Finite Markov Decision Processes and Reproducible Solver Benchmarks}},
  year = {2026},
  version = {0.2.1},
  url = {https://github.com/OrsoF/mdpforge},
  note = {Python software}
}
```

## Contributing

See the guides for [adding a model](https://github.com/OrsoF/mdpforge/blob/main/docs/adding-a-model.md) or [adding a solver](https://github.com/OrsoF/mdpforge/blob/main/docs/adding-a-solver.md).
