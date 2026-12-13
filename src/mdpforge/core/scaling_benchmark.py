"""Build reproducible size sweeps using the existing benchmark engine."""

from collections.abc import Iterable
from importlib import import_module
from inspect import signature

from mdpforge.core.benchmark import Benchmark
from mdpforge.utils.catalogue import _select_models


class ScalingBenchmark(Benchmark):
    """Benchmark one catalogue model across state sizes."""

    def __init__(self, criterion="discounted"):
        super().__init__(criterion=criterion)
        self._scaling_study = None

    def add_family(
        self,
        model_name: str,
        sizes: Iterable[int],
        **model_options: object,
    ):
        """Register one catalogue model across requested state counts.

        model_name: Catalogue ID, such as "rooms".
        sizes: Distinct positive integers passed as state_dim.
        **model_options: Other model constructor options, excluding state_dim.
        """
        if self._scaling_study is not None or self._mdps:
            raise ValueError("Register one family per ScalingBenchmark study")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a nonempty catalogue ID")
        sizes = list(sizes)
        if not sizes or any(type(size) is not int or size < 1 for size in sizes):
            raise ValueError("sizes must contain positive integers")
        if len(set(sizes)) != len(sizes):
            raise ValueError("sizes must be distinct")
        if "state_dim" in model_options:
            raise ValueError("state_dim is controlled by sizes")

        catalogue = self._model_catalogue()
        entry = _select_models([model_name], catalogue=catalogue)[0]
        if not entry["available"]:
            raise ValueError(f"Model {model_name!r} is unavailable: {entry['reason']}")
        model_type = import_module(f"{catalogue.__name__}.{model_name}").Model
        parameters = signature(model_type).parameters
        if "state_dim" not in parameters:
            raise ValueError(f"Model {model_name!r} does not accept state_dim")

        built = []
        metadata = {}
        for size in sizes:
            model = model_type(state_dim=size, **model_options)
            if type(model.state_dim) is not int or model.state_dim < 1:
                raise ValueError("Model must provide a positive integer state_dim")
            name = getattr(model, "name", None)
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Model must provide a nonempty name")
            if name in metadata:
                raise ValueError(
                    f"Duplicate model name {name!r}; choose distinct sizes"
                )
            expected_states, expected_actions = model.state_dim, model.action_dim
            model.create_model(cache="off")
            if (model.state_dim, model.action_dim) != (
                expected_states,
                expected_actions,
            ):
                raise ValueError("Model dimensions changed during matrix construction")
            model.requested_state_dim = size
            metadata[name] = {
                "state_dim": model.state_dim,
                "requested_state_dim": size,
                "instance": 0,
            }
            built.append(model)

        for model in built:
            self.add_mdp(model)
        self._scaling_study = {
            "type": "scaling",
            "variable": "state_dim",
            "family": model_name,
            "sizes": sorted({entry["state_dim"] for entry in metadata.values()}),
            "requested_state_dims": sizes,
            "instances": 1,
            "models": metadata,
        }
        return self

    def reset(self, *, models=True, solvers=True):
        """Reset registrations and clear scaling metadata when models are removed."""
        super().reset(models=models, solvers=solvers)
        if models:
            self._scaling_study = None
        return self

    def remove_model(self, model_name: str):
        """Remove a model only when no scaling family is registered.

        model_name: exact registered name or unique catalogue ID.
        """
        if self._scaling_study is not None:
            raise ValueError("Reset the scaling family before removing a model")
        return super().remove_model(model_name)

    def run(self, *args, **kwargs):
        """Execute the inherited benchmark and attach the scaling study metadata."""
        if self._scaling_study is None:
            raise ValueError("Call add_family() before running a scaling benchmark")
        if {model.name for model in self._mdps} != set(self._scaling_study["models"]):
            raise ValueError("A scaling benchmark can contain only its family models")
        result = super().run(*args, **kwargs)
        result.experiment["study"] = self._scaling_study.copy()
        return result
