"""Load and save model matrices and discounted value references."""

import json
import os
import tempfile
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote
from zipfile import BadZipFile

import numpy as np
from scipy.sparse import csr_matrix

ARTIFACTS_PATH = Path.cwd() / "artifacts"
SAVED_MODELS_PATH = ARTIFACTS_PATH / "saved_models"
SAVED_VALUE_FUNCTIONS_PATH = ARTIFACTS_PATH / "saved_value_functions"

_SOURCE_DIRECTORY = Path(__file__).resolve().parents[2]
_CHECKOUT_ROOT = _SOURCE_DIRECTORY.parent
BENCHMARKS_PATH = (
    _CHECKOUT_ROOT / "artifacts" / "benchmark"
    if _SOURCE_DIRECTORY.name == "src" and (_CHECKOUT_ROOT / "pyproject.toml").is_file()
    else ARTIFACTS_PATH / "benchmark"
)

CACHE_MODES = frozenset({"readwrite", "readonly", "refresh", "off"})


def validate_cache_mode(cache):
    if cache not in CACHE_MODES:
        raise ValueError(f"cache must be one of {sorted(CACHE_MODES)}")
    return cache


#### NPZ storage ####


class CacheCorruptError(ValueError):
    """A cache entry is incomplete, corrupted or incompatible."""


@contextmanager
def _write_lock(path):
    """Serialize publications across processes, including on Windows."""
    lock = path.with_suffix(path.suffix + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _read(path):
    try:
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].tobytes().decode("utf-8"))
            data = {
                key: archive[key].copy() for key in archive.files if key != "metadata"
            }
        if not isinstance(metadata, dict):
            raise ValueError("Invalid metadata")
        return metadata, data
    except (OSError, ValueError, KeyError, BadZipFile, EOFError, TypeError) as exc:
        raise CacheCorruptError(f"Invalid cache entry {path}: {exc}") from exc


def write_npz(path, **arrays):
    """Publish NPZ arrays atomically through a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".cache-", suffix=".npz", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


#### Models ####


def model_cache_path(model):
    """Return the NPZ path identified by the model's unique name."""
    return Path(SAVED_MODELS_PATH) / f"{quote(model.name, safe='')}.npz"


def load_model(model, *, strict=False):
    """Load and validate named matrices before updating the model."""
    from mdpforge.core.validation import validate_model

    path = model_cache_path(model)
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as arrays:
            rewards = arrays["rewards"]
            states, actions = rewards.shape
            if actions != model.action_dim:
                raise ValueError("Cached action count differs from requested model")
            matrices = [
                csr_matrix(
                    (
                        arrays[f"t{i}_data"],
                        arrays[f"t{i}_indices"],
                        arrays[f"t{i}_indptr"],
                    ),
                    shape=(states, states),
                )
                for i in range(actions)
            ]
        for matrix in matrices:
            matrix.check_format(full_check=True)
        candidate = SimpleNamespace(
            name=model.name,
            state_dim=states,
            action_dim=actions,
            transition_matrix=matrices,
            reward_matrix=rewards,
        )
        validate_model(candidate)
    except (
        OSError,
        ValueError,
        KeyError,
        BadZipFile,
        EOFError,
        TypeError,
        IndexError,
    ) as exc:
        if strict:
            raise CacheCorruptError(f"Invalid model cache {path}: {exc}") from exc
        return False
    model.state_dim = candidate.state_dim
    model.action_dim = candidate.action_dim
    model.transition_matrix = candidate.transition_matrix
    model.reward_matrix = candidate.reward_matrix
    return True


def save_model(model):
    """Atomically save CSR transitions and rewards under the model's name."""
    arrays = {"rewards": model.reward_matrix}
    for i, matrix in enumerate(model.transition_matrix):
        arrays[f"t{i}_data"] = matrix.data
        arrays[f"t{i}_indices"] = matrix.indices
        arrays[f"t{i}_indptr"] = matrix.indptr
    write_npz(model_cache_path(model), **arrays)


#### Value functions ####


def value_function_cache_path(model, discount):
    """Return the named path for a built model's discounted value reference."""
    if not hasattr(model, "transition_matrix") or not hasattr(model, "reward_matrix"):
        raise ValueError("Build the MDP before accessing its value cache")
    name = quote(f"{discount}_{model.name}", safe="")
    return Path(SAVED_VALUE_FUNCTIONS_PATH) / f"{name}.npz"


def load_value_entry(path, key, model, discount, precision):
    """Return a named reference when its discount, shape and precision match."""
    metadata, arrays = _read(path)
    if (
        metadata.get("schema") != 2
        or metadata.get("kind") != "value"
        or metadata.get("key") != key
    ):
        raise CacheCorruptError("Value cache identity mismatch")
    try:
        stored_precision = float.fromhex(metadata["precision"])
        if not np.isfinite(stored_precision) or stored_precision <= 0:
            raise ValueError("Invalid cached precision")
        if (
            stored_precision > precision
            or metadata.get("discount") != float(discount).hex()
            or metadata.get("solver") != "mdpforge_vi"
        ):
            return None
        value = arrays["value"]
        if value.shape != (model.state_dim,) or not np.isfinite(value).all():
            raise ValueError("Invalid cached value shape or nonfinite values")
        return value
    except (KeyError, TypeError, ValueError) as exc:
        raise CacheCorruptError(f"Invalid value entry {path}: {exc}") from exc


def save_value_entry(path, key, model, discount, precision, value, *, replace=False):
    value = np.asarray(value, dtype=float)
    if value.shape != (model.state_dim,) or not np.isfinite(value).all():
        raise ValueError("Invalid value shape or nonfinite values")
    metadata = {
        "schema": 2,
        "kind": "value",
        "key": key,
        "discount": float(discount).hex(),
        "precision": float(precision).hex(),
        "solver": "mdpforge_vi",
    }
    with _write_lock(path):
        if path.exists() and not replace:
            try:
                previous = load_value_entry(path, key, model, discount, precision)
            except CacheCorruptError:
                pass
            else:
                if previous is not None:
                    return previous
        write_npz(
            path,
            metadata=np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8),
            value=value,
        )
    return value


def get_cached_value_function(
    model, discount, precision, compute: Callable[[], np.ndarray], *, cache="readwrite"
):
    """Fetch or calculate a discounted value reference."""
    validate_cache_mode(cache)
    if not (0 < discount < 1) or not np.isfinite(discount):
        raise ValueError("discount must be strictly between 0 and 1")
    if not np.isfinite(precision) or precision <= 0:
        raise ValueError("precision must be positive and finite")
    if not hasattr(model, "transition_matrix") or not hasattr(model, "reward_matrix"):
        raise ValueError("Build the MDP before computing or loading reference values")
    if cache == "off":
        return np.asarray(compute(), dtype=float)
    path = value_function_cache_path(model, discount)
    key = f"{discount}_{model.name}"
    if cache != "refresh" and path.exists():
        try:
            cached = load_value_entry(path, key, model, discount, precision)
        except CacheCorruptError:
            if cache == "readonly":
                raise
        else:
            if cached is not None:
                return cached
    value = np.asarray(compute(), dtype=float)
    if cache in ("refresh", "readwrite"):
        return save_value_entry(
            path,
            key,
            model,
            discount,
            precision,
            value,
            replace=cache == "refresh",
        )
    return value
