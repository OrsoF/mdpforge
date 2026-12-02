"""Model recipes and imported JANI source metadata."""

from importlib.resources import files

from mdpforge.utils.catalogue import (
    _MODEL_CATEGORIES,
    _read_metadata,
    _validate_model_category,
)


def list_models(
    category: str | None = None,
    *,
    size: str | None = None,
    available: bool | None = None,
) -> list[dict]:
    """Read individual model modules without importing them or building matrices.

    category: abstract, navigation, distributed_systems, service_operations,
        asset_management, games_and_puzzles or None; selects a task family.
    size: tiny, small, medium, large or None; selects an available preset.
    available: True for recipes, False for unavailable sources, None for both.
    """
    if available is not None and type(available) is not bool:
        raise ValueError("available must be True, False or None")
    if size is not None and size not in ("tiny", "small", "medium", "large"):
        raise ValueError("size must be 'tiny', 'small', 'medium', 'large' or None")
    _validate_model_category(category)
    directory = files(__package__)
    entries = []
    for name, metadata in _read_metadata(directory):
        model_category = metadata.get("category")
        if (
            not isinstance(model_category, str)
            or model_category not in _MODEL_CATEGORIES
        ):
            raise ValueError(
                f"{name}: category must be one of {', '.join(_MODEL_CATEGORIES)}; "
                f"got {model_category!r}"
            )
        entry = dict(metadata)
        entry["name"] = name
        entry.setdefault("sizes", {})
        entry.setdefault("available", True)
        entry.setdefault("reason", None)
        if type(entry["available"]) is not bool:
            raise ValueError(f"{name}: available must be Boolean")
        entries.append(entry)
    return [
        entry
        for entry in sorted(entries, key=lambda item: item["name"])
        if (category is None or entry["category"] == category)
        and (size is None or entry["sizes"].get(size, {}).get("parameters") is not None)
        and (available is None or entry["available"] == available)
    ]
