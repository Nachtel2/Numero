"""Choosing a detector or transcriber by name."""
from __future__ import annotations

from importlib import import_module


def make(known: dict, name: str, settings: dict):
    """Build the engine called `name`, giving it its own section of the settings.

    The name is one of the `known` ones, or "module:Class" to try something
    that lives outside this package.
    """
    if ":" in name:
        module, _, called = name.partition(":")
        engine = getattr(import_module(module), called)
    elif name in known:
        engine = known[name]
    else:
        raise ValueError(f"There's no “{name}”. Choose from: {', '.join(sorted(known))}, or module:Class.")
    return engine(**settings.get(name.replace(":", "."), {}))
