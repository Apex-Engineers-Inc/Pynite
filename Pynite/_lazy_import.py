"""Defer importing heavy optional dependencies (pyvista, vtk, matplotlib, IPython).

Apex: Pynite must import without these installed (Apex Member Designer's packaged
server excludes them). Modules bind ``pv = lazy_module('pyvista')`` instead of
``import pyvista as pv``; the real import happens on first attribute access.
"""
from __future__ import annotations

from importlib import import_module
from typing import Any
from collections.abc import Callable


class _LazyModule:

    def __init__(self, name: str, on_load: Callable[[Any], None] | None = None) -> None:
        self._name = name
        self._on_load = on_load
        self._module = None

    def __getattr__(self, attr: str) -> Any:
        if self._module is None:
            try:
                module = import_module(self._name)
            except ImportError as e:
                raise ImportError(f"'{self._name}' is required for this Pynite feature. Install it with: pip install {self._name.split('.')[0]}") from e
            if self._on_load is not None:
                self._on_load(module)
            self._module = module
        return getattr(self._module, attr)


def lazy_module(name: str, on_load: Callable[[Any], None] | None = None) -> Any:
    """Return a stand-in for module ``name`` that imports it on first attribute access."""
    return _LazyModule(name, on_load)
