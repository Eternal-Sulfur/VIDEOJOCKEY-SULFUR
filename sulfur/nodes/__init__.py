"""SULFUR - node library.

One node per file, grouped by family: tops/ (2D images), values/ (CHOP-like values),
dats/ (data), scene3d/ (3D). Every module under this package is imported here, so a node
file registers itself just by existing: there is no list to edit when you add a node.

Each family keeps its shared bases and helpers in its own _base.py.

PyInstaller: automatic discovery uses pkgutil, which cannot see the modules inside a frozen
.exe. When packaging, add `--collect-submodules sulfur.nodes` (or list them in
hiddenimports in the .spec file).
"""
import importlib
import pkgutil

from ..engine.core import REGISTRY


def _cargar_todos():
    for mod in pkgutil.walk_packages(__path__, __name__ + "."):
        importlib.import_module(mod.name)
    # Node box order: each node's ORDER (lower first); nodes without ORDER go last.
    ordenados = sorted(REGISTRY.items(), key=lambda kv: getattr(kv[1], "ORDER", 10 ** 9))
    REGISTRY.clear()
    REGISTRY.update(ordenados)


_cargar_todos()
