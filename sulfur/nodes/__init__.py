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
import logging
import pkgutil
import traceback

from ..engine.core import REGISTRY

log = logging.getLogger("sulfur")
FALLOS = {}     # module -> error. A broken node file never stops SULFUR: that node is missing and the app says so


def _importar(nombre):
    antes = set(REGISTRY)
    try:
        importlib.import_module(nombre)
    except Exception as ex:
        for t in set(REGISTRY) - antes:     # half a module is worse than none
            del REGISTRY[t]
        FALLOS[nombre.replace(__name__ + ".", "")] = f"{type(ex).__name__}: {ex}"
        log.error("Node file %s could not be loaded:\n%s", nombre, traceback.format_exc())


def _cargar_todos():
    # walk_packages imports each family to look inside it; a family that fails is reported by _importar
    for mod in pkgutil.walk_packages(__path__, __name__ + ".", onerror=lambda n: None):
        _importar(mod.name)
    # Node box order: each node's ORDER (lower first); nodes without ORDER go last.
    ordenados = sorted(REGISTRY.items(), key=lambda kv: getattr(kv[1], "ORDER", 10 ** 9))
    REGISTRY.clear()
    REGISTRY.update(ordenados)


_cargar_todos()
