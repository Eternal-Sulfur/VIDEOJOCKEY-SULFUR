"""SULFUR - val.constante node."""
from ...engine.core import P, register
from ._base import ValBase


@register
class ConstanteV(ValBase):
    TYPE, LABEL = "val.constante", "Constant"
    BASE = "constant"
    ORDER = 250
    HELP = "Four fixed values (or expressions)."
    NAMES = ["v1", "v2", "v3", "v4"]
    PARAMS = [P(f"v{i}", "float", 0.0, f"Value {i}", -1, 1) for i in range(1, 5)]

    def cook(self):
        self.ch = [float(self.p(f"v{i}")) for i in range(1, 5)]
