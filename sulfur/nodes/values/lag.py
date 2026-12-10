"""SULFUR - val.lag node."""
import math
from ...engine.core import P, VAL, register
from ._base import ValBase


@register
class Lag(ValBase):
    TYPE, LABEL = "val.lag", "Lag"
    BASE = "lag"
    ORDER = 320
    HELP = "Smooths sudden changes, with rise and fall times."
    INPUTS = [("Input", VAL)]
    NAMES = ["lag"]
    PARAMS = [P("subida", "float", 0.2, "Rise (s)", 0, 5), P("bajada", "float", 0.5, "Fall (s)", 0, 5)]

    def cook(self):
        c = self.in_chans(0) or [0.0]
        if len(self.ch) != len(c):
            self.ch = list(c)
        dt = self.graph.dt
        out = []
        for y, x in zip(self.ch, c):
            tau = self.p("subida") if x > y else self.p("bajada")
            k = 1.0 if tau <= 1e-4 else 1 - math.exp(-dt / tau)
            out.append(y + (x - y) * k)
        self.ch = out
