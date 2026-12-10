"""SULFUR - val.limite node."""
from ...engine.core import P, VAL, register
from ._base import ValBase


@register
class Limite(ValBase):
    TYPE, LABEL = "val.limite", "Limit"
    BASE = "limit"
    ORDER = 330
    HELP = "Clamps, loops or bounces the input between min and max."
    INPUTS = [("Input", VAL)]
    NAMES = ["l"]
    PARAMS = [P("modo", "menu", "recortar", "Mode", options=["recortar", "bucle", "zigzag"], option_labels=["clamp", "loop", "zigzag"]),
              P("minimo", "float", 0.0, "Min", -10, 10), P("maximo", "float", 1.0, "Max", -10, 10)]

    def cook(self):
        a, b = self.p("minimo"), self.p("maximo")
        r = (b - a) or 1e-9
        out = []
        for x in (self.in_chans(0) or [0.0]):
            m = self.pi("modo")
            if m == 0:
                v = max(a, min(b, x))
            elif m == 1:
                v = a + ((x - a) % r)
            else:
                k = ((x - a) % (2 * r))
                v = a + (k if k <= r else 2 * r - k)
            out.append(v)
        self.ch = out
