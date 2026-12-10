"""SULFUR - val.math node."""
import math
from ...engine.core import P, VAL, register
from ._base import ValBase


OPS = ["suma", "resta", "multiplicar", "dividir", "máximo", "mínimo", "potencia", "solo A"]


OPS_EN = ["add", "subtract", "multiply", "divide", "maximum", "minimum", "power", "A only"]


@register
class Math(ValBase):
    TYPE, LABEL = "val.math", "Math"
    BASE = "math"
    ORDER = 280
    HELP = "Combines A with B, then rescales: (x + pre) * gain + post, or from one range to another."
    INPUTS = [("A", VAL), ("B", VAL)]
    NAMES = ["m"]
    PARAMS = [
        P("op", "menu", "solo A", "Operation", options=OPS, option_labels=OPS_EN),
        P("pre", "float", 0.0, "Pre add", -5, 5), P("ganancia", "float", 1.0, "Gain", -10, 10),
        P("post", "float", 0.0, "Post add", -5, 5),
        P("usar_rango", "bool", False, "Remap range", page="Range"),
        P("de", "xy", [0, 1], "From (min, max)", page="Range"), P("a", "xy", [0, 1], "To (min, max)", page="Range"),
        P("recortar", "bool", False, "Clamp to range", page="Range"),
    ]

    def cook(self):
        A = self.in_chans(0) or [0.0]
        B = self.in_chans(1)
        op = self.pi("op")
        out = []
        for i, a in enumerate(A):
            b = (B[i] if i < len(B) else B[0]) if B else 0.0
            v = [a + b, a - b, a * b, a / b if b else 0.0, max(a, b), min(a, b),
                 math.copysign(abs(a) ** b, a) if a or b > 0 else 0.0, a][op]
            v = (v + self.p("pre")) * self.p("ganancia") + self.p("post")
            if self.p("usar_rango"):
                d0, d1 = self.p("de")
                a0, a1 = self.p("a")
                k = (v - d0) / ((d1 - d0) or 1e-9)
                if self.p("recortar"):
                    k = max(0.0, min(1.0, k))
                v = a0 + k * (a1 - a0)
            out.append(v)
        self.ch = out
