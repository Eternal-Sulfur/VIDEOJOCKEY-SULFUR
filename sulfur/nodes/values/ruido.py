"""SULFUR - val.ruido node."""
from ...engine.core import P, _ruido1d, register
from ._base import ValBase


@register
class RuidoV(ValBase):
    TYPE, LABEL = "val.ruido", "Noise"
    BASE = "noise"
    ORDER = 270
    HELP = "A smooth random value that changes over time."
    NAMES = ["noise"]
    PARAMS = [P("frecuencia", "float", 0.5, "Frequency", 0, 10), P("amplitud", "float", 1.0, "Amplitude", 0, 5),
              P("offset", "float", 0.0, "Offset", -5, 5), P("octavas", "int", 2, "Octaves", 1, 6),
              P("semilla", "int", 1, "Seed", 0, 999), P("canales", "int", 1, "Channels", 1, 8)]

    def cook(self):
        t = self.graph.t * self.p("frecuencia")
        out = []
        for c in range(int(self.p("canales"))):
            s, a, n, f = 0.0, 1.0, 0.0, 1.0
            for _ in range(int(self.p("octavas"))):
                s += a * _ruido1d(t * f + c * 13.7, int(self.p("semilla")) + c)
                n += a
                a *= 0.5
                f *= 2.0
            out.append(s / n * self.p("amplitud") + self.p("offset"))
        self.ch = out
