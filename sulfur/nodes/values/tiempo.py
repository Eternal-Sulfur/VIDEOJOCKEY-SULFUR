"""SULFUR - val.tiempo node."""
from ...engine.core import P, register
from ._base import ValBase


@register
class Tiempo(ValBase):
    TYPE, LABEL = "val.tiempo", "Time / BPM"
    BASE = "time"
    ORDER = 290
    HELP = "Seconds, frame and pulse at a tempo (bpm)."
    NAMES = ["seconds", "frame", "pulse", "beat", "bar"]
    PARAMS = [P("bpm", "float", 120.0, "BPM", 40, 220), P("tiempos", "int", 4, "Beats per bar", 1, 16)]

    def cook(self):
        t = self.graph.t
        b = t * self.p("bpm") / 60.0
        self.ch = [t, float(self.graph.frame), b % 1.0, float(int(b)), float(int(b / max(1, self.p("tiempos"))))]
