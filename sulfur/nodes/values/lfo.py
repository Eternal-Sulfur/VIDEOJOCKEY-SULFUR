"""SULFUR - val.lfo node."""
import math
from ...engine.core import P, register
from ._base import ValBase


FORMAS = ["seno", "triángulo", "cuadrada", "sierra", "pulso"]


FORMAS_EN = ["sine", "triangle", "square", "saw", "pulse"]


@register
class LFO(ValBase):
    TYPE, LABEL = "val.lfo", "LFO"
    BASE = "lfo"
    ORDER = 260
    HELP = "Low frequency oscillator: sine, triangle, square, saw or pulse."
    NAMES = ["lfo"]
    PARAMS = [
        P("forma", "menu", "seno", "Waveform", options=FORMAS, option_labels=FORMAS_EN), P("frecuencia", "float", 0.5, "Frequency (Hz)", 0, 10),
        P("amplitud", "float", 1.0, "Amplitude", 0, 5), P("offset", "float", 0.0, "Offset", -5, 5),
        P("fase", "float", 0.0, "Phase", 0, 1), P("ancho", "float", 0.1, "Pulse width", 0.01, 1),
        P("bipolar", "bool", True, "Bipolar (-1..1)"),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self.ph = 0.0

    def cook(self):
        self.ph = (self.ph + self.graph.dt * self.p("frecuencia")) % 1.0
        x = (self.ph + self.p("fase")) % 1.0
        f = self.pi("forma")
        if f == 0:
            v = math.sin(x * 2 * math.pi)
        elif f == 1:
            v = 1 - 4 * abs(x - 0.5)
        elif f == 2:
            v = 1.0 if x < 0.5 else -1.0
        elif f == 3:
            v = 2 * x - 1
        else:
            v = 1.0 if x < self.p("ancho") else -1.0
        if not self.p("bipolar"):
            v = v * 0.5 + 0.5
        self.ch = [v * self.p("amplitud") + self.p("offset")]
