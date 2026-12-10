"""SULFUR - val.velocidad node."""
from ...engine.core import P, VAL, register
from ._base import ValBase


@register
class Velocidad(ValBase):
    TYPE, LABEL = "val.velocidad", "Speed"
    BASE = "speed"
    ORDER = 310
    HELP = "Accumulates: adds the input (or 'value') per second. Great for smooth spinning."
    INPUTS = [("Input", VAL)]
    NAMES = ["s"]
    PARAMS = [P("valor", "float", 1.0, "Value/sec (no input)", -10, 10), P("reiniciar", "button", None, "Reset")]

    def __init__(self, *a):
        super().__init__(*a)
        self.acc = [0.0]

    def on_button(self, name):
        self.acc = [0.0] * len(self.acc)

    def cook(self):
        c = self.in_chans(0) or [self.p("valor")]
        if len(self.acc) != len(c):
            self.acc = [0.0] * len(c)
        self.acc = [a + v * self.graph.dt for a, v in zip(self.acc, c)]
        self.ch = list(self.acc)
