"""SULFUR - val.contador node."""
from ...engine.core import P, VAL, register
from ._base import ValBase


@register
class Contador(ValBase):
    TYPE, LABEL = "val.contador", "Count"
    BASE = "count"
    ORDER = 300
    HELP = "Counts every time the input (or the key) goes from 0 to 1."
    INPUTS = [("Trigger", VAL)]
    NAMES = ["count"]
    PARAMS = [P("tecla", "str", "", "Trigger key"), P("paso", "float", 1.0, "Step", -10, 10),
              P("limite", "menu", "sin límite", "Limit", options=["sin límite", "bucle", "detener"], option_labels=["no limit", "loop", "stop"]),
              P("maximo", "float", 8.0, "Max", 1, 100), P("reiniciar", "button", None, "Reset")]

    def __init__(self, *a):
        super().__init__(*a)
        self.n, self.prev = 0.0, 0.0

    def on_button(self, name):
        self.n = 0.0

    def cook(self):
        c = self.in_chans(0)
        v = c[0] if c else 0.0
        k = (self.p("tecla") or "").strip().lower()
        hit = (v > 0.5 and self.prev <= 0.5) or (k and k in self.graph.keys_pressed)
        self.prev = v
        if hit:
            self.n += self.p("paso")
            m = self.p("maximo")
            if self.p("limite") == "bucle":
                self.n %= m
            elif self.p("limite") == "detener":
                self.n = min(self.n, m)
        self.ch = [self.n]
