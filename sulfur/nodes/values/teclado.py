"""SULFUR - val.teclado node."""
from ...engine.core import P, register
from ._base import ValBase


@register
class Teclado(ValBase):
    TYPE, LABEL = "val.teclado", "Keyboard In"
    BASE = "keyboard"
    ORDER = 340
    HELP = "One channel per key (letters, numbers, space, up, down, left, right)."
    PARAMS = [P("teclas", "str", "a s d f", "Keys"),
              P("modo", "menu", "mantener", "Mode", options=["mantener", "alternar", "pulso"], option_labels=["hold", "toggle", "pulse"])]

    def __init__(self, *a):
        super().__init__(*a)
        self.state = {}

    def channel_names(self):
        return self._keys()

    def _keys(self):
        return [k.strip().lower() for k in str(self.p("teclas")).replace(",", " ").split() if k.strip()]

    def cook(self):
        out = []
        m = self.p("modo")
        for k in self._keys():
            if m == "mantener":
                v = 1.0 if k in self.graph.keys else 0.0
            elif m == "alternar":
                if k in self.graph.keys_pressed:
                    self.state[k] = 1.0 - self.state.get(k, 0.0)
                v = self.state.get(k, 0.0)
            else:
                v = 1.0 if k in self.graph.keys_pressed else 0.0
            out.append(v)
        self.ch = out or [0.0]
