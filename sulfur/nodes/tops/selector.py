"""SULFUR - top.selector node."""
from ...engine.core import P, TOP, register
from ._base import TOPBase


@register
class Selector(TOPBase):
    COMMON = False   # passes its input through: no image of its own
    TYPE, LABEL, CAT = "top.selector", "Switch", "Compositing"
    BASE = "switch"
    ORDER = 210
    HELP = ("Picks one of its wires by index, like TD's Switch: ONE input that takes any number of wires "
            "(0, 1, 2...). The index wraps around, so floor(beat) cycles through all of them.")
    INPUTS = [("Inputs", TOP)]
    MULTI = True
    PARAMS = [P("indice", "int", 0, "Index", 0, 31)]

    def cook(self):
        pass

    def output_tex(self):
        if not self.inputs:
            return None
        return self.input_tex(int(self.p("indice")) % len(self.inputs))
