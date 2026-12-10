"""SULFUR - top.selector node."""
from ...engine.core import P, TOP, register
from ._base import TOPBase


@register
class Selector(TOPBase):
    COMMON = False   # passes its input through: no image of its own
    TYPE, LABEL, CAT = "top.selector", "Switch", "Compositing"
    BASE = "switch"
    ORDER = 210
    HELP = "Picks one of its inputs by index (can be animated with an expression)."
    INPUTS = [("0", TOP), ("1", TOP), ("2", TOP), ("3", TOP)]
    PARAMS = [P("indice", "int", 0, "Index", 0, 3)]

    def cook(self):
        pass

    def output_tex(self):
        i = int(self.p("indice")) % 4
        return self.input_tex(i)
