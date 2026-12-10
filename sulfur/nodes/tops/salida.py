"""SULFUR - top.salida node."""
from ...engine.core import P, TOP, register
from ._base import TOPBase


@register
class Salida(TOPBase):
    COMMON = False   # passes its input through: no image of its own
    TYPE, LABEL, CAT = "top.salida", "Out", "Output"
    BASE = "out"
    ORDER = 230
    HELP = "Whatever reaches this node goes to the projector and to export. 'Screen' picks which output."
    INPUTS = [("Input", TOP)]
    PARAMS = [P("pantalla", "int", 1, "Screen", 1, 4)]

    def output_tex(self):
        return self.input_tex(0)
