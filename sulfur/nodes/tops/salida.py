"""SULFUR - top.salida node."""
from ...engine.core import P, TOP, register
from ._base import TOPBase


@register
class Salida(TOPBase):
    COMMON = False   # passes its input through: no image of its own
    TYPE, LABEL, CAT = "top.salida", "Out", "Output"
    BASE = "out"
    ORDER = 230
    HELP = ("The end of a chain: what goes to the projector and to export. Have as many as you like and choose which one "
            "is on the screen here, in the Output menu, in the status bar or with the little screen on the node.")
    INPUTS = [("Input", TOP)]
    PARAMS = [P("pantalla", "int", 1, "Order", 1, 4,
                help="Until you choose an Out, the one with the lowest number is on the screen.")]

    def output_tex(self):
        return self.input_tex(0)
