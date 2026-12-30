"""SULFUR - top.null node."""
from ...engine.core import TOP, register
from ._base import TOPBase


@register
class Null(TOPBase):
    COMMON = False   # passes its input through: no image of its own
    TYPE, LABEL, CAT = "top.null", "Null", "Output"
    BASE = "null"
    ORDER = 220
    HELP = "Passes the image through unchanged (a reference point)."
    INPUTS = [("Input", TOP)]

    def output_tex(self):
        return self.input_tex(0)
