"""SULFUR - dat.texto node."""
from ...engine.core import P, register
from ._base import DatBase


@register
class TextoDAT(DatBase):
    TYPE, LABEL = "dat.texto", "Text DAT"
    BASE = "textdat"
    ORDER = 360
    HELP = "Free text: for the Text node, GLSL shaders or notes."
    PARAMS = [P("texto", "code", "", "Contents")]

    def text(self):
        return str(self.p("texto"))
