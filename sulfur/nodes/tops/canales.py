"""SULFUR - top.canales node."""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP


CANALES = ["rojo", "verde", "azul", "alfa", "luma", "0", "1"]


CANALES_EN = ["red", "green", "blue", "alpha", "luma", "0", "1"]


@register
class Canales(ShaderTOP):
    TYPE, LABEL, CAT = "top.canales", "Reorder", "Filters"
    BASE = "reorder"
    ORDER = 200
    HELP = "Reorders or replaces the RGBA channels."
    INPUTS = [("Input", TOP)]
    PARAMS = [P("r", "menu", "rojo", "Red <-", options=CANALES, option_labels=CANALES_EN), P("g", "menu", "verde", "Green <-", options=CANALES, option_labels=CANALES_EN),
              P("b", "menu", "azul", "Blue <-", options=CANALES, option_labels=CANALES_EN), P("a", "menu", "alfa", "Alpha <-", options=CANALES, option_labels=CANALES_EN)]
    SRC = """uniform ivec4 uSel; out vec4 fragColor;
float pick(vec4 c, int i){ return i==0?c.r: i==1?c.g: i==2?c.b: i==3?c.a: i==4?sf_luma(c.rgb): i==5?0.0: 1.0; }
void main(){ vec4 c = texture(sTD2DInputs[0], vUV.st);
 fragColor = TDOutputSwizzle(vec4(pick(c, uSel.x), pick(c, uSel.y), pick(c, uSel.z), pick(c, uSel.w))); }"""

    def uniforms(self):
        return {"uSel": (self.pi("r"), self.pi("g"), self.pi("b"), self.pi("a"))}
