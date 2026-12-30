"""SULFUR - top.canales node."""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP


CANALES = ["rojo", "verde", "azul", "alfa", "luma", "0", "1", "rojo2", "verde2", "azul2", "alfa2", "luma2"]


CANALES_EN = ["red", "green", "blue", "alpha", "luma", "0", "1",
              "input 2 red", "input 2 green", "input 2 blue", "input 2 alpha", "input 2 luma"]


@register
class Canales(ShaderTOP):
    TYPE, LABEL, CAT = "top.canales", "Reorder", "Filters"
    BASE = "reorder"
    ORDER = 200
    HELP = ("Reorders or replaces the RGBA channels. Like TD's Reorder, a second input can give channels too "
            "(e.g. red and green from a noise, blue from a ramp).")
    INPUTS = [("Input", TOP), ("Input 2 (optional)", TOP)]
    PARAMS = [P("r", "menu", "rojo", "Red <-", options=CANALES, option_labels=CANALES_EN), P("g", "menu", "verde", "Green <-", options=CANALES, option_labels=CANALES_EN),
              P("b", "menu", "azul", "Blue <-", options=CANALES, option_labels=CANALES_EN), P("a", "menu", "alfa", "Alpha <-", options=CANALES, option_labels=CANALES_EN)]
    SRC = """uniform ivec4 uSel; out vec4 fragColor;
float pick1(vec4 c, int i){ return i==0?c.r: i==1?c.g: i==2?c.b: i==3?c.a: i==4?sf_luma(c.rgb): i==5?0.0: 1.0; }
float pick(vec4 c, vec4 d, int i){ return i < 7 ? pick1(c, i) : pick1(d, i - 7); }
void main(){ vec4 c = texture(sTD2DInputs[0], vUV.st); vec4 d = texture(sTD2DInputs[1], vUV.st);
 fragColor = TDOutputSwizzle(vec4(pick(c, d, uSel.x), pick(c, d, uSel.y), pick(c, d, uSel.z), pick(c, d, uSel.w))); }"""

    def uniforms(self):
        return {"uSel": (self.pi("r"), self.pi("g"), self.pi("b"), self.pi("a"))}
