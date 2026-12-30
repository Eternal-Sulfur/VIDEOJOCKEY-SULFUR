"""SULFUR - top.desplazar node."""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP


@register
class Desplazar(ShaderTOP):
    TYPE, LABEL, CAT = "top.desplazar", "Displace", "Filters"
    BASE = "displace"
    ORDER = 180
    HELP = "Warps the Source using the red/green channels of the Map."
    INPUTS = [("Source", TOP), ("Map", TOP)]
    PARAMS = [P("cantidad", "float", 0.1, "Amount (Displace Weight)", -1, 1),
              P("centrado", "bool", True, "Subtract Midpoint"),
              P("medio", "xy", [0.5, 0.5], "Midpoint", 0, 1, enable_if=("centrado", [True]),
                help="Map value that means 'no displacement' (TD Midpoint). 0,1 pushes everything one way."),
              P("borde", "menu", "espejo", "Extend", options=["espejo", "repetir", "estirar"], option_labels=["mirror", "repeat", "stretch"])]
    SRC = """uniform float uA; uniform vec2 uMedio; uniform int uCen, uBorde; out vec4 fragColor;
void main(){ vec2 m = texture(sTD2DInputs[1], vUV.st).rg; if(uCen==1) m -= uMedio; vec2 p = vUV.st + m*uA;
 if(uBorde==0) p = 1.0 - abs(mod(p, 2.0) - 1.0); else if(uBorde==1) p = fract(p); else p = clamp(p, 0.0, 1.0);
 fragColor = TDOutputSwizzle(texture(sTD2DInputs[0], p)); }"""

    def uniforms(self):
        return {"uA": self.p("cantidad"), "uCen": int(bool(self.p("centrado"))), "uBorde": self.pi("borde"),
                "uMedio": tuple(self.p("medio"))}
