"""SULFUR - top.lookup node."""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP


@register
class Lookup(ShaderTOP):
    TYPE, LABEL, CAT = "top.lookup", "Lookup", "Filters"
    BASE = "lookup"
    ORDER = 190
    HELP = "Colors the image by its brightness using a connected Ramp or two colors."
    INPUTS = [("Input", TOP), ("Ramp", TOP)]
    PARAMS = [P("oscuro", "rgb", [0.05, 0.0, 0.2], "Dark color"), P("claro", "rgb", [1.0, 0.8, 0.3], "Light color"),
              P("contraste", "float", 1.0, "Contrast", 0, 4), P("desplazar", "float", 0.0, "Offset", -1, 1)]
    SRC = """uniform vec3 uA, uB; uniform float uC, uD; uniform int uTieneRampa; out vec4 fragColor;
void main(){ vec4 c = texture(sTD2DInputs[0], vUV.st); float l = sf_luma(c.a > 1e-5 ? c.rgb/c.a : c.rgb);
 l = clamp((l - 0.5)*uC + 0.5 + uD, 0.0, 1.0);
 vec3 o = uTieneRampa==1 ? texture(sTD2DInputs[1], vec2(l, 0.5)).rgb : mix(uA, uB, l);
 fragColor = TDOutputSwizzle(vec4(o*c.a, c.a)); }"""

    def uniforms(self):
        return {"uA": tuple(self.p("oscuro")), "uB": tuple(self.p("claro")), "uC": self.p("contraste"),
                "uD": self.p("desplazar"), "uTieneRampa": int(self.inp(1) is not None)}
