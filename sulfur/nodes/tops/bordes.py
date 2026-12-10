"""SULFUR - top.bordes node."""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP


@register
class Bordes(ShaderTOP):
    TYPE, LABEL, CAT = "top.bordes", "Edge", "Filters"
    BASE = "edge"
    ORDER = 170
    HELP = "Detects outlines."
    INPUTS = [("Input", TOP)]
    PARAMS = [P("fuerza", "float", 2.0, "Strength", 0, 10), P("grosor", "float", 1.0, "Width", 0.5, 5),
              P("color", "rgb", [1, 1, 1], "Color"),
              P("mezcla", "float", 0.0, "Over original", 0, 1)]
    SRC = """uniform float uF, uG, uM; uniform vec3 uCol; out vec4 fragColor;
float L(vec2 o){ return sf_luma(texture(sTD2DInputs[0], vUV.st + o*uTDOutputInfo.res.xy*uG).rgb); }
void main(){ float gx = -L(vec2(-1,-1)) - 2.0*L(vec2(-1,0)) - L(vec2(-1,1)) + L(vec2(1,-1)) + 2.0*L(vec2(1,0)) + L(vec2(1,1));
 float gy = -L(vec2(-1,-1)) - 2.0*L(vec2(0,-1)) - L(vec2(1,-1)) + L(vec2(-1,1)) + 2.0*L(vec2(0,1)) + L(vec2(1,1));
 float e = clamp(length(vec2(gx, gy))*uF, 0.0, 1.0); vec4 c = texture(sTD2DInputs[0], vUV.st);
 fragColor = TDOutputSwizzle(vec4(c.rgb*uM + uCol*e, max(e, c.a*uM))); }"""

    def uniforms(self):
        return {"uF": self.p("fuerza"), "uG": self.p("grosor"), "uCol": tuple(self.p("color")), "uM": self.p("mezcla")}
