"""SULFUR - top.espejo node."""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP


@register
class Espejo(ShaderTOP):
    TYPE, LABEL, CAT = "top.espejo", "Mirror / Kaleidoscope", "Filters"
    BASE = "mirror"
    ORDER = 120
    HELP = "Mirrors the image or turns it into a kaleidoscope."
    INPUTS = [("Input", TOP)]
    PARAMS = [
        P("modo", "menu", "horizontal", "Mode", options=["horizontal", "vertical", "cuatro", "caleidoscopio"], option_labels=["horizontal", "vertical", "four", "kaleidoscope"]),
        P("lado", "bool", False, "Flip side"), P("segmentos", "int", 6, "Segments", 2, 24),
        P("rotar", "float", 0.0, "Rotate", -180, 180), P("centro", "xy", [0.5, 0.5], "Center"),
    ]
    SRC = """uniform int uModo, uLado; uniform float uSeg, uRot; uniform vec2 uC; out vec4 fragColor;
void main(){ vec2 uv = vUV.st; float asp = uTDOutputInfo.res.z/uTDOutputInfo.res.w;
 if(uModo==0 || uModo==2){ float x = uv.x - uC.x; uv.x = uC.x + (uLado==1 ? abs(x) : -abs(x)); }
 if(uModo==1 || uModo==2){ float y = uv.y - uC.y; uv.y = uC.y + (uLado==1 ? abs(y) : -abs(y)); }
 if(uModo==3){ vec2 p = uv - uC; p.x *= asp; float r = length(p); float a = atan(p.y, p.x) + radians(uRot);
   float s = 6.2831853/uSeg; a = mod(a, s); a = abs(a - s*0.5); p = r*vec2(cos(a), sin(a)); p.x /= asp; uv = uC + p; }
 uv = 1.0 - abs(mod(uv, 2.0) - 1.0);
 fragColor = TDOutputSwizzle(texture(sTD2DInputs[0], uv)); }"""

    def uniforms(self):
        return {"uModo": self.pi("modo"), "uLado": int(bool(self.p("lado"))), "uSeg": float(self.p("segmentos")),
                "uRot": self.p("rotar"), "uC": tuple(self.p("centro"))}
