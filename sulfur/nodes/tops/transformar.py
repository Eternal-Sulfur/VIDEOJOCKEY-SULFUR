"""SULFUR - top.transformar node."""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP


@register
class Transformar(ShaderTOP):
    TYPE, LABEL, CAT = "top.transformar", "Transform", "Filters"
    BASE = "transform"
    ORDER = 110
    HELP = "Move, scale and rotate the image."
    INPUTS = [("Input", TOP)]
    PARAMS = [
        P("trasladar", "xy", [0, 0], "Translate"), P("escala", "xy", [1, 1], "Scale"),
        P("rotar", "float", 0.0, "Rotate", -180, 180), P("pivote", "xy", [0.5, 0.5], "Pivot"),
        P("borde", "menu", "transparente", "Extend", options=["transparente", "repetir", "espejo", "estirar"], option_labels=["transparent", "repeat", "mirror", "stretch"]),
    ]
    SRC = """uniform vec2 uT, uS, uP; uniform float uR; uniform int uBorde; out vec4 fragColor;
void main(){ float asp = uTDOutputInfo.res.z/uTDOutputInfo.res.w; vec2 p = vUV.st - uP - uT; p.x *= asp;
 float a = -radians(uR); p = mat2(cos(a), sin(a), -sin(a), cos(a))*p; p.x /= asp; p /= max(abs(uS), vec2(1e-4))*sign(uS + 1e-9); p += uP;
 if(uBorde==0 && (any(lessThan(p, vec2(0.0))) || any(greaterThan(p, vec2(1.0))))){ fragColor = vec4(0.0); return; }
 if(uBorde==1) p = fract(p);
 if(uBorde==2) p = 1.0 - abs(mod(p, 2.0) - 1.0);
 fragColor = TDOutputSwizzle(texture(sTD2DInputs[0], clamp(p, 0.0, 1.0))); }"""

    def uniforms(self):
        return {"uT": tuple(self.p("trasladar")), "uS": tuple(self.p("escala")), "uR": self.p("rotar"),
                "uP": tuple(self.p("pivote")), "uBorde": self.pi("borde")}
