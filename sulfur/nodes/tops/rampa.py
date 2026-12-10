"""SULFUR - top.rampa node."""
from ...engine.core import P, register
from ._base import ShaderTOP


@register
class Rampa(ShaderTOP):
    TYPE, LABEL, CAT = "top.rampa", "Ramp", "Generators"
    BASE = "ramp"
    ORDER = 20
    HELP = "Linear, radial or circular gradient between two colors."
    PARAMS = [
        P("tipo", "menu", "lineal", "Type", options=["lineal", "radial", "circular"], option_labels=["linear", "radial", "circular"]),
        P("a", "rgba", [0, 0, 0, 1], "Color A"), P("b", "rgba", [1, 1, 1, 1], "Color B"),
        P("angulo", "float", 90.0, "Angle", -180, 180),
        P("centro", "xy", [0.5, 0.5], "Center"),
        P("repetir", "float", 1.0, "Repeat", 1, 10), P("fase", "float", 0.0, "Phase", -1, 1),
    ]
    SRC = """uniform vec4 uA, uB; uniform int uTipo; uniform vec2 uCentro; uniform float uFase, uRep, uAng;
out vec4 fragColor;
void main(){ vec2 uv = vUV.st; float asp = uTDOutputInfo.res.z/uTDOutputInfo.res.w;
 vec2 p = uv-uCentro; p.x *= asp; float k;
 if(uTipo==0){ float a = radians(uAng); k = dot(uv-0.5, vec2(cos(a), sin(a)))+0.5; }
 else if(uTipo==1){ k = length(p)*2.0; }
 else { k = atan(p.y, p.x)/6.2831853+0.5; }
 k = k*uRep + uFase;
 k = (uRep > 1.0 || uFase != 0.0) ? fract(k) : clamp(k, 0.0, 1.0);
 vec4 a = vec4(uA.rgb*uA.a, uA.a), b = vec4(uB.rgb*uB.a, uB.a);
 fragColor = TDOutputSwizzle(mix(a, b, k)); }"""

    def uniforms(self):
        return {"uA": tuple(self.p("a")), "uB": tuple(self.p("b")), "uTipo": self.pi("tipo"),
                "uCentro": tuple(self.p("centro")), "uFase": self.p("fase"), "uRep": self.p("repetir"),
                "uAng": self.p("angulo")}
