"""SULFUR - top.key node."""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP


@register
class Key(ShaderTOP):
    TYPE, LABEL, CAT = "top.key", "Key (chroma / luma)", "Filters"
    BASE = "key"
    ORDER = 90
    HELP = "Keys out a color (green screen) or brightness, leaving a clean alpha."
    INPUTS = [("Input", TOP)]
    PARAMS = [
        P("modo", "menu", "croma", "Mode", options=["croma", "luma"], option_labels=["chroma", "luma"]),
        P("color", "rgb", [0.1, 0.8, 0.2], "Key color"),
        P("tolerancia", "float", 0.15, "Tolerance", 0, 1), P("suavidad", "float", 0.08, "Softness", 0, 0.5),
        P("despill", "float", 0.5, "Despill", 0, 1), P("invertir", "bool", False, "Invert"),
    ]
    SRC = """uniform vec3 uK; uniform float uT, uS, uD; uniform int uModo, uInv; out vec4 fragColor;
vec2 cbcr(vec3 c){ return vec2(-0.1687*c.r - 0.3313*c.g + 0.5*c.b, 0.5*c.r - 0.4187*c.g - 0.0813*c.b); }
void main(){ vec4 c = texture(sTD2DInputs[0], vUV.st); vec3 rgb = c.a > 1e-5 ? c.rgb/c.a : c.rgb; float a;
 if(uModo==0){ float d = distance(cbcr(rgb), cbcr(uK)); a = smoothstep(uT*0.5, (uT + uS)*0.5 + 1e-5, d);
   float l = sf_luma(rgb); vec3 kn = normalize(uK + 1e-4);
   float spill = max(0.0, dot(rgb, kn) - max(max(rgb.r*(1.0-kn.r), rgb.g*(1.0-kn.g)), rgb.b*(1.0-kn.b)));
   rgb = mix(rgb, rgb - kn*spill + vec3(spill)*0.33, uD*(1.0 - a*0.5)); rgb = max(rgb, 0.0); }
 else { a = smoothstep(uT, uT + uS + 1e-5, sf_luma(rgb)); }
 if(uInv==1) a = 1.0 - a; a *= c.a;
 fragColor = TDOutputSwizzle(vec4(rgb*a, a)); }"""

    def uniforms(self):
        return {"uK": tuple(self.p("color")), "uT": self.p("tolerancia"), "uS": self.p("suavidad"),
                "uD": self.p("despill"), "uModo": self.pi("modo"), "uInv": int(bool(self.p("invertir")))}
