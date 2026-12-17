"""SULFUR - top.matematica node (TD's Math TOP: ranges and multiply/add)."""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP


@register
class Matematica(ShaderTOP):
    TYPE, LABEL, CAT = "top.matematica", "Math", "Filters"
    BASE = "math"
    ORDER = 205
    HELP = ("Remaps values like TD's Math TOP. Range: each channel's own range (Red, Green, Blue, Alpha), then "
            "From Range -> To Range on every channel. Values are not clamped, so it can make negatives or numbers "
            "above 1 (useful for positions of a Point Cloud; use 32-bit Pixel Format for those).")
    INPUTS = [("Input", TOP)]
    PARAMS = [
        P("multiplicar", "float", 1.0, "Multiply", -10, 10, page="Mult-Add"),
        P("sumar", "float", 0.0, "Add", -10, 10, page="Mult-Add"),
        P("desde", "xy", [0.0, 1.0], "From Range", -10, 10, page="Range"),
        P("hasta", "xy", [0.0, 1.0], "To Range", -10, 10, page="Range"),
        P("desde_r", "xy", [0.0, 1.0], "Red From Range", -10, 10, page="Range"),
        P("hasta_r", "xy", [0.0, 1.0], "Red To Range", -10, 10, page="Range"),
        P("desde_g", "xy", [0.0, 1.0], "Green From Range", -10, 10, page="Range"),
        P("hasta_g", "xy", [0.0, 1.0], "Green To Range", -10, 10, page="Range"),
        P("desde_b", "xy", [0.0, 1.0], "Blue From Range", -10, 10, page="Range"),
        P("hasta_b", "xy", [0.0, 1.0], "Blue To Range", -10, 10, page="Range"),
        P("desde_a", "xy", [0.0, 1.0], "Alpha From Range", -10, 10, page="Range"),
        P("hasta_a", "xy", [0.0, 1.0], "Alpha To Range", -10, 10, page="Range"),
    ]
    SRC = """uniform float uMul, uSum; uniform vec2 uDe, uA; uniform vec4 uDe0, uDe1, uA0, uA1;
out vec4 fragColor;
vec4 rango(vec4 v, vec4 d0, vec4 d1, vec4 a0, vec4 a1){
 vec4 den = d1 - d0; den = mix(den, vec4(1e-6), vec4(lessThan(abs(den), vec4(1e-6))));
 return a0 + (v - d0) / den * (a1 - a0); }
void main(){ vec4 c = texture(sTD2DInputs[0], vUV.st);
 c = c * uMul + uSum;
 c = rango(c, uDe0, uDe1, uA0, uA1);
 c = rango(c, vec4(uDe.x), vec4(uDe.y), vec4(uA.x), vec4(uA.y));
 fragColor = TDOutputSwizzle(c); }"""

    def uniforms(self):
        d = [self.p(f"desde_{k}") for k in "rgba"]
        a = [self.p(f"hasta_{k}") for k in "rgba"]
        return {"uMul": self.p("multiplicar"), "uSum": self.p("sumar"),
                "uDe": tuple(self.p("desde")), "uA": tuple(self.p("hasta")),
                "uDe0": tuple(x[0] for x in d), "uDe1": tuple(x[1] for x in d),
                "uA0": tuple(x[0] for x in a), "uA1": tuple(x[1] for x in a)}
