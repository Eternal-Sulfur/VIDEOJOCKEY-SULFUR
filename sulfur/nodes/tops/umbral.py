"""SULFUR - top.umbral node."""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP


@register
class Umbral(ShaderTOP):
    TYPE, LABEL, CAT = "top.umbral", "Threshold", "Filters"
    BASE = "thresh"
    ORDER = 80
    HELP = "Splits lights from darks. Outputs black & white or a cutout with alpha."
    INPUTS = [("Input", TOP)]
    PARAMS = [
        P("umbral", "float", 0.5, "Threshold", 0, 1), P("suavidad", "float", 0.02, "Softness", 0, 0.5),
        P("canal", "menu", "luma", "Channel", options=["luma", "rojo", "verde", "azul", "alfa"], option_labels=["luma", "red", "green", "blue", "alpha"]),
        P("salida", "menu", "blanco y negro", "Output", options=["blanco y negro", "recorte", "máscara alfa"], option_labels=["black & white", "cutout", "alpha mask"]),
        P("invertir", "bool", False, "Invert (TD Comparator: Less)"),
    ]
    SRC = """uniform float uU, uS; uniform int uCanal, uSal, uInv; out vec4 fragColor;
void main(){ vec4 c = texture(sTD2DInputs[0], vUV.st); vec3 rgb = c.a > 1e-5 ? c.rgb/c.a : c.rgb;
 float v = uCanal==0 ? sf_luma(rgb) : uCanal==1 ? rgb.r : uCanal==2 ? rgb.g : uCanal==3 ? rgb.b : c.a;
 float m = smoothstep(uU - uS, uU + uS + 1e-5, v); if(uInv==1) m = 1.0 - m;
 vec4 o = uSal==0 ? vec4(vec3(m), 1.0) : uSal==1 ? c*m : vec4(vec3(m), m);
 fragColor = TDOutputSwizzle(o); }"""

    def uniforms(self):
        return {"uU": self.p("umbral"), "uS": self.p("suavidad"), "uCanal": self.pi("canal"),
                "uSal": self.pi("salida"), "uInv": int(bool(self.p("invertir")))}
