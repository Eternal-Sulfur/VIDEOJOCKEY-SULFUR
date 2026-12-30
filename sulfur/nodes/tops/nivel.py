"""SULFUR - top.nivel node."""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP


@register
class Nivel(ShaderTOP):
    TYPE, LABEL, CAT = "top.nivel", "Level", "Filters"
    BASE = "level"
    ORDER = 70
    HELP = "Brightness, contrast, gamma, saturation, hue, invert and opacity."
    INPUTS = [("Input", TOP)]
    PARAMS = [
        P("brillo", "float", 1.0, "Brightness", 0, 3), P("contraste", "float", 1.0, "Contrast", 0, 3),
        P("gamma", "float", 1.0, "Gamma", 0.1, 4), P("saturacion", "float", 1.0, "Saturation", 0, 3),
        P("tono", "float", 0.0, "Hue", -0.5, 0.5), P("negro", "float", 0.0, "Black level", 0, 1),
        P("blanco", "float", 1.0, "White level", 0, 1), P("invertir", "bool", False, "Invert"),
        P("opacidad", "float", 1.0, "Opacity", 0, 1),
        P("orden", "menu", "sulfur", "Order", options=["sulfur", "td"],
          option_labels=["SULFUR (invert last)", "TouchDesigner (invert first; brightness, gamma, contrast)"],
          help="TD applies Invert (Pre page) before Brightness, Gamma and Contrast. Use it to match a TD project."),
    ]
    SRC = """uniform float uB, uC, uG, uS, uH, uN, uW, uO; uniform int uInv, uTD; out vec4 fragColor;
void main(){ vec4 c = texture(sTD2DInputs[0], vUV.st); float a = c.a;
 vec3 rgb = a > 1e-5 ? c.rgb/a : c.rgb;
 if(uTD==1){
   if(uInv==1) rgb = 1.0 - rgb;
   rgb = (rgb - uN)/max(uW - uN, 1e-4);
   rgb *= uB; rgb = pow(max(rgb, 0.0), vec3(1.0/uG)); rgb = (rgb - 0.5)*uC + 0.5;
 } else {
 rgb = (rgb - uN)/max(uW - uN, 1e-4);
 rgb *= uB; rgb = (rgb - 0.5)*uC + 0.5; rgb = pow(max(rgb, 0.0), vec3(1.0/uG)); }
 if(uS != 1.0 || uH != 0.0){ vec3 hsv = TDRGBToHSV(max(rgb, 0.0)); hsv.x = fract(hsv.x + uH); hsv.y *= uS; rgb = TDHSVToRGB(hsv); }
 if(uInv==1 && uTD==0) rgb = 1.0 - rgb;
 a *= uO;
 fragColor = TDOutputSwizzle(vec4(rgb*a, a)); }"""

    def uniforms(self):
        return {"uB": self.p("brillo"), "uC": self.p("contraste"), "uG": self.p("gamma"), "uS": self.p("saturacion"),
                "uH": self.p("tono"), "uN": self.p("negro"), "uW": self.p("blanco"),
                "uInv": int(bool(self.p("invertir"))), "uO": self.p("opacidad"),
                "uTD": int(self.p("orden") == "td")}
