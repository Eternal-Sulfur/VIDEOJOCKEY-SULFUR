"""SULFUR - top.rectangulo node (Rectangle, like TD's Rectangle TOP)."""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP


@register
class Rectangulo(ShaderTOP):
    TYPE, LABEL, CAT = "top.rectangulo", "Rectangle", "Generators"
    BASE = "rectangle"
    ORDER = 45
    HELP = ("A rectangle with fill and/or a border line (frames, windows, bars). Size and center are fractions "
            "of the image; border width and softness are in pixels (at 1080 high). Optional input: drawn over it.")
    INPUTS = [("Input (optional)", TOP)]
    PARAMS = [
        P("tamano", "xy", [0.5, 0.5], "Size", 0, 1), P("centro", "xy", [0.5, 0.5], "Center", 0, 1),
        P("rotar", "float", 0.0, "Rotate", -180, 180),
        P("relleno", "bool", True, "Fill"), P("color", "rgba", [1, 1, 1, 1], "Fill color"),
        P("borde", "float", 0.0, "Border width (px)", 0, 50),
        P("color_borde", "rgba", [1, 1, 1, 1], "Border color"),
        P("suave", "float", 1.0, "Softness (px)", 0, 50),
        P("redondeo", "float", 0.0, "Corner radius (px)", 0, 300),
    ]
    SRC = """uniform vec2 uTam, uCen; uniform float uRot, uBorde, uSuave, uRad; uniform int uRelleno;
uniform vec4 uColor, uColorB; out vec4 fragColor;
void main(){
 vec2 res = uTDOutputInfo.res.zw; float px = res.y/1080.0;
 vec2 p = (vUV.st - uCen)*res;                       // pixels
 float a = -radians(uRot); p = mat2(cos(a), sin(a), -sin(a), cos(a))*p;
 vec2 b = 0.5*uTam*res;
 float r = min(uRad*px, min(b.x, b.y));
 vec2 q = abs(p) - b + r;
 float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;   // signed distance, pixels
 float s = max(uSuave*px, 0.75);
 vec4 c = vec4(0.0);
 if(uRelleno == 1) c = uColor*vec4(vec3(uColor.a), 1.0)*(1.0 - smoothstep(-s*0.5, s*0.5, d));
 if(uBorde > 0.0){
   float w = uBorde*px;
   float k = 1.0 - smoothstep(w*0.5 - s*0.5, w*0.5 + s*0.5, abs(d + w*0.5));
   vec4 cb = vec4(uColorB.rgb*uColorB.a, uColorB.a)*k;
   c = cb + c*(1.0 - cb.a); }
 vec4 fondo = texture(sTD2DInputs[0], vUV.st);
 fragColor = TDOutputSwizzle(c + fondo*(1.0 - c.a)); }"""

    def uniforms(self):
        return {"uTam": tuple(self.p("tamano")), "uCen": tuple(self.p("centro")), "uRot": self.p("rotar"),
                "uBorde": self.p("borde"), "uSuave": self.p("suave"), "uRad": self.p("redondeo"),
                "uRelleno": int(bool(self.p("relleno"))), "uColor": tuple(self.p("color")),
                "uColorB": tuple(self.p("color_borde"))}
