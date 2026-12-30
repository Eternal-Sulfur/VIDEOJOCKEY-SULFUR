"""SULFUR - top.rampa node (Ramp, like TD's Ramp TOP with its keys table)."""
from ...engine.core import P, register
from ._base import ShaderTOP
from . import paletas

OPC_PALETA = ["personalizada"] + paletas.IDS
ETQ_PALETA = ["Custom (edit the keys)"] + paletas.NOMBRES


@register
class Rampa(ShaderTOP):
    TYPE, LABEL, CAT = "top.rampa", "Ramp", "Generators"
    BASE = "ramp"
    ORDER = 20
    HELP = ("Gradient with as many color keys as you want, like TD's Ramp. Pick a ready palette or edit the bar: "
            "click it to add a key, drag a key to move it, right-click a key to delete it. "
            "Connect it to a Lookup to color an image with it.")
    PARAMS = [
        P("paleta", "menu", "blanco_negro", "Palette", options=OPC_PALETA, option_labels=ETQ_PALETA,
          help="Ready palettes. Choosing one replaces the keys; editing the keys switches to Custom."),
        P("claves", "rampa", paletas.claves("blanco_negro"), "Keys"),
        P("interp", "menu", "lineal", "Interpolation", options=["lineal", "suave", "escalones"],
          option_labels=["Linear", "Smooth", "Step (TD 'Interpolate Notches' off)"]),
        P("tipo", "menu", "lineal", "Type", options=["lineal", "radial", "circular"],
          option_labels=["Linear", "Radial", "Circular"]),
        P("angulo", "float", 90.0, "Angle", -180, 180, enable_if=("tipo", ["lineal"]),
          help="90 = bottom to top, 0 = left to right."),
        P("centro", "xy", [0.5, 0.5], "Center"),
        P("repetir", "float", 1.0, "Repeat", 1, 10), P("fase", "float", 0.0, "Phase", -1, 1),
        P("extender", "menu", "auto", "Extend", options=["auto", "repetir", "espejo", "sostener"],
          option_labels=["auto (repeat if Repeat/Phase are used)", "repeat", "mirror", "hold"],
          help="What happens past the ends of the ramp, like TD's Extend Left/Right. TD period P = Repeat 1/P."),
    ]
    SRC = paletas.GLSL + """uniform int uTipo, uExt; uniform vec2 uCentro; uniform float uFase, uRep, uAng;
out vec4 fragColor;
void main(){ vec2 uv = vUV.st; float asp = uTDOutputInfo.res.z/uTDOutputInfo.res.w;
 vec2 p = uv-uCentro; p.x *= asp; float k;
 if(uTipo==0){ float a = radians(uAng); k = dot(uv-0.5, vec2(cos(a), sin(a)))+0.5; }
 else if(uTipo==1){ k = length(p)*2.0; }
 else { k = atan(p.y, p.x)/6.2831853+0.5; }
 k = k*uRep + uFase;
 if(uExt==0) k = (uRep > 1.0 || uFase != 0.0) ? fract(k) : clamp(k, 0.0, 1.0);
 else if(uExt==1) k = fract(k);
 else if(uExt==2) k = 1.0 - abs(fract(k*0.5)*2.0 - 1.0);
 else k = clamp(k, 0.0, 1.0);
 vec4 c = rampa(k);
 fragColor = TDOutputSwizzle(vec4(c.rgb*c.a, c.a)); }"""

    def on_param_change(self, name):
        super().on_param_change(name)
        if name == "paleta" and self.vals.get("paleta") != "personalizada":
            self.vals["claves"] = paletas.claves(self.vals["paleta"])
        elif name == "claves" and self.vals.get("paleta") != "personalizada":
            # solo si de verdad se editaron (al cargar un proyecto también se avisa de cada parámetro)
            if paletas.ordenar(self.vals["claves"]) != paletas.ordenar(paletas.claves(self.vals["paleta"])):
                self.vals["paleta"] = "personalizada"

    def on_load(self, params):
        super().on_load(params)
        if "claves" not in params and ("a" in params or "b" in params):
            a = list(params.get("a", [0, 0, 0, 1]))
            b = list(params.get("b", [1, 1, 1, 1]))
            self.vals["claves"] = [[0.0] + a, [1.0] + b]       # Ramp viejo de dos colores
            self.vals["paleta"] = "personalizada"

    def uniforms(self):
        u = paletas.uniforms(self.p("claves"), ["lineal", "suave", "escalones"].index(self.p("interp")))
        u.update({"uTipo": self.pi("tipo"), "uCentro": tuple(self.p("centro")), "uFase": self.p("fase"),
                  "uRep": self.p("repetir"), "uAng": self.p("angulo"), "uExt": self.pi("extender")})
        return u
