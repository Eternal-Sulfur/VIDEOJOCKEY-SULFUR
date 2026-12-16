"""SULFUR - top.tinte node (Tint: duotone / tritone)."""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP
from . import paletas


@register
class Tinte(ShaderTOP):
    TYPE, LABEL, CAT = "top.tinte", "Tint", "Filters"
    BASE = "tint"
    ORDER = 112
    HELP = ("Recolors the image by brightness: shadows, midtones and highlights each get a color "
            "(duotone or tritone, the cold monochrome look). Contrast and Balance shape it; Mix blends with the original.")
    INPUTS = [("Input", TOP)]
    PARAMS = [
        P("paleta", "menu", "personalizada", "Palette", options=["personalizada"] + paletas.IDS,
          option_labels=["Custom (colors below)"] + paletas.NOMBRES,
          help="Fills Shadows / Midtones / Highlights from a ready palette."),
        P("modo", "menu", "tritono", "Mode", options=["duotono", "tritono"], option_labels=["Duotone", "Tritone"]),
        P("sombras", "rgb", [0.0, 0.01, 0.04], "Shadows"),
        P("medios", "rgb", [0.12, 0.35, 0.62], "Midtones", enable_if=("modo", ["tritono"])),
        P("luces", "rgb", [0.92, 0.98, 1.0], "Highlights"),
        P("contraste", "float", 1.3, "Contrast", 0, 4), P("balance", "float", 0.5, "Balance", 0.05, 0.95,
                                                          help="Where the midtone color sits (Tritone)."),
        P("mezcla", "float", 1.0, "Mix", 0, 1),
    ]
    SRC = """uniform vec3 uS, uM, uL; uniform float uCon, uBal, uMix; uniform int uModo; out vec4 fragColor;
void main(){
 vec4 c = texture(sTD2DInputs[0], vUV.st);
 vec3 rgb = c.a > 0.0 ? c.rgb/c.a : vec3(0.0);
 float y = clamp((dot(rgb, vec3(0.2126, 0.7152, 0.0722)) - 0.5)*uCon + 0.5, 0.0, 1.0);
 vec3 t = uModo == 0 ? mix(uS, uL, y)
        : (y < uBal ? mix(uS, uM, y/uBal) : mix(uM, uL, (y - uBal)/(1.0 - uBal)));
 fragColor = TDOutputSwizzle(vec4(mix(rgb, t, uMix)*c.a, c.a)); }"""

    def on_param_change(self, name):
        super().on_param_change(name)
        pid = self.vals.get("paleta")
        if name == "paleta" and pid != "personalizada":
            cl = paletas.claves(pid)
            self.vals["modo"] = "tritono"
            self.vals["sombras"] = paletas.muestra(cl, 0.0)[:3]
            self.vals["medios"] = paletas.muestra(cl, float(self.vals.get("balance", 0.5)))[:3]
            self.vals["luces"] = paletas.muestra(cl, 1.0)[:3]
        elif name in ("sombras", "medios", "luces") and pid != "personalizada":
            cl = paletas.claves(pid)
            ref = {"sombras": paletas.muestra(cl, 0.0)[:3], "luces": paletas.muestra(cl, 1.0)[:3],
                   "medios": paletas.muestra(cl, float(self.vals.get("balance", 0.5)))[:3]}[name]
            if any(abs(float(a) - float(b)) > 1e-4 for a, b in zip(self.vals[name], ref)):
                self.vals["paleta"] = "personalizada"

    def uniforms(self):
        return {"uS": tuple(self.p("sombras")), "uM": tuple(self.p("medios")), "uL": tuple(self.p("luces")),
                "uCon": self.p("contraste"), "uBal": self.p("balance"), "uMix": self.p("mezcla"),
                "uModo": self.pi("modo")}
