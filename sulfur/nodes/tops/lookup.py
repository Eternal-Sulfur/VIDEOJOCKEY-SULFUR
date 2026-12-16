"""SULFUR - top.lookup node (Lookup, like TD's Lookup TOP)."""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP
from . import paletas

OPC = ["dos_colores"] + paletas.IDS
ETQ = ["Two colors (below)"] + paletas.NOMBRES


@register
class Lookup(ShaderTOP):
    TYPE, LABEL, CAT = "top.lookup", "Lookup", "Filters"
    BASE = "lookup"
    ORDER = 190
    HELP = ("Colors the image by its brightness. Uses the Ramp connected to the 2nd input (like TD); "
            "with nothing connected, uses the chosen Palette, or the two colors.")
    INPUTS = [("Input", TOP), ("Ramp (optional)", TOP)]
    PARAMS = [P("paleta", "menu", "dos_colores", "Palette (no Ramp connected)", options=OPC, option_labels=ETQ),
              P("canal", "menu", "luma", "Index channel", options=["luma", "rgb"],
                option_labels=["Luminance", "RGB independent (TD)"],
                help="Luminance: one color per brightness. RGB independent: red looks up the ramp's red, etc."),
              P("oscuro", "rgb", [0.05, 0.0, 0.2], "Dark color", enable_if=("paleta", ["dos_colores"])),
              P("claro", "rgb", [1.0, 0.8, 0.3], "Light color", enable_if=("paleta", ["dos_colores"])),
              P("contraste", "float", 1.0, "Contrast", 0, 4), P("desplazar", "float", 0.0, "Offset", -1, 1)]
    SRC = paletas.GLSL + """uniform vec3 uA, uB; uniform float uC, uD; uniform int uFuente, uCanal; out vec4 fragColor;
vec4 tabla(float l){
 if(uFuente == 2) return texture(sTD2DInputs[1], vec2(l, 0.5));
 if(uFuente == 1) return rampa(l);
 return vec4(mix(uA, uB, l), 1.0); }
float aj(float v){ return clamp((v - 0.5)*uC + 0.5 + uD, 0.0, 1.0); }
void main(){ vec4 c = texture(sTD2DInputs[0], vUV.st); vec3 rgb = c.a > 1e-5 ? c.rgb/c.a : c.rgb;
 vec3 o;
 if(uCanal == 1) o = vec3(tabla(aj(rgb.r)).r, tabla(aj(rgb.g)).g, tabla(aj(rgb.b)).b);
 else o = tabla(aj(sf_luma(rgb))).rgb;
 fragColor = TDOutputSwizzle(vec4(o*c.a, c.a)); }"""

    def uniforms(self):
        fuente = 2 if self.inp(1) is not None else (0 if self.p("paleta") == "dos_colores" else 1)
        u = paletas.uniforms(paletas.claves(self.p("paleta")) if fuente == 1 else paletas.claves("blanco_negro"))
        u.update({"uA": tuple(self.p("oscuro")), "uB": tuple(self.p("claro")), "uC": self.p("contraste"),
                  "uD": self.p("desplazar"), "uFuente": fuente, "uCanal": self.pi("canal")})
        return u
