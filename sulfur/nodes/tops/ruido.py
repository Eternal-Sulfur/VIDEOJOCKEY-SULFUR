"""SULFUR - top.ruido node."""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP


@register
class Ruido(ShaderTOP):
    TYPE, LABEL, CAT = "top.ruido", "Noise", "Generators"
    BASE = "noise"
    ORDER = 30
    RES_DEFECTO = (256, 256)     # como el Noise TOP de TD; súbela en la página Common si la necesitas nítida
    HELP = ("Animated fractal simplex noise. Starts at 256x256 like TouchDesigner (it is smooth, so it scales "
            "up well); raise it on the Common page. Color computes it three times: about 3x slower. "
            "With an input, like TD, the input's RGB is the XYZ position where each pixel samples the noise "
            "(a UV grid in, a smooth warp out: the base of point clouds).")
    INPUTS = [("Coordinates (optional)", TOP)]
    PARAMS = [
        P("escala", "float", 3.0, "Scale", 0.1, 30), P("octavas", "int", 4, "Octaves", 1, 8),
        P("rugosidad", "float", 0.5, "Roughness", 0, 1), P("velocidad", "float", 0.2, "Speed", 0, 3),
        P("amplitud", "float", 1.0, "Amplitude", 0, 3), P("offset", "float", 0.5, "Offset", -1, 2),
        P("desplazar", "xy", [0, 0], "Offset"), P("semilla", "float", 0.0, "Seed", 0, 100),
        P("color", "bool", False, "Color"),
        P("desplazar_z", "float", 0.0, "Offset Z", -10, 10, help="With an input connected: moves through the noise in depth (like TD's Translate Z)."),
        P("tipo", "menu", "simplex3d", "Type", options=["simplex3d", "2d"],
          option_labels=["Simplex 3D", "2D (about 2x faster, like TD's Perlin 2D)"],
          help="2D: the noise does not change in depth; Speed then slides it sideways."),
        P("espaciado", "float", 2.03, "Harmonic Spread", 1.1, 10,
          help="How much finer each octave is than the one before, like TD's Harmonic Spread. "
               "High values (around 6) with low Roughness give hairy, fibrous detail."),
        P("azul", "bool", True, "Compute blue (Color)", enable_if=("color", [True]),
          help="Off: skips the blue noise (a third faster) when something else replaces that channel."),
    ]
    SRC = """uniform float uEsc, uVel, uAmp, uOff, uOct, uRug, uSem; uniform int uColor; uniform vec2 uDesp;
out vec4 fragColor;
float fbm(vec3 p){ float s=0.0, a=1.0, n=0.0; for(int i=0;i<8;i++){ if(float(i)>=uOct) break;
  s += a*TDSimplexNoise(p); n += a; a *= uRug; p = p*2.03 + 1.7; } return s/max(n,1e-4); }
void main(){ vec2 uv = vUV.st; uv.x *= uTDOutputInfo.res.z/uTDOutputInfo.res.w;
 vec3 p = vec3((uv+uDesp)*uEsc, uTDTime*uVel + uSem*17.13);
 vec3 v;
 if(uColor==1) v = vec3(fbm(p), fbm(p+vec3(31.7,11.1,0.0)), fbm(p+vec3(-7.3,47.3,0.0)));
 else v = vec3(fbm(p));
 v = v*0.5*uAmp + uOff;
 fragColor = TDOutputSwizzle(vec4(v, 1.0)); }"""
    # versión completa: entrada de coordenadas, tipo 2D, Harmonic Spread, Offset Z y sin azul. Si no se usa
    # ninguna de esas opciones se usa SRC tal cual, para que los proyectos de antes den la misma imagen.
    SRC_ENTRADA = """uniform float uEsc, uVel, uAmp, uOff, uOct, uRug, uSem, uDespZ, uEsp;
uniform int uColor, uEntrada, uDos, uAzul; uniform vec2 uDesp;
out vec4 fragColor;
float fbm(vec3 p){ float s=0.0, a=1.0, n=0.0; for(int i=0;i<10;i++){ if(float(i)>=uOct) break;
  s += a*TDSimplexNoise(p); n += a; a *= uRug; p = p*uEsp + 1.7; } return s/max(n,1e-4); }
float fbm2(vec2 p){ float s=0.0, a=1.0, n=0.0; for(int i=0;i<10;i++){ if(float(i)>=uOct) break;
  s += a*TDSimplexNoise(p); n += a; a *= uRug; p = p*uEsp + 1.7; } return s/max(n,1e-4); }
float ruido(vec3 p){ return uDos==1 ? fbm2(p.xy) : fbm(p); }
void main(){ vec2 uv = vUV.st; uv.x *= uTDOutputInfo.res.z/uTDOutputInfo.res.w;
 vec3 p;
 if(uEntrada==1){ vec3 q = texture(sTD2DInputs[0], vUV.st).rgb;
   p = vec3((q.xy+uDesp)*uEsc, (q.z+uDespZ)*uEsc); }
 else p = vec3((uv+uDesp)*uEsc, uDespZ);
 if(uDos==1) p.xy += vec2(0.83, 0.56)*uTDTime*uVel + vec2(uSem*17.13, uSem*7.31);
 else p.z += uTDTime*uVel + uSem*17.13;
 vec3 v;
 if(uColor==1) v = vec3(ruido(p), ruido(p+vec3(31.7,11.1,0.0)), uAzul==1 ? ruido(p+vec3(-7.3,47.3,0.0)) : 0.0);
 else v = vec3(ruido(p));
 v = v*0.5*uAmp + uOff;
 fragColor = TDOutputSwizzle(vec4(v, 1.0)); }"""

    def cook(self):
        extra = (self.inp(0) is not None or self.p("tipo") != "simplex3d" or abs(self.p("espaciado") - 2.03) > 1e-6
                 or self.p("desplazar_z") != 0 or not self.p("azul"))
        if extra:
            self.SRC = self.SRC_ENTRADA      # solo en esta instancia
        else:
            self.__dict__.pop("SRC", None)
        super().cook()

    def uniforms(self):
        return {"uEsc": self.p("escala"), "uVel": self.p("velocidad"), "uAmp": self.p("amplitud"),
                "uOff": self.p("offset"), "uOct": float(self.p("octavas")), "uRug": self.p("rugosidad"),
                "uSem": self.p("semilla"), "uColor": int(bool(self.p("color"))), "uDesp": tuple(self.p("desplazar")),
                "uDespZ": self.p("desplazar_z"), "uEntrada": int(self.inp(0) is not None),
                "uEsp": self.p("espaciado"), "uDos": int(self.p("tipo") == "2d"), "uAzul": int(bool(self.p("azul")))}
