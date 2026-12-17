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
    # con entrada: el mismo ruido, muestreado donde dicen los colores de la entrada (sin entrada se usa SRC
    # tal cual, para que los proyectos de antes den exactamente la misma imagen)
    SRC_ENTRADA = """uniform float uEsc, uVel, uAmp, uOff, uOct, uRug, uSem, uDespZ; uniform int uColor, uEntrada; uniform vec2 uDesp;
out vec4 fragColor;
float fbm(vec3 p){ float s=0.0, a=1.0, n=0.0; for(int i=0;i<8;i++){ if(float(i)>=uOct) break;
  s += a*TDSimplexNoise(p); n += a; a *= uRug; p = p*2.03 + 1.7; } return s/max(n,1e-4); }
void main(){ vec2 uv = vUV.st; uv.x *= uTDOutputInfo.res.z/uTDOutputInfo.res.w;
 vec3 p = vec3((uv+uDesp)*uEsc, uTDTime*uVel + uSem*17.13);
 p.z += uDespZ;
 if(uEntrada==1){ vec3 q = texture(sTD2DInputs[0], vUV.st).rgb;
   p = vec3((q.xy+uDesp)*uEsc, (q.z+uDespZ)*uEsc + uTDTime*uVel + uSem*17.13); }
 vec3 v;
 if(uColor==1) v = vec3(fbm(p), fbm(p+vec3(31.7,11.1,0.0)), fbm(p+vec3(-7.3,47.3,0.0)));
 else v = vec3(fbm(p));
 v = v*0.5*uAmp + uOff;
 fragColor = TDOutputSwizzle(vec4(v, 1.0)); }"""

    def cook(self):
        if self.inp(0) is not None:
            self.SRC = self.SRC_ENTRADA      # solo en esta instancia
        else:
            self.__dict__.pop("SRC", None)
        super().cook()

    def uniforms(self):
        return {"uEsc": self.p("escala"), "uVel": self.p("velocidad"), "uAmp": self.p("amplitud"),
                "uOff": self.p("offset"), "uOct": float(self.p("octavas")), "uRug": self.p("rugosidad"),
                "uSem": self.p("semilla"), "uColor": int(bool(self.p("color"))), "uDesp": tuple(self.p("desplazar")),
                "uDespZ": self.p("desplazar_z"), "uEntrada": int(self.inp(0) is not None)}
