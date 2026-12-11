"""SULFUR - top.ruido node."""
from ...engine.core import P, register
from ._base import ShaderTOP


@register
class Ruido(ShaderTOP):
    TYPE, LABEL, CAT = "top.ruido", "Noise", "Generators"
    BASE = "noise"
    ORDER = 30
    RES_DEFECTO = (256, 256)     # como el Noise TOP de TD; súbela en la página Common si la necesitas nítida
    HELP = ("Animated fractal simplex noise. Starts at 256x256 like TouchDesigner (it is smooth, so it scales "
            "up well); raise it on the Common page. Color computes it three times: about 3x slower.")
    PARAMS = [
        P("escala", "float", 3.0, "Scale", 0.1, 30), P("octavas", "int", 4, "Octaves", 1, 8),
        P("rugosidad", "float", 0.5, "Roughness", 0, 1), P("velocidad", "float", 0.2, "Speed", 0, 3),
        P("amplitud", "float", 1.0, "Amplitude", 0, 3), P("offset", "float", 0.5, "Offset", -1, 2),
        P("desplazar", "xy", [0, 0], "Offset"), P("semilla", "float", 0.0, "Seed", 0, 100),
        P("color", "bool", False, "Color"),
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

    def uniforms(self):
        return {"uEsc": self.p("escala"), "uVel": self.p("velocidad"), "uAmp": self.p("amplitud"),
                "uOff": self.p("offset"), "uOct": float(self.p("octavas")), "uRug": self.p("rugosidad"),
                "uSem": self.p("semilla"), "uColor": int(bool(self.p("color"))), "uDesp": tuple(self.p("desplazar"))}
