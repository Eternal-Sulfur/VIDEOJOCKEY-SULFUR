"""SULFUR - fx.glitchcore: glitchcore look (neon posterized colors, RGB split, slices, blocks, stripes)."""
import math

from ...engine.core import P, register
from ._base import FXBase


@register
class Glitchcore(FXBase):
    TYPE, LABEL = "fx.glitchcore", "Glitchcore"
    BASE = "glitchcore"
    ORDER = 600
    HELP = ("Glitchcore look: the image is turned into saturated neon colors by brightness (the dark lines of a "
            "drawing stay black), with RGB split, sliced bands that jump sideways, datamosh blocks, colored line "
            "stripes, ordered dithering and scanlines. The glitch pattern changes at Rate (per second, or per "
            "beat with Sync = BPM). Amount scales everything at once.")
    KNOBS = ["cantidad", "neon", "niveles", "caos", "ciclo", "split", "rebanadas", "tam_rebanada", "bloques",
             "tam_bloque", "franjas", "dither", "lineas", "velocidad", "semilla", "mezcla"]
    PARAMS = [
        P("cantidad", "float", 0.7, "Amount", 0, 1, help="Overall glitch strength (slices, blocks, stripes, split)."),
        P("neon", "float", 0.85, "Neon", 0, 1, help="How much the colors are replaced by the neon palette."),
        P("niveles", "int", 5, "Colors", 2, 12, help="Brightness levels mapped to neon colors (posterize)."),
        P("caos", "float", 0.6, "Rainbow", 0, 1,
          help="Color changes from place to place (patches of different neon colors), not only by brightness."),
        P("ciclo", "float", 0.15, "Hue Cycle", -2, 2, help="How fast the neon palette rotates (turns per second)."),
        P("split", "float", 0.4, "RGB Split", 0, 1),
        P("rebanadas", "float", 0.35, "Slices", 0, 1, help="How many horizontal bands jump sideways."),
        P("tam_rebanada", "float", 24.0, "Slice Size", 2, 200, help="Height of the bands, in pixels."),
        P("bloques", "float", 0.3, "Blocks", 0, 1, help="Datamosh blocks copied from somewhere else."),
        P("tam_bloque", "float", 32.0, "Block Size", 4, 160, help="Block size in pixels."),
        P("franjas", "float", 0.3, "Stripes", 0, 1, help="Groups of lines with rotated, inverted or neon colors."),
        P("dither", "float", 0.25, "Dither", 0, 1, help="Ordered dithering: fewer levels per color, 4x4 pattern."),
        P("lineas", "float", 0.3, "Scanlines", 0, 1),
        P("velocidad", "float", 8.0, "Rate", 0, 30,
          help="How often the glitch pattern changes: times per second (Sync = Free) or per beat (Sync = BPM). "
               "0 = frozen."),
        P("ritmo", "menu", "libre", "Sync", options=["libre", "bpm"], option_labels=["Free (Hz)", "BPM (beats)"]),
        P("semilla", "float", 0.0, "Seed", 0, 100, help="Another random pattern."),
    ]
    SRC = """uniform float uAmt, uNeon, uNiv, uCaos, uCiclo, uSplit, uReb, uTamReb, uBloq, uTamBloq, uFranjas, uDither,
 uLineas, uPaso, uSem, uT;
out vec4 fragColor;
float h11(float x){ return fract(sin(x*127.1 + uSem*13.7)*43758.5453); }
float h21(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7)) + uSem*13.7)*43758.5453); }
vec3 hsv(float h, float s, float v){ vec3 k = clamp(abs(fract(h + vec3(0.0, 2.0/3.0, 1.0/3.0))*6.0 - 3.0) - 1.0, 0.0, 1.0);
 return v*mix(vec3(1.0), k, s); }
float bayer4(vec2 p){ ivec2 q = ivec2(mod(p, 4.0)); int i = q.x + q.y*4;
 float m[16] = float[](0.,8.,2.,10.,12.,4.,14.,6.,3.,11.,1.,9.,15.,7.,13.,5.); return (m[i] + 0.5)/16.0; }
void main(){
 vec2 res = uTDOutputInfo.res.zw;
 vec2 uv = vUV.st; vec2 px = floor(uv*res);
 float paso = uPaso;
 // rebanadas: bandas horizontales que saltan de lado
 float nb = max(2.0, res.y / max(1.0, uTamReb));
 float banda = floor(uv.y*nb);
 float corr = 0.0;
 if(h21(vec2(banda, paso)) < uReb*uAmt) corr = (h21(vec2(banda + 7.1, paso)) - 0.5)*0.35*uAmt;
 uv.x += corr;
 // bloques datamosh: la celda se copia de otro lado
 vec2 cel = floor(px / max(4.0, uTamBloq));
 bool bloque = h21(cel + paso*1.37) < uBloq*uAmt*0.5;
 if(bloque) uv += (vec2(h21(cel + 3.3 + paso), h21(cel + 9.1 + paso)) - 0.5)*0.25;
 // separación RGB, más fuerte en las bandas corridas
 float sp = uSplit*uAmt*0.02*(1.0 + 40.0*abs(corr));
 vec4 base = texture(sTD2DInputs[0], uv);
 vec3 c = vec3(texture(sTD2DInputs[0], uv + vec2(sp, 0.0)).r, base.g, texture(sTD2DInputs[0], uv - vec2(sp, 0.0)).b);
 float a = max(base.a, 1e-5);
 vec3 un = clamp(c / a, 0.0, 1.0);
 float L = dot(un, vec3(0.299, 0.587, 0.114));
 // neón: brillo posterizado -> paleta saturada que gira con el tiempo
 float niv = max(2.0, uNiv);
 float q = floor(clamp(L + (bayer4(px) - 0.5)*uDither/niv, 0.0, 1.0)*(niv - 0.001))/(niv - 1.0);
 // manchas de arcoíris: el tono cambia por zonas (ruido suave) y salta a primarios puros (RGB CMY)
 float zona = TDSimplexNoise(vec3(vUV.st*vec2(2.2, 3.4), uT*0.12 + uSem*0.37 + floor(paso*0.125)*0.5));
 float hue = q*0.618 + zona*0.9*uCaos + uT*uCiclo + h11(banda*0.1 + floor(paso*0.25))*0.15*uAmt;
 hue = floor(fract(hue)*6.0 + 0.5)/6.0;
 vec3 neon = hsv(hue, 1.0, 1.0)*smoothstep(0.04, 0.22, L);
 neon = mix(neon, vec3(1.0), smoothstep(0.82, 0.97, L)*0.85);
 vec3 col = mix(un, neon, uNeon);
 // franjas de líneas con el color rotado, invertido o neón
 float alto = 2.0 + floor(h11(paso)*3.0);
 float g = floor(px.y/alto);
 if(h21(vec2(floor(banda*0.5), paso + 2.0)) < 0.45 && h21(vec2(g*0.37, paso)) < uFranjas*uAmt*1.2){
   float tipo = h21(vec2(g, paso + 5.0));
   if(tipo < 0.33) col = col.brg;
   else if(tipo < 0.66) col = vec3(1.0) - col;
   else col = hsv(fract(hue + 0.5), 1.0, 1.0)*step(0.15, L);
 }
 if(bloque){ if(h21(cel + paso + 0.7) < 0.5) col = col.gbr; else col = floor(col*2.0 + 0.5)/2.0; }
 // dithering de color: pocos niveles por canal con patrón 4x4
 if(uDither > 0.0){ float lv = mix(64.0, 3.0, uDither); col = floor(col*lv + (bayer4(px) - 0.5)*uDither + 0.5)/lv; }
 col *= 1.0 - uLineas*0.35*step(0.5, fract(px.y*0.5));
 fragColor = TDOutputSwizzle(vec4(clamp(col, 0.0, 1.0)*base.a, base.a));
}"""

    def uniforms(self):
        g = self.graph
        v = max(0.0, float(self.p("velocidad")))
        if v <= 0:
            paso = 0.0
        elif self.p("ritmo") == "bpm":
            paso = math.floor(g.beat * v)
        else:
            paso = math.floor(g.t * v)
        return {"uAmt": self.p("cantidad"), "uNeon": self.p("neon"), "uNiv": float(self.p("niveles")),
                "uCaos": self.p("caos"),
                "uCiclo": self.p("ciclo"), "uSplit": self.p("split"), "uReb": self.p("rebanadas"),
                "uTamReb": self.p("tam_rebanada"), "uBloq": self.p("bloques"), "uTamBloq": self.p("tam_bloque"),
                "uFranjas": self.p("franjas"), "uDither": self.p("dither"), "uLineas": self.p("lineas"),
                "uPaso": float(paso % 9973), "uSem": self.p("semilla"), "uT": g.t}
