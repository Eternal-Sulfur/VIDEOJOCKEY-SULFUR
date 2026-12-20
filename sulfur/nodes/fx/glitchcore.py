"""SULFUR - fx.glitchcore: glitchcore look made from the image's own colors.

Crushed contrast and per-channel posterize (the picture's own colors pushed to their pure primaries, black
and white), vertical drips that melt the bright parts downward, thin vertical data lines, RGB fringes on the
edges, a few slices that jump sideways and pixel scatter. No palette is laid on top: every color comes from
the input.
"""
import math

from ...engine.core import P, register
from ._base import FXBase


@register
class Glitchcore(FXBase):
    TYPE, LABEL = "fx.glitchcore", "Glitchcore"
    BASE = "glitchcore"
    ORDER = 600
    HELP = ("Glitchcore from the image's own colors (nothing is laid on top): Crush and Levels push each color "
            "channel to its extremes (black, white and the picture's pure primaries), Melt drips the bright "
            "parts downward in vertical streaks, Data Lines add thin vertical corruption lines, Edge Split puts "
            "RGB fringes on the edges, Slices jump sideways and Scatter sprays stray pixels. The pattern changes "
            "at Rate (per second, or per beat with Sync = BPM). Amount scales everything at once.")
    KNOBS = ["cantidad", "contraste", "niveles", "color", "derretir", "largo", "rayas", "split", "rebanadas",
             "chispas", "velocidad", "semilla", "mezcla"]
    PARAMS = [
        P("cantidad", "float", 0.8, "Amount", 0, 1, help="Overall strength of every part of the effect."),
        P("contraste", "float", 0.6, "Crush", 0, 1,
          help="Crushes the blacks and blows the whites, then posterizes each channel (0 = untouched colors)."),
        P("niveles", "int", 3, "Levels", 2, 16,
          help="Levels per color channel when posterizing: 2 = only black, white and pure primaries."),
        P("color", "float", 0.35, "Color", 0, 1, help="Saturates the image's own colors before crushing them."),
        P("derretir", "float", 0.5, "Melt", 0, 1, help="How many columns drip downward (vertical streaks)."),
        P("largo", "float", 240.0, "Drip Length", 4, 1000, help="Longest drip, in pixels."),
        P("rayas", "float", 0.35, "Data Lines", 0, 1,
          help="Thin vertical lines that stretch one pixel's color, like corrupted video data."),
        P("split", "float", 0.4, "Edge Split", 0, 1, help="RGB fringes on the edges (red one way, blue the other)."),
        P("rebanadas", "float", 0.2, "Slices", 0, 1, help="Thin horizontal bands that jump sideways."),
        P("chispas", "float", 0.15, "Scatter", 0, 1, help="Stray pixels copied from nearby (digital speckle)."),
        P("velocidad", "float", 8.0, "Rate", 0, 30,
          help="How often the glitch pattern changes: times per second (Sync = Free) or per beat (Sync = BPM). "
               "0 = frozen."),
        P("ritmo", "menu", "libre", "Sync", options=["libre", "bpm"], option_labels=["Free (Hz)", "BPM (beats)"]),
        P("semilla", "float", 0.0, "Seed", 0, 100, help="Another random pattern."),
    ]
    SRC = """uniform float uAmt, uCrush, uNiv, uColor, uMelt, uLargo, uRayas, uSplit, uReb, uChispas, uPaso, uSem, uT;
out vec4 fragColor;
float h11(float x){ return fract(sin(x*127.1 + uSem*13.7)*43758.5453); }
float h21(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7)) + uSem*13.7)*43758.5453); }
vec4 fuente(vec2 uv){ return texture(sTD2DInputs[0], uv); }
float luma(vec3 c){ return dot(c, vec3(0.299, 0.587, 0.114)); }
vec3 despremult(vec4 c){ return c.a > 1e-4 ? c.rgb / c.a : vec3(0.0); }
void main(){
 vec2 res = uTDOutputInfo.res.zw;
 vec2 ipx = uTDOutputInfo.res.xy;
 vec2 uv = vUV.st;
 float paso = uPaso;
 // 1) slices: thin bands that jump sideways
 float nb = mix(18.0, 110.0, h11(paso*0.37 + 1.3));
 float banda = floor(uv.y*nb);
 if(h21(vec2(banda, paso)) < uReb*uAmt*0.5)
   uv.x += (h21(vec2(banda + 7.1, paso)) - 0.5)*0.14*uAmt;
 // 2) scatter: some pixels copy a nearby pixel
 vec2 px = floor(vUV.st*res);
 if(h21(px + paso*0.731) < uChispas*uAmt*0.35)
   uv += (vec2(h21(px + 3.1 + paso), h21(px + 9.7 + paso)) - 0.5)*40.0*ipx;
 // 3) melt: some columns (3 px wide) take the brightest pixel a stretch above them: bright parts drip down
 float col = floor(uv.x*res.x/3.0);
 float lento = floor(paso*0.25);
 float zona = smoothstep(-0.3, 0.5, TDSimplexNoise(vec2(uv.x*2.3 + uSem*0.31, lento*0.21)));
 float r = h21(vec2(col, lento));
 float r2 = h21(vec2(col + 17.0, lento));
 float on = step(r, uMelt*uAmt*(0.3 + 0.7*zona));
 float largo = on*uLargo*(0.2 + 0.8*r2*r2)*(0.45 + 0.55*fract(uT*0.25 + r2*3.7))*ipx.y;
 vec2 uvm = uv;
 if(largo > ipx.y){
   float mejor = -1.0;
   float j = h21(px + 0.37);
   for(int k = 0; k < 16; k++){
     vec2 q = vec2(uv.x, uv.y + largo*(float(k) + j)/16.0);
     float l = luma(despremult(fuente(q)))*(1.0 - 0.25*float(k)/16.0);
     if(l > mejor){ mejor = l; uvm = q; }
   }
 }
 // 4) data lines: a thin column stretches one pixel's color over a stretch of the image
 float lc = floor(vUV.s*res.x);
 float dens = uRayas*uAmt*smoothstep(-0.4, 0.6, TDSimplexNoise(vec2(vUV.s*5.0 + uSem, paso*0.17)));
 if(h21(vec2(lc, paso)) < dens*0.45){
   float y0 = h21(vec2(lc + 3.3, paso));
   float alto = 0.15 + 0.85*h21(vec2(lc + 5.9, paso));
   if(abs(vUV.t - y0) < alto*0.5) uvm = vec2(uvm.x, y0);
 }
 // 5) RGB fringes (red one way, blue the other), grown a little at the edges
 float d = uSplit*uAmt*(2.0 + 10.0*h11(paso*0.53 + 2.0))*ipx.x;
 vec4 cg = fuente(uvm);
 float rr = despremult(fuente(uvm + vec2(d, 0.0))).r;
 float bb = despremult(fuente(uvm - vec2(d, 0.0))).b;
 vec3 c = vec3(rr, despremult(cg).g, bb);
 // 6) the image's own colors: saturate, crush, posterize each channel
 float l = luma(c);
 c = max(mix(vec3(l), c, 1.0 + 1.8*uColor*uAmt), 0.0);
 float k = uCrush*uAmt;
 float lo = 0.33*k, hi = 1.0 - 0.28*k;
 c = clamp((c - lo)/max(hi - lo, 1e-3), 0.0, 1.0);
 float n = max(uNiv - 1.0, 1.0);
 c = mix(c, floor(c*n + 0.5)/n, min(1.0, k*1.4));
 float a = cg.a;
 fragColor = TDOutputSwizzle(vec4(c*a, a));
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
        return {"uAmt": self.p("cantidad"), "uCrush": self.p("contraste"), "uNiv": float(self.p("niveles")),
                "uColor": self.p("color"), "uMelt": self.p("derretir"), "uLargo": self.p("largo"),
                "uRayas": self.p("rayas"), "uSplit": self.p("split"), "uReb": self.p("rebanadas"),
                "uChispas": self.p("chispas"), "uPaso": float(paso % 9973), "uSem": self.p("semilla"),
                "uT": g.t}
