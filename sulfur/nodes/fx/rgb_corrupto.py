"""SULFUR - fx.rgb_corrupto (RGB Corrupt): the colour breaks, the picture stays where it is.

Read frame by frame from the owner's reference (an anime edit made of damaged tape): the light of the picture survives
while its colour jumps to another state every few frames. What happens there, and here:
  a gun is lost     red, green or blue nearly die and the rest burns (that is how a frame turns yellow, red or green)
  bands             the same thing in stripes of many heights, gathered in one zone of the frame, with smeared colour
  crossed channels  each channel computed from the others: black and acid lime, cyan faces
  negative          of everything, or of one or two channels
  hue slip, solarize, difference with an older frame, light turned into hue, few levels
  melted colour     the colour comes off the picture and slides
Then the finish: burnt whites that glow, combed (interlaced) edges, broken dashes, fringes.
WHEN is `_pulso.py` (the same pulse as Glitch); the default is Constant. All sizes are in pixels of a 1080p picture and
everything is hashed from the step and the hit, so a 4K render is the same and exports repeat.
"""
import math

from ...engine.core import P, register
from ...engine.neuronal import GLSL_COMUN
from ._base import FXBase
from ._pulso import PULSO_AUDIO, PULSO_FORMA, PULSO_RITMO, PulsoMixin, pulso_look

G = GLSL_COMUN + """uniform float uE, uK, uS, uU;
float h(float a, float b){ return h21(vec2(a + b*0.0137, uK + b)); }
#define D (uTDOutputInfo.res.zw/uU)
vec3 ycc(vec3 c){ return vec3(luma(c), (c.b - luma(c))*0.564, (c.r - luma(c))*0.713); }
vec3 rgb(vec3 y){ return vec3(y.x + 1.403*y.z, y.x - 0.344*y.y - 0.714*y.z, y.x + 1.773*y.y); }
"""

COPIA_SRC = """out vec4 fragColor; void main(){ fragColor = texture(sTD2DInputs[0], vUV.st); }"""

# the colour as a bad tape keeps it: a long horizontal blur, at a quarter of the width
BAJA_SRC = G + """out vec4 fragColor;
void main(){ vec3 s = vec3(0.0); float w = 0.0;
 for(int i = -6; i <= 6; i++){ float k = exp(-float(i*i)/14.0); s += clamp(despremult(texture(sTD2DInputs[0], vUV.st + vec2(float(i)*7.0/D.x, 0.0))), 0.0, 1.0)*k; w += k; }
 fragColor = vec4(s/w, 1.0); }"""

# input 0 = picture, 1 = smeared colour, 2 = an older frame
COLOR_SRC = G + """
uniform vec3 uPal[5]; uniform vec2 uZona;
uniform float uSalto, uFranja, uAlto, uPierde, uCruza, uFase, uNega, uSolar, uResta, uIris, uNiveles, uMancha, uBloque, uCorre, uPeine, uRaya;
out vec4 fragColor;
vec3 P(vec2 uv){ return clamp(despremult(texture(sTD2DInputs[0], uv)), 0.0, 1.0); }
vec3 gira(vec3 c, float a){ vec3 y = ycc(c); float s = sin(a), k = cos(a); return rgb(vec3(y.x, y.y*k - y.z*s, y.y*s + y.z*k)); }

// a gun is lost: the darks sink, the middle takes the colour of what is left, the lights spill over into the other channels
vec3 canon(vec3 c, vec3 g){
 float m = max(g.r, max(g.g, g.b)), l = luma(c); vec3 b = mix(c, vec3(l), 0.42), k = g/max(m, 0.01);
 vec3 r = b*g*1.22 - 0.13*(1.0 - k)*(1.0 - b);
 float luz = smoothstep(0.42, 1.02, l*0.8 + 0.2*max(c.r, max(c.g, c.b)));
 return r + (0.22 + 0.78*k.gbr*k.r)*luz*luz*0.52*min(m, 1.0) + pow(luz, 6.0)*0.24*min(m, 1.0);
}

// one state of the damage: id picks it, f says how far it goes, forz = how surely a gun is lost (-1 = whole frame)
vec3 rompe(vec3 c, float id, float f, float forz){
 vec3 o = c; float l = luma(c);
 if(h(id, 1.0) < uCruza){ float k = h(id, 2.0); vec3 d = abs(c - c.gbr);                                      // channels made of each other
   c = k < 0.28 ? vec3(d.r*1.5, c.r*1.15, c.g*c.b*1.1) : k < 0.46 ? vec3(c.g*c.b, d.g*1.8, c.r) : k < 0.64 ? c.gbr : k < 0.82 ? c.brg : vec3(c.r, d.b*1.7, c.g*c.g);
   c = clamp((c - 0.10)*1.25, 0.0, 1.0); }
 if(h(id, 3.0) < uFase) c = gira(c, (h(id, 4.0) < 0.5 ? -1.0 : 1.0)*mix(0.9, 3.1416, h(id, 5.0)));
 if(h(id, 6.0) < uSolar){ vec3 n = 1.0 + floor(vec3(h(id, 7.0), h(id, 8.0), h(id, 9.0))*2.99); c = 0.5 - 0.5*cos(3.14159*clamp(c, 0.0, 1.0)*n); }
 if(forz > -5.0 && h(id, 12.0) < max(uPierde, forz)){ int j = int(h(id, 13.0)*4.999); if(forz < 0.0 && j == 3) j = 0; vec3 g = uPal[j];    // the whole frame never goes dark
 float m = max(g.r, max(g.g, g.b));
   c = canon(c, forz < 0.0 ? mix(g, vec3(1.0)*max(m, 0.9), 0.24) : g); }
 c = mix(o, clamp(c, 0.0, 1.0), clamp(f, 0.0, 1.0));
 if(h(id, 10.0) < uNega*min(f*1.9, 1.0)){ float k = h(id, 11.0); vec3 m = k < 0.60 ? vec3(1.0) : k < 0.80 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0);    // whole or not at all: half a negative is grey
   c = mix(c, 1.0 - c, m); }
 return c;
}

void main(){
 vec2 uv = vUV.st; float Y = (1.0 - uv.y)*D.y, X = uv.x*D.x, asp = D.x/D.y, fila = floor(Y/3.0), E = clamp(uE, 0.0, 1.0);
 // the zone where the tape is worst
 float dist = abs(Y/D.y - uZona.x)/max(uZona.y, 0.01) + 0.35*TDSimplexNoise(vec2(Y/210.0, uS*3.7 + uK*91.0));
 float reg = 1.0 - smoothstep(0.55, 1.25, dist);

 // --- where each channel is read: the comb of the two fields, and colours that slip
 if(uPeine > 0.0){ float n = TDSimplexNoise(vec3(uv.x*asp*1.3, uv.y*2.6, uS*1.7 + uK*31.0)); uv.x += uPeine*E*30.0/D.x*smoothstep(-0.05, 0.75, n)*(mod(fila, 2.0) < 1.0 ? 0.5 : -0.5); }
 vec3 c; vec3 baja = texture(sTD2DInputs[1], uv).rgb;
 float tr = h(uS, 20.0) < 0.6 ? 1.0 : 0.25, bs = floor(Y/(uAlto*34.0) + h(uS, 21.0)*5.0), sl = tr*(h(uS, 22.0) - 0.5)*1.4;
 if(h(bs + uS*57.0, 23.0) < 0.30) sl += (h(bs + uS*57.0, 24.0) - 0.5)*4.0;
 if(uCorre*E*abs(sl) > 1e-4){ vec2 d = vec2(sl*52.0, (h(uS, 25.0) - 0.5)*14.0*tr)*uCorre*E/D; c = vec3(P(uv + d).r, P(uv - d*vec2(0.12, 0.0)).g, P(uv - d).b); }
 else c = P(uv);

 // --- the colour comes off: carried away in lumps, part of it from another moment
 if(uMancha > 0.0){ vec2 q = vec2(uv.x*asp, uv.y), z = vec2(TDSimplexNoise(vec3(q*1.6, uS*0.37 + uK*17.0)), TDSimplexNoise(vec3(q*1.1 + 9.0, uS*0.37 + uK*17.0)));
   vec2 celda = floor(q*vec2(9.0, 14.0)); float r = h21(celda + vec2(uS*3.0, uK)); z += step(0.86, r)*(vec2(h21(celda + uK + 5.0), h21(celda + uK + 8.0)) - 0.5)*1.6;
   vec2 p = uv + z*vec2(0.13, 0.30)*uMancha*E; vec3 y = ycc(c), k = ycc(texture(sTD2DInputs[1], p).rgb), v = ycc(texture(sTD2DInputs[2], p).rgb);
   k = mix(k, v, step(0.45, TDSimplexNoise(vec3(q*1.4 - 4.0, uS*0.2 + uK*7.0)) + 0.3));
   c = clamp(rgb(vec3(y.x, mix(y.yz, k.yz*(1.0 + 1.6*uMancha), clamp(uMancha*1.4, 0.0, 1.0)*E))), 0.0, 1.0); }
 if(uResta > 0.0){ vec3 a = texture(sTD2DInputs[2], uv + vec2(0.004, 0.0)).brg; c = mix(c, clamp(abs(c - a*0.9)*1.7, 0.0, 1.0), clamp(uResta, 0.0, 1.0)*E*(h(uS, 26.0) < 0.75 ? 1.0 : 0.25)); }
 if(uIris > 0.0){ float l = luma(c); vec3 k = TDHSVToRGB(vec3(fract(l*1.35 + h(uS, 27.0)*0.55 + uK), 0.92, clamp(0.12 + 1.15*l, 0.0, 1.0))); c = mix(c, k, clamp(uIris, 0.0, 1.0)*E); }
 vec3 sucio = clamp(c + 1.25*(baja - vec3(luma(baja))) - 0.75*(c - vec3(luma(c))), 0.0, 1.0);                 // the light of the picture with the tape's colour

 // --- the whole frame jumps to another state, with a few clean steps in between
 float g = h(uS, 30.0) < 0.76 ? 0.55 + 0.45*h(uS, 31.0) : 0.0;
 c = rompe(c, 5000.0 + uS*7.0, g*uSalto*uE, -1.0);

 // --- wrong colour in blocks of the codec
 if(uBloque > 0.0){ for(int o = 0; o < 2; o++){ float a = uAlto*(o == 0 ? 32.0 : 16.0), y = floor(Y/a), L = a*2.0*floor(mix(1.0, 5.5, pow(h(y + uS*31.0, 60.0 + float(o)), 2.0))), x = floor(X/L + h(y, 62.0)*3.0);
     float gr = TDSimplexNoise(vec3(X/330.0, Y/210.0, uS*2.3 + uK*51.0 + float(o)*7.0)), id = floor(h21(vec2(x + 9.0*float(o), y) + vec2(uS, uK))*997.0);
     if(gr > 0.62 - 0.62*uBloque*min(uE, 1.4) && h(id, 63.0) < 0.55) c = rompe(sucio, 9000.0 + id, E*(0.75 + 0.25*h(id, 64.0)), 0.72); } }

 // --- bands: a noise that only depends on the line picks the state, so they come in every height, some soft and some cut;
 //     a few hard ones on top. The picture always reads through them
 if(uFranja > 0.0){ float a = uAlto*1.15, z = uS*5.3 + uK*77.0, X2 = X/1100.0;
   float n = TDSimplexNoise(vec2(Y/(92.0*a), z)) + 0.62*TDSimplexNoise(vec2(Y/(27.0*a), z + 9.0)) + 0.27*TDSimplexNoise(vec2(Y/(9.5*a), z + 21.0)) + 0.07*TDSimplexNoise(vec2(Y/4.2, z + 33.0));
   float corr = 0.10*TDSimplexNoise(vec2(X2*1.3, floor(Y/(40.0*a)) + z)), v = (n + corr)*1.2 + h(uS, 32.0)*5.0, k = floor(v), f = smoothstep(0.40, 0.60, fract(v));
   vec3 g = mix(uPal[int(mod(k*2.0 + 10.0, 5.0))], uPal[int(mod(k*2.0 + 12.0, 5.0))], f);
   float cubre = smoothstep(0.62, 0.30, abs(TDSimplexNoise(vec2(Y/(61.0*a), z + 47.0)))*(1.35 - 0.75*reg) + (1.0 - reg)*0.55 + 0.34 - 0.36*min(uFranja*uE, 1.6));
   cubre *= 0.72 + 0.28*TDSimplexNoise(vec2(X2*0.9 + z, Y/(33.0*a)));
   vec3 q = sucio; if(max(uNega, max(uCruza, uFase)) > 0.0) q = rompe(q, 700.0 + floor(Y/(74.0*a) + n*0.35) + uS*131.0, 1.0, -9.0);
   q = canon(q, g)*(0.92 + 0.22*TDSimplexNoise(vec2(X2*2.0, Y/5.0 + z))); c = mix(c, clamp(q, 0.0, 1.0), clamp(cubre, 0.0, 1.0)*min(E, 1.0));
   for(int o = 0; o < 2; o++){ float H = a*(o == 0 ? 24.0 : 6.5), y = Y/H + h(uS, 34.0 + float(o))*9.0, b = floor(y), u = fract(y), id = b*3.0 + float(o)*977.0 + uS*131.0;
     if(h(id, 40.0) < uFranja*mix(0.03, 1.0, reg)*min(uE, 1.5)*(o == 0 ? 0.20 : 0.15)){ float t = 2.6/H, borde = smoothstep(0.0, t, u)*smoothstep(0.0, t, 1.0 - u);
       c = mix(c, clamp(canon(sucio, uPal[int(h(id, 41.0)*4.999)])*mix(0.7, 1.2, h(id, 43.0)), 0.0, 1.0), borde*E*mix(0.45, 0.95, h(id, 42.0))); } } }

 // --- what is left of the lines that broke
 if(uRaya > 0.0){ float gr = floor(Y/26.0 + h(uS, 49.0)), r = floor(Y/4.0), id = r*5.0 + uS*17.0, u = fract(Y/4.0); if(h(gr + uS*13.0, 50.0) < 0.19*uRaya*mix(0.04, 1.0, reg)*E && h(id, 54.0) < 0.75){
     float L = mix(10.0, 40.0, h(id, 51.0)), x = X/L + 9.0*h(id, 52.0), n = TDSimplexNoise(vec2(x*0.9, id)), lado = TDSimplexNoise(vec2(X/430.0, gr*3.1 + uS));
     float m = smoothstep(0.18, 0.42, n)*smoothstep(-0.45, 0.05, lado)*smoothstep(0.0, 0.3, u)*smoothstep(1.0, 0.7, u);
     c = mix(c, h(id, 53.0) < 0.85 ? c*0.05 : clamp(sucio*1.3 + 0.15, 0.0, 1.0), m*0.9); } }

 if(uNiveles > 0.0){ float n = mix(9.0, 1.6, clamp(uNiveles, 0.0, 1.0)); vec3 x = c*n, f = fract(x); c = mix(c, clamp((floor(x) + smoothstep(0.38, 0.62, f))/n, 0.0, 1.0), min(uNiveles*3.0, 1.0)*E); }
 fragColor = vec4(c, texture(sTD2DInputs[0], uv).a);
}"""

BRILLO_SRC = G + """uniform vec2 uDir; uniform float uPrimero; out vec4 fragColor;
void main(){ vec3 s = vec3(0.0); float w = 0.0;
 for(int i = -7; i <= 7; i++){ float k = exp(-float(i*i)/18.0); vec3 c = texture(sTD2DInputs[0], vUV.st + uDir*float(i)*5.5/D).rgb; if(uPrimero > 0.5) c = c*smoothstep(0.55, 1.0, max(c.r, max(c.g, c.b))); s += c*k; w += k; }
 fragColor = vec4(s/w, 1.0); }"""

FIN_SRC = G + """uniform float uQuema, uSatura, uFleco, uGrano; out vec4 fragColor;
void main(){ vec2 d = vec2(uFleco*uE*3.0/D.x, 0.0); vec4 a = texture(sTD2DInputs[0], vUV.st); vec3 c = a.rgb;
 if(d.x > 0.0){ c.r = texture(sTD2DInputs[0], vUV.st + d).r; c.b = texture(sTD2DInputs[0], vUV.st - d).b; }
 float E = clamp(uE, 0.0, 1.0), q = uQuema*E, s = mix(1.0, uSatura, E);
 c = (c - 0.46)*(1.0 + 0.75*q) + 0.46 + 0.05*q;
 float l = luma(c); c = mix(vec3(l), c, s*(1.0 + 0.15*q));
 c += texture(sTD2DInputs[1], vUV.st).rgb*q*0.75;
 if(uGrano > 0.0){ vec2 p = floor(vUV.st*D/1.5); float r = floor(p.y/2.0); c += (vec3(h21(p + vec2(uS, uK)), h21(p + vec2(uS + 9.0, uK)), h21(vec2(floor(p.x/6.0), r) + vec2(uS, uK + 3.0))) - 0.5)*0.26*uGrano*E; }
 fragColor = vec4(clamp(c, 0.0, 1.0)*a.a, a.a); }"""

# what survives of (red, green, blue) when a gun is lost: five states per palette
PALETAS = {
    "rotos": ((1.32, 0.24, 0.13), (0.20, 1.02, 0.24), (1.28, 0.80, 0.12), (0.16, 0.09, 0.15), (1.20, 0.22, 0.66)),
    "fuego": ((1.40, 0.14, 0.05), (1.40, 0.55, 0.05), (1.30, 1.05, 0.10), (0.26, 0.03, 0.05), (1.30, 0.42, 0.40)),
    "toxico": ((0.62, 1.30, 0.04), (0.10, 1.05, 0.12), (0.10, 1.20, 0.95), (0.03, 0.10, 0.03), (1.10, 1.20, 0.08)),
    "hielo": ((0.10, 0.28, 1.40), (0.12, 1.00, 1.25), (0.62, 0.72, 1.40), (0.03, 0.04, 0.24), (0.50, 0.18, 1.30)),
    "dulce": ((1.30, 0.10, 1.10), (0.10, 1.10, 1.30), (1.30, 1.20, 0.10), (0.18, 0.04, 0.34), (1.35, 0.26, 0.50)),
    "primarios": ((1.40, 0.04, 0.04), (0.04, 1.20, 0.04), (0.06, 0.10, 1.45), (1.25, 1.20, 0.04), (0.04, 1.15, 1.25)),
}

PATRON = dict(cantidad=1.0, paso=12.0, paleta="rotos", quieto=0.35,
              salto=0.0, pierde=0.0, cruza=0.0, fase=0.0, nega=0.0, solar=0.0, resta=0.0, iris=0.0, niveles=0.0, mancha=0.0, bloque=0.0,
              franja=0.0, alto=1.0, zona=0.34, pos=0.4, vaga=0.6, raya=0.0, peine=0.0,
              corre=0.0, quema=0.35, satura=1.15, fleco=0.4, grano=0.12)
LOOKS = [
    # key, label, values
    ("podrida", "Rotten Tape", dict(salto=0.85, pierde=0.7, cruza=0.14, nega=0.1, fase=0.12, franja=1.0, raya=0.8, peine=0.45, corre=0.35, mancha=0.18, quema=0.7, satura=1.15, fleco=0.9)),
    ("franjas", "Colour Bands", dict(franja=1.1, zona=0.5, raya=0.25, quema=0.3)),
    ("salto", "Palette Jump", dict(salto=1.0, pierde=1.0, quema=0.6, satura=1.3, fleco=0.7)),
    ("negativo", "Negative", dict(salto=1.0, nega=1.0, paso=8.0, quema=0.3, fleco=0.6)),
    ("nega_roto", "Broken Negative", dict(salto=0.8, nega=0.85, fase=0.3, franja=0.6, zona=0.6, corre=0.4, quema=0.5, satura=1.3, paleta="dulce")),
    ("canon", "Lost Gun", dict(salto=1.0, pierde=1.0, paso=4.0, paleta="primarios", quema=0.3)),
    ("cruzado", "Crossed Wires", dict(salto=1.0, cruza=1.0, paso=6.0, quema=0.5, satura=1.25, fleco=0.7)),
    ("toxico", "Toxic", dict(salto=1.0, cruza=0.55, pierde=0.85, resta=0.3, franja=0.45, raya=0.3, paleta="toxico", quema=0.7, satura=1.4)),
    ("fuego", "Burning Tape", dict(salto=0.85, pierde=0.95, franja=0.7, raya=0.55, pos=0.6, paleta="fuego", quema=1.0, satura=1.35, fleco=0.6)),
    ("frio", "Cold Burn", dict(salto=0.9, pierde=0.9, nega=0.35, franja=0.45, peine=0.5, paleta="hielo", quema=1.1, satura=1.2, fleco=0.8)),
    ("acido", "Glitchcore", dict(salto=0.9, pierde=0.45, nega=0.35, solar=0.3, niveles=0.62, bloque=0.5, corre=0.7, paleta="dulce", quema=0.5, satura=1.7, fleco=1.0, paso=14.0)),
    ("solar", "Solarized", dict(salto=1.0, solar=1.0, paso=6.0, quema=0.2, satura=1.2)),
    ("iris", "Light to Hue", dict(iris=1.0, paso=6.0, niveles=0.3, quema=0.2, satura=1.2)),
    ("corrido", "RGB Slip", dict(corre=1.2, quema=0.3, satura=1.25, fleco=0.0, paso=14.0)),
    ("derretido", "Melted Colour", dict(mancha=1.0, paso=5.0, quema=0.35, satura=1.5, fleco=0.7)),
    ("bloques", "Colour Blocks", dict(bloque=1.1, franja=0.2, quema=0.35, satura=1.3, paso=9.0)),
    ("resta", "Difference", dict(resta=1.0, salto=0.4, cruza=0.4, quema=0.6, satura=1.5, paso=8.0)),
    ("leve", "Slightly Off", dict(cantidad=0.55, salto=0.35, pierde=0.35, fase=0.2, franja=0.45, corre=0.2, quema=0.15, satura=1.1, paso=8.0, quieto=0.6)),
]
VALORES_LOOK = {k: dict(PATRON, **v) for k, _, v in LOOKS}
_DEF = VALORES_LOOK["podrida"]
_COLORES = ["salto", "pierde", "cruza", "fase", "nega", "solar", "resta", "iris", "niveles", "mancha", "bloque"]


def _f(k, label, lo, hi, page, help=""):
    return P(k, "float", _DEF[k], label, lo, hi, page=page, help=help)


def _r(a, b):
    """A fixed random number."""
    x = math.sin((a % 100003) * 12.9898 + b * 78.233) * 43758.5453
    return x - math.floor(x)


@register
class RGBCorrupto(PulsoMixin, FXBase):
    TYPE, LABEL = "fx.rgb_corrupto", "RGB Corrupt"
    BASE = "rgbcorrupt"
    ORDER = 606
    PAGINAS_RACK = True
    PATRON, VALORES, SOLOS = PATRON, VALORES_LOOK, [k for k, _, _ in LOOKS]
    HELP = ("Breaks the colour of the video, not its shapes: bands of wrong colour, whole frames that jump to another palette, negative, lost and "
            "crossed channels, burnt whites. Look picks the damage, Colours the palette it falls into, Pulse when it comes. "
            "Put it before or after Glitch and Old TV / VHS. It flashes a lot: lower Speed or raise Hold if the audience may be sensitive.")
    PARAMS = [
        # Look: everything you need to play it
        P("look", "menu", "podrida", "Look", page="Look", options=[k for k, _, _ in LOOKS], option_labels=[n for _, n, _ in LOOKS],
          help="Which damage. Choosing one sets the knobs of Colour, Bands and Finish; it never touches the pulse."),
        P("paleta", "menu", _DEF["paleta"], "Colours", page="Look", options=["todas"] + list(PALETAS), option_labels=["Any", "Red & green", "Fire", "Toxic", "Ice", "Candy", "Primaries"],
          help="Where the colour falls when a gun is lost, in the bands and in the whole frame."),
        *pulso_look("constante"),
        _f("cantidad", "Amount", 0, 2, "Look", "How much of the colour breaks, and how far."),
        *PULSO_RITMO,
        _f("paso", "Speed", 0.5, 30, "Look", "How many times a second the colour may change."),
        _f("quieto", "Hold", 0, 1, "Look", "How often it keeps the same state a little longer instead of changing. It makes the rhythm uneven."),
        # Colour
        _f("salto", "Jump", 0, 1, "Colour", "The whole frame falls into another state, step after step. The next six say which states can come out."),
        _f("pierde", "Lost Gun", 0, 1, "Colour", "Red, green or blue nearly die and the rest burns (see Colours)."),
        _f("cruza", "Crossed", 0, 1, "Colour", "Each channel is computed from the others."),
        _f("fase", "Hue Slip", 0, 1, "Colour", "The hue turns by a big angle at once."),
        _f("nega", "Negative", 0, 1, "Colour", "Of everything, or of one or two channels."),
        _f("solar", "Solarize", 0, 1, "Colour", "The lights fold over into darks, each channel its own way."),
        _f("resta", "Differ.", 0, 1, "Colour", "The difference with an older frame whose channels are crossed."),
        _f("iris", "To Hue", 0, 1, "Colour", "The light of the picture becomes its hue."),
        _f("niveles", "Levels", 0, 1, "Colour", "Fewer and fewer levels per channel: flat, hard colours."),
        _f("mancha", "Melt", 0, 1, "Colour", "The colour comes off the picture and slides away."),
        _f("bloque", "Blocks", 0, 1.5, "Colour", "Blocks with the wrong colour."),
        # Bands
        _f("franja", "Bands", 0, 1.5, "Bands", "Stripes where the colour is broken."),
        _f("alto", "Height", 0.25, 4, "Bands", "Height of the stripes and size of the blocks."),
        _f("zona", "Spread", 0.05, 1.5, "Bands", "How much of the frame they take. 1.5 = all of it."),
        _f("pos", "Place", 0, 1, "Bands", "Where they gather: 0 = top, 1 = bottom."),
        _f("vaga", "Roam", 0, 1, "Bands", "How much that place moves."),
        _f("raya", "Dashes", 0, 1.5, "Bands", "Broken black dashes, what is left of a lost line."),
        # Shape
        *PULSO_FORMA,
        P("semilla", "int", 1, "Seed", 1, 99, page="Shape", help="Another draw: other colours, other places."),
        # Finish
        _f("corre", "RGB Slip", 0, 2, "Finish", "Red and blue jump sideways, more in some stripes."),
        _f("peine", "Comb", 0, 2, "Finish", "Odd and even lines come apart, like a badly interlaced video."),
        _f("fleco", "Fringe", 0, 3, "Finish", "Fine red and blue edges."),
        _f("quema", "Burn", 0, 2, "Finish", "Contrast, crushed blacks and whites that glow."),
        _f("satura", "Saturate", 0, 3, "Finish"),
        _f("grano", "Noise", 0, 2, "Finish", "Colour noise."),
        # Audio
        *PULSO_AUDIO,
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self.vals["look_puesto"] = "podrida"
        self._rc_t = self._rc_n = None
        self.pulso_cero()

    def perillas(self):
        m, fuera = self.p("cuando"), set()
        if m != "segundo":
            fuera.add("vel")
        if m not in ("azar", "constante"):
            fuera.add("cada")
        if m in ("constante", "mano"):
            fuera |= {"largo", "azar", "base"}
        return [p for p in super().perillas() if p.name not in fuera]

    def controles(self):
        m, fuera = self.p("cuando"), set()
        if m != "beat":
            fuera.add("compas")
        if m in ("constante", "mano"):
            fuera.add("forma")
        return [p for p in super().controles() if p.name not in fuera]

    def _buf(self, attr, size, dtype="f2"):
        fbo = self.target(size=size, attr="_rc_" + attr, dtype=dtype)
        return getattr(self, "_rc_" + attr), fbo

    def _estado(self, paso):
        """The step in play: some steps keep the state of the one before (Hold), so the rhythm is uneven."""
        q, sem = float(self.q("quieto")) * 0.85, float(self.p("semilla"))
        for _ in range(12):
            if _r(paso + 31.0 * sem, 3) >= q:
                break
            paso -= 1
        return paso

    def _guns(self, i, s):
        pal = self.q("paleta")
        if pal == "todas":                                       # another palette every few steps
            todas = list(PALETAS)
            pal = todas[int(_r(math.floor(s / 5) + 57 * i, 8 + float(self.p("semilla"))) * len(todas)) % len(todas)]
        return PALETAS.get(pal, PALETAS["rotos"])

    def procesar(self):
        self.aplica_look()
        gpu, g = self.gpu, self.graph
        ent = self.input_tex(0) or gpu.black
        W, H = size = self.out_size()
        t, corto = float(g.t), float(min(size))
        nuevo = self._rc_t is None or t < self._rc_t - 1e-6 or t > self._rc_t + 1.0
        self._rc_t = t
        if nuevo:
            self.pulso_cero()

        # an older frame, half size, one every 0.17 s (two buffers: the one read is 0.17 to 0.34 s old)
        chico, n = (max(W // 2, 2), max(H // 2, 2)), math.floor(t / 0.17 + 1e-6)
        if nuevo or self._rc_n is None:
            for j in (0, 1):
                gpu.run(gpu.program(COPIA_SRC), self._buf(f"ant{j}", chico, "f1")[1], [ent])
        elif n != self._rc_n:
            gpu.run(gpu.program(COPIA_SRC), self._buf(f"ant{n % 2}", chico, "f1")[1], [ent])
        self._rc_n = n
        ant = self._buf(f"ant{(n + 1) % 2}", chico, "f1")[0]

        i, e, _, _, paso = self.pulso(t)
        fuerza = e * max(float(self.q("cantidad")), 0.0)
        if fuerza <= 0.004:
            gpu.run(gpu.program(COPIA_SRC), self.target(), [ent])
            return
        s, sem = self._estado(paso), float(self.p("semilla"))
        q = {k: max(float(self.q(k)), 0.0) for k in PATRON if k != "paleta"}
        u = {"uE": fuerza, "uK": _r(i * 7 + 1, sem), "uS": float(s % 65536), "uU": corto / 1080.0}
        # the zone moves with every hit, wanders slowly and trembles
        y = q["pos"] + q["vaga"] * (0.55 * (_r(i, 60 + sem) - 0.5) + 0.10 * math.sin(t * 0.9 + sem) + 0.08 * (_r(s, 61) - 0.5))

        baja, fb = self._buf("baja", (max(W // 4, 2), max(H // 2, 2)), "f1")
        gpu.run(gpu.program(BAJA_SRC), fb, [ent], u)
        col, fc = self._buf("col", size)
        gpu.run(gpu.program(COLOR_SRC), fc, [ent, baja, ant], dict(
            u, uPal=self._guns(i, s), uZona=(min(max(y, 0.0), 1.0), q["zona"] * (0.8 + 0.4 * _r(s, 62)) * (4.0 if q["zona"] >= 1.45 else 1.0)),
            uSalto=q["salto"], uFranja=q["franja"], uAlto=max(q["alto"], 0.05), uPierde=q["pierde"], uCruza=q["cruza"], uFase=q["fase"],
            uNega=q["nega"], uSolar=q["solar"], uResta=q["resta"], uIris=q["iris"], uNiveles=q["niveles"], uMancha=q["mancha"],
            uBloque=q["bloque"], uCorre=q["corre"], uPeine=q["peine"], uRaya=q["raya"]))
        brillo = gpu.black
        if q["quema"] > 0:
            m = (max(W // 4, 2), max(H // 4, 2))
            a, fa = self._buf("bra", m)
            b, fbr = self._buf("brb", m)
            gpu.run(gpu.program(BRILLO_SRC), fa, [col], dict(u, uDir=(1.0, 0.0), uPrimero=1.0))
            gpu.run(gpu.program(BRILLO_SRC), fbr, [a], dict(u, uDir=(0.0, 1.0), uPrimero=0.0))
            brillo = b
        gpu.run(gpu.program(FIN_SRC), self.target(), [col, brillo], dict(u, uQuema=q["quema"], uSatura=q["satura"], uFleco=q["fleco"], uGrano=q["grano"]))
