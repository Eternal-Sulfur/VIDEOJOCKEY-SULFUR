"""SULFUR - top.soplido node (Blow, like Resolume's Blow effect).

The trick (Resolume's own explanation): clamp the coordinates used to read the image. Inside a band of
width Width around Center the image is untouched; outside it, the last line of pixels is repeated, so the
image "blows out" into streaks. Extras for the cyber/glitch look: angle, split into bands that each blow
from a random position (re-rolled at Speed per second), RGB split, fade of the streaks, and mix.
"""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP


@register
class Soplido(ShaderTOP):
    TYPE, LABEL, CAT = "top.soplido", "Blow", "Filters"
    BASE = "blow"
    ORDER = 185
    HELP = ("Like Resolume's Blow: keeps a strip of the image and repeats its edge pixels outwards as streaks. "
            "Bands splits it into slices that each blow from a random place (glitch look).")
    INPUTS = [("Input", TOP)]
    PARAMS = [
        P("direccion", "menu", "ambas", "Direction", options=["horizontal", "vertical", "ambas"],
          option_labels=["Horizontal", "Vertical", "Both (rectangle)"]),
        P("lado", "menu", "ambos", "Side", options=["ambos", "despues", "antes"],
          option_labels=["Both sides", "Right / Up", "Left / Down"]),
        P("x", "float", 0.5, "X", 0, 1, help="Center of the untouched area (0 = left, 1 = right)."),
        P("y", "float", 0.5, "Y", 0, 1, help="Center of the untouched area (0 = bottom, 1 = top)."),
        P("ancho", "float", 0.5, "Width", 0, 1, help="Width of the untouched area. 0 = only one line, all streaks."),
        P("alto", "float", 0.5, "Height", 0, 1, help="Height of the untouched area (Vertical and Both)."),
        P("angulo", "float", 0.0, "Angle", -180, 180),
        P("desvanecer", "float", 0.0, "Streak Fade", 0, 5, help="Darkens the streaks the farther they go."),
        P("rgb", "float", 0.0, "RGB Split", 0, 0.1, help="Red and blue blow from slightly different places."),
        P("bandas", "int", 0, "Bands", 0, 64, page="Glitch",
          help="Split the image into this many slices across the streaks. 0 = off."),
        P("salto", "float", 0.3, "Band Jitter", 0, 1, page="Glitch",
          help="How far each band's strip jumps from Center."),
        P("velocidad", "float", 4.0, "Speed (changes/s)", 0, 60, page="Glitch",
          help="How many times per second the bands jump. 0 = still."),
        P("semilla", "float", 0.0, "Seed", 0, 100, page="Glitch"),
        P("mezcla", "float", 1.0, "Mix", 0, 1),
    ]
    SRC = """uniform vec2 uCen; uniform float uAncho, uAlto, uAng, uFade, uRGB, uBandas, uSalto, uVel, uSem, uMezcla;
uniform int uDir, uLado;
out vec4 fragColor;
float h1(float n){ return fract(sin(n*127.1 + uSem*311.7)*43758.5453); }
vec2 rot(vec2 v, float a){ float c = cos(a), s = sin(a); return vec2(c*v.x - s*v.y, s*v.x + c*v.y); }
float limita(float x, float lo, float hi){
  if(uLado == 1) return min(x, hi);
  if(uLado == 2) return max(x, lo);
  return clamp(x, lo, hi); }
// returns the coordinate to read and how far it was pushed (for the fade)
vec3 soplar(vec2 uv, float corr){
  float asp = uTDOutputInfo.res.z/uTDOutputInfo.res.w;
  vec2 p = uv - uCen; p.x *= asp;
  float a = radians(uAng) + (uDir == 1 ? 1.5707963 : 0.0);
  p = rot(p, -a);
  float off = corr;
  if(uBandas > 0.5){
    float b = floor((p.y + 4.0)*uBandas*0.5);
    float paso = uVel > 0.0 ? floor(uTDTime*uVel) : 0.0;
    off += (h1(b*13.7 + paso*1.31) - 0.5)*2.0*uSalto*asp;
  }
  float tam = uDir == 1 ? uAlto : uAncho;      // vertical: the rotated x axis is the image's y
  float lo = -tam*0.5*(uDir == 1 ? 1.0 : asp), hi = -lo;
  float x = p.x - off;
  float nx = limita(x, lo, hi);
  float d = abs(nx - x);
  p.x = nx + off;
  if(uDir == 2){ float ny = limita(p.y, -uAlto*0.5, uAlto*0.5); d = max(d, abs(ny - p.y)); p.y = ny; }
  p = rot(p, a); p.x /= asp;
  return vec3(p + uCen, d); }
void main(){
  vec2 uv = vUV.st;
  vec3 g = soplar(uv, 0.0);
  vec4 c = texture(sTD2DInputs[0], g.xy);
  if(uRGB > 0.0){
    c.r = texture(sTD2DInputs[0], soplar(uv,  uRGB).xy).r;
    c.b = texture(sTD2DInputs[0], soplar(uv, -uRGB).xy).b; }
  c.rgb *= exp(-g.z*uFade*4.0);
  vec4 o = texture(sTD2DInputs[0], uv);
  fragColor = TDOutputSwizzle(mix(o, c, uMezcla)); }"""

    def uniforms(self):
        return {"uCen": (self.p("x"), self.p("y")), "uAncho": self.p("ancho"), "uAlto": self.p("alto"),
                "uAng": self.p("angulo"),
                "uFade": self.p("desvanecer"), "uRGB": self.p("rgb"), "uBandas": float(self.p("bandas")),
                "uSalto": self.p("salto"), "uVel": self.p("velocidad"), "uSem": self.p("semilla"),
                "uMezcla": self.p("mezcla"), "uDir": self.pi("direccion"), "uLado": self.pi("lado")}
