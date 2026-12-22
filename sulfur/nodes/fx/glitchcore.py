"""SULFUR - fx.glitchcore: music-video glitch (neon edges, datamosh, echo, chroma, streaks, emboss).

The look of a VFX-heavy music video edit (the owner's reference: mikke.edit's work on kato_0444's "estrellas
en tu cara"): the picture's own colors pushed hard, edges that burn like neon tubes with a soft glow over a dark
interior, real datamosh (old pixels carried along the video's own motion in blocks, swirled by vortices, until
a keyframe cleans them), ghost echoes, RGB fringes, horizontal line streaks and an emboss relief.

Passes (all on the GPU, every frame):
  1. lum: quarter-res luminance of the input (ping-pong: this frame and the last one).
  2. vectors: one motion vector per block, by block matching the two luminance frames (like a codec's P-frame
     vectors), plus a curl-noise swirl. One texel per block.
  3. mosh state (ping-pong, project size): each block takes the last state moved by its vector (whole pixels,
     so it never blurs); some blocks refresh with the new frame (fewer as Mosh grows; all on a keyframe).
     New pixels are punched (saturation, crushed blacks) and mixed with the last state for Echo.
  4. edges: Sobel on the mosh state, colored with the brightest neighbor's pure hue, iridescent.
  5. glow (quarter res): two separable blurs of the edges.
  6. output: dimmed interior + neon edges + glow + emboss, chroma split and streaks.
"""
import math

from ...engine.core import P, register
from ._base import FXBase

COMUN = """
float luma(vec3 c){ return dot(c, vec3(0.299, 0.587, 0.114)); }
vec3 despremult(vec4 c){ return c.a > 1e-4 ? c.rgb / c.a : vec3(0.0); }
float h21(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7)))*43758.5453); }
"""

LUM_SRC = COMUN + """out vec4 fragColor;
void main(){ fragColor = vec4(vec3(luma(despremult(texture(sTD2DInputs[0], vUV.st)))), 1.0); }"""

# block matching: the offset d (in quarter-res pixels, up to 4 = 16 project pixels per frame) that best maps the
# last frame onto this one, sampled on a 4x4 grid inside the block. Ties or flat blocks keep 0 (no jitter).
VECTORES_SRC = COMUN + """uniform float uBloque, uSwirl, uT, uSem, uMovimiento; out vec4 fragColor;
void main(){
 ivec2 b = ivec2(gl_FragCoord.xy);
 ivec2 sz = textureSize(sTD2DInputs[0], 0);
 int bs = max(int(uBloque/4.0 + 0.5), 1);
 int paso = max(bs/4, 1);
 ivec2 o = b*bs;
 float mejor = 1e9; ivec2 dm = ivec2(0);
 float sad0 = 0.0;
 if(uMovimiento > 0.5){
  for(int dy = -4; dy <= 4; dy++) for(int dx = -4; dx <= 4; dx++){
   float s = 0.0;
   for(int sy = 0; sy < 4; sy++) for(int sx = 0; sx < 4; sx++){
     ivec2 q = clamp(o + ivec2(sx, sy)*paso, ivec2(0), sz - 1);
     float c = texelFetch(sTD2DInputs[0], q, 0).r;
     float v = texelFetch(sTD2DInputs[1], clamp(q + ivec2(dx, dy), ivec2(0), sz - 1), 0).r;
     s += abs(c - v);
   }
   s += 0.004*length(vec2(dx, dy));
   if(dx == 0 && dy == 0) sad0 = s;
   if(s < mejor){ mejor = s; dm = ivec2(dx, dy); }
  }
  if(sad0 - mejor < 0.06) dm = ivec2(0);
 }
 vec2 d = vec2(dm)*4.0;
 // swirl: curl of a slow noise field (vortices), in project pixels per frame
 vec2 bloques = vec2(textureSize(sTD2DInputs[2], 0));
 vec2 p = (vec2(b) + 0.5)/bloques*vec2(bloques.x/bloques.y, 1.0)*1.6 + uSem*0.37;
 float e = 0.05, z = uT*0.12;
 float nx = TDSimplexNoise(vec3(p + vec2(e, 0.0), z)) - TDSimplexNoise(vec3(p - vec2(e, 0.0), z));
 float ny = TDSimplexNoise(vec3(p + vec2(0.0, e), z)) - TDSimplexNoise(vec3(p - vec2(0.0, e), z));
 vec2 curl = vec2(ny, -nx)/(2.0*e);
 d += curl*uSwirl*3.5;
 // shards: each block also jumps a little on its own, so the swirl tears into fragments like a broken stream
 d += (vec2(h21(vec2(b) + uT*7.31), h21(vec2(b) + uT*3.17 + 9.0)) - 0.5)*uSwirl*6.0*step(0.5, h21(vec2(b) + 4.2 + uSem));
 fragColor = vec4(d, 0.0, 1.0);
}"""

# mosh state: last state moved by the block's vector, or a refreshed block of the new (punched) frame
MOSH_SRC = COMUN + """uniform float uBloque, uMosh, uEco, uFrame, uClave, uColor, uPunch, uSem; out vec4 fragColor;
vec3 punch(vec3 c){
 float l = luma(c);
 c = max(mix(vec3(l), c, 1.0 + 1.6*uColor), 0.0);
 float lo = 0.22*uPunch, hi = 1.0 - 0.12*uPunch;
 c = max((c - lo)/(hi - lo), 0.0);
 return pow(c, vec3(1.0 + 0.5*uPunch));
}
void main(){
 ivec2 p = ivec2(gl_FragCoord.xy);
 ivec2 sz = textureSize(sTD2DInputs[1], 0);
 ivec2 b = p/max(int(uBloque + 0.5), 1);
 vec2 d = texelFetch(sTD2DInputs[2], clamp(b, ivec2(0), textureSize(sTD2DInputs[2], 0) - 1), 0).xy;
 vec4 viejo = texelFetch(sTD2DInputs[1], clamp(p - ivec2(floor(d + 0.5)), ivec2(0), sz - 1), 0);
 vec4 s = texture(sTD2DInputs[0], vUV.st);
 vec3 nuevo = punch(despremult(s));
 vec3 aqui = despremult(texelFetch(sTD2DInputs[1], p, 0));
 nuevo = mix(nuevo, max(nuevo, aqui), uEco*0.85);          // echo: ghosts of what was there
 float refresco = uClave > 0.5 ? 1.0 : pow(1.0 - uMosh, 1.6);
 float r = h21(vec2(b) + vec2(uFrame*0.618, uFrame*0.313) + uSem);
 if(viejo.a < 0.01 || r < refresco) fragColor = vec4(nuevo, 1.0);
 else fragColor = viejo;
}"""

# neon edges: Sobel at Edge Width, colored with the brightest neighbor's pure hue (gray stays white),
# hue turned along the edge's direction and time (Iridescence)
BORDES_SRC = COMUN + """uniform float uGrosor, uIris, uT; out vec4 fragColor;
vec3 girarTono(vec3 c, float a){
 const mat3 aYIQ = mat3(0.299, 0.596, 0.211, 0.587, -0.274, -0.523, 0.114, -0.322, 0.312);
 const mat3 deYIQ = mat3(1.0, 1.0, 1.0, 0.956, -0.272, -1.106, 0.621, -0.647, 1.703);
 vec3 y = aYIQ*c; float cs = cos(a), sn = sin(a);
 y.yz = vec2(y.y*cs - y.z*sn, y.y*sn + y.z*cs);
 return max(deYIQ*y, 0.0);
}
void main(){
 vec2 px = 1.0/vec2(textureSize(sTD2DInputs[0], 0));
 vec2 tx = uGrosor*px;
 vec3 s[9]; vec3 mas = vec3(0.0); float lm = -1.0;
 for(int j = 0; j < 3; j++) for(int i = 0; i < 3; i++){
   // half a texel off: the bilinear fetch is a 2x2 average, so fine grain (grass, fur) does not light up
   vec3 c = despremult(texture(sTD2DInputs[0], vUV.st + vec2(i - 1, j - 1)*tx + 0.5*px));
   s[j*3 + i] = c;
   float l = luma(c); if(l > lm){ lm = l; mas = c; }
 }
 vec3 gx = (s[2] + 2.0*s[5] + s[8]) - (s[0] + 2.0*s[3] + s[6]);
 vec3 gy = (s[6] + 2.0*s[7] + s[8]) - (s[0] + 2.0*s[1] + s[2]);
 vec3 m3 = sqrt(gx*gx + gy*gy);
 float m = max(max(m3.r, m3.g), m3.b);
 float e = smoothstep(0.3, 1.1, m)*(0.3 + 0.7*smoothstep(0.0, 0.5, lm));
 float mx = max(max(mas.r, mas.g), mas.b);
 vec3 tono = mas/max(mx, 0.06);
 float sat = mx > 1e-3 ? (mx - min(min(mas.r, mas.g), mas.b))/mx : 0.0;
 float ang = atan(luma(gy), luma(gx));
 // gray edges take a rainbow hue from their direction (with Iridescence) instead of turning white
 float hue = fract(ang/6.2832 + uT*0.05 + (vUV.s - vUV.t)*0.6);
 vec3 arcoiris = clamp(abs(fract(hue + vec3(0.0, 2.0/3.0, 1.0/3.0))*6.0 - 3.0) - 1.0, 0.0, 1.0);
 vec3 gris = mix(vec3(1.0), arcoiris, uIris);
 tono = mix(gris, tono, smoothstep(0.08, 0.4, sat));
 tono = girarTono(tono, uIris*(ang*1.2 + uT*0.9 + (vUV.s + vUV.t)*4.0));
 fragColor = vec4(tono*e, e);
}"""

DESENFOQUE_SRC = """uniform vec2 uDir; uniform float uPeso; out vec4 fragColor;
vec4 m(vec2 uv){ vec4 c = texture(sTD2DInputs[0], uv); return uPeso > 0.5 ? c*c.a : c; }
void main(){
 vec2 tx = uDir/vec2(textureSize(sTD2DInputs[0], 0));
 const float w[5] = float[5](0.227, 0.195, 0.122, 0.054, 0.016);
 vec4 c = m(vUV.st)*w[0];
 for(int i = 1; i < 5; i++){
   c += m(vUV.st + tx*float(i))*w[i];
   c += m(vUV.st - tx*float(i))*w[i];
 }
 fragColor = c;
}"""

SALIDA_SRC = COMUN + """uniform float uAmt, uNeon, uInterior, uGlow, uSplit, uRayas, uRelieve, uPaso, uSem, uT;
out vec4 fragColor;
float h11(float x){ return fract(sin(x*127.1 + uSem*13.7)*43758.5453); }
vec2 tx;
vec3 capa(vec2 uv){
 vec3 base = despremult(texture(sTD2DInputs[0], uv));
 if(uRelieve > 0.0){
   float l1 = luma(despremult(texture(sTD2DInputs[0], uv - tx*1.5)));
   float l2 = luma(despremult(texture(sTD2DInputs[0], uv + tx*1.5)));
   float l = luma(base);
   vec3 relieve = vec3(clamp(0.55 + (l2 - l1)*2.5 + (l - 0.5)*0.25, 0.0, 1.2)) + (base - l)*0.35;
   base = mix(base, relieve, uRelieve*uAmt);
 }
 float neon = uNeon*uAmt;
 vec4 e = texture(sTD2DInputs[1], uv);
 vec3 g = texture(sTD2DInputs[2], uv).rgb;
 vec3 c = base*mix(1.0, uInterior, neon);
 c += e.rgb*neon*1.5 + vec3(smoothstep(0.8, 1.0, e.a))*neon*0.25;
 c += g*uGlow*uAmt*1.6;
 // hue-preserving clip: overbright neon keeps its color instead of burning white
 float mx = max(max(c.r, c.g), c.b);
 if(mx > 1.0) c = mix(c/mx, min(c, vec3(1.0)), 0.1);
 return c;
}
void main(){
 vec2 res = uTDOutputInfo.res.zw;
 tx = uTDOutputInfo.res.xy;
 vec2 uv = vUV.st;
 // streaks: thin rows that stretch one pixel's color sideways
 float fila = floor(uv.y*res.y/2.0);
 if(h21(vec2(fila, uPaso)) < uRayas*uAmt*0.18){
   float x0 = h21(vec2(fila + 3.7, uPaso));
   float largo = 0.1 + 0.9*h21(vec2(fila + 9.1, uPaso));
   if(abs(uv.x - x0) < largo*0.5) uv.x = x0 + (uv.x - x0)*0.01;
 }
 // chroma split: red one way, blue the other, direction and size change at Rate
 float ang = (h11(uPaso*0.71) - 0.5)*0.9 + (h11(uPaso*0.29 + 4.0) < 0.2 ? 1.5708 : 0.0);
 vec2 d = vec2(cos(ang), sin(ang))*uSplit*uAmt*(2.0 + 10.0*h11(uPaso*0.53 + 2.0))*tx;
 vec3 c = vec3(capa(uv + d).r, capa(uv).g, capa(uv - d).b);
 fragColor = TDOutputSwizzle(vec4(c, 1.0));
}"""


def _h(k, sem):
    x = math.sin(k * 127.1 + sem * 13.7) * 43758.5453
    return x - math.floor(x)


@register
class Glitchcore(FXBase):
    TYPE, LABEL = "fx.glitchcore", "Glitchcore"
    BASE = "glitchcore"
    ORDER = 600
    HELP = ("Music-video glitch from the picture's own colors. Neon Edges burn the outlines like neon tubes (their "
            "color is the picture's own hue, turned by Iridescence) over a darker Interior, with Glow around them. "
            "Mosh is real datamosh: old pixels keep sliding along the video's own motion in blocks (Block Size), "
            "Swirl adds vortices, and a keyframe (Keyframes chance at each Rate step, or the Keyframe button) "
            "cleans it. Echo leaves ghosts, Chroma splits red and blue, Streaks stretch thin rows, Emboss turns it "
            "into relief, Color and Punch push the colors and crush the blacks. Amount scales everything.")
    KNOBS = ["cantidad", "neon", "grosor", "interior", "brillo", "iris", "color", "contraste", "mosh", "remolino",
             "bloque", "eco", "split", "rayas", "relieve", "claves", "velocidad", "semilla", "mezcla"]
    PARAMS = [
        P("cantidad", "float", 1.0, "Amount", 0, 1, help="Overall strength of every part of the effect."),
        P("neon", "float", 0.85, "Neon Edges", 0, 1, help="Outlines that glow like neon tubes."),
        P("grosor", "float", 1.2, "Edge Width", 0.5, 6, help="How far apart the edge detector looks, in pixels: "
          "thicker, softer outlines as it grows."),
        P("interior", "float", 0.2, "Interior", 0, 1,
          help="How much of the picture stays inside the outlines (0 = black, only the neon)."),
        P("brillo", "float", 0.8, "Glow", 0, 2, help="Soft light around the neon edges."),
        P("iris", "float", 0.7, "Iridescence", 0, 1,
          help="Turns the edges' hue along their direction and over time (rainbow sheen); 0 = the picture's hue."),
        P("color", "float", 0.5, "Color", 0, 1, help="Saturates the picture's own colors."),
        P("contraste", "float", 0.35, "Punch", 0, 1, help="Crushes the blacks and lifts the contrast."),
        P("mosh", "float", 0.4, "Mosh", 0, 1,
          help="Datamosh: how much of the old picture keeps sliding in blocks instead of being refreshed "
               "(1 = never refreshed until a keyframe)."),
        P("remolino", "float", 0.3, "Swirl", 0, 1, help="Vortices that stir the moshed blocks."),
        P("bloque", "int", 16, "Block Size", 4, 64, help="Size of the moshed blocks, in pixels (like a codec's)."),
        P("eco", "float", 0.15, "Echo", 0, 1, help="Ghosts: bright things leave fading copies behind."),
        P("split", "float", 0.2, "Chroma", 0, 1, help="Red and blue fringes that jump at Rate."),
        P("rayas", "float", 0.06, "Streaks", 0, 1, help="Thin rows that stretch one pixel's color sideways."),
        P("relieve", "float", 0.0, "Emboss", 0, 1, help="Gray relief, like an embossed photo."),
        P("claves", "float", 0.25, "Keyframes", 0, 1,
          help="Chance that each Rate step is a keyframe that cleans the mosh."),
        P("velocidad", "float", 4.0, "Rate", 0, 30,
          help="Steps per second (Sync = Free) or per beat (Sync = BPM): chroma and streaks jump, keyframes may "
               "come. 0 = frozen."),
        P("ritmo", "menu", "libre", "Sync", options=["libre", "bpm"], option_labels=["Free (Hz)", "BPM (beats)"]),
        P("semilla", "float", 0.0, "Seed", 0, 100, help="Another random pattern."),
        P("clave", "button", None, "Keyframe", help="Cleans the mosh now (like an I-frame)."),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self._t_ant = None
        self._paso_ant = None
        self._forzar = True

    def on_button(self, name):
        if name == "clave":
            self._forzar = True

    def _paso(self):
        g = self.graph
        v = max(0.0, float(self.p("velocidad")))
        if v <= 0:
            return 0
        return int(math.floor((g.beat if self.p("ritmo") == "bpm" else g.t) * v))

    def _buf(self, attr, size, dtype):
        tex = getattr(self, attr, None)
        nuevo = tex is None or tex.size != tuple(size) or tex.dtype != dtype
        fbo = self.target(size=size, attr=attr, dtype=dtype)
        if nuevo:
            fbo.clear(0, 0, 0, 0)
        return getattr(self, attr), fbo

    def procesar(self):
        g, gpu = self.graph, self.gpu
        src = self.input_tex(0)
        if src is None:
            return
        w, h = (int(x) for x in self.out_size())
        dt = self.out_dtype()
        amt = float(self.p("cantidad"))
        bloque = max(4, int(self.p("bloque")))
        sem = float(self.p("semilla"))
        paso = self._paso()

        # time: a jump back (or a new size) restarts the mosh; paused = the mosh stays as it is
        t = g.t
        atras = self._t_ant is not None and t < self._t_ant - 1e-6
        corre = self._t_ant is None or t != self._t_ant
        self._t_ant = t
        estado = getattr(self, "_mosh_a", None)
        if atras or estado is None or estado.size != (w, h):
            self._forzar = True
        clave = self._forzar
        if paso != self._paso_ant:
            if self._paso_ant is not None and _h(paso * 0.913 + 0.5, sem) < float(self.p("claves")):
                clave = True
            self._paso_ant = paso
        mosh = float(self.p("mosh")) * amt
        eco = float(self.p("eco")) * amt

        chico = (max(1, w // 4), max(1, h // 4))
        nb = (max(1, -(-w // bloque)), max(1, -(-h // bloque)))
        lum_a, _ = self._buf("_lum_a", chico, "f2")
        lum_b, lum_b_fbo = self._buf("_lum_b", chico, "f2")
        if corre or clave or (mosh <= 0 and eco <= 0):
            gpu.run(gpu.program(LUM_SRC), lum_b_fbo, [src])
            vec, vec_fbo = self._buf("_vec", nb, "f4")
            gpu.run(gpu.program(VECTORES_SRC), vec_fbo, [lum_b, lum_a, vec],
                    {"uBloque": float(bloque), "uSwirl": float(self.p("remolino")) * amt * (1.0 if corre else 0.0),
                     "uT": t, "uSem": sem, "uMovimiento": 1.0 if corre else 0.0})
            prev, _ = self._buf("_mosh_a", (w, h), dt)
            _, nuevo_fbo = self._buf("_mosh_b", (w, h), dt)
            gpu.run(gpu.program(MOSH_SRC), nuevo_fbo, [src, prev, vec],
                    {"uBloque": float(bloque), "uMosh": mosh if corre else 0.0, "uEco": eco if corre else 0.0,
                     "uFrame": float(int(round(t * 60.0)) % 100000), "uClave": 1.0 if clave else 0.0,
                     "uColor": float(self.p("color")) * amt, "uPunch": float(self.p("contraste")) * amt,
                     "uSem": sem})
            self._mosh_a, self._mosh_b = self._mosh_b, self._mosh_a
            self._mosh_a_fbo, self._mosh_b_fbo = self._mosh_b_fbo, self._mosh_a_fbo
            self._lum_a, self._lum_b = self._lum_b, self._lum_a
            self._lum_a_fbo, self._lum_b_fbo = self._lum_b_fbo, self._lum_a_fbo
            self._forzar = False
        estado = self._mosh_a

        # neon edges (project size: thin lines) and their glow (quarter res, two blur sizes)
        bordes, bordes_fbo = self._buf("_bordes", (w, h), "f2")
        gpu.run(gpu.program(BORDES_SRC), bordes_fbo, [estado],
                {"uGrosor": float(self.p("grosor")), "uIris": float(self.p("iris")), "uT": t})
        ga, ga_fbo = self._buf("_glow_a", chico, "f2")
        gb, gb_fbo = self._buf("_glow_b", chico, "f2")
        blur = gpu.program(DESENFOQUE_SRC)
        gpu.run(blur, ga_fbo, [bordes], {"uDir": (2.0, 0.0), "uPeso": 1.0})
        gpu.run(blur, gb_fbo, [ga], {"uDir": (0.0, 2.0), "uPeso": 0.0})
        gpu.run(blur, ga_fbo, [gb], {"uDir": (3.5, 0.0), "uPeso": 0.0})
        gpu.run(blur, gb_fbo, [ga], {"uDir": (0.0, 3.5), "uPeso": 0.0})

        fbo = self.target()
        gpu.run(gpu.program(SALIDA_SRC), fbo, [estado, bordes, gb],
                {"uAmt": amt, "uNeon": float(self.p("neon")), "uInterior": float(self.p("interior")),
                 "uGlow": float(self.p("brillo")), "uSplit": float(self.p("split")), "uRayas": float(self.p("rayas")),
                 "uRelieve": float(self.p("relieve")), "uPaso": float(paso % 9973), "uSem": sem, "uT": t})
