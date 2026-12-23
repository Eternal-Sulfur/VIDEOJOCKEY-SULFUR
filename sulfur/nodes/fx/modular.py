"""SULFUR - fx.modular: video frequency modulation, the look of an analog modular video synth.

The reference is Decaying Sun's TouchDesigner work (his "Frequency Modulation" component: "real time frequency
modulation on everything", unipolar / bipolar drivers, scan direction, bloom). It is the classic video-synth patch:
a carrier of thin scan lines whose phase is pushed by the picture's brightness (the modulator). Where the image is
flat the lines run straight and evenly; where the brightness changes they bend, and on the edges, where it changes
fast, they bunch together into bright "electric" contours that outline everything. The carrier flows over time
(Speed, or per beat), and a little noise in the phase makes the lines crawl like current.

Passes (all at the effect's size; the modulator at half size):
  1. modulator: the picture's luma, blurred by Smooth (a soft modulator gives smooth bends, a sharp one gives
     jagged ones).
  2. carrier: phase = scan coordinate x Lines + modulator x Depth - flow; antialiased lines of constant pixel
     width (fwidth); where the lines get closer than a couple of pixels they turn into their average light plus
     Edge Glow (no moire, the bunched edges just burn); colors from the picture or a tint; Trails keep a decaying
     copy of the last frame (feedback, like a video synth's loop).
  3. glow: a quarter-size blur of the bright lines added back (Glow; 0 = crisp).
"""
import math

from ...engine.core import P, register
from ...engine.neuronal import GLSL_COMUN
from ._base import FXBase

MOD_SRC = GLSL_COMUN + """uniform float uSuave, uAnalog, uT; out vec4 fragColor;
void main(){
 vec2 uv = vUV.st;
 float fila = floor(uv.y*uTDOutputInfo.res.w);
 uv.x += (h21(vec2(fila, floor(uT*30.0))) - 0.5)*uAnalog*0.004 + sin(uv.y*40.0 + uT*7.0)*uAnalog*0.002;
 vec2 px = 1.0/uTDOutputInfo.res.zw;
 float acc = 0.0, wsum = 0.0;
 // golden-angle spiral: a round blur of radius Smooth (in modulator pixels) in one pass
 for(int i = 0; i < 16; i++){
   float r = sqrt((float(i) + 0.5)/16.0)*uSuave;
   float a = float(i)*2.39996;
   vec4 c = texture(sTD2DInputs[0], uv + vec2(cos(a), sin(a))*r*px);
   vec3 rgb = c.a > 1e-5 ? c.rgb/c.a : c.rgb;
   float w = 1.0 - 0.5*float(i)/16.0;
   acc += sf_luma(clamp(rgb, 0.0, 4.0))*w; wsum += w;
 }
 fragColor = vec4(acc/wsum, 0.0, 0.0, 1.0);
}"""

FM_SRC = """uniform float uFreq, uProf, uFase, uAng, uRadial, uGrosor, uBorde, uCorriente, uImagen, uEstela,
  uAnalog, uT, uNucleo, uSombra;
uniform int uBipolar, uColor;
uniform vec3 uTinte;
out vec4 fragColor;
void main(){
 vec2 uv = vUV.st;
 vec2 res = uTDOutputInfo.res.zw;
 float asp = res.x/res.y;
 float fila = floor(uv.y*res.y);
 // Analog: rows slip sideways a little (unstable sync) and the colors split
 vec2 uvs = uv + vec2(sin(uv.y*40.0 + uT*7.0)*uAnalog*0.002, 0.0);
 vec4 ci = texture(sTD2DInputs[0], uvs);
 vec3 img = ci.a > 1e-5 ? ci.rgb/ci.a : ci.rgb;
 if(uAnalog > 0.0){
   float o = uAnalog*0.004;
   vec4 cr = texture(sTD2DInputs[0], uvs + vec2(o, 0.0)), cb = texture(sTD2DInputs[0], uvs - vec2(o, 0.0));
   img.r = cr.a > 1e-5 ? cr.r/cr.a : cr.r;
   img.b = cb.a > 1e-5 ? cb.b/cb.a : cb.b;
 }
 float m = texture(sTD2DInputs[1], uv).r;
 float drv = uBipolar == 1 ? m*2.0 - 1.0 : m;        // the modulation driver
 // scan coordinate: straight lines at Angle, bent towards rings around the center by Radial
 vec2 p = (uv - 0.5)*vec2(asp, 1.0);
 float s = mix(dot(p, vec2(cos(uAng), sin(uAng))), length(p)*1.6, uRadial);
 // current: a little noise in the phase that crawls along the lines
 float n = TDSimplexNoise(vec3(p*vec2(90.0, 90.0), uT*6.0))*0.6 + TDSimplexNoise(vec3(p*18.0, uT*2.3))*0.4;
 float fase = s*uFreq + drv*uProf - uFase + n*uCorriente*0.35;
 float d = abs(fract(fase + 0.5) - 0.5);              // distance to the nearest line, in carrier cycles
 float fw = max(fwidth(fase), 1e-4);                 // cycles per pixel here
 // width: brighter parts get thicker lines when Shade is on (the picture reads through the lines)
 float w = uGrosor*0.5*mix(1.0, mix(0.25, 1.0, smoothstep(0.0, 0.9, m)), uSombra);
 w = max(w, fw*0.5);                                  // never thinner than about one pixel
 float linea = 1.0 - smoothstep(w, w + fw*1.25, d);
 // lines closer than ~2 px: their average light (no moire), and the bunched edges burn
 float denso = smoothstep(0.25, 0.7, fw);
 linea = mix(linea, min(0.8, 1.6*w + 0.08), denso);
 vec2 tx = 1.0/vec2(textureSize(sTD2DInputs[1], 0));
 float gx = texture(sTD2DInputs[1], uv + vec2(tx.x, 0.0)).r - texture(sTD2DInputs[1], uv - vec2(tx.x, 0.0)).r;
 float gy = texture(sTD2DInputs[1], uv + vec2(0.0, tx.y)).r - texture(sTD2DInputs[1], uv - vec2(0.0, tx.y)).r;
 float borde = smoothstep(0.02, 0.25, length(vec2(gx, gy))*(0.4 + uProf*0.15));
 float luz = linea*(0.35 + 0.55*smoothstep(0.0, 0.8, m))*(1.0 + uBorde*borde*1.6);
 // color: the picture's own color pushed towards its pure hue, or the tint; a white-hot core on bright lines
 vec3 base = uColor == 0 ? img/max(max(img.r, max(img.g, img.b)), 0.08) : uTinte;
 base = mix(vec3(dot(base, vec3(0.333))), base, 1.25);
 vec3 col = clamp(base, 0.0, 1.5)*luz;
 col += vec3(1.0)*pow(clamp(luz, 0.0, 1.5), 3.0)*0.35*uNucleo;
 vec3 o = img*uImagen*(1.0 - 0.6*clamp(linea, 0.0, 1.0)) + col;
 // Trails: the last frame fades instead of vanishing (a video synth's feedback loop)
 vec3 prev = texture(sTD2DInputs[2], uv).rgb;
 o = max(o, prev*uEstela);
 fragColor = vec4(o, 1.0);
}"""

BRILLO_SRC = """out vec4 fragColor;
void main(){
 vec2 tx = 1.0/vec2(textureSize(sTD2DInputs[0], 0));
 vec3 c = vec3(0.0);
 for(int i = -1; i <= 2; i++) for(int j = -1; j <= 2; j++)
   c += texture(sTD2DInputs[0], vUV.st + (vec2(i, j) - 0.5)*tx).rgb;
 c /= 16.0;
 fragColor = vec4(max(c - 0.45, 0.0), 1.0);          // only the bright lines glow
}"""

DESENFOQUE_SRC = """uniform vec2 uDir; out vec4 fragColor;
void main(){
 vec2 tx = uDir/vec2(textureSize(sTD2DInputs[0], 0));
 const float w[5] = float[5](0.227, 0.195, 0.122, 0.054, 0.016);
 vec4 c = texture(sTD2DInputs[0], vUV.st)*w[0];
 for(int i = 1; i < 5; i++){
   c += texture(sTD2DInputs[0], vUV.st + tx*float(i))*w[i];
   c += texture(sTD2DInputs[0], vUV.st - tx*float(i))*w[i];
 }
 fragColor = c;
}"""

SALIDA_SRC = """uniform float uGlow; out vec4 fragColor;
void main(){
 vec3 c = texture(sTD2DInputs[0], vUV.st).rgb + texture(sTD2DInputs[1], vUV.st).rgb*uGlow*1.2;
 vec3 x = max(c - 0.85, 0.0);
 c = min(c, 0.85) + 0.15*(1.0 - exp(-x/0.15));         // soft shoulder: burning lines roll into white
 fragColor = TDOutputSwizzle(vec4(c, 1.0));
}"""


@register
class Modular(FXBase):
    TYPE, LABEL = "fx.modular", "Modular FM"
    BASE = "modular"
    ORDER = 600
    HELP = ("Video frequency modulation, like an analog modular video synth: a carrier of thin scan lines whose "
            "phase is pushed by the picture's brightness. Flat areas give straight lines, shapes bend them, and on "
            "the edges they bunch into bright electric contours that outline everything. Lines = how many lines, "
            "Depth = how hard the picture bends them, Polarity = Unipolar (bright pushes one way) or Bipolar (dark "
            "and bright push opposite ways), Angle / Radial = scan direction (straight or rings), Speed = flow "
            "(Sync = BPM to move with the beat), Current = crawling electric jitter, Edge Glow = how much the "
            "contours burn, Width and Shade = line thickness (Shade: bright parts get thicker lines), Smooth = soft "
            "or jagged bends, Image = how much of the picture stays under the lines, Trails = feedback, "
            "Analog = sync wobble and color split, Glow = bloom (0 = crisp).")
    KNOBS = ["frecuencia", "profundidad", "velocidad", "angulo", "radial", "corriente", "borde", "grosor",
             "suave", "imagen", "estela", "pulso", "analogo", "brillo", "mezcla"]
    PARAMS = [
        P("frecuencia", "float", 90.0, "Lines", 4, 400, help="Carrier lines across the screen's height."),
        P("profundidad", "float", 6.0, "Depth", 0, 40,
          help="How many line spacings the picture's brightness pushes the lines (0 = straight lines)."),
        P("polaridad", "menu", "bipolar", "Polarity", options=["unipolar", "bipolar"],
          option_labels=["Unipolar", "Bipolar"],
          help="Unipolar: brightness pushes the lines one way. Bipolar: mid gray stays, dark and bright push "
               "opposite ways (bends both ways around each shape)."),
        P("velocidad", "float", 0.6, "Speed", -8, 8, help="Carrier flow, in line spacings per second (or per beat)."),
        P("ritmo", "menu", "libre", "Sync", options=["libre", "bpm"], option_labels=["Free (s)", "BPM (beats)"]),
        P("angulo", "float", 90.0, "Angle", -180, 180, help="Scan direction in degrees (90 = horizontal lines)."),
        P("radial", "float", 0.0, "Radial", 0, 1, help="0 = straight scan lines, 1 = rings around the center."),
        P("corriente", "float", 0.35, "Current", 0, 2, help="Electric jitter crawling along the lines."),
        P("borde", "float", 0.6, "Edge Glow", 0, 3, help="How much the bunched lines on the edges burn."),
        P("grosor", "float", 0.14, "Width", 0.02, 0.9, help="Line thickness, as a part of the line spacing."),
        P("sombra", "bool", True, "Shade", help="Bright parts get thicker lines: the picture reads through them."),
        P("suave", "float", 3.0, "Smooth", 0, 16,
          help="Blur of the modulator: high = smooth flowing bends, 0 = jagged bends that follow every detail."),
        P("imagen", "float", 0.15, "Image", 0, 1, help="How much of the picture stays visible under the lines."),
        P("color", "menu", "imagen", "Color", options=["imagen", "tinte"], option_labels=["Image", "Tint"],
          help="Image = each line takes the picture's own color (pushed to its pure hue). Tint = one color."),
        P("tinte", "rgb", [0.35, 0.85, 1.0], "Tint Color", enable_if=("color", ["tinte"])),
        P("nucleo", "float", 1.0, "Hot Core", 0, 2, help="White-hot center on the brightest lines."),
        P("estela", "float", 0.0, "Trails", 0, 0.97, help="Feedback: how much of the last frame survives."),
        P("pulso", "float", 0.0, "Beat Pulse", 0, 3, help="Depth jumps on every beat and settles."),
        P("analogo", "float", 0.0, "Analog", 0, 2, help="Unstable sync (rows slip) and RGB split."),
        P("brillo", "float", 0.0, "Glow", 0, 1.5, help="Bloom on the bright lines (0 = crisp)."),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self._fase = 0.0
        self._t_previo = None

    def _avanzar(self):
        """Carrier phase = integral of Speed, so turning Speed live never makes the lines jump; a timeline jump
        resets it to t x Speed, so exports repeat the preview."""
        g = self.graph
        bpm = self.p("ritmo") == "bpm"
        t = float(g.beat if bpm else g.t)
        v = float(self.p("velocidad"))
        d = None if self._t_previo is None else t - self._t_previo
        if d is None or not (0.0 <= d <= (2.0 if bpm else 0.5)):
            self._fase = t * v
        else:
            self._fase += d * v
        self._t_previo = t
        return self._fase

    def _buf(self, attr, size, clear=False):
        tex = getattr(self, attr, None)
        nuevo = tex is None or tex.size != tuple(size)
        fbo = self.target(size=size, attr=attr, dtype="f2")
        if nuevo and clear:
            fbo.clear(0, 0, 0, 0)
        return getattr(self, attr), fbo

    def procesar(self):
        g, gpu = self.graph, self.gpu
        src = self.input_tex(0)
        if src is None:
            return
        w, h = self.out_size()
        mw, mh = max(8, w // 2), max(8, h // 2)
        # 1. modulator (half size)
        mod, mod_fbo = self._buf("_mod", (mw, mh))
        gpu.run(gpu.program(MOD_SRC), mod_fbo, [src],
                {"uSuave": float(self.p("suave")), "uAnalog": float(self.p("analogo")), "uT": float(g.t)})
        # 2. carrier, with the last frame for Trails
        prev, _ = self._buf("_fm_a", (w, h), clear=True)
        nuevo, nuevo_fbo = self._buf("_fm_b", (w, h), clear=True)
        prof = float(self.p("profundidad"))
        pulso = float(self.p("pulso"))
        if pulso > 0:
            f = float(g.beat) % 1.0
            prof *= 1.0 + pulso * math.exp(-f * 6.0)
        gpu.run(gpu.program(FM_SRC), nuevo_fbo, [src, mod, prev], {
            "uFreq": float(self.p("frecuencia")), "uProf": prof, "uFase": self._avanzar(),
            "uAng": math.radians(float(self.p("angulo"))), "uRadial": float(self.p("radial")),
            "uGrosor": float(self.p("grosor")), "uBorde": float(self.p("borde")),
            "uCorriente": float(self.p("corriente")), "uImagen": float(self.p("imagen")),
            "uEstela": float(self.p("estela")), "uAnalog": float(self.p("analogo")), "uT": float(g.t),
            "uNucleo": float(self.p("nucleo")), "uSombra": 1.0 if self.p("sombra") else 0.0,
            "uBipolar": 1 if self.p("polaridad") == "bipolar" else 0,
            "uColor": 0 if self.p("color") == "imagen" else 1, "uTinte": tuple(self.p("tinte"))[:3]})
        self._fm_a, self._fm_b = self._fm_b, self._fm_a
        self._fm_a_fbo, self._fm_b_fbo = self._fm_b_fbo, self._fm_a_fbo
        lineas = self._fm_a
        # 3. glow (quarter size) and output
        glow = float(self.p("brillo"))
        if glow > 0:
            qw, qh = max(4, w // 4), max(4, h // 4)
            ga, ga_fbo = self._buf("_gl_a", (qw, qh))
            gb, gb_fbo = self._buf("_gl_b", (qw, qh))
            gpu.run(gpu.program(BRILLO_SRC), ga_fbo, [lineas])
            gpu.run(gpu.program(DESENFOQUE_SRC), gb_fbo, [ga], {"uDir": (1.6, 0.0)})
            gpu.run(gpu.program(DESENFOQUE_SRC), ga_fbo, [gb], {"uDir": (0.0, 1.6)})
            halo = ga
        else:
            halo = lineas
        gpu.run(gpu.program(SALIDA_SRC), self.target(), [lineas, halo], {"uGlow": glow})
