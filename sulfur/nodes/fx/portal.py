"""SULFUR - fx.portal: the owner's M4GICO glitch rig as one effect.

The rig (Pixabay-style thunder video -> soft inverted Threshold -> luminance-difference Composite with the
picture; that image displaces a Feedback with a huge offset and Extend = stretch, an inverted Level
(opacity 0.921) and a Difference with a soft Threshold close the loop; Lookup by luma + Level gamma 0.8
at the end; every TOP 8-bit) is computed here in two passes at the input's resolution:

  1. state pass (8-bit, ping-pong): storm mask, luminance difference, stretched displacement of the last
     state, inverted level, difference. Every step rounds to 8 bits like the rig's TOPs, because the
     clamping and rounding are what make the image flip between positive and negative and settle.
  2. output pass: luma, gamma 0.8, optional image colors.

The storm is the rig's own thunder clip (`sulfur/assets/thunder.mp4`, played at 3x like the rig's Movie File In,
or any clip chosen in Thunder Clip). The clip is the owner's (a Resolume content pack), so it is NOT in the public
repo (.gitignore): without it, or with Storm = Internal, an internal storm stands in: soft cloud noise whose
brightness jumps between black, full flashes and half-lit patches (Storm Rate, or per beat with Sync = BPM).
"""
import math
import os

import moderngl

from ...engine.core import P, register
from ..tops import paletas
from ._base import FXBase

PALETA_GLSL = paletas.GLSL

COMUN = """
float q(float x){ return floor(clamp(x, 0.0, 1.0)*255.0 + 0.5)/255.0; }
vec3 q3(vec3 x){ return floor(clamp(x, 0.0, 1.0)*255.0 + 0.5)/255.0; }
"""

PASO_SRC = COMUN + """uniform float uImg, uPortal, uEdge, uStretch, uMedio, uGlow, uContraste, uFeedback, uEnv, uNubes, uT, uSem;
uniform int uExt, uBorde, uModo;
uniform sampler2D uTrueno;
out vec4 fragColor;
float nubes(vec2 uv){
 vec2 asp = vec2(uTDOutputInfo.res.z/uTDOutputInfo.res.w, 1.0);
 vec3 p = vec3(uv*asp*uNubes + uSem*7.31, uT*0.12);
 float n = TDSimplexNoise(p)*0.55 + TDSimplexNoise(p*2.03 + 3.7)*0.3 + TDSimplexNoise(p*4.1 + 9.1)*0.15;
 return 0.5 + 0.5*n;
}
void main(){
 vec2 uv = vUV.st;
 vec4 ci = texture(sTD2DInputs[0], uv);
 vec3 img = ci.a > 1e-5 ? ci.rgb/ci.a : ci.rgb;
 vec3 l3 = q3(img*uImg);                                         // Level (image brightness)
 float m2;                                                       // storm mask: Threshold, inverted, soft 0.5
 if(uExt == 1) m2 = texture(sTD2DInputs[2], uv).g;
 else if(uExt == 2){                   // the thunder clip (BGRA rows top first): Threshold 0.621, soft 0.5, inverted
   float L = sf_luma(texture(uTrueno, vec2(uv.x, 1.0 - uv.y)).bgr);
   m2 = q(1.0 - smoothstep(uPortal - 0.5, uPortal + 0.5 + 1e-5, q(L)));
 } else {
   float c = nubes(uv);
   float L = clamp(uEnv*1.7*(0.35 + 0.65*c) - 0.15*(1.0 - uEnv), 0.0, 1.0);
   m2 = q(1.0 - smoothstep(uPortal - 0.5, uPortal + 0.5 + 1e-5, L));
 }
 float c4 = q(abs(sf_luma(l3) - m2));                            // Composite: luminance difference
 float s1 = q(1.0 - smoothstep(uEdge - 0.5, uEdge + 0.5 + 1e-5, c4));   // Threshold on green, inverted
 vec2 p = uv + (vec2(c4) - vec2(0.0, uMedio))*uStretch;          // Displace: map - midpoint (0,1), Extend stretch
 if(uBorde == 0) p = clamp(p, 0.0, 1.0); else p = 1.0 - abs(mod(p, 2.0) - 1.0);
 vec4 F = texture(sTD2DInputs[1], p);
 if(uModo == 1){                       // color trail: the video's colors dragged along the same path
   fragColor = vec4(q3(mix(img, F.rgb, uFeedback)), 1.0);
   return;
 }
 F = vec4(q3(F.rgb), q(F.a));
 float a = F.a;                                                  // Level: invert first (TD order)
 vec3 rgb = a > 1e-5 ? F.rgb/a : F.rgb;
 rgb = 1.0 - rgb;
 rgb *= uGlow;
 rgb = pow(max(rgb, 0.0), vec3(1.0/1.24));
 rgb = (rgb - 0.5)*uContraste + 0.5;
 a *= uFeedback;
 vec3 l2 = q3(rgb*a);
 fragColor = vec4(q3(abs(l2 - vec3(s1))), 1.0);                  // Composite: difference, alpha 1
}"""

SALIDA_SRC = COMUN + PALETA_GLSL + """uniform float uColor, uTono, uSat, uFaseColor; uniform int uModoColor;
out vec4 fragColor;
vec3 hsv2rgb(vec3 c){ vec3 p = abs(fract(c.xxx + vec3(0.0, 2.0/3.0, 1.0/3.0))*6.0 - 3.0);
                      return c.z*mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y); }
vec3 girar_tono(vec3 c, float h){          // hue rotation that keeps the brightness (YIQ)
 float a = h*6.2831853, co = cos(a), si = sin(a);
 vec3 yiq = mat3(0.299, 0.596, 0.211, 0.587, -0.274, -0.523, 0.114, -0.322, 0.312)*c;
 yiq.yz = mat2(co, si, -si, co)*yiq.yz;
 return max(mat3(1.0, 1.0, 1.0, 0.956, -0.272, -1.106, 0.621, -0.647, 1.703)*yiq, 0.0);
}
void main(){
 vec3 e = texture(sTD2DInputs[0], vUV.st).rgb;
 float g = q(pow(q(sf_luma(e)), 1.0/0.8));                        // Lookup by luma, Level gamma 0.8
 vec4 ci = texture(sTD2DInputs[1], vUV.st);
 vec3 img = ci.a > 1e-5 ? ci.rgb/ci.a : ci.rgb;
 vec3 rastro = texture(sTD2DInputs[2], vUV.st).rgb;               // the video's colors, dragged like the portal
 vec3 col = mix(img, rastro, 0.6);
 float m = max(col.r, max(col.g, col.b));
 // the portal sets the value (HSV V), the video its hue and saturation: bright parts stay in the video's
 // pure color instead of going white, dark parts go dark in that color
 vec3 tinte = mix(vec3(g), col/max(m, 1e-4)*g, smoothstep(0.02, 0.1, m));
 vec3 c = mix(vec3(g), tinte, uColor);
 if(uModoColor == 1){                  // Palette: the portal's light read through a color ramp (gradient map)
   c = mix(vec3(g), rampa(g).rgb, uColor);
 } else if(uModoColor == 2){           // Rainbow: the hue follows the light and slides over time
   float e2 = sf_luma(texture(sTD2DInputs[0], vUV.st + vec2(0.003, 0.0)).rgb);
   float h = fract(g*0.85 + e2*0.25 + uFaseColor);
   c = mix(vec3(g), hsv2rgb(vec3(h, 0.85, g)), uColor);
 }
 if(uTono != 0.0) c = girar_tono(c, uTono);
 float l = sf_luma(c);
 c = max(mix(vec3(l), c, uSat), 0.0);
 fragColor = TDOutputSwizzle(vec4(c, 1.0));
}"""


def _h(k, sem):
    """Repeatable random number in [0, 1) for step k."""
    x = math.sin(k * 127.1 + sem * 311.7 + 0.5) * 43758.5453
    return x - math.floor(x)


@register
class Portal(FXBase):
    TYPE, LABEL = "fx.portal", "Portal"
    BASE = "portal"
    ORDER = 610
    HELP = ("A storm opens glitch portals inside the image: soft clouds flash between black and white, cut the "
            "picture by luminance difference, and that cut drags the last frame with a huge offset, so pixels "
            "stretch from the edges into the image; each frame is inverted and differenced again, so it flips "
            "between positive and negative and settles. Portal = how much of the storm opens holes, Storm Rate "
            "= how often the flashes change (Sync = BPM for beats), Stretch = how far pixels are dragged, Offset = the drag's direction (1 = down a whole screen like the rig, "
            "0 = only diagonal), "
            "Feedback = how long the trails live, Edge = where the cut lines fall, Glow and Contrast = the "
            "inverted level, Image = picture brightness, Colors = Video colors (the picture's own hues), Palette (a "
            "color ramp painted on the portal's light) or Rainbow; Color = how much (0 = black and white like the "
            "original rig), Hue and Saturation on top. Built from the M4GICO rig.")
    KNOBS = ["portal", "vel_trueno", "tormenta", "nubes", "estirar", "desfase", "feedback", "borde", "brillo", "contraste", "imagen",
             "color", "tono", "saturacion", "vel_color", "semilla", "mezcla"]
    PARAMS = [
        P("portal", "float", 0.621, "Portal", 0, 1.5,
          help="Threshold of the storm: lower = the flashes open more of the image."),
        P("fuente", "menu", "video", "Storm", options=["video", "interna"],
          option_labels=["Thunder Clip", "Internal"],
          help="Thunder Clip = the rig's own thunder video (sulfur/assets/thunder.mp4, or the clip below). "
               "Internal = generated clouds (used too when the clip is missing)."),
        P("trueno", "file", "", "Thunder Clip",
          help="Another storm video. Empty = SULFUR's thunder.mp4 (sulfur/assets)."),
        P("vel_trueno", "float", 3.0, "Clip Speed", 0, 10, help="Thunder clip speed (the rig plays it at 3x)."),
        P("tormenta", "float", 3.0, "Storm Rate", 0, 30,
          help="How often the storm changes between dark, flash and half-lit (per second, or per beat with "
               "Sync = BPM). 0 = frozen."),
        P("ritmo", "menu", "libre", "Sync", options=["libre", "bpm"], option_labels=["Free (Hz)", "BPM (beats)"]),
        P("nubes", "float", 1.6, "Clouds", 0.2, 8, help="Size of the storm clouds: low = big soft shapes."),
        P("estirar", "float", 1.0, "Stretch", 0, 2,
          help="How far the last frame is dragged: the stretched pixels come from the image's edges."),
        P("desfase", "float", 1.0, "Offset", -1, 1,
          help="The Displace midpoint's vertical value (the rig's 1): 1 drags the picture down a whole screen "
               "(long stretched pixels), 0 only drags it diagonally by its brightness, negative drags it up."),
        P("feedback", "float", 0.921, "Feedback", 0, 1, help="How much of the last frame survives each frame."),
        P("borde", "float", 0.528, "Edge", 0, 1.5, help="Threshold of the cut lines (the rig's thresh1)."),
        P("brillo", "float", 1.08, "Glow", 0, 3, help="Brightness of the inverted feedback (the rig's level2)."),
        P("contraste", "float", 1.5, "Contrast", 0, 4, help="Contrast of the inverted feedback."),
        P("imagen", "float", 1.0, "Image", 0, 2, help="Brightness of the picture before the cut (the rig's level3)."),
        P("color", "float", 1.0, "Color", 0, 1,
          help="1 = the video's own colors (the portal gives the light, the video its hue and saturation, like a "
               "Luminosity blend); 0 = black and white like the original rig."),
        P("modo_color", "menu", "video", "Colors", options=["video", "paleta", "arcoiris"],
          option_labels=["Video colors", "Palette", "Rainbow"],
          help="Video colors: the picture's own hues (a black and white input stays black and white). Palette: the "
               "portal's light painted with a color ramp. Rainbow: the hue follows the light and slides over time. "
               "Color sets how much of it (0 = black and white)."),
        P("paleta", "menu", "neon", "Palette", options=paletas.IDS, option_labels=paletas.NOMBRES,
          help="The color ramp of Colors = Palette (dark parts take the left of the ramp, bright ones the right)."),
        P("tono", "float", 0.0, "Hue", -0.5, 0.5, help="Turns every color around the color wheel."),
        P("saturacion", "float", 1.0, "Saturation", 0, 2),
        P("vel_color", "float", 0.1, "Color Speed", 0, 2, help="Rainbow: how fast the colors slide (turns per second)."),
        P("semilla", "float", 0.0, "Seed", 0, 100, help="Another storm."),
        P("extremos", "menu", "estirar", "Edges", options=["estirar", "espejo"], option_labels=["Stretch", "Mirror"],
          help="What the drag picks up past the image's edges: stretched edge pixels (the rig) or a mirror."),
        P("reiniciar", "button", None, "Reset", help="Clears the trails."),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self._mascara_ext = None        # tests: a ready storm mask texture instead of the internal storm
        self._lector = None             # the thunder clip's reader (tops.video._Lector), opened on first use
        self._lector_ruta = None
        self._lector_idx = -1

    def on_button(self, name):
        if name == "reiniciar":
            for attr in ("_est_a", "_est_b", "_col_a", "_col_b"):
                fbo = getattr(self, attr + "_fbo", None)
                if fbo is not None:
                    fbo.clear(0, 0, 0, 0)

    def _envolvente(self):
        """Storm brightness now: each step is dark, a full flash or half-lit, with a quick fade between steps
        and a little flicker while it is lit (like the thunder clip the rig used)."""
        g = self.graph
        v = max(0.0, float(self.p("tormenta")))
        sem = float(self.p("semilla"))
        if v <= 0:
            pos = 0.0
        else:
            pos = (g.beat if self.p("ritmo") == "bpm" else g.t) * v
        k, f = math.floor(pos), pos - math.floor(pos)

        def nivel(i):
            r, r2 = _h(i, sem), _h(i + 0.37, sem)
            if r < 0.4:
                return 0.02 * r2
            if r < 0.75:
                return 0.85 + 0.15 * r2
            return 0.15 + 0.6 * r2
        e = nivel(k - 1) + (nivel(k) - nivel(k - 1)) * (lambda x: x * x * (3 - 2 * x))(min(1.0, f / 0.2))
        if e > 0.3:
            e *= 0.9 + 0.1 * _h(math.floor(g.t * 24), sem + 5)
        return e

    def _con_clip(self):
        return self.p("fuente") == "video" and self._ruta_trueno() is not None

    def perillas(self):
        # the rack shows only the knobs of the storm in use
        fuera = ("tormenta", "nubes", "semilla") if self._con_clip() else ("vel_trueno",)
        if self.p("modo_color") != "arcoiris":
            fuera += ("vel_color",)
        return [p for p in super().perillas() if p.name not in fuera]

    def controles(self):
        return [p for p in super().controles() if not (p.name == "ritmo" and self._con_clip())
                and not (p.name == "paleta" and self.p("modo_color") != "paleta")]

    def _ruta_trueno(self):
        ruta = self.p("trueno") or ""
        if not ruta:
            ruta = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "assets", "thunder.mp4")
        return ruta if os.path.exists(ruta) else None

    def _trueno(self):
        """This frame of the thunder clip as a texture (None = use the internal storm). The clip follows the
        timeline (t x fps x Clip Speed, looped), so an export repeats the preview exactly."""
        if self.p("fuente") != "video":
            return None
        ruta = self._ruta_trueno()
        if ruta != self._lector_ruta:
            self._cerrar_lector()
            self._lector_ruta = ruta
            if ruta is not None:
                try:
                    from ..tops.video import _Lector
                    self._lector = _Lector(ruta)
                    w, h = self._lector.w, self._lector.h
                    if h > 540:                  # a soft thresholded cloud: half HD is plenty, and cheaper
                        self._lector.escala_a = (max(2, int(w * 540 / h)) // 2 * 2, 540)
                except Exception as e:
                    self._lector = None
                    self.error = f"Thunder clip: {e}"[:160]
        L = self._lector
        if L is None:
            return None
        idx = int(self.graph.t * L.vfps * float(self.p("vel_trueno"))) % max(1, L.n)
        if self.graph.offline:
            fr = L.get(idx)
        else:
            L.target = idx
            fr = L.frame
        if fr is None:
            return getattr(self, "_tex_trueno", None)
        h, w = fr.shape[:2]
        tex = getattr(self, "_tex_trueno", None)
        if tex is None or tex.size != (w, h):
            if tex is not None:
                self.gpu.idle()
                tex.release()
            tex = self.ctx.texture((w, h), 4, dtype="f1")
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._tex_trueno = tex
            self._lector_idx = -1
        if L.frame_idx != self._lector_idx or self.graph.offline:
            tex.write(fr.tobytes())
            self._lector_idx = L.frame_idx
        return tex

    def _cerrar_lector(self):
        if self._lector is not None:
            self._lector.close()
        self._lector = None

    def destroy(self):
        self._cerrar_lector()
        super().destroy()

    def _estado(self, attr, size):
        tex = getattr(self, attr, None)
        nuevo = tex is None or tex.size != size or tex.dtype != "f1"
        fbo = self.target(size=size, attr=attr, dtype="f1")
        if nuevo:
            fbo.clear(0, 0, 0, 0)
        return getattr(self, attr), fbo

    def procesar(self):
        g, gpu = self.graph, self.gpu
        src = self.input_tex(0)
        if src is None:
            return
        size = tuple(self.out_size())
        prev, _ = self._estado("_est_a", size)
        nuevo, nuevo_fbo = self._estado("_est_b", size)
        ext = self._mascara_ext
        trueno = None if ext is not None else self._trueno()
        u = {
            "uImg": self.p("imagen"), "uPortal": self.p("portal"), "uEdge": self.p("borde"),
            "uStretch": self.p("estirar"), "uMedio": self.p("desfase"), "uGlow": self.p("brillo"), "uContraste": self.p("contraste"),
            "uFeedback": self.p("feedback"), "uEnv": self._envolvente(), "uNubes": self.p("nubes"),
            "uT": g.t, "uSem": self.p("semilla"),
            "uExt": 1 if ext is not None else (2 if trueno is not None else 0),
            "uBorde": 0 if self.p("extremos") == "estirar" else 1}
        prog = gpu.program(PASO_SRC)
        if trueno is not None:
            trueno.use(location=7)
            prog["uTrueno"].value = 7
        gpu.run(prog, nuevo_fbo, [src, prev, ext if ext is not None else src], dict(u, uModo=0))
        color = float(self.p("color")) > 0.0 and self.p("modo_color") == "video"
        if color:                       # same drag for a color copy of the video (only when it is shown)
            cprev, _ = self._estado("_col_a", size)
            _, cfbo = self._estado("_col_b", size)
            gpu.run(prog, cfbo, [src, cprev, ext if ext is not None else src], dict(u, uModo=1))
            self._col_a, self._col_b = self._col_b, self._col_a
            self._col_a_fbo, self._col_b_fbo = self._col_b_fbo, self._col_a_fbo
        # swap: the new state is next frame's "last frame"
        self._est_a, self._est_b = self._est_b, self._est_a
        self._est_a_fbo, self._est_b_fbo = self._est_b_fbo, self._est_a_fbo
        fbo = self.target()
        psal = gpu.program(SALIDA_SRC)
        rampa = paletas.uniforms(paletas.claves(self.p("paleta")))
        for k in ("uRPos", "uRCol"):            # the compiler trims unused array tails
            if k in psal:
                rampa[k] = rampa[k][:psal[k].array_length]
        gpu.run(psal, fbo, [self._est_a, src, self._col_a if color else src],
                dict(rampa, uColor=self.p("color"),
                     uModoColor=["video", "paleta", "arcoiris"].index(self.p("modo_color")),
                     uTono=float(self.p("tono")), uSat=float(self.p("saturacion")),
                     uFaseColor=float(g.t) * float(self.p("vel_color")) % 1.0))
