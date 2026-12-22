"""SULFUR - top.rayos: 'God Rays'. Light that streams out of the bright areas towards the viewer, as if it
scattered through smoke or dust (screen-space volumetric light scattering, GPU Gems 3 ch. 13).

Cheap on purpose: the bright parts are taken at half resolution, smeared towards the Light Position in two
radial passes (a long one with 32 steps and a short one that fills its gaps: ~1000 samples for the price of 64,
with a per-pixel random start so there are no bands), and added back on the full-resolution image.
"""
from ...engine.core import P, TOP, register
from ._base import TOPBase

RAYOS_PRE = """uniform float uU, uS, uSat; out vec4 fragColor;
void main(){ vec2 px = uTD2DInfos[0].res.xy; vec4 c = vec4(0.0);
 c += texture(sTD2DInputs[0], vUV.st + px*vec2(-0.5,-0.5)); c += texture(sTD2DInputs[0], vUV.st + px*vec2(0.5,-0.5));
 c += texture(sTD2DInputs[0], vUV.st + px*vec2(-0.5,0.5)); c += texture(sTD2DInputs[0], vUV.st + px*vec2(0.5,0.5)); c *= 0.25;
 float l = max(max(c.r, c.g), c.b); float k = smoothstep(uU - uS, uU + uS + 1e-5, l);
 float sat = (l - min(min(c.r, c.g), c.b))/max(l, 1e-4);   // 0 = gray, 1 = pure color
 k *= mix(1.0, smoothstep(0.25, 0.75, sat), uSat);
 fragColor = vec4(c.rgb*k, 1.0); }"""

RAYOS_RADIAL = """uniform vec2 uC; uniform float uLen, uDecay; out vec4 fragColor;
float hash(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233)))*43758.5453); }
void main(){
 vec2 uv = vUV.st;
 vec2 d = (uv - uC)*uLen/32.0;
 vec2 p = uv - d*hash(gl_FragCoord.xy);            // random start: no bands
 vec3 acc = vec3(0.0); float w = 1.0, tot = 0.0;
 for(int i = 0; i < 32; i++){ acc += texture(sTD2DInputs[0], p).rgb*w; tot += w; w *= uDecay; p -= d; }
 fragColor = vec4(acc/max(tot, 1e-4), 1.0); }"""

RAYOS_FIN = """uniform float uI; uniform vec3 uTinte; uniform int uSolo; out vec4 fragColor;
void main(){ vec4 c = texture(sTD2DInputs[0], vUV.st); vec3 r = texture(sTD2DInputs[1], vUV.st).rgb*uI*uTinte;
 if(uSolo == 1){ fragColor = vec4(r, 1.0); return; }
 fragColor = TDOutputSwizzle(vec4(c.rgb + r, max(c.a, clamp(max(max(r.r, r.g), r.b), 0.0, 1.0)))); }"""


@register
class RayosDivinos(TOPBase):
    TYPE, LABEL, CAT = "top.rayos", "God Rays", "Filters"
    BASE = "godrays"
    ORDER = 141
    HELP = ("Light streaming out of the bright areas towards the Light Position, as if it scattered through "
            "smoke or dust (volumetric light). Put it after a Render: a glowing core inside particles shines "
            "through every gap.")
    INPUTS = [("Input", TOP)]
    PARAMS = [
        P("centro", "xy", [0.5, 0.5], "Light Position", 0, 1, help="Where the light comes from (0-1, 0.5 = center)."),
        P("umbral", "float", 0.35, "Threshold", 0, 2, help="Only parts brighter than this cast rays."),
        P("suavidad", "float", 0.25, "Softness", 0, 1),
        P("saturado", "float", 0.0, "Colored Only", 0, 1,
          help="1 = only colored light casts rays (a red core), not white or gray highlights."),
        P("longitud", "float", 0.6, "Length", 0, 2, help="How far the rays reach (1 = from the light to the pixel)."),
        P("caida", "float", 0.97, "Decay", 0.8, 1.0, help="How fast the rays fade along their length."),
        P("intensidad", "float", 1.0, "Intensity", 0, 10),
        P("tinte", "rgb", [1, 1, 1], "Tint"),
        P("solo", "bool", False, "Rays only"),
    ]

    def cook(self):
        src = self.inputs_for_shader(1)[0] or self.gpu.black
        fbo = self.target()
        w, h = self.out_size()
        tam = (max(1, w // 2), max(1, h // 2))
        bufs = getattr(self, "_bufs", None)
        if bufs is None or bufs[0][0].size != tam:
            self.gpu.idle()
            for t, f in (bufs or []):
                t.release(); f.release()
            self._bufs = [(lambda t: (t, self.ctx.framebuffer([t])))(self.gpu.texture(tam)) for _ in range(3)]
        (a, fa), (b, fb), (c, fc) = self._bufs
        g = self.gpu
        g.run(g.program(RAYOS_PRE), fa, [src], {"uU": self.p("umbral"), "uS": self.p("suavidad"),
                                                  "uSat": float(self.p("saturado"))},
              sampler=self.sampler())
        cen = tuple(float(x) for x in self.p("centro"))
        largo = float(self.p("longitud"))
        rad = g.program(RAYOS_RADIAL)
        g.run(rad, fb, [a], {"uC": cen, "uLen": largo, "uDecay": float(self.p("caida"))})
        g.run(rad, fc, [b], {"uC": cen, "uLen": largo / 16.0, "uDecay": 1.0})
        g.run(g.program(RAYOS_FIN), fbo, [src, c],
              {"uI": float(self.p("intensidad")) * 1.6, "uTinte": tuple(self.p("tinte")),
               "uSolo": int(bool(self.p("solo")))})

    def release(self):
        self.gpu.idle()
        for t, f in (getattr(self, "_bufs", None) or []):
            t.release(); f.release()
        self._bufs = None
        super().release()
