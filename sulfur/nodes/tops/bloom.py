"""SULFUR - top.bloom node."""
from ...engine.core import P, TOP, register
from ._base import TOPBase


BLOOM_PRE = """uniform float uU, uS; out vec4 fragColor;
void main(){ vec2 px = uTD2DInfos[0].res.xy; vec4 c = vec4(0.0);
 c += texture(sTD2DInputs[0], vUV.st + px*vec2(-0.5,-0.5)); c += texture(sTD2DInputs[0], vUV.st + px*vec2(0.5,-0.5));
 c += texture(sTD2DInputs[0], vUV.st + px*vec2(-0.5,0.5)); c += texture(sTD2DInputs[0], vUV.st + px*vec2(0.5,0.5)); c *= 0.25;
 float l = max(max(c.r, c.g), c.b); float k = smoothstep(uU - uS, uU + uS + 1e-5, l);
 fragColor = vec4(c.rgb*k, 1.0); }"""


BLOOM_DOWN = """uniform float uSpread; out vec4 fragColor;
void main(){ vec2 h = uTD2DInfos[0].res.xy*uSpread; vec2 uv = vUV.st; vec4 s = texture(sTD2DInputs[0], uv)*4.0;
 s += texture(sTD2DInputs[0], uv - h); s += texture(sTD2DInputs[0], uv + h);
 s += texture(sTD2DInputs[0], uv + vec2(h.x, -h.y)); s += texture(sTD2DInputs[0], uv - vec2(h.x, -h.y));
 fragColor = s/8.0; }"""


BLOOM_UP = """uniform float uSpread; out vec4 fragColor;
void main(){ vec2 h = uTD2DInfos[0].res.xy*uSpread; vec2 uv = vUV.st; vec4 s = vec4(0.0);
 s += texture(sTD2DInputs[0], uv + vec2(-h.x*2.0, 0.0)); s += texture(sTD2DInputs[0], uv + vec2(-h.x, h.y))*2.0;
 s += texture(sTD2DInputs[0], uv + vec2(0.0, h.y*2.0)); s += texture(sTD2DInputs[0], uv + vec2(h.x, h.y))*2.0;
 s += texture(sTD2DInputs[0], uv + vec2(h.x*2.0, 0.0)); s += texture(sTD2DInputs[0], uv + vec2(h.x, -h.y))*2.0;
 s += texture(sTD2DInputs[0], uv + vec2(0.0, -h.y*2.0)); s += texture(sTD2DInputs[0], uv + vec2(-h.x, -h.y))*2.0;
 fragColor = s/12.0 + texture(sTD2DInputs[1], uv); }"""


BLOOM_FIN = """uniform float uI; uniform vec3 uTinte; uniform int uSolo; out vec4 fragColor;
void main(){ vec4 c = texture(sTD2DInputs[0], vUV.st); vec3 b = texture(sTD2DInputs[1], vUV.st).rgb*uI*uTinte;
 if(uSolo==1){ fragColor = vec4(b, 1.0); return; }
 fragColor = TDOutputSwizzle(vec4(c.rgb + b, max(c.a, clamp(max(max(b.r, b.g), b.b), 0.0, 1.0)))); }"""


@register
class Bloom(TOPBase):
    TYPE, LABEL, CAT = "top.bloom", "Bloom", "Filters"
    BASE = "bloom"
    ORDER = 140
    HELP = "Glow around bright areas, in floating point (never clips)."
    INPUTS = [("Input", TOP)]
    PARAMS = [
        P("umbral", "float", 0.6, "Threshold", 0, 2), P("suavidad", "float", 0.2, "Softness", 0, 1),
        P("intensidad", "float", 1.0, "Intensity", 0, 5), P("tamano", "int", 6, "Size", 1, 8),
        P("difusion", "float", 1.0, "Spread", 0.5, 2), P("tinte", "rgb", [1, 1, 1], "Tint"),
        P("solo_bloom", "bool", False, "Bloom only"),
    ]

    def cook(self):
        src = self.inputs_for_shader(1)[0] or self.gpu.black
        fbo = self.target()
        w, h = self.out_size()
        n = int(self.p("tamano"))
        sizes = []
        sw, sh = max(1, w // 2), max(1, h // 2)
        for i in range(n + 1):
            sizes.append((max(1, sw), max(1, sh)))
            sw, sh = sw // 2, sh // 2
        levels = getattr(self, "_lv", None)
        if levels is None or [t.size for t, _ in levels] != sizes:
            self.gpu.idle()
            if levels:
                for t, f in levels:
                    t.release(); f.release()
                for t, f in self._up:
                    t.release(); f.release()
            self._lv = [(lambda t: (t, self.ctx.framebuffer([t])))(self.gpu.texture(s)) for s in sizes]
            self._up = [(lambda t: (t, self.ctx.framebuffer([t])))(self.gpu.texture(s)) for s in sizes]
        g = self.gpu
        sp = self.p("difusion")
        g.run(g.program(BLOOM_PRE), self._lv[0][1], [src], {"uU": self.p("umbral"), "uS": self.p("suavidad")},
              sampler=self.sampler())
        down = g.program(BLOOM_DOWN)
        for i in range(1, len(sizes)):
            g.run(down, self._lv[i][1], [self._lv[i - 1][0]], {"uSpread": sp})
        up = g.program(BLOOM_UP)
        prev = self._lv[-1][0]
        for i in range(len(sizes) - 2, -1, -1):
            g.run(up, self._up[i][1], [prev, self._lv[i][0]], {"uSpread": sp})
            prev = self._up[i][0]
        g.run(g.program(BLOOM_FIN), fbo, [src, prev],
              {"uI": self.p("intensidad") * 1.5 / (n + 1), "uTinte": tuple(self.p("tinte")),
               "uSolo": int(bool(self.p("solo_bloom")))})

    def release(self):
        self.gpu.idle()
        for attr in ("_lv", "_up"):
            for t, f in (getattr(self, attr, None) or []):
                t.release(); f.release()
            setattr(self, attr, None)
        super().release()
