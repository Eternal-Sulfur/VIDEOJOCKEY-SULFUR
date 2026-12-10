"""SULFUR - top.rgbdelay node."""
from ...engine.core import P, TOP, register
from ._base import COPY_SRC, TOPBase, copiar


RGBD_SRC = """uniform vec2 uOR, uOB; uniform float uMezcla; out vec4 fragColor;
void main(){ vec2 uv = vUV.st; vec2 px = uTDOutputInfo.res.xy;
 vec4 r = texture(sTD2DInputs[0], uv + uOR*px); vec4 g = texture(sTD2DInputs[1], uv); vec4 b = texture(sTD2DInputs[2], uv + uOB*px);
 vec4 o = vec4(r.r, g.g, b.b, max(max(r.a, g.a), b.a));
 vec4 c = texture(sTD2DInputs[1], uv);
 fragColor = TDOutputSwizzle(mix(c, o, uMezcla)); }"""


@register
class RGBRetraso(TOPBase):
    TYPE, LABEL, CAT = "top.rgbdelay", "RGB Delay", "Filters"
    BASE = "rgbdelay"
    ORDER = 150
    HELP = "Splits the red and blue channels in time and space."
    INPUTS = [("Input", TOP)]
    PARAMS = [
        P("retraso", "int", 4, "Delay (frames)", 0, 15),
        P("desp_rojo", "xy", [6, 0], "Red offset (px)"), P("desp_azul", "xy", [-6, 0], "Blue offset (px)"),
        P("mezcla", "float", 1.0, "Mix", 0, 1),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self.ring, self.head = [], 0

    def cook(self):
        src = self.input_tex(0) or self.gpu.black
        d = int(self.p("retraso"))
        k = 2 * d + 1
        res = tuple(self.out_size())
        if len(self.ring) != k or (self.ring and self.ring[0][0].size != res):
            self.gpu.idle()
            for t, f in self.ring:
                t.release(); f.release()
            self.ring = []
            for _ in range(k):
                t = self.gpu.texture(res, "f1")
                f = self.ctx.framebuffer([t])
                copiar(self.gpu, src, f)
                self.ring.append((t, f))
            self.head = 0
        self.head = (self.head + 1) % k
        self.gpu.run(self.gpu.program(COPY_SRC), self.ring[self.head][1], [src], {"uFlip": (0.0, 0.0)},
                     sampler=self.sampler())
        r = self.ring[self.head][0]
        g = self.ring[(self.head - d) % k][0]
        b = self.ring[(self.head - 2 * d) % k][0]
        s = res[1] / 1080
        self.gpu.run(self.gpu.program(RGBD_SRC), self.target(), [r, g, b],
                     {"uOR": tuple(v * s for v in self.p("desp_rojo")), "uOB": tuple(v * s for v in self.p("desp_azul")),
                      "uMezcla": self.p("mezcla")})

    def release(self):
        self.gpu.idle()
        for t, f in self.ring:
            t.release(); f.release()
        self.ring = []
        super().release()
