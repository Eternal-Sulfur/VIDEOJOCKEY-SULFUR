"""SULFUR - base of the FX family (shared file: announce changes)."""
from ...engine.core import TOP, P
from ..tops._base import ShaderTOP

MEZCLA_SRC = """uniform float uMix; out vec4 fragColor;
void main(){ vec4 e = texture(sTD2DInputs[0], vUV.st); vec4 o = texture(sTD2DInputs[1], vUV.st);
 fragColor = TDOutputSwizzle(mix(o, e, uMix)); }"""


class FXBase(ShaderTOP):
    """An effect: SRC processes input 0. Every FX gets On (bypass) and Dry/Wet, and its knobs are its
    float/int parameters (KNOBS lists their order for the rack; by default, PARAMS order)."""
    CAT = "FX"
    INPUTS = [("Input", TOP)]
    KNOBS = None

    def __init_subclass__(cls, **kw):
        if not any(p.name == "activo" for p in cls.PARAMS):
            cls.PARAMS = [P("activo", "bool", True, "On", page="FX", help="Off: the image passes untouched."),
                          P("mezcla", "float", 1.0, "Dry/Wet", 0, 1, page="FX",
                            help="0 = original image, 1 = full effect.")] + list(cls.PARAMS)
        super().__init_subclass__(**kw)

    def input_tex(self, i):
        """The rack reads its source's own image (graph.tex_de(source) is the rack's output)."""
        src = self.inp(i)
        return src.output_tex() if src is not None and src.OUT == TOP else None

    def _clave_cache(self, u):
        return None                       # effects are lively; always drawn

    def cook(self):
        if not self.p("activo") or self.inp(0) is None:
            return
        self._version = 0
        self.procesar()
        m = float(self.p("mezcla"))
        self._mezclado = m < 0.999
        if self._mezclado:
            fbo = self.target(attr="_mix")
            self.gpu.run(self.gpu.program(MEZCLA_SRC), fbo, [self.tex, self.input_tex(0) or self.gpu.black],
                         {"uMix": m}, sampler=self.sampler())
        self._version = None              # downstream ShaderTOPs never cache an effect

    def out_size(self):
        """Like any TOP, but with Use Input an effect never works on more pixels than the project: a 13 MP
        photo or a 4K clip on a 1080p project is processed at about 1080p (same aspect), which looks the
        same on the output and costs a fraction. Any other Output Resolution is used as set."""
        w, h = super().out_size()
        if self.p("res_modo") == "entrada":
            pw, ph = self.graph.res
            k = ((pw * ph) / float(w * h)) ** 0.5
            if k < 0.95:
                w, h = max(1, int(round(w * k))), max(1, int(round(h * k)))
        return (w, h)

    def procesar(self):
        """Draws the effect into self.tex. Default: one pass of SRC (ShaderTOP). Effects with several passes
        or their own feedback buffers override this."""
        ShaderTOP.cook(self)

    def output_tex(self):
        if not self.p("activo"):
            return self.input_tex(0)
        if getattr(self, "_mezclado", False):
            return getattr(self, "_mix", None)
        return getattr(self, "tex", None)

    def perillas(self):
        """Parameters shown as knobs in the rack (float and int, minus On)."""
        ps = [p for p in self.PARAMS if p.kind in ("float", "int") and p.page != "Common"]
        if self.KNOBS:
            orden = {k: i for i, k in enumerate(self.KNOBS)}
            ps.sort(key=lambda p: orden.get(p.name, 999))
        return ps

    def controles(self):
        """Menus and toggles shown as small controls in the rack (minus On)."""
        return [p for p in self.PARAMS if p.kind in ("menu", "bool") and p.name != "activo"
                and p.page != "Common"]
