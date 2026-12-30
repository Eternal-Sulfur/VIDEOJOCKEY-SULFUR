"""SULFUR - top.desenfoque node."""
from ...engine.core import P, TOP, register
from ._base import TOPBase


BLUR_SRC = """uniform vec2 uDir; uniform float uRad; out vec4 fragColor;
void main(){ vec2 px = uTDOutputInfo.res.xy; vec4 s = vec4(0.0); float wsum = 0.0;
 float step_ = max(uRad/12.0, 0.0);
 for(int i=-12;i<=12;i++){ float x = float(i); float w = exp(-x*x/(2.0*36.0));
   s += texture(sTD2DInputs[0], vUV.st + uDir*px*x*step_)*w; wsum += w; }
 fragColor = s/wsum; }"""


@register
class Desenfoque(TOPBase):
    TYPE, LABEL, CAT = "top.desenfoque", "Blur", "Filters"
    BASE = "blur"
    ORDER = 130
    HELP = "Gaussian blur."
    INPUTS = [("Input", TOP)]
    PARAMS = [P("radio", "float", 10.0, "Radius (px)", 0, 100), P("direccion", "menu", "ambas", "Direction",
                                                                    options=["ambas", "horizontal", "vertical"], option_labels=["both", "horizontal", "vertical"])]

    def cook(self):
        src = self.inputs_for_shader(1)[0]
        fbo = self.target()
        self.target(attr="tmp")
        prog = self.gpu.program(BLUR_SRC)
        r = self.p("radio") * self.out_size()[1] / 1080
        smp = self.sampler()
        d = self.p("direccion")
        if d == "vertical":
            self.gpu.run(prog, fbo, [src], {"uDir": (0.0, 1.0), "uRad": r}, sampler=smp)
            return
        self.gpu.run(prog, self.tmp_fbo if d == "ambas" else fbo, [src], {"uDir": (1.0, 0.0), "uRad": r}, sampler=smp)
        if d == "ambas":
            self.gpu.run(prog, fbo, [self.tmp], {"uDir": (0.0, 1.0), "uRad": r})
