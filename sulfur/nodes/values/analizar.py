"""SULFUR - val.analizar node."""
import numpy as np
from ...engine.core import TOP, register
from ._base import ValBase


@register
class Analizar(ValBase):
    TYPE, LABEL = "val.analizar", "Analyze"
    BASE = "analyze"
    ORDER = 350
    HELP = "Average brightness and color of an image (so video can drive parameters)."
    INPUTS = [("Image", TOP)]
    NAMES = ["luma", "r", "g", "b", "alpha"]

    def cook(self):
        src = self.input_tex(0)
        if src is None:
            self.ch = [0.0] * 5
            return
        g = self.graph.gpu
        if getattr(self, "small", None) is None:
            self.small = g.texture((16, 16), "f4")
            self.small_fbo = g.ctx.framebuffer([self.small])
        prog = g.program("""out vec4 fragColor; void main(){ vec4 s = vec4(0.0);
 for(int y=0;y<4;y++) for(int x=0;x<4;x++) s += texture(sTD2DInputs[0], (floor(vUV.st*16.0) + (vec2(x,y)+0.5)/4.0)/16.0);
 fragColor = s/16.0; }""")
        g.run(prog, self.small_fbo, [src])
        a = np.frombuffer(self.small_fbo.read(components=4, dtype="f4"), "f4").reshape(-1, 4).mean(0)
        r, gg, b, al = (float(x) for x in a)
        self.ch = [0.2126 * r + 0.7152 * gg + 0.0722 * b, r, gg, b, al]
