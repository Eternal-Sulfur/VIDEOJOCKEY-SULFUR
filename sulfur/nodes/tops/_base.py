"""SULFUR - 2D image nodes (TOP). Shared bases and helpers for this family."""
import moderngl
import numpy as np
from ...engine.core import Node, TOP


class TOPBase(Node):
    OUT = TOP
    CAT = "Imagen"
    DTYPE = "f2"

    @property
    def gpu(self):
        return self.graph.gpu

    @property
    def ctx(self):
        return self.graph.gpu.ctx

    def target(self, size=None, attr="tex", dtype=None):
        size = tuple(size or self.graph.res)
        tex = getattr(self, attr, None)
        if tex is None or tex.size != size:
            self.gpu.idle()
            if tex is not None:
                tex.release()
                fb = getattr(self, attr + "_fbo", None)
                if fb is not None:
                    fb.release()
            tex = self.gpu.texture(size, dtype or self.DTYPE)
            setattr(self, attr, tex)
            setattr(self, attr + "_fbo", self.ctx.framebuffer([tex]))
            fb = getattr(self, attr + "_fbo")
            fb.use()
            self.ctx.clear(0, 0, 0, 0)
        return getattr(self, attr + "_fbo")

    def aspect(self):
        w, h = self.graph.res
        return w / h


class ShaderTOP(TOPBase):
    SRC = ""

    def uniforms(self):
        return {}

    def cook(self):
        fbo = self.target()
        prog = self.gpu.program(self.SRC)
        ins = [self.input_tex(i) for i in range(min(3, len(self.INPUTS)))]
        u = self.uniforms()
        u["uTDTime"] = self.graph.t
        self.gpu.run(prog, fbo, ins, u)


COPY_SRC = """
uniform vec2 uFlip;
out vec4 fragColor;
void main(){ vec2 uv = vUV.st; if(uFlip.y>0.5) uv.y = 1.0-uv.y; fragColor = texture(sTD2DInputs[0], uv); }
"""


def copiar(gpu, src, fbo, flip=False):
    gpu.run(gpu.program(COPY_SRC), fbo, [src], {"uFlip": (0.0, 1.0 if flip else 0.0)})


# ----------------------------------------------------------------------- video
FIT_SRC = """uniform int uModo; uniform vec2 uSrc; uniform int uEspejo; out vec4 fragColor;
void main(){ vec2 uv = vUV.st; vec2 o = uTDOutputInfo.res.zw; float ra = (uSrc.x/uSrc.y)/(o.x/o.y);
 vec2 s = vec2(1.0);
 if(uModo==0){ if(ra>1.0) s.x = 1.0/ra; else s.y = ra; }      // llenar (recorta)
 else if(uModo==1){ if(ra>1.0) s.y = ra; else s.x = 1.0/ra; } // encajar (bordes)
 vec2 p = (uv-0.5)*s+0.5;
 if(uEspejo==1) p.x = 1.0-p.x;
 if(any(lessThan(p, vec2(0.0))) || any(greaterThan(p, vec2(1.0)))) { fragColor = vec4(0.0); return; }
 vec3 c = texture(sTD2DInputs[0], vec2(p.x, 1.0-p.y)).rgb;
 fragColor = TDOutputSwizzle(vec4(c, 1.0)); }"""


class _VideoBase(TOPBase):
    def _upload(self, fr):
        h, w = fr.shape[:2]
        src = getattr(self, "src", None)
        if src is None or src.size != (w, h):
            if src is not None:
                src.release()
            self.src = self.ctx.texture((w, h), 3, dtype="f1", alignment=1)
            self.src.swizzle = "BGR1"
            self.src.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.src.write(np.ascontiguousarray(fr).tobytes())

    def _fit(self, espejo=False):
        fbo = self.target()
        src = getattr(self, "src", None)
        if src is None:
            fbo.use()
            self.ctx.clear(0, 0, 0, 1)
            return
        modo = ["llenar", "encajar", "estirar"].index(self.p("ajuste"))
        self.gpu.run(self.gpu.program(FIT_SRC), fbo, [src],
                     {"uModo": modo, "uSrc": tuple(map(float, src.size)), "uEspejo": int(espejo)})
