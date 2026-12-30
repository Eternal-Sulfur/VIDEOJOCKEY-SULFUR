"""SULFUR - top.render node."""
import moderngl
import numpy as np
from ...engine.core import CAM, GEO, LUZ, OBJ3D, P, PRT, register
from ...engine.gpu import look_at, perspective
from ..tops._base import TOPBase


class _RC:
    pass


@register
class Render(TOPBase):
    TYPE, LABEL, CAT = "top.render", "Render", "3D"
    BASE = "render"
    ORDER = 410
    HELP = "Draws geometry and particles with a camera and lights. Uses defaults if none are connected."
    INPUTS = [("Object 1", OBJ3D), ("Object 2", OBJ3D), ("Object 3", OBJ3D), ("Object 4", OBJ3D),
              ("Camera", CAM), ("Light 1", LUZ), ("Light 2", LUZ)]
    PARAMS = [P("fondo", "rgba", [0, 0, 0, 0], "Background"), P("ambiente", "rgb", [0.15, 0.15, 0.18], "Ambient light"),
              P("antialias", "bool", True, "Antialias (MSAA x4)")]

    def _ms(self):
        res = tuple(self.out_size())
        samples = 4 if self.p("antialias") else 0
        key = (res, samples)
        if getattr(self, "_mskey", None) != key:
            self.gpu.idle()
            for k in ("ms_fbo", "ms_col", "ms_dep"):
                o = getattr(self, k, None)
                if o is not None:
                    o.release()
            try:
                self.ms_col = self.ctx.renderbuffer(res, 4, samples=samples, dtype="f2")
                self.ms_dep = self.ctx.depth_renderbuffer(res, samples=samples)
            except Exception:
                self.ms_col = self.ctx.renderbuffer(res, 4, dtype="f2")
                self.ms_dep = self.ctx.depth_renderbuffer(res)
            self.ms_fbo = self.ctx.framebuffer([self.ms_col], self.ms_dep)
            self._mskey = key
        return self.ms_fbo

    def cook(self):
        ctx = self.ctx
        out = self.target()
        ms = self._ms()
        w, h = self.out_size()
        cam = self.inp(4)
        rc = _RC()
        rc.ctx, rc.w, rc.h = ctx, w, h
        if cam is not None:
            rc.eye, view, proj = cam.eye(), cam.view(), cam.proj(w / h)
        else:
            rc.eye = np.array([0, 0.3, 4.0], "f4")
            view, proj = look_at(rc.eye, (0, 0, 0)), perspective(40, w / h, 0.05, 200)
        rc.view, rc.proj = view, proj
        rc.vp = proj @ view
        rc.ambient = tuple(self.p("ambiente"))
        rc.lights = [l.data() for l in (self.inp(5), self.inp(6)) if l is not None]
        if not rc.lights:
            rc.lights = [((0.5, 0.7, 0.6, 0.0), (1.0, 1.0, 1.0))]
        ms.use()
        bg = self.p("fondo")
        ctx.clear(bg[0] * bg[3], bg[1] * bg[3], bg[2] * bg[3], bg[3], depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
        ctx.disable(moderngl.BLEND | moderngl.CULL_FACE)
        ms.depth_mask = True
        objs = [self.inp(i) for i in range(4)]
        for o in objs:
            if o is not None and o.OUT == GEO:
                o.draw(rc)
        ms.depth_mask = False
        ctx.enable(moderngl.BLEND)
        for o in objs:
            if o is not None and o.OUT == PRT:
                o.draw(rc)
        ms.depth_mask = True
        ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        ctx.copy_framebuffer(out, ms)

    def release(self):
        self._mskey = None
        super().release()
