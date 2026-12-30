"""SULFUR - geo.nube node: point cloud drawn from a positions image (TD's instancing from a TOP)."""
import math

import moderngl
import numpy as np

from ...engine.core import PRT, TOP, Node, P, register
from ...engine.gpu import mat_bytes

VS = """#version 330
uniform sampler2D uPos; uniform sampler2D uCol; uniform int uTieneCol; uniform int uPaso;
uniform mat4 uVP; uniform mat4 uM; uniform float uTam; uniform vec4 uColor;
out vec4 vCol;
void main(){
 ivec2 ts = textureSize(uPos, 0);
 int i = gl_VertexID * uPaso;
 ivec2 xy = ivec2(i % ts.x, i / ts.x);
 vec3 p = texelFetch(uPos, xy, 0).rgb;
 vec4 c = uColor;
 if(uTieneCol == 1){ vec2 uv = (vec2(xy) + 0.5) / vec2(ts); c *= texture(uCol, uv); }
 vCol = c;
 gl_Position = uVP * uM * vec4(p, 1.0);
 gl_PointSize = uTam;
}"""

FS = """#version 330
in vec4 vCol; out vec4 fragColor;
void main(){ fragColor = vec4(vCol.rgb * vCol.a, vCol.a); }"""


def _rot(rx, ry, rz):
    """Rotation in TD's default order (X, then Y, then Z), in degrees."""
    cx, sx = math.cos(math.radians(rx)), math.sin(math.radians(rx))
    cy, sy = math.cos(math.radians(ry)), math.sin(math.radians(ry))
    cz, sz = math.cos(math.radians(rz)), math.sin(math.radians(rz))
    X = np.array([[1, 0, 0, 0], [0, cx, -sx, 0], [0, sx, cx, 0], [0, 0, 0, 1]], "f4")
    Y = np.array([[cy, 0, sy, 0], [0, 1, 0, 0], [-sy, 0, cy, 0], [0, 0, 0, 1]], "f4")
    Z = np.array([[cz, -sz, 0, 0], [sz, cz, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "f4")
    return Z @ Y @ X


def _tras(t):
    m = np.eye(4, dtype="f4")
    m[:3, 3] = t
    return m


@register
class Nube(Node):
    TYPE, LABEL, CAT, OUT = "geo.nube", "Point Cloud", "3D", PRT
    BASE = "pointcloud"
    ORDER = 405
    HELP = ("Draws one point per pixel of an image: its RGB is the point's XYZ position, like instancing a "
            "point sprite from a TOP in TouchDesigner. A 1280x1280 image is 1.6 million points. Connect it to a "
            "Render. Optional second image: color per point. Use 'Every Nth pixel' to make it lighter.")
    INPUTS = [("Positions (RGB = XYZ)", TOP), ("Color (optional)", TOP)]
    PARAMS = [
        P("tamano", "float", 1.0, "Point size (px)", 0.5, 20),
        P("color", "rgb", [1.0, 1.0, 1.0], "Color"),
        P("opacidad", "float", 0.1, "Opacity", 0, 1),
        P("mezcla", "menu", "normal", "Blending", options=["normal", "aditiva"], option_labels=["over", "additive"]),
        P("paso", "int", 1, "Every Nth pixel", 1, 16, help="Draws one point every N pixels: N=2 is half the points."),
        P("escalar", "bool", True, "Size follows resolution",
          help="Point size is in pixels at 1080p: at 4K a 1 px point is drawn 2 px, so the image looks the same "
               "at any export resolution."),
        P("trasladar", "xyz", [0.0, 0.0, 0.0], "Translate", -10, 10, page="Transform"),
        P("rotar", "xyz", [0.0, 0.0, 0.0], "Rotate", -180, 180, page="Transform"),
        P("escala", "xyz", [1.0, 1.0, 1.0], "Scale", -10, 10, page="Transform"),
    ]

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.prog = self.vao = None

    def cook(self):
        pass

    def draw(self, rc):
        src = self.inp(0)
        tex = self.graph.tex_de(src) if src is not None else None
        if tex is None:
            return
        ctx = rc.ctx
        if self.prog is None:
            self.prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
            self.vao = ctx.vertex_array(self.prog, [])
        w, h = tex.size
        paso = max(1, int(self.p("paso")))
        n = (w * h) // paso
        tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        tex.use(0)
        col = self.inp(1)
        ctex = self.graph.tex_de(col) if col is not None else None
        (ctex or self.graph.gpu.black).use(1)
        s = self.p("escala")
        M = _tras(self.p("trasladar")) @ _rot(*self.p("rotar")) @ np.diag([s[0], s[1], s[2], 1.0]).astype("f4")
        pr = self.prog
        c = self.p("color")
        u = {"uPos": 0, "uCol": 1, "uTieneCol": int(ctex is not None), "uPaso": paso,
             "uTam": float(self.p("tamano")) * (rc.h / 1080.0 if self.p("escalar") else 1.0),
             "uColor": (c[0], c[1], c[2], float(self.p("opacidad")))}
        for k, v in u.items():
            if k in pr:
                pr[k].value = v
        pr["uVP"].write(mat_bytes(rc.vp))
        pr["uM"].write(mat_bytes(M))
        if self.p("mezcla") == "aditiva":
            ctx.blend_func = moderngl.ONE, moderngl.ONE, moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        else:
            ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        self.vao.render(moderngl.POINTS, vertices=n)
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

    def release(self):
        self.graph.gpu.idle()
        for k in ("vao", "prog"):
            o = getattr(self, k, None)
            if o is not None:
                o.release()
                setattr(self, k, None)
