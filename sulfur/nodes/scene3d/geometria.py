"""SULFUR - geo.geometria node."""
import moderngl
import numpy as np
from ...engine.core import GEO, Node, P, register
from ...engine.gpu import mat_bytes, trs
from ._base import helice, maniqui


FUENTES = ["esfera", "caja", "toro", "plano", "cilindro", "hélice ADN", "maniquí meditando", "maniquí de pie", "archivo"]


# what the user sees (same order); the Spanish values above are what projects save
FUENTES_EN = ["sphere", "box", "torus", "plane", "cylinder", "DNA helix", "mannequin meditating", "mannequin standing", "file"]


def construir_malla(fuente, archivo=""):
    import trimesh
    if fuente == "esfera":
        m = trimesh.creation.icosphere(4, 1.0)
    elif fuente == "caja":
        m = trimesh.creation.box([1.4, 1.4, 1.4])
        m = m.subdivide().subdivide()
        m.unmerge_vertices()
    elif fuente == "toro":
        m = trimesh.creation.torus(0.75, 0.28, 64, 32)
    elif fuente == "plano":
        n = 40
        x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
        v = np.stack([x.ravel(), y.ravel(), np.zeros(n * n)], 1)
        f = []
        for j in range(n - 1):
            for i in range(n - 1):
                a = j * n + i
                f += [(a, a + 1, a + n + 1), (a, a + n + 1, a + n)]
        m = trimesh.Trimesh(v, np.array(f), process=False)
    elif fuente == "cilindro":
        m = trimesh.creation.cylinder(0.6, 1.6, sections=48)
    elif fuente == "hélice ADN":
        m = helice()
    elif fuente == "maniquí meditando":
        m = maniqui("meditando")
    elif fuente == "maniquí de pie":
        m = maniqui("de pie")
    else:
        if not archivo:
            raise ValueError("choose a 3D file (.obj .glb .gltf .stl .ply)")
        m = trimesh.load(archivo, force="mesh")
        if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
            raise ValueError("the file has no triangle mesh")
    return m


MESH_VS = """#version 330
uniform mat4 uM, uVP; uniform float uPt;
in vec3 in_pos; in vec3 in_nrm; out vec3 wP; out vec3 wN;
void main(){ vec4 w = uM*vec4(in_pos, 1.0); wP = w.xyz; wN = mat3(uM)*in_nrm; gl_Position = uVP*w; gl_PointSize = uPt; }"""


MESH_FS = """#version 330
uniform vec4 uColor; uniform float uEmis, uSpec, uShin; uniform vec3 uAmb, uCam; uniform int uNL;
uniform vec4 uLP[4]; uniform vec3 uLC[4];
in vec3 wP; in vec3 wN; out vec4 f;
void main(){ vec3 N = normalize(wN); if(!gl_FrontFacing) N = -N; vec3 V = normalize(uCam - wP);
 vec3 c = uColor.rgb*uAmb;
 for(int i=0;i<4;i++){ if(i>=uNL) break; vec3 L; float att = 1.0;
   if(uLP[i].w < 0.5) L = normalize(uLP[i].xyz); else { vec3 d = uLP[i].xyz - wP; float r = length(d); L = d/max(r,1e-4); att = 1.0/(1.0 + 0.15*r*r); }
   float df = max(dot(N, L), 0.0); vec3 H = normalize(L + V); float sp = pow(max(dot(N, H), 0.0), uShin)*uSpec;
   c += (uColor.rgb*df + vec3(sp))*uLC[i]*att; }
 c += uColor.rgb*uEmis;
 f = vec4(c*uColor.a, uColor.a); }"""


@register
class Geometria(Node):
    TYPE, LABEL, CAT, OUT = "geo.geometria", "Geometry", "3D", GEO
    BASE = "geo"
    ORDER = 380
    HELP = "A 3D mesh: primitives, a test human figure or your file (.obj .glb .stl .ply)."
    PARAMS = [
        P("fuente", "menu", "esfera", "Source", options=FUENTES, option_labels=FUENTES_EN),
        P("archivo", "file", "", "3D file", filetypes=["*.obj", "*.glb", "*.gltf", "*.stl", "*.ply", "*.off"]),
        P("normalizar", "bool", True, "Center and fit size"), P("tamano", "float", 2.0, "Size", 0.1, 10),
        P("trasladar", "xyz", [0, 0, 0], "Translate", page="Transform"),
        P("rotar", "xyz", [0, 0, 0], "Rotate (deg)", page="Transform"),
        P("escala", "float", 1.0, "Scale", 0.01, 10, page="Transform"),
        P("girar", "xyz", [0, 0, 0], "Spin (deg/s)", page="Transform"),
        P("modo", "menu", "sólido", "Draw as", options=["sólido", "alambre", "puntos", "oculto"], page="Material", option_labels=["solid", "wireframe", "points", "hidden"]),
        P("color", "rgba", [0.8, 0.8, 0.85, 1.0], "Color", page="Material"),
        P("emisivo", "float", 0.0, "Emissive (self glow)", 0, 10, page="Material"),
        P("especular", "float", 0.4, "Specular", 0, 2, page="Material"),
        P("brillo", "float", 32.0, "Shininess", 1, 256, page="Material"),
        P("tam_punto", "float", 2.0, "Point size", 1, 20, page="Material"),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self.mesh, self.mesh_version, self._key = None, 0, None
        self.vao = self.vbo = self.ibo = self.prog = None
        self._vao_ver = -1

    def cook(self):
        key = (self.p("fuente"), self.p("archivo"), self.p("normalizar"), self.p("tamano"))
        if key != self._key:
            self._key = key
            m = construir_malla(key[0], key[1])
            if key[2]:
                lo, hi = m.bounds
                m.apply_translation(-(lo + hi) / 2)
                ext = float(np.max(hi - lo)) or 1.0
                m.apply_scale(key[3] / ext)
            self.mesh = m
            self.mesh_version += 1

    def matrix(self):
        sp = np.array(self.p("girar")) * self.graph.t
        r = np.array(self.p("rotar")) + sp
        s = self.p("escala")
        return trs(self.p("trasladar"), r, (s, s, s))

    def draw(self, rc):
        if self.mesh is None or self.p("modo") == "oculto":
            return
        ctx = rc.ctx
        if self.prog is None:
            self.prog = ctx.program(vertex_shader=MESH_VS, fragment_shader=MESH_FS)
        if self._vao_ver != self.mesh_version:
            for o in (self.vao, self.vbo, self.ibo):
                if o is not None:
                    o.release()
            v = np.asarray(self.mesh.vertices, "f4")
            n = np.asarray(self.mesh.vertex_normals, "f4")
            self.vbo = ctx.buffer(np.hstack([v, n]).astype("f4").tobytes())
            self.ibo = ctx.buffer(np.asarray(self.mesh.faces, "u4").tobytes())
            self.vao = ctx.vertex_array(self.prog, [(self.vbo, "3f 3f", "in_pos", "in_nrm")], self.ibo)
            self._vao_ver = self.mesh_version
        pr = self.prog
        pr["uM"].write(mat_bytes(self.matrix()))
        pr["uVP"].write(mat_bytes(rc.vp))
        for k, v in (("uPt", self.p("tam_punto") * rc.h / 1080), ("uColor", tuple(self.p("color"))),
                     ("uEmis", self.p("emisivo")), ("uSpec", self.p("especular")), ("uShin", self.p("brillo")),
                     ("uAmb", rc.ambient), ("uCam", tuple(rc.eye)), ("uNL", len(rc.lights))):
            if k in pr:
                pr[k].value = v
        lp = [l[0] for l in rc.lights] + [(0, 0, 0, 0)] * (4 - len(rc.lights))
        lc = [l[1] for l in rc.lights] + [(0, 0, 0)] * (4 - len(rc.lights))
        if "uLP" in pr:
            pr["uLP"].write(np.array(lp, "f4").tobytes())
            pr["uLC"].write(np.array(lc, "f4").tobytes())
        modo = self.p("modo")
        if modo == "alambre":
            ctx.wireframe = True
            self.vao.render(moderngl.TRIANGLES)
            ctx.wireframe = False
        elif modo == "puntos":
            self.vao.render(moderngl.POINTS)
        else:
            self.vao.render(moderngl.TRIANGLES)

    def release(self):
        for k in ("vao", "vbo", "ibo", "prog"):
            o = getattr(self, k, None)
            if o is not None:
                try:
                    o.release()
                except Exception:
                    pass
            setattr(self, k, None)
        self._vao_ver = -1
