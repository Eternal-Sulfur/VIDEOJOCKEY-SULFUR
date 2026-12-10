"""SULFUR - 3D: Geometría, Cámara, Luz, Render y Partículas (GPU)."""
import math
import numpy as np
import moderngl
from ..engine.core import Node, P, register, TOP, GEO, PRT, CAM, LUZ, OBJ3D
from ..engine.gpu import perspective, look_at, trs, mat_bytes
from .tops import TOPBase

FUENTES = ["esfera", "caja", "toro", "plano", "cilindro", "hélice ADN", "maniquí meditando", "maniquí de pie", "archivo"]
# what the user sees (same order); the Spanish values above are what projects save
FUENTES_EN = ["sphere", "box", "torus", "plane", "cylinder", "DNA helix", "mannequin meditating", "mannequin standing", "file"]


# ======================================================================= mallas
def _capsula(a, b, r, seg=14):
    import trimesh
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return trimesh.creation.icosphere(2, r).apply_translation(a)
    m = trimesh.creation.capsule(height=L, radius=r, count=[seg, seg])
    T = trimesh.geometry.align_vectors([0, 0, 1], d / L)
    m.apply_transform(T)
    m.apply_translation((a + b) / 2)
    return m


def _esfera(c, r, sy=1.0):
    import trimesh
    m = trimesh.creation.icosphere(3, r)
    m.apply_scale([1, sy, 1])
    return m.apply_translation(c)


def maniqui(pose="meditando"):
    """Figura humana hecha de cápsulas (sirve de modelo de prueba para las partículas)."""
    import trimesh
    p = []
    if pose == "meditando":
        J = dict(pel=(0, 0.02, 0), pecho=(0, 0.55, 0), cue0=(0, 0.64, 0), cue1=(0, 0.76, 0), cab=(0, 0.9, 0.02),
                 hL=(-0.21, 0.62, 0), hR=(0.21, 0.62, 0), cL=(-0.33, 0.33, 0.08), cR=(0.33, 0.33, 0.08),
                 mL=(-0.37, 0.07, 0.32), mR=(0.37, 0.07, 0.32), caL=(-0.11, 0.0, 0.03), caR=(0.11, 0.0, 0.03),
                 rL=(-0.5, -0.06, 0.3), rR=(0.5, -0.06, 0.3), tL=(0.14, -0.12, 0.42), tR=(-0.14, -0.08, 0.38))
        pies = [(J["tL"], (0.26, -0.12, 0.4)), (J["tR"], (-0.26, -0.08, 0.36))]
    else:
        J = dict(pel=(0, 0.0, 0), pecho=(0, 0.52, 0), cue0=(0, 0.62, 0), cue1=(0, 0.74, 0), cab=(0, 0.88, 0.0),
                 hL=(-0.21, 0.6, 0), hR=(0.21, 0.6, 0), cL=(-0.27, 0.3, 0.0), cR=(0.27, 0.3, 0.0),
                 mL=(-0.3, 0.03, 0.04), mR=(0.3, 0.03, 0.04), caL=(-0.1, -0.02, 0), caR=(0.1, -0.02, 0),
                 rL=(-0.11, -0.48, 0.02), rR=(0.11, -0.48, 0.02), tL=(-0.12, -0.92, 0), tR=(0.12, -0.92, 0))
        pies = [(J["tL"], (-0.13, -0.95, 0.13)), (J["tR"], (0.13, -0.95, 0.13))]
    p.append(_capsula(J["pel"], J["pecho"], 0.155))
    p.append(_capsula((-0.13, J["pel"][1], 0), (0.13, J["pel"][1], 0), 0.13))
    p.append(_capsula((-0.15, J["pecho"][1] - 0.02, 0), (0.15, J["pecho"][1] - 0.02, 0), 0.125))
    p.append(_capsula(J["cue0"], J["cue1"], 0.05))
    p.append(_esfera(J["cab"], 0.115, 1.18))
    for s in "LR":
        p.append(_capsula(J["h" + s], J["c" + s], 0.048))
        p.append(_capsula(J["c" + s], J["m" + s], 0.04))
        m = np.array(J["m" + s])
        p.append(_esfera(m + (0, -0.02, 0.03), 0.05, 0.6))
        p.append(_capsula(J["ca" + s], J["r" + s], 0.075))
        p.append(_capsula(J["r" + s], J["t" + s], 0.055))
    for a, b in pies:
        p.append(_capsula(a, b, 0.04))
    return trimesh.util.concatenate(p)


def helice(vueltas=4.0, radio=0.13, alto=1.6, grosor=0.022, pasos=160, escalones=22):
    import trimesh
    parts = []
    for fase in (0.0, math.pi):
        pts = []
        for i in range(pasos + 1):
            k = i / pasos
            a = k * vueltas * 2 * math.pi + fase
            pts.append((math.cos(a) * radio, (k - 0.5) * alto, math.sin(a) * radio))
        for i in range(pasos):
            parts.append(trimesh.creation.cylinder(grosor, segment=[pts[i], pts[i + 1]], sections=8))
        for q in pts[::8]:
            parts.append(trimesh.creation.icosphere(1, grosor * 1.05).apply_translation(q))
    for j in range(escalones):
        k = (j + 0.5) / escalones
        a = k * vueltas * 2 * math.pi
        p0 = (math.cos(a) * radio, (k - 0.5) * alto, math.sin(a) * radio)
        p1 = (-p0[0], p0[1], -p0[2])
        parts.append(trimesh.creation.cylinder(grosor * 0.55, segment=[p0, p1], sections=6))
    return trimesh.util.concatenate(parts)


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


# ======================================================================= Geometría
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


# ======================================================================= Cámara y Luz
@register
class Camara3D(Node):
    TYPE, LABEL, CAT, OUT = "geo.camara", "Camera", "3D", CAM
    BASE = "cam"
    HELP = "Orbit camera around a target. 'Spin' makes it circle on its own."
    PARAMS = [
        P("distancia", "float", 4.0, "Distance", 0.2, 50), P("azimut", "float", 0.0, "Azimuth (deg)", -180, 180),
        P("elevacion", "float", 8.0, "Elevation (deg)", -89, 89), P("objetivo", "xyz", [0, 0, 0], "Look at"),
        P("girar", "float", 0.0, "Spin (deg/s)", -90, 90), P("fov", "float", 40.0, "Field of view (deg)", 5, 120),
        P("cerca", "float", 0.05, "Near plane", 0.001, 10), P("lejos", "float", 200.0, "Far plane", 1, 5000),
    ]

    def eye(self):
        az = math.radians(self.p("azimut") + self.p("girar") * self.graph.t)
        el = math.radians(self.p("elevacion"))
        d = self.p("distancia")
        o = np.array(self.p("objetivo"), "f4")
        return o + d * np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)], "f4")

    def view(self):
        return look_at(self.eye(), self.p("objetivo"))

    def proj(self, aspect):
        return perspective(self.p("fov"), aspect, self.p("cerca"), self.p("lejos"))


@register
class Luz(Node):
    TYPE, LABEL, CAT, OUT = "geo.luz", "Light", "3D", LUZ
    BASE = "light"
    HELP = "Directional light (like the sun) or point light (like a bulb)."
    PARAMS = [
        P("tipo", "menu", "direccional", "Type", options=["direccional", "puntual"], option_labels=["directional", "point"]),
        P("color", "rgb", [1, 1, 1], "Color"), P("intensidad", "float", 1.0, "Intensity", 0, 10),
        P("azimut", "float", 35.0, "Azimuth (deg)", -180, 180), P("elevacion", "float", 40.0, "Elevation (deg)", -90, 90),
        P("posicion", "xyz", [2, 2, 2], "Position (point)"),
    ]

    def data(self):
        c = tuple(float(x) * self.p("intensidad") for x in self.p("color"))
        if self.p("tipo") == "direccional":
            az, el = math.radians(self.p("azimut")), math.radians(self.p("elevacion"))
            d = (math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el))
            return ((*d, 0.0), c)
        return ((*map(float, self.p("posicion")), 1.0), c)


# ======================================================================= Render
class _RC:
    pass


@register
class Render(TOPBase):
    TYPE, LABEL, CAT = "top.render", "Render", "3D"
    BASE = "render"
    HELP = "Draws geometry and particles with a camera and lights. Uses defaults if none are connected."
    INPUTS = [("Object 1", OBJ3D), ("Object 2", OBJ3D), ("Object 3", OBJ3D), ("Object 4", OBJ3D),
              ("Camera", CAM), ("Light 1", LUZ), ("Light 2", LUZ)]
    PARAMS = [P("fondo", "rgba", [0, 0, 0, 0], "Background"), P("ambiente", "rgb", [0.15, 0.15, 0.18], "Ambient light"),
              P("antialias", "bool", True, "Antialias (MSAA x4)")]

    def _ms(self):
        res = tuple(self.graph.res)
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
        w, h = self.graph.res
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


# ======================================================================= Partículas
SIM_SRC = """
uniform sampler2D uPos, uVel, uRest, uImg;
uniform mat4 uM;
uniform float uDt, uT, uRet, uTurb, uEscR, uVelR, uGrav, uArr, uVib, uDesp, uDesde, uSuave, uVida, uProf, uTamImg, uAsp;
uniform vec3 uViento, uEje; uniform int uInv, uReset, uModoImg, uEjeI; uniform float uLo, uHi;
layout(location=0) out vec4 oPos; layout(location=1) out vec4 oVel;
#define N1(q) TDSimplexNoise(q)
#define N2(q) TDSimplexNoise((q)+vec3(31.4,-17.2,9.1))
#define N3(q) TDSimplexNoise((q)+vec3(-12.7,45.3,23.9))
vec3 curl(vec3 p){ const float e = 0.08; vec3 dx = vec3(e,0,0), dy = vec3(0,e,0), dz = vec3(0,0,e);
 float a = N3(p+dy) - N3(p-dy), b = N2(p+dz) - N2(p-dz), c = N1(p+dz) - N1(p-dz);
 float d = N3(p+dx) - N3(p-dx), g = N2(p+dx) - N2(p-dx), h = N1(p+dy) - N1(p-dy);
 return vec3(a - b, c - d, g - h)/(2.0*e); }
float hash(float n){ return fract(sin(n*12.9898)*43758.5453); }
void main(){
 ivec2 c = ivec2(gl_FragCoord.xy);
 vec4 P = texelFetch(uPos, c, 0), V = texelFetch(uVel, c, 0), R = texelFetch(uRest, c, 0);
 vec3 tgt; float coord;
 if(uModoImg==1){ vec4 im = texture(uImg, R.xy); float l = sf_luma(im.rgb);
   tgt = vec3((R.x - 0.5)*uAsp, R.y - 0.5, l*uProf)*uTamImg; coord = uEjeI==0 ? R.y : uEjeI==1 ? R.x : l; }
 else { tgt = R.xyz; coord = (dot(R.xyz, uEje) - uLo)/max(uHi - uLo, 1e-5); }
 tgt = (uM*vec4(tgt, 1.0)).xyz;
 float rnd = R.w;
 float zona = smoothstep(uDesde - uSuave, uDesde + uSuave + 1e-4, coord); if(uInv==1) zona = 1.0 - zona;
 float det = step(rnd, uDesp*zona - 1e-5);
 if(uReset==1){ oPos = vec4(tgt, hash(rnd*91.7)); oVel = vec4(0.0, 0.0, 0.0, det); return; }
 vec3 p = P.xyz, v = V.xyz; float life = P.w;
 vec3 cn = curl(p*uEscR + vec3(0.0, -uT*uVelR, uT*uVelR*0.37));
 if(det > 0.5){
   if(V.w < 0.5) life = 0.0;
   life += uDt/max(uVida, 0.01);
   if(life >= 1.0){ p = tgt; v = vec3(0.0); life = fract(life); }
   v += (cn*uTurb + uViento + vec3(0.0, -uGrav, 0.0))*uDt;
   v *= exp(-uArr*uDt);
   p += v*uDt;
 } else {
   float k = uRet;
   vec3 a = (tgt - p)*k - v*2.0*sqrt(k) + cn*uVib;
   v += a*uDt; p += v*uDt; life = 0.5;
 }
 oPos = vec4(p, life); oVel = vec4(v, det);
}"""

DRAW_VS = """#version 330
uniform sampler2D uHist, uVel, uRest, uImg;
uniform int uSide, uLines, uModoImg, uColImg, uFade, uK, uHead;
uniform mat4 uVP; uniform float uTam, uAlpha, uVH, uUmbral, uCola, uSalto;
uniform vec3 uCol, uCol2;
out vec4 vCol;
float lum(vec3 c){ return dot(c, vec3(0.2126,0.7152,0.0722)); }
vec4 H(ivec2 c, int age){ int s = uHead - age + uK*64; s = s - (s/uK)*uK;
 return texelFetch(uHist, ivec2(c.x + s*uSide, c.y), 0); }
void main(){
 int segs = max(uK - 1, 1);
 int id, j, seg;
 if(uLines==1){ int per = segs*2; id = gl_VertexID/per; int r = gl_VertexID - id*per; seg = r/2; j = seg + (r - seg*2); }
 else { id = gl_VertexID; seg = 0; j = 0; }
 ivec2 c = ivec2(id - (id/uSide)*uSide, id/uSide);
 vec4 P = H(c, j); vec4 V = texelFetch(uVel, c, 0);
 vec4 clip = uVP*vec4(P.xyz, 1.0); gl_Position = clip;
 gl_PointSize = max(1.0, uTam*uVH/1080.0*3.0/max(clip.w, 0.2));
 float a = uAlpha; float det = V.w; float life = clamp(P.w, 0.0, 1.0);
 if(uLines==1){ vec4 A = H(c, seg), B = H(c, seg + 1);
   if(B.w > A.w + 1e-4 || distance(A.xyz, B.xyz) > uSalto) a = 0.0;
   a *= mix(1.0, uCola, float(j)/float(segs)); }
 if(uFade==1 && det > 0.5) a *= sin(3.14159265*life);
 vec3 col = mix(uCol, uCol2, det*life);
 if(uModoImg==1){ vec4 R = texelFetch(uRest, c, 0); vec4 im = texture(uImg, R.xy);
   if(lum(im.rgb) < uUmbral) a = 0.0; if(uColImg==1) col = im.a > 1e-4 ? im.rgb/im.a : im.rgb; }
 vCol = vec4(col, a); }"""
HIST_SRC = """#version 330
uniform sampler2D uSrc; uniform int uOff; out vec4 f;
void main(){ f = texelFetch(uSrc, ivec2(gl_FragCoord.xy) - ivec2(uOff, 0), 0); }"""
HIST_VS = None
DRAW_FS = """#version 330
in vec4 vCol; uniform int uBlend, uPuntos; out vec4 f;
void main(){ float a = vCol.a;
 if(uPuntos==1){ vec2 q = gl_PointCoord*2.0 - 1.0; float r = dot(q, q); if(r > 1.0) discard; a *= smoothstep(1.0, 0.6, r); }
 if(uBlend==1) f = vec4((1.0 - vCol.rgb)*a, a);
 else f = vec4(vCol.rgb*a, a); }"""


@register
class Particulas(Node):
    TYPE, LABEL, CAT, OUT = "geo.particulas", "Particles", "3D", PRT
    BASE = "particles"
    HELP = ("Turns a Geometry (or a video/image) into GPU particles. They stick to the surface and can "
            "break away with noise and wind. Connect it to a Render.")
    INPUTS = [("Geometry", GEO), ("Image", TOP)]
    PARAMS = [
        P("fuente", "menu", "geometría", "Source", options=["geometría", "imagen"], page="Emit", option_labels=["geometry", "image"]),
        P("cantidad", "int", 150000, "Amount", 1000, 1000000, page="Emit"),
        P("semilla", "int", 1, "Seed", 0, 999, page="Emit"),
        P("profundidad", "float", 0.4, "Depth from brightness (image)", -2, 2, page="Emit"),
        P("tam_imagen", "float", 2.0, "Plane size (image)", 0.1, 10, page="Emit"),
        P("umbral", "float", 0.05, "Hide darks (image)", 0, 1, page="Emit"),
        P("reiniciar", "button", None, "Reset", page="Emit"),
        P("retorno", "float", 60.0, "Return force", 0, 400, page="Forces"),
        P("vibracion", "float", 0.6, "Jitter (attached)", 0, 10, page="Forces"),
        P("turbulencia", "float", 1.2, "Turbulence", 0, 10, page="Forces"),
        P("escala_ruido", "float", 1.5, "Noise scale", 0.05, 10, page="Forces"),
        P("vel_ruido", "float", 0.3, "Noise speed", 0, 5, page="Forces"),
        P("viento", "xyz", [0, 0.6, 0], "Wind", -5, 5, page="Forces"),
        P("gravedad", "float", 0.0, "Gravity", -5, 5, page="Forces"),
        P("arrastre", "float", 0.8, "Drag", 0, 10, page="Forces"),
        P("desprender", "float", 0.0, "Break away (0-1)", 0, 1, page="Break away"),
        P("eje", "menu", "Y", "Zone axis", options=["Y", "X", "Z"], page="Break away"),
        P("desde", "float", 0.8, "Zone from (0 bottom, 1 top)", 0, 1, page="Break away"),
        P("suavidad", "float", 0.05, "Zone softness", 0, 0.5, page="Break away"),
        P("invertir", "bool", False, "Invert zone", page="Break away"),
        P("vida", "float", 3.0, "Life (s)", 0.1, 20, page="Break away"),
        P("dibujo", "menu", "hebras", "Draw as", options=["hebras", "puntos"], page="Draw", option_labels=["strands", "points"]),
        P("estela", "int", 8, "Strand length (frames)", 2, 16, page="Draw"),
        P("cola", "float", 0.15, "Tail opacity", 0, 1, page="Draw"),
        P("tamano", "float", 1.5, "Point size", 0.5, 20, page="Draw"),
        P("color", "rgb", [0.95, 0.75, 0.45], "Color", page="Draw"),
        P("color2", "rgb", [1.0, 0.95, 0.85], "Color when free", page="Draw"),
        P("opacidad", "float", 0.5, "Opacity", 0, 1, page="Draw"),
        P("mezcla", "menu", "aditiva", "Mix", options=["aditiva", "tinta", "normal"], page="Draw", option_labels=["additive", "ink", "normal"]),
        P("color_imagen", "bool", True, "Color from image", page="Draw"),
        P("desvanecer", "bool", True, "Fade out at death", page="Draw"),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self._key, self.side, self.n, self.flip, self.need_reset = None, 0, 0, 0, True
        self.tex_p = [None, None]
        self.tex_v = [None, None]
        self.fbos = [None, None]
        self.rest = None
        self.dprog = self.dvao = None

    def on_button(self, name):
        if name == "reiniciar":
            self.need_reset = True

    @property
    def gpu(self):
        return self.graph.gpu

    def _alloc(self, side):
        ctx = self.gpu.ctx
        self.release_sim()
        for i in range(2):
            self.tex_p[i] = ctx.texture((side, side), 4, dtype="f4")
            self.tex_v[i] = ctx.texture((side, side), 4, dtype="f4")
            for t in (self.tex_p[i], self.tex_v[i]):
                t.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self.fbos[i] = ctx.framebuffer([self.tex_p[i], self.tex_v[i]])
        self.rest = ctx.texture((side, side), 4, dtype="f4")
        self.rest.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.side = side
        self._alloc_hist()

    def _alloc_hist(self):
        K = int(self.p("estela"))
        self.gpu.idle()
        if getattr(self, "hist", None) is not None:
            self.hist_fbo.release(); self.hist.release()
        self.hist = self.gpu.ctx.texture((self.side * K, self.side), 4, dtype="f4")
        self.hist.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.hist_fbo = self.gpu.ctx.framebuffer([self.hist])
        self.K, self.head, self.hist_fill = K, 0, True

    def release_sim(self):
        self.gpu.idle()
        for lst in (self.fbos, self.tex_p, self.tex_v):
            for i, o in enumerate(lst):
                if o is not None:
                    o.release()
                lst[i] = None
        if self.rest is not None:
            self.rest.release()
            self.rest = None
        if getattr(self, "hist", None) is not None:
            self.hist_fbo.release(); self.hist.release()
            self.hist = self.hist_fbo = None

    def _rest_data(self, geo, n, side, seed, modo):
        rng = np.random.default_rng(seed)
        tot = side * side
        d = np.zeros((tot, 4), "f4")
        d[:, 3] = rng.random(tot)
        if modo == "imagen":
            ids = np.arange(tot)
            d[:, 0] = ((ids % side) + 0.5) / side
            d[:, 1] = ((ids // side) + 0.5) / side
        else:
            import trimesh
            if geo is None or geo.mesh is None:
                raise ValueError("connect a Geometry (or set Source to image)")
            pts, _ = trimesh.sample.sample_surface(geo.mesh, n, seed=seed)
            d[:n, :3] = pts
            d[n:, :3] = pts[: tot - n] if tot - n <= n else pts[0]
        return d

    def cook(self):
        modo = self.p("fuente")
        n = int(self.p("cantidad"))
        side = int(math.ceil(math.sqrt(n)))
        if modo == "imagen":
            n = side * side
        geo = self.inp(0)
        gv = geo.mesh_version if geo is not None else -1
        key = (modo, n, int(self.p("semilla")), gv if modo != "imagen" else 0)
        if key != self._key or self.rest is None:
            if side != self.side or self.rest is None:
                self._alloc(side)
            self.rest.write(self._rest_data(geo, n, side, key[2], modo).tobytes())
            self._key = key
            self.n = n
            self.need_reset = True
        if int(self.p("estela")) != getattr(self, "K", 0):
            self._alloc_hist()
        img = self.input_tex(1)
        g = self.gpu
        prog = g.program(SIM_SRC)
        src, dst = self.flip, 1 - self.flip
        M = geo.matrix() if geo is not None else np.eye(4, dtype="f4")
        self.tex_p[src].use(0); self.tex_v[src].use(1); self.rest.use(2)
        (img or g.black).use(3)
        eje = {"Y": (0, 1, 0), "X": (1, 0, 0), "Z": (0, 0, 1)}[self.p("eje")]
        ei = {"Y": 0, "X": 1, "Z": 2}[self.p("eje")]
        lo, hi = -1.0, 1.0
        if geo is not None and geo.mesh is not None:
            b = geo.mesh.bounds
            ax = {"Y": 1, "X": 0, "Z": 2}[self.p("eje")]
            lo, hi = float(b[0][ax]), float(b[1][ax])
        asp = 1.0
        if img is not None:
            asp = img.size[0] / img.size[1]
        u = {"uPos": 0, "uVel": 1, "uRest": 2, "uImg": 3, "uDt": float(min(self.graph.dt, 1 / 20)), "uT": self.graph.t,
             "uRet": self.p("retorno"), "uTurb": self.p("turbulencia"), "uEscR": self.p("escala_ruido"),
             "uVelR": self.p("vel_ruido"), "uGrav": self.p("gravedad"), "uArr": self.p("arrastre"),
             "uVib": self.p("vibracion"), "uDesp": self.p("desprender"), "uDesde": self.p("desde"),
             "uSuave": self.p("suavidad"), "uVida": self.p("vida"), "uProf": self.p("profundidad"),
             "uTamImg": self.p("tam_imagen"), "uAsp": asp, "uViento": tuple(self.p("viento")), "uEje": eje,
             "uInv": int(bool(self.p("invertir"))), "uReset": int(self.need_reset), "uModoImg": int(modo == "imagen"),
             "uEjeI": ei, "uLo": lo, "uHi": hi}
        fbo = self.fbos[dst]
        fbo.use()
        g.ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
        for k, v in u.items():
            if k in prog:
                prog[k].value = v
        prog["uM"].write(mat_bytes(M))
        g.quad(prog).render(moderngl.TRIANGLE_STRIP)
        self.flip = dst
        # historial de posiciones (para las hebras con curva)
        cp = g.program(HIST_SRC, td=False)
        self.tex_p[dst].use(0)
        cp["uSrc"].value = 0
        self.head = (self.head + 1) % self.K
        slots = range(self.K) if (self.need_reset or self.hist_fill) else [self.head]
        for sl in slots:
            self.hist_fbo.viewport = (sl * self.side, 0, self.side, self.side)
            self.hist_fbo.use()
            cp["uOff"].value = sl * self.side
            g.quad(cp).render(moderngl.TRIANGLE_STRIP)
        self.hist_fill = False
        self.need_reset = False

    def draw(self, rc):
        if self.rest is None:
            return
        ctx = rc.ctx
        if self.dprog is None:
            self.dprog = ctx.program(vertex_shader=DRAW_VS, fragment_shader=DRAW_FS)
            self.dvao = ctx.vertex_array(self.dprog, [])
        pr = self.dprog
        lines = self.p("dibujo") == "hebras"
        cur = self.flip
        self.hist.use(0); self.tex_v[cur].use(1); self.rest.use(2)
        img = None
        src = self.inp(1)
        if src is not None:
            img = src.output_tex()
        (img or self.gpu.black).use(3)
        blend = self.pi("mezcla")
        u = {"uHist": 0, "uVel": 1, "uRest": 2, "uImg": 3, "uSide": self.side, "uLines": int(lines),
             "uK": self.K, "uHead": self.head, "uSalto": 0.5,
             "uModoImg": int(self.p("fuente") == "imagen"), "uColImg": int(bool(self.p("color_imagen"))),
             "uFade": int(bool(self.p("desvanecer"))), "uTam": self.p("tamano"),
             "uAlpha": self.p("opacidad"), "uVH": float(rc.h), "uUmbral": self.p("umbral"), "uCola": self.p("cola"),
             "uCol": tuple(self.p("color")), "uCol2": tuple(self.p("color2")), "uBlend": int(blend == 1),
             "uPuntos": int(not lines)}
        for k, v in u.items():
            if k in pr:
                pr[k].value = v
        pr["uVP"].write(mat_bytes(rc.vp))
        if blend == 0:
            ctx.blend_func = moderngl.ONE, moderngl.ONE
        elif blend == 1:
            ctx.blend_func = moderngl.ZERO, moderngl.ONE_MINUS_SRC_COLOR, moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        else:
            ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        if lines:
            self.dvao.render(moderngl.LINES, vertices=self.n * 2 * (self.K - 1))
        else:
            self.dvao.render(moderngl.POINTS, vertices=self.n)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    def channels(self):
        return [float(self.n)]

    def channel_names(self):
        return ["count"]

    def release(self):
        self.release_sim()
        for k in ("dvao", "dprog"):
            o = getattr(self, k, None)
            if o is not None:
                o.release()
            setattr(self, k, None)
        self._key, self.side = None, 0
