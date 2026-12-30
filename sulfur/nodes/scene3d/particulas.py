"""SULFUR - geo.particulas node."""
import math, moderngl
import numpy as np
from ...engine.core import GEO, Node, P, PRT, TOP, register
from ...engine.gpu import mat_bytes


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
    ORDER = 420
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
            img = self.graph.tex_de(src)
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
            # aditivo en color, pero el alfa se combina normal: no pasa de 1 (alfa premultiplicado válido;
            # si pasara de 1, un Level con Invert u otros filtros darían colores equivocados)
            ctx.blend_func = moderngl.ONE, moderngl.ONE, moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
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
