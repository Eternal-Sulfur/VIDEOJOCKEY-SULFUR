"""SULFUR - utilidades de GPU (moderngl) y cabecera GLSL compatible con TouchDesigner."""
import re
import numpy as np
import moderngl
import OpenGL
OpenGL.ERROR_CHECKING = False  # same setting as the app; must come before OpenGL.GL
from OpenGL import GL as _gl

VERT_QUAD = """#version 330
in vec2 in_pos;
out vec3 vUV;
void main(){ vUV = vec3(in_pos*0.5+0.5, 0.0); gl_Position = vec4(in_pos, 0.0, 1.0); }
"""

# Funciones y uniforms que TouchDesigner ofrece en sus GLSL TOP: así tus shaders de TD
# funcionan casi sin cambios (vUV, sTD2DInputs, uTDOutputInfo, TDOutputSwizzle...).
TD_HEADER = r"""#version 330
uniform sampler2D sTD2DInputs[3];
struct TDTexInfo { vec4 res; vec4 depth; };
uniform TDTexInfo uTD2DInfos[3];
uniform TDTexInfo uTDOutputInfo;
uniform float uTDTime;
in vec3 vUV;
vec4 TDOutputSwizzle(vec4 c){ return c; }
vec4 TDDither(vec4 c){ return c; }
vec3 _sf_mod289(vec3 x){ return x - floor(x*(1.0/289.0))*289.0; }
vec4 _sf_mod289(vec4 x){ return x - floor(x*(1.0/289.0))*289.0; }
vec2 _sf_mod289(vec2 x){ return x - floor(x*(1.0/289.0))*289.0; }
vec3 _sf_perm(vec3 x){ return _sf_mod289(((x*34.0)+1.0)*x); }
vec4 _sf_perm(vec4 x){ return _sf_mod289(((x*34.0)+1.0)*x); }
float TDSimplexNoise(vec2 v){
  const vec4 C = vec4(0.211324865405187, 0.366025403784439, -0.577350269189626, 0.024390243902439);
  vec2 i = floor(v + dot(v, C.yy)); vec2 x0 = v - i + dot(i, C.xx);
  vec2 i1 = (x0.x > x0.y) ? vec2(1.0,0.0) : vec2(0.0,1.0);
  vec4 x12 = x0.xyxy + C.xxzz; x12.xy -= i1; i = _sf_mod289(i);
  vec3 p = _sf_perm(_sf_perm(i.y + vec3(0.0, i1.y, 1.0)) + i.x + vec3(0.0, i1.x, 1.0));
  vec3 m = max(0.5 - vec3(dot(x0,x0), dot(x12.xy,x12.xy), dot(x12.zw,x12.zw)), 0.0);
  m = m*m; m = m*m;
  vec3 x = 2.0*fract(p*C.www) - 1.0; vec3 h = abs(x) - 0.5; vec3 ox = floor(x + 0.5); vec3 a0 = x - ox;
  m *= 1.79284291400159 - 0.85373472095314*(a0*a0 + h*h);
  vec3 g; g.x = a0.x*x0.x + h.x*x0.y; g.yz = a0.yz*x12.xz + h.yz*x12.yw;
  return 130.0*dot(m, g);
}
float TDSimplexNoise(vec3 v){
  const vec2 C = vec2(1.0/6.0, 1.0/3.0); const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);
  vec3 i = floor(v + dot(v, C.yyy)); vec3 x0 = v - i + dot(i, C.xxx);
  vec3 g = step(x0.yzx, x0.xyz); vec3 l = 1.0 - g; vec3 i1 = min(g.xyz, l.zxy); vec3 i2 = max(g.xyz, l.zxy);
  vec3 x1 = x0 - i1 + C.xxx; vec3 x2 = x0 - i2 + C.yyy; vec3 x3 = x0 - D.yyy;
  i = _sf_mod289(i);
  vec4 p = _sf_perm(_sf_perm(_sf_perm(i.z + vec4(0.0, i1.z, i2.z, 1.0)) + i.y + vec4(0.0, i1.y, i2.y, 1.0)) + i.x + vec4(0.0, i1.x, i2.x, 1.0));
  float n_ = 0.142857142857; vec3 ns = n_*D.wyz - D.xzx;
  vec4 j = p - 49.0*floor(p*ns.z*ns.z); vec4 x_ = floor(j*ns.z); vec4 y_ = floor(j - 7.0*x_);
  vec4 x = x_*ns.x + ns.yyyy; vec4 y = y_*ns.x + ns.yyyy; vec4 h = 1.0 - abs(x) - abs(y);
  vec4 b0 = vec4(x.xy, y.xy); vec4 b1 = vec4(x.zw, y.zw);
  vec4 s0 = floor(b0)*2.0 + 1.0; vec4 s1 = floor(b1)*2.0 + 1.0; vec4 sh = -step(h, vec4(0.0));
  vec4 a0 = b0.xzyw + s0.xzyw*sh.xxyy; vec4 a1 = b1.xzyw + s1.xzyw*sh.zzww;
  vec3 p0 = vec3(a0.xy, h.x); vec3 p1 = vec3(a0.zw, h.y); vec3 p2 = vec3(a1.xy, h.z); vec3 p3 = vec3(a1.zw, h.w);
  vec4 norm = 1.79284291400159 - 0.85373472095314*vec4(dot(p0,p0), dot(p1,p1), dot(p2,p2), dot(p3,p3));
  p0 *= norm.x; p1 *= norm.y; p2 *= norm.z; p3 *= norm.w;
  vec4 m = max(0.6 - vec4(dot(x0,x0), dot(x1,x1), dot(x2,x2), dot(x3,x3)), 0.0); m = m*m;
  return 42.0*dot(m*m, vec4(dot(p0,x0), dot(p1,x1), dot(p2,x2), dot(p3,x3)));
}
float TDSimplexNoise(vec4 v){ return TDSimplexNoise(v.xyz + v.w*vec3(0.31,0.17,0.53)); }
float TDPerlinNoise(vec2 v){ return TDSimplexNoise(v); }
float TDPerlinNoise(vec3 v){ return TDSimplexNoise(v); }
float TDPerlinNoise(vec4 v){ return TDSimplexNoise(v); }
vec3 TDHSVToRGB(vec3 c){ vec4 K = vec4(1.0, 2.0/3.0, 1.0/3.0, 3.0); vec3 p = abs(fract(c.xxx + K.xyz)*6.0 - K.www);
  return c.z*mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y); }
vec3 TDRGBToHSV(vec3 c){ vec4 K = vec4(0.0, -1.0/3.0, 2.0/3.0, -1.0);
  vec4 p = mix(vec4(c.bg, K.wz), vec4(c.gb, K.xy), step(c.b, c.g));
  vec4 q = mix(vec4(p.xyw, c.r), vec4(c.r, p.yzx), step(p.x, c.r));
  float d = q.x - min(q.w, q.y); float e = 1.0e-10;
  return vec3(abs(q.z + (q.w - q.y)/(6.0*d + e)), d/(q.x + e), q.x); }
float sf_luma(vec3 c){ return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
#line 1
"""
TD_HEADER_LINES = TD_HEADER.count("\n")


def limpiar_glsl(src):
    """Quita #version y lo que la cabecera ya declara (para pegar shaders de TD)."""
    out = []
    for ln in src.splitlines():
        s = ln.strip()
        if s.startswith("#version"):
            out.append("// " + ln)
            continue
        if re.match(r"uniform\s+sampler2D\s+sTD2DInputs", s) or re.match(r"in\s+vec3\s+vUV\s*;", s):
            out.append("// " + ln)
            continue
        out.append(ln)
    return "\n".join(out)


class GPU:
    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self.quad_vbo = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4").tobytes())
        self._progs = {}
        self._vaos = {}
        self._black = None
        self._samplers = {}
        self._idle_tex = ctx.texture((1, 1), 4)
        self._idle_fbo = ctx.framebuffer([self._idle_tex])

    def idle(self):
        """Enlaza un framebuffer propio antes de liberar otros (moderngl reenlaza el último usado)."""
        self._idle_fbo.use()

    def es_comun(self, obj):
        """True for what all the nodes share (the black image, cached programs, samplers...). A node may keep
        one of these in an attribute, but removing that node must not free it: everything else would fail."""
        if any(obj is o for o in (self._black, self._idle_tex, self._idle_fbo, self.quad_vbo)):
            return True
        return any(obj is o for c in (self._progs, self._vaos, self._samplers) for o in c.values())

    def program(self, frag, vert=None, td=True):
        key = (frag, vert, td)
        p = self._progs.get(key)
        if p is None:
            fs = (TD_HEADER + frag) if td else frag
            p = self.ctx.program(vertex_shader=vert or VERT_QUAD, fragment_shader=fs)
            self._progs[key] = p
        return p

    def quad(self, prog):
        v = self._vaos.get(id(prog))
        if v is None:
            v = self.ctx.vertex_array(prog, [(self.quad_vbo, "2f", "in_pos")])
            self._vaos[id(prog)] = v
        return v

    @property
    def black(self):
        if self._black is None:
            self._black = self.ctx.texture((4, 4), 4, np.zeros(64, "u1").tobytes())
        return self._black

    def texture(self, size, dtype="f2", comps=4, filt=True, repeat=False):
        t = self.ctx.texture(tuple(size), comps, dtype=dtype)
        if filt:
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
        else:
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        t.repeat_x = t.repeat_y = repeat
        return t

    def sampler(self, suavizado="lineal", extender="sostener"):
        """How a node reads its inputs (TD 'Input Smoothness' and 'Input Extend'). Cached."""
        key = (suavizado, extender)
        s = self._samplers.get(key)
        if s is None:
            filt = {"cercano": (moderngl.NEAREST, moderngl.NEAREST),
                    "mipmap": (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)}.get(
                suavizado, (moderngl.LINEAR, moderngl.LINEAR))
            rep = extender in ("repetir", "espejo")
            kw = {"border_color": (0.0, 0.0, 0.0, 0.0)} if extender == "cero" else {}
            s = self.ctx.sampler(repeat_x=rep, repeat_y=rep, filter=filt, **kw)
            if extender == "espejo":
                for eje in (_gl.GL_TEXTURE_WRAP_S, _gl.GL_TEXTURE_WRAP_T):
                    _gl.glSamplerParameteri(getattr(s, "glo", None) or s._glo, eje, _gl.GL_MIRRORED_REPEAT)
            self._samplers[key] = s
        return s

    def run(self, prog, fbo, inputs=(), uniforms=None, out_res=None, sampler=None):
        """Dibuja un pase a pantalla completa estilo GLSL TOP de TD.
        sampler: optional moderngl Sampler applied to the input units (see GPU.sampler)."""
        ctx = self.ctx
        fbo.use()
        ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        res = out_res or fbo.size
        units = []
        for i in range(3):
            tex = inputs[i] if i < len(inputs) and inputs[i] is not None else self.black
            tex.use(location=i)
            if sampler is not None:
                sampler.use(location=i)
            units.append(i)
            k = f"uTD2DInfos[{i}].res"
            if k in prog:
                w, h = tex.size
                prog[k].value = (1.0 / w, 1.0 / h, w, h)
        if "sTD2DInputs" in prog:
            n = prog["sTD2DInputs"].array_length
            prog["sTD2DInputs"].value = units[:n] if n > 1 else units[0]
        if "uTDOutputInfo.res" in prog:
            prog["uTDOutputInfo.res"].value = (1.0 / res[0], 1.0 / res[1], res[0], res[1])
        if uniforms:
            for k, v in uniforms.items():
                if k in prog:
                    try:
                        prog[k].value = v
                    except Exception:
                        prog[k].value = tuple(v) if isinstance(v, (list, tuple)) else v
        self.quad(prog).render(moderngl.TRIANGLE_STRIP)
        if sampler is not None:
            for i in units:
                sampler.clear(location=i)


def perspective(fov_deg, aspect, near, far):
    f = 1.0 / np.tan(np.radians(fov_deg) / 2)
    m = np.zeros((4, 4), "f4")
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1
    return m


def look_at(eye, target, up=(0, 1, 0)):
    eye, target, up = (np.array(v, "f4") for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f) + 1e-9
    s = np.cross(f, up)
    if np.linalg.norm(s) < 1e-6:
        s = np.cross(f, np.array([0, 0, 1], "f4"))
    s /= np.linalg.norm(s) + 1e-9
    u = np.cross(s, f)
    m = np.eye(4, dtype="f4")
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def trs(t=(0, 0, 0), r=(0, 0, 0), s=(1, 1, 1)):
    """Matriz modelo: escala, rotación XYZ (grados), traslación."""
    rx, ry, rz = np.radians(r)
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    m = np.eye(4, dtype="f4")
    m[:3, :3] = (Rz @ Ry @ Rx) * np.array(s)
    m[:3, 3] = t
    return m


def mat_bytes(m):
    """numpy fila-mayor -> bytes columna-mayor para GLSL."""
    return np.ascontiguousarray(np.asarray(m, "f4").T).tobytes()
