"""SULFUR - neural depth from one image (shared file: announce changes).

Models (downloaded once, see engine/neuronal.py):
  - Fast: MiDaS v2.1 small 256 (MIT, Intel ISL), 66 MB, blurry.
  - Quality: Depth Anything V2 Small, dynamic ONNX export by fabio-sim (Apache-2.0), 99 MB, sharp.

`Profundidad(node).mapa(src, (w, h), choice, smooth)` returns a nearness texture (0 far .. 1 near, may go a
little over 1) at the given size: the model runs in the background live (the last result is used meanwhile)
and frame by frame while exporting; its small map is normalized by robust percentiles eased over time,
upsampled with joint bilateral filtering guided by the picture's colors and blended over time (flicker eased,
big changes taken at once). Without a model it falls back to a rough depth guessed from the picture.
Used by the Vision effect and the Particle Image node.
"""
import math

import numpy as np

from . import neuronal
from .neuronal import COPIA_CAJA_SRC, COPIA_SRC, GLSL_COMUN, JBU_SRC, TEMPORAL_SRC

MEDIA = np.array([0.485, 0.456, 0.406], np.float32)
DESV = np.array([0.229, 0.224, 0.225], np.float32)


def _preparar(rapido):
    def preparar(rgb):
        # a mirrored margin: the models invent a bright band along the frame's edges, it lands in the margin
        m = 14
        rgb = np.pad(rgb, ((m, m), (m, m), (0, 0)), mode="reflect")
        h0, w0 = rgb.shape[:2]
        if rapido:
            import cv2
            rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
        x = (rgb.astype(np.float32) / 255.0 - MEDIA) / DESV
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None]), (m, w0, h0)
    return preparar


def _terminar(rapido):
    def terminar(y, extra):
        m, w0, h0 = extra
        d = np.asarray(y, np.float32).reshape(y.shape[-2], y.shape[-1])
        if rapido:
            import cv2
            d = cv2.resize(d, (w0, h0), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(d[m:-m, m:-m])
    return terminar


neuronal.registrar("rapido", "midas_v21_small_256.onnx", "Fast",
                   "https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx",
                   "2d8c6cb8f415229daf1eb041024208e2608c9f98e17c81cc7c6ecb449c56fd58", _preparar(True), _terminar(True))
neuronal.registrar("calidad", "depth_anything_v2_vits_dynamic.onnx", "Quality",
                   "https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/"
                   "depth_anything_v2_vits_dynamic.onnx",
                   "46c4e8eeda3a27f34701831b6a2ec7753d7b38779b215acb5633424703deed8f", _preparar(False),
                   _terminar(False))
MOTOR = neuronal.Motor("Depth")

# rough depth when there is no model: lower in the frame = nearer, dark and saturated = a bit nearer
FALSA_SRC = GLSL_COMUN + """out vec4 fragColor;
void main(){
 vec3 c = texture(sTD2DInputs[0], vUV.st).rgb;
 float mx = max(max(c.r, c.g), c.b), mn = min(min(c.r, c.g), c.b);
 float n = 0.6*(1.0 - vUV.t) + 0.25*(1.0 - luma(c)) + 0.15*(mx - mn);
 fragColor = vec4(n, 0.0, 0.0, 1.0);
}"""


def tamano_modelo(modelo, aspecto, export):
    """Model input size (w, h), without the 14 px margins added in correr()."""
    if modelo == "rapido":
        return (228, 228)          # + the margins = the model's 256x256
    alto = 364
    if not export:
        ms = MOTOR.ms.get("calidad", 0.0)
        alto = 196 if ms < 260 else (154 if ms < 480 else 126)   # a slow computer gets a smaller live input
    ancho = int(round(alto * aspecto / 14.0)) * 14
    return (max(14, min(ancho, 924)), alto)


class Profundidad:
    """Depth for one node. Its buffers live on the node (attribute names start with `pre`)."""

    def __init__(self, nodo, pre=""):
        self.n, self.pre = nodo, pre
        self.lo = self.hi = None
        self.baja = None
        self.t_pedido = None
        self.reiniciar = True
        self.guia = None               # the model-size 8-bit copy of the input (also handy for averages)
        self.caja_baja = None          # the box the current low-res map covers (None = the whole picture)
        self._caja_pedida = None

    def modelo(self, eleccion):
        if eleccion == "ninguno":
            return None
        m = eleccion
        if m == "auto":
            # always Quality (Fast is too blurry: faces became smooth "bags"); on a slow computer it runs smaller
            # live instead (tamano_modelo), exports always at full size
            m = "calidad" if "calidad" not in MOTOR.fallo else "rapido"
        return None if m in MOTOR.fallo else m

    def _buf(self, nombre, size, dtype):
        n, attr = self.n, self.pre + nombre
        tex = getattr(n, attr, None)
        nuevo = tex is None or tex.size != tuple(size) or tex.dtype != dtype
        fbo = n.target(size=size, attr=attr, dtype=dtype)
        if nuevo:
            fbo.clear(0, 0, 0, 0)
        return getattr(n, attr), fbo

    def _subir(self, disp):
        """Normalize the disparity to 0..1 nearness (robust range, eased over time) and upload it."""
        sub = disp[::4, ::4]
        lo, hi = (float(x) for x in np.percentile(sub, [2.0, 98.0]))
        if self.lo is None:
            self.lo, self.hi = lo, hi
        else:
            self.lo += (lo - self.lo) * 0.3
            self.hi += (hi - self.hi) * 0.3
        # not clipped at 1: the nearest ground keeps its slope (a flat clipped band would read as upright)
        n = np.clip((disp - self.lo) / max(self.hi - self.lo, 1e-6), 0.0, 1.6)
        self.baja = neuronal.subir_mapa(self.n.ctx, self.n.gpu, self.baja, n)

    def mapa(self, src, size, eleccion="auto", suave=0.3, nitidez=40.0, caja=None):
        """Nearness texture at `size`. Sets node.error while a model downloads or loads.
        caja (u0, v0, u1, v1): run the model on that box of the picture only (the person, from a mask), so it
        gets all the model's pixels (a face gets eyes, nose and mouth); outside the box the nearness is 0."""
        n, g, gpu = self.n, self.n.graph, self.n.gpu
        w, h = size
        modelo = self.modelo(eleccion)
        if modelo is None:
            caja = None
        caja = None if caja is None else tuple(float(x) for x in caja)
        ow, oh = n.out_size()
        aspecto = ow / float(oh)
        if caja is not None:
            aspecto *= (caja[2] - caja[0]) / max(caja[3] - caja[1], 1e-3)
        tam = tamano_modelo(modelo or "calidad", aspecto, g.offline)
        if modelo is None:
            tam = (max(16, ow // 8), max(16, oh // 8))
        guia, guia_fbo = self._buf("_guia", tam, "f1")
        if caja is None:
            gpu.run(gpu.program(COPIA_SRC), guia_fbo, [src])
        else:
            gpu.run(gpu.program(COPIA_CAJA_SRC), guia_fbo, [src], {"uCaja": caja})
        self.guia = guia
        if modelo is not None:
            if g.offline:
                d = MOTOR.sincrono(modelo, neuronal.leer_rgb(guia))
                if d is not None:
                    self._subir(d)
                    self.caja_baja = caja
            else:
                r = MOTOR.tomar(id(self))
                if r is not None:
                    self._subir(r[1])
                    self.caja_baja = self._caja_pedida
                if MOTOR.libre() and (self.t_pedido != g.t or self.baja is None):
                    if MOTOR.pedir(id(self), modelo, neuronal.leer_rgb(guia)):
                        self.t_pedido = g.t
                        self._caja_pedida = caja
        n.error = MOTOR.estado or neuronal.aviso() or None
        if modelo is None and eleccion != "ninguno" and not n.error:
            motivo = MOTOR.motivo("calidad") or MOTOR.motivo("rapido")
            if motivo:                  # still works with the rough depth, but say why
                n.error = ("Depth (rough, no model): " + motivo)[:160]
        baja, caja_b = self.baja, self.caja_baja
        if modelo is None or baja is None:
            falsa, falsa_fbo = self._buf("_falsa", tam, "f2")
            gpu.run(gpu.program(FALSA_SRC), falsa_fbo, [guia])
            baja, caja_b = falsa, caja
        # the guide colors must cover the same box as the low-res map (live, the map is from an earlier box)
        guia_j = guia
        if caja_b != caja:
            guia_j, gj_fbo = self._buf("_guia_j", (baja.width, baja.height), "f1")
            if caja_b is None:
                gpu.run(gpu.program(COPIA_SRC), gj_fbo, [src])
            else:
                gpu.run(gpu.program(COPIA_CAJA_SRC), gj_fbo, [src], {"uCaja": caja_b})
        jbu, jbu_fbo = self._buf("_jbu", (w, h), "f2")
        gpu.run(gpu.program(JBU_SRC), jbu_fbo, [baja, guia_j, src],
                {"uNitidez": nitidez, "uCaja": caja_b or (0.0, 0.0, 1.0, 1.0)})
        prev, _ = self._buf("_prof_a", (w, h), "f2")
        _, nuevo_fbo = self._buf("_prof_b", (w, h), "f2")
        k = 1.0 - math.exp(-max(g.dt if hasattr(g, "dt") else 1 / 30.0, 1e-3) / (0.01 + 0.45 * float(suave) ** 2))
        gpu.run(gpu.program(TEMPORAL_SRC), nuevo_fbo, [jbu, prev],
                {"uK": k, "uReinicio": 1.0 if self.reiniciar else 0.0})
        self.reiniciar = False
        a, b = self.pre + "_prof_a", self.pre + "_prof_b"
        ta, tb = getattr(n, a), getattr(n, b)
        fa, fb = getattr(n, a + "_fbo"), getattr(n, b + "_fbo")
        setattr(n, a, tb), setattr(n, b, ta), setattr(n, a + "_fbo", fb), setattr(n, b + "_fbo", fa)
        return getattr(n, a)
