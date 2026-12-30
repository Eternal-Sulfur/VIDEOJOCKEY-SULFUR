"""SULFUR - top.quitar_fondo: removes the background behind people with an open neural segmentation model.

Models (Apache-2.0, downloaded once on first use, see engine/neuronal.py):
  - Fast: PP-HumanSeg (PaddleSeg, 2023 export from OpenCV Zoo), 192x192, ~6 MB. Made for webcams: a few ms.
  - Quality: U²-Net human segmentation (Qin et al., the rembg build), 320x320, ~176 MB. Sharp, slow (~1 s).
Auto = Fast live and Quality while exporting.

The model's small mask is refined on the GPU: joint bilateral upsampling to the full resolution guided by the
picture's colors (the mask's edge snaps to the person's edge), a temporal blend (no flicker, no trails), then
Choke / Edge Softness and the output: transparent (alpha), a color, the background blurred, or the mask.

`Recortador` does all of it for any node: this one, and the Webcam's "Remove Background" toggle.
"""
import numpy as np

from ...engine.core import P, TOP, register
from ...engine import neuronal
from ...engine.neuronal import COPIA_SRC, DESENFOQUE_SRC, GLSL_COMUN, JBU_SRC, TEMPORAL_SRC
from ._base import TOPBase

MEDIA = np.array([0.485, 0.456, 0.406], np.float32)
DESV = np.array([0.229, 0.224, 0.225], np.float32)


def _pp_preparar(rgb):
    x = (rgb.astype(np.float32) / 255.0 - 0.5) / 0.5
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None]), None


def _pp_terminar(y, extra):
    return np.ascontiguousarray(np.asarray(y, np.float32)[0, 1])          # person probability


def _u2_preparar(rgb):
    x = (rgb.astype(np.float32) / 255.0 - MEDIA) / DESV
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None]), None


def _u2_terminar(y, extra):
    d = np.asarray(y, np.float32)[0, 0]
    return np.ascontiguousarray((d - d.min()) / max(float(d.max() - d.min()), 1e-6))


neuronal.registrar("fondo_rapido", "human_segmentation_pphumanseg_2023mar.onnx", "Fast background",
                   "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
                   "human_segmentation_pphumanseg/human_segmentation_pphumanseg_2023mar.onnx",
                   "552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24", _pp_preparar, _pp_terminar)
neuronal.registrar("fondo_calidad", "u2net_human_seg.onnx", "Quality background",
                   "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_human_seg.onnx",
                   "01eb6a29a5c4d8edb30b56adad9bb3a2a0535338e480724a213e0acfd2d1c73c", _u2_preparar, _u2_terminar)
MOTOR = neuronal.Motor("Background")
TAMANO = {"fondo_rapido": (192, 192), "fondo_calidad": (320, 320)}

SALIDA_SRC = GLSL_COMUN + """uniform int uModo, uInvertir; uniform vec3 uColor; uniform float uCorte, uSuave, uHay;
out vec4 fragColor;
void main(){
 vec4 c = texture(sTD2DInputs[0], vUV.st);
 float m = uHay > 0.5 ? texture(sTD2DInputs[1], vUV.st).r : 1.0;
 float centro = 0.5 + 0.35*uCorte, ancho = 0.02 + 0.3*uSuave;
 float a = smoothstep(centro - ancho, centro + ancho, m);
 if(uInvertir > 0) a = 1.0 - a;
 if(uModo == 0) fragColor = c*a;                                       // transparent (premultiplied)
 else if(uModo == 1) fragColor = vec4(mix(uColor, c.rgb, a), 1.0);
 else if(uModo == 2) fragColor = mix(texture(sTD2DInputs[2], vUV.st), c, a);
 else fragColor = vec4(vec3(a), 1.0);
 fragColor = TDOutputSwizzle(fragColor);
}"""

FONDOS = ["transparente", "color", "desenfoque", "mascara"]


class Recortador:
    """Background removal for any node (buffers live on the node, attributes prefixed _rf)."""

    def __init__(self, nodo):
        self.n = nodo
        self.baja = None
        self.reiniciar = True
        self.t_pedido = None
        self.caja = None               # the person's box (u0, v0, u1, v1, GL uv), eased; None = nobody found

    def modelo(self, eleccion):
        m = {"auto": "fondo_calidad" if self.n.graph.offline else "fondo_rapido",
             "rapido": "fondo_rapido", "calidad": "fondo_calidad"}[eleccion]
        if m in MOTOR.fallo and m == "fondo_calidad" and "fondo_rapido" not in MOTOR.fallo:
            m = "fondo_rapido"          # Quality failed (e.g. no room for 176 MB): Fast still works
        return None if m in MOTOR.fallo else m

    def _buf(self, attr, size, dtype):
        n = self.n
        tex = getattr(n, attr, None)
        nuevo = tex is None or tex.size != tuple(size) or tex.dtype != dtype
        fbo = n.target(size=size, attr=attr, dtype=dtype)
        if nuevo:
            fbo.clear(0, 0, 0, 0)
        return getattr(n, attr), fbo

    def _medir_caja(self, m, k):
        """The box around the person in mask m (top row first), with a margin, eased by k. Nodes that need more
        detail on the person (Particle Image's depth) work on this box only."""
        filas = np.nonzero((m > 0.5).any(axis=1))[0]
        cols = np.nonzero((m > 0.5).any(axis=0))[0]
        if len(filas) < 2 or len(cols) < 2 or (m > 0.5).mean() < 0.003:
            self.caja = None
            return
        h, w = m.shape
        u0, u1 = cols[0] / float(w), (cols[-1] + 1) / float(w)
        v0, v1 = 1.0 - (filas[-1] + 1) / float(h), 1.0 - filas[0] / float(h)
        mu, mv = (u1 - u0) * 0.12 + 0.02, (v1 - v0) * 0.12 + 0.02
        nueva = np.clip([u0 - mu, v0 - mv, u1 + mu, v1 + mv], 0.0, 1.0)
        if self.caja is None or k >= 1.0:
            self.caja = nueva
        else:
            # grows at once (nobody is cut), shrinks slowly (no jitter)
            vieja = np.asarray(self.caja)
            crece = np.array([nueva[0] < vieja[0], nueva[1] < vieja[1], nueva[2] > vieja[2], nueva[3] > vieja[3]])
            self.caja = np.where(crece, nueva, vieja + (nueva - vieja) * k * 0.4)

    def procesar(self, src, fbo, eleccion="auto", fondo="transparente", color=(0, 0, 0), corte=0.0, suave=0.3,
                 desenfoque=0.6, suave_t=0.3, invertir=False):
        n, g, gpu = self.n, self.n.graph, self.n.gpu
        w, h = fbo.size
        modelo = self.modelo(eleccion)
        if modelo is not None:
            guia, guia_fbo = self._buf("_rf_guia", TAMANO[modelo], "f1")
            gpu.run(gpu.program(COPIA_SRC), guia_fbo, [src])
            if g.offline:
                m = MOTOR.sincrono(modelo, neuronal.leer_rgb(guia))
                if m is not None:
                    self.baja = neuronal.subir_mapa(n.ctx, gpu, self.baja, m)
                    self._medir_caja(m, 1.0)
            else:
                r = MOTOR.tomar(id(self))
                if r is not None and r[0] == modelo:
                    self.baja = neuronal.subir_mapa(n.ctx, gpu, self.baja, r[1])
                    self._medir_caja(r[1], 0.35)
                if MOTOR.libre() and (self.t_pedido != g.t or self.baja is None):
                    if MOTOR.pedir(id(self), modelo, neuronal.leer_rgb(guia)):
                        self.t_pedido = g.t
        estado = MOTOR.estado or neuronal.aviso()
        if modelo is None:
            m = "fondo_calidad" if eleccion == "calidad" else "fondo_rapido"
            estado = "Background: " + (MOTOR.motivo(m) or "no model")[:160]
        n.error = estado or None
        hay = self.baja is not None and modelo is not None
        mascara = gpu.black
        if hay:
            _, jbu_fbo = self._buf("_rf_jbu", (w, h), "f2")
            gpu.run(gpu.program(JBU_SRC), jbu_fbo, [self.baja, n._rf_guia, src], {"uNitidez": 60.0, "uCaja": (0.0, 0.0, 1.0, 1.0)})
            prev, _ = self._buf("_rf_a", (w, h), "f2")
            _, nuevo_fbo = self._buf("_rf_b", (w, h), "f2")
            dt = max(getattr(g, "dt", 1 / 30.0) or 1 / 30.0, 1e-3)
            k = 1.0 - np.exp(-dt / (0.01 + 0.3 * float(suave_t) ** 2))
            gpu.run(gpu.program(TEMPORAL_SRC), nuevo_fbo, [n._rf_jbu, prev],
                    {"uK": float(k), "uReinicio": 1.0 if self.reiniciar else 0.0})
            self.reiniciar = False
            n._rf_a, n._rf_b = n._rf_b, n._rf_a
            n._rf_a_fbo, n._rf_b_fbo = n._rf_b_fbo, n._rf_a_fbo
            mascara = n._rf_a
        borroso = gpu.black
        if fondo == "desenfoque":
            cuarto = (max(1, w // 4), max(1, h // 4))
            ga, ga_fbo = self._buf("_rf_ga", cuarto, "f2")
            gb, gb_fbo = self._buf("_rf_gb", cuarto, "f2")
            r = 0.5 + 3.5 * float(desenfoque)
            blur = gpu.program(DESENFOQUE_SRC)
            gpu.run(blur, ga_fbo, [src], {"uDir": (r, 0.0)})
            gpu.run(blur, gb_fbo, [ga], {"uDir": (0.0, r)})
            gpu.run(blur, ga_fbo, [gb], {"uDir": (2 * r, 0.0)})
            gpu.run(blur, gb_fbo, [ga], {"uDir": (0.0, 2 * r)})
            borroso = gb
        gpu.run(gpu.program(SALIDA_SRC), fbo, [src, mascara, borroso], {
            "uModo": FONDOS.index(fondo), "uInvertir": 1 if invertir else 0, "uColor": tuple(color)[:3],
            "uCorte": float(corte), "uSuave": float(suave), "uHay": 1.0 if hay else 0.0})


@register
class QuitarFondo(TOPBase):
    TYPE, LABEL, CAT = "top.quitar_fondo", "Remove Background", "Filters"
    BASE = "nobg"
    ORDER = 91
    HELP = ("Removes the background behind people with a neural network (no green screen): PP-HumanSeg live "
            "(fast, made for webcams) and U²-Net when exporting (sharper). Both Apache-2.0, downloaded once. "
            "Background: Transparent (alpha, to composite over anything), a Color, the background Blurred, or "
            "the Mask itself. Choke shrinks or grows the cut, Edge Softness feathers it, Invert keeps the "
            "background and removes the person.")
    INPUTS = [("Input", TOP)]
    PARAMS = [
        P("fondo", "menu", "transparente", "Background", options=FONDOS,
          option_labels=["Transparent", "Color", "Blur", "Mask Only"]),
        P("color", "rgb", [0.0, 0.0, 0.0], "Color", enable_if=("fondo", ["color"])),
        P("desenfoque", "float", 0.6, "Blur Amount", 0, 1, enable_if=("fondo", ["desenfoque"])),
        P("modelo", "menu", "auto", "Model", options=["auto", "rapido", "calidad"],
          option_labels=["Auto", "Fast", "Quality"],
          help="Auto = Fast live (a few ms a frame) and Quality while exporting (frame by frame, exact)."),
        P("encoger", "float", 0.0, "Choke", -1, 1, help="Positive shrinks the cut, negative grows it."),
        P("borde", "float", 0.3, "Edge Softness", 0, 1),
        P("suave_t", "float", 0.3, "Smooth", 0, 1, help="Smooths the cut over time (less flicker, a bit of lag)."),
        P("invertir", "bool", False, "Invert", help="Keep the background, remove the person."),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self.recorte = Recortador(self)

    def cook(self):
        src = self.input_tex(0)
        if src is None:
            return
        self.recorte.procesar(src, self.target(), self.p("modelo"), self.p("fondo"), self.p("color"),
                              self.p("encoger"), self.p("borde"), self.p("desenfoque"), self.p("suave_t"),
                              self.p("invertir"))
