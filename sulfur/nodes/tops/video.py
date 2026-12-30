"""SULFUR - top.video node."""
import logging, os, threading, time
import numpy as np
from ...engine.core import P, register
from ._base import _VideoBase

IMAGENES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".tga", ".exr", ".hdr", ".psd")
VIDEOS = ("*.mp4", "*.mov", "*.avi", "*.mkv", "*.webm", "*.gif", "*.m4v", "*.wmv", "*.mpg")


class _Imagen:
    """Imagen fija (PNG, JPG...) con la misma interfaz que _Lector: un solo cuadro.
    Se lee con Pillow (OpenCV no abre bien PNG como video y falla con rutas con tildes en Windows).
    Conserva la transparencia: devuelve BGRA con alfa premultiplicado."""
    def __init__(self, path):
        from PIL import Image, ImageOps
        im = ImageOps.exif_transpose(Image.open(path))
        tiene_alfa = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
        if im.mode in ("I;16", "I;16B", "I;16L", "I"):
            im = im.point(lambda v: v / 256).convert("L")
        im = im.convert("RGBA" if tiene_alfa else "RGB")
        a = np.asarray(im)
        if tiene_alfa:
            a = a.astype(np.float32)
            a[..., :3] *= a[..., 3:4] / 255.0
            a = (a + 0.5).astype(np.uint8)[..., [2, 1, 0, 3]]
        else:
            a = a[..., ::-1]
        self.frame = np.ascontiguousarray(a)
        self.n, self.vfps = 1, 30.0
        self.frame_idx, self.target = 0, 0

    def get(self, idx):
        return self.frame

    def close(self):
        pass


log = logging.getLogger("sulfur")
# Decodificación por hardware (Intel Quick Sync, NVIDIA, AMD vía D3D11 en Windows). Si el equipo o el
# archivo no la soportan, se vuelve a abrir por software. SULFUR_HW_DECODE=0 la apaga.
HW_DECODE = os.environ.get("SULFUR_HW_DECODE", "1") != "0"


def _abrir_video(cv2, path):
    """(cap, primer cuadro, 'hardware'|'software'). Prueba hardware y verifica que de verdad decodifique."""
    acel = getattr(cv2, "VIDEO_ACCELERATION_ANY", None)
    if HW_DECODE and acel is not None:
        try:
            cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_HW_ACCELERATION, acel])
            if cap.isOpened() and cap.get(cv2.CAP_PROP_HW_ACCELERATION) not in (0, None):
                ok, fr = cap.read()
                if ok and fr is not None:
                    return cap, fr, "hardware"
            cap.release()
        except Exception:
            pass
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return cap, None, "software"
    ok, fr = cap.read()
    return cap, (fr if ok else None), "software"


class _Lector:
    """Decodifica video en un hilo; en exportación se lee sincrónico.
    escala_a = (w, h): el hilo reduce cada cuadro a ese tamaño antes de entregarlo (el nodo lo pide cuando
    su salida es mucho más chica que el video: menos datos que subir a la GPU en cada cuadro)."""
    def __init__(self, path):
        import cv2
        self.cv2 = cv2
        self.cap, primero, self.decodificacion = _abrir_video(cv2, path)
        if not self.cap.isOpened():
            raise IOError(f"could not open {path}")
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or (primero.shape[1] if primero is not None else 0)
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or (primero.shape[0] if primero is not None else 0)
        self.escala_a = None
        log.info("video %s: %dx%d, %s decoding", os.path.basename(path), self.w, self.h, self.decodificacion)
        n = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        # algunos formatos reportan 0 o un número absurdo (negativo); entonces se trata como 1 cuadro
        self.n = int(n) if 0 < n < 1e9 else 1
        self.vfps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.cur = -1
        self.frame = None
        self.frame_idx = -1
        if primero is not None:          # el cuadro 0 ya se leyó al abrir
            self.cur, self.frame, self.frame_idx = 0, self._reducir(primero), 0
        self.target = 0
        self.lock = threading.Lock()
        self.alive = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def get(self, idx, vivo=False):
        """Frame idx (BGRA, already reduced). vivo = live playback from the thread: when the decoder is
        behind it skips forward with grab() (decodes without converting the color, ~3x faster than read)
        instead of seeking. A forward seek only pays off past the next keyframe, and in long-GOP files
        (stock clips, phone videos: a keyframe every 8 s or more) each seek decodes hundreds of frames, so
        seeking whenever it fell 12 frames behind made those videos crawl at a fraction of their speed."""
        if not vivo:
            self.target = idx            # export / direct reads: the thread must not drag it back elsewhere
        with self.lock:
            if not self.alive and vivo:
                return self.frame
            if idx == self.cur and self.frame is not None:
                return self.frame
            salto = max(12, int(self.vfps * 4)) if vivo else 12
            if idx < self.cur or idx > self.cur + salto:
                self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, idx)
                self.cur = idx - 1
            while self.cur < idx - 1:                     # frames nobody will see: decode only
                if not self.cap.grab():
                    break
                self.cur += 1
                if vivo and not self.alive:
                    return self.frame
            f = None
            if self.cur < idx:
                ok, fr = self.cap.read()
                if ok:
                    self.cur += 1
                    f = fr
            if f is not None:
                self.frame, self.frame_idx = self._reducir(f), self.cur
            return self.frame

    def _reducir(self, f):
        """Runs in the decoding thread: scales the frame down if asked and adds alpha, so the main thread
        uploads 4-byte BGRA pixels (the drivers' fast path; 3-byte BGR is repacked by the driver)."""
        e = self.escala_a
        if e is not None and (f.shape[1], f.shape[0]) != e:
            f = self.cv2.resize(f, e, interpolation=self.cv2.INTER_AREA)
        if f.ndim == 3 and f.shape[2] == 3:
            f = self.cv2.cvtColor(f, self.cv2.COLOR_BGR2BGRA)
        return f

    def _loop(self):
        while self.alive:
            t = self.target
            if t != self.frame_idx:
                try:
                    self.get(t, vivo=True)
                except Exception:
                    time.sleep(0.01)
            else:
                time.sleep(0.002)
        with self.lock:                  # the thread frees the decoder itself: never while it is decoding
            self.cap.release()

    def close(self):
        self.alive = False
        try:
            self.th.join(0.5)
        except Exception:
            pass


PLAY = ["secuencial", "indice", "linea"]
UNIDADES = ["cuadros", "segundos", "fraccion"]
EXTENDER = ["bucle", "sostener", "espejo", "cero"]
EXT_LABELS = ["Loop", "Hold", "Mirror", "Zero"]


@register
class MovieIn(_VideoBase):
    TYPE, LABEL, CAT = "top.video", "Movie File In", "Generators"
    BASE = "moviefilein"
    ORDER = 50
    HELP = ("Plays a video file or shows an image (PNG with transparency, JPG...). Play Mode works like TouchDesigner: Sequential (its own clock, with Speed), "
            "Specify Index (you drive the frame with Index, e.g. from an LFO) or Locked to Timeline. "
            "Channels for expressions: frames, fps, index, seconds, progress.")
    PARAMS = [
        P("archivo", "file", "", "File", filetypes=list(VIDEOS) + ["*" + e for e in IMAGENES] + ["*.*"], page="Play"),
        P("modo_play", "menu", "secuencial", "Play Mode", options=PLAY,
          option_labels=["Sequential", "Specify Index", "Locked to Timeline"], page="Play"),
        P("play", "bool", True, "Play", page="Play", enable_if=("modo_play", ["secuencial"])),
        P("velocidad", "float", 1.0, "Speed", -4, 4, page="Play", enable_if=("modo_play", ["secuencial", "linea"])),
        P("indice", "float", 0.0, "Index", 0, 1000, page="Play",
          help="Which frame to show in Specify Index mode (unit below). Drive it with an expression.",
          enable_if=("modo_play", ["indice"])),
        P("unidad", "menu", "cuadros", "Index Unit", options=UNIDADES, option_labels=["Frames", "Seconds", "Fraction"],
          page="Play"),
        P("cue", "bool", False, "Cue", page="Play", help="While on, holds the video at the Cue Point."),
        P("punto_cue", "float", 0.0, "Cue Point", 0, 1000, page="Play", enable_if=("cue", [True])),
        P("reiniciar", "button", None, "Cue Pulse (jump to Cue Point)", page="Play"),
        P("ajuste", "menu", "llenar", "Fit (if the resolution differs)", options=["llenar", "encajar", "estirar"],
          option_labels=["Fill", "Fit Inside", "Stretch"], page="Play"),
        P("recortar", "bool", False, "Trim", page="Trim"),
        P("trim_in", "float", 0.0, "Trim Start", 0, 1000, page="Trim", enable_if=("recortar", [True])),
        P("trim_out", "float", 1.0, "Trim End", 0, 1000, page="Trim", enable_if=("recortar", [True])),
        P("unidad_trim", "menu", "fraccion", "Trim Unit", options=UNIDADES,
          option_labels=["Frames", "Seconds", "Fraction"], page="Trim", enable_if=("recortar", [True])),
        P("ext_izq", "menu", "bucle", "Extend Left", options=EXTENDER, option_labels=EXT_LABELS, page="Trim",
          help="What happens before the start (when playing backwards)."),
        P("ext_der", "menu", "bucle", "Extend Right", options=EXTENDER, option_labels=EXT_LABELS, page="Trim",
          help="What happens after the end: Loop, Hold the last frame, Mirror (ping-pong) or Zero (black)."),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self.lector, self._path, self._last_idx = None, None, -1
        self.cabezal = 0.0          # playhead in frames (Sequential mode)
        self.idx = 0            # frame shown
        self.cero = False       # Extend = Zero and we are outside the clip

    def channels(self):
        L = self.lector
        n = float(L.n) if L else 0.0
        fps = float(L.vfps) if L else 0.0
        return [n, fps, float(self.idx), self.idx / fps if fps else 0.0, self.idx / max(1.0, n - 1)]

    def channel_names(self):
        return ["frames", "fps", "index", "seconds", "progress"]

    def on_load(self, params):
        super().on_load(params)
        if "modo_play" in params:
            return
        # a project from the first version: Loop, Pause and Start (s), and the clip fitted to the project's size
        self.vals["res_modo"] = "proyecto"
        self.vals["play"] = not params.get("pausa", False)
        if not params.get("bucle", True):
            self.vals["ext_izq"] = self.vals["ext_der"] = "sostener"
        if params.get("inicio", 0.0) > 0:
            self.vals.update(recortar=True, trim_in=float(params["inicio"]), trim_out=1e6, unidad_trim="segundos")

    def _a_cuadros(self, v, unidad):
        L = self.lector
        if unidad == "segundos":
            return v * L.vfps
        if unidad == "fraccion":
            return v * (L.n - 1)
        return v

    def on_button(self, name):
        if name == "reiniciar" and self.lector:
            self.cabezal = self._a_cuadros(self.p("punto_cue"), self.p("unidad"))

    def _extender(self, rel, largo, modo):
        """rel: frames from the clip start. Returns a frame inside [0, largo) or None for Zero."""
        if 0 <= rel < largo:
            return rel
        if modo == "cero":
            return None
        if modo == "sostener":
            return min(max(rel, 0), largo - 1)
        if modo == "espejo":
            p = rel % (2 * largo)
            return p if p < largo else 2 * largo - 1 - p
        return rel % largo

    def cook(self):
        path = self.p("archivo")
        if path and not os.path.isabs(path) and not os.path.exists(path):
            # a relative path that is not under the current folder: try SULFUR's own folder (demos use
            # sulfur/assets/... so they open wherever SULFUR was launched from)
            raiz = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
            cand = os.path.join(raiz, path)
            if os.path.exists(cand):
                path = cand
        if path != self._path:
            # Opening a file can take a while (probing the hardware decoder, a big image): it happens in a
            # thread, and the node keeps showing (and playing) the previous file until the new one is ready,
            # so changing the file never freezes SULFUR. An export waits for it instead.
            self._path = path
            self._error_carga = None
            if not path:
                self._cambiar_lector(None)
            else:
                es_imagen = os.path.splitext(path)[1].lower() in IMAGENES

                def abrir(p=path, img=es_imagen):
                    try:
                        self._abierto = (p, _Imagen(p) if img else _Lector(p), None)
                    except Exception as e:
                        self._abierto = (p, None, e)
                self._hilo_carga = threading.Thread(target=abrir, daemon=True)
                self._hilo_carga.start()
                self._hilo_carga.join(0.15)              # quick files (images, short clips) show at once
        h = getattr(self, "_hilo_carga", None)
        if h is not None and self.graph.offline and h.is_alive():
            h.join()
        nuevo = getattr(self, "_abierto", None)
        if nuevo is not None:
            self._abierto = None
            p, L_nuevo, err = nuevo
            if p != self._path:                           # the file changed again meanwhile
                if L_nuevo is not None:
                    L_nuevo.close()
            elif err is not None:
                self._error_carga = f"can't open {os.path.basename(p)}: {err}"
                self._cambiar_lector(None)
            else:
                self._cambiar_lector(L_nuevo)
        if getattr(self, "_error_carga", None):
            self.error = self._error_carga
        L = self.lector
        if L is None:
            self._fit()
            return
        # clip range (Trim)
        a, b = 0.0, float(L.n)
        if self.p("recortar"):
            ut = self.p("unidad_trim")
            a = max(0.0, min(self._a_cuadros(self.p("trim_in"), ut), L.n - 1))
            b = max(a + 1, min(self._a_cuadros(self.p("trim_out"), ut) + 1, L.n))
        largo = max(1.0, b - a)
        modo = self.p("modo_play")
        unidad = self.p("unidad")
        if self.p("cue"):
            self.cabezal = self._a_cuadros(self.p("punto_cue"), unidad)
            pos = self.cabezal
        elif modo == "indice":
            pos = self._a_cuadros(self.p("indice"), unidad)
        elif modo == "linea":
            pos = a + self.graph.t * L.vfps * self.p("velocidad")
        else:
            if self.p("play"):
                self.cabezal += self.graph.dt * L.vfps * self.p("velocidad")
            pos = self.cabezal
        rel = pos - a
        ext = self.p("ext_der") if rel >= 0 else self.p("ext_izq")
        r = self._extender(rel, largo, ext)
        self.cero = r is None
        if self.cero:
            self._fit()
            fbo = self.target()
            fbo.use()
            self.ctx.clear(0, 0, 0, 0)
            return
        idx = int(a + r)
        idx = max(0, min(idx, L.n - 1))
        self.idx = idx
        self._limitar(L)
        if self.graph.offline:
            fr = L.get(idx)
        else:
            L.target = idx
            fr = L.frame
        if fr is not None and (L.frame_idx != self._last_idx or getattr(self, "src", None) is None):
            self._upload(fr)
            self._last_idx = L.frame_idx
        self._fit()

    def _cambiar_lector(self, L):
        """Swap to a new reader (or none) and drop the previous file's image."""
        if self.lector:
            self.lector.close()
        self.lector = L
        if getattr(self, "src", None) is not None:
            self.gpu.idle()
            self.src.release()
            self.src = None
        self.cabezal = 0.0
        self._last_idx = -1

    def destroy(self):
        if self.lector:
            self.lector.close()
        super().destroy()
