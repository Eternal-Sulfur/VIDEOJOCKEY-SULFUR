"""SULFUR - top.video node."""
import threading, time
from ...engine.core import P, register
from ._base import _VideoBase


class _Lector:
    """Decodifica video en un hilo; en exportación se lee sincrónico."""
    def __init__(self, path):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise IOError(f"could not open {path}")
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        self.vfps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.cur = -1
        self.frame = None
        self.frame_idx = -1
        self.target = 0
        self.lock = threading.Lock()
        self.alive = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def get(self, idx):
        with self.lock:
            if idx == self.cur and self.frame is not None:
                return self.frame
            if idx < self.cur or idx > self.cur + 12:
                self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, idx)
                self.cur = idx - 1
            f = None
            while self.cur < idx:
                ok, fr = self.cap.read()
                if not ok:
                    break
                self.cur += 1
                f = fr
            if f is not None:
                self.frame, self.frame_idx = f, self.cur
            return self.frame

    def _loop(self):
        while self.alive:
            t = self.target
            if t != self.frame_idx:
                try:
                    self.get(t)
                except Exception:
                    time.sleep(0.01)
            else:
                time.sleep(0.002)

    def close(self):
        self.alive = False
        try:
            self.th.join(0.5)
        except Exception:
            pass
        self.cap.release()


@register
class MovieIn(_VideoBase):
    TYPE, LABEL, CAT = "top.video", "Movie File In", "Generators"
    BASE = "moviefilein"
    ORDER = 50
    HELP = "Plays a video file in a loop."
    PARAMS = [
        P("archivo", "file", "", "File", filetypes=["*.mp4", "*.mov", "*.avi", "*.mkv", "*.webm", "*.*"]),
        P("velocidad", "float", 1.0, "Speed", -2, 4), P("bucle", "bool", True, "Loop"),
        P("pausa", "bool", False, "Pause"),
        P("ajuste", "menu", "llenar", "Fit", options=["llenar", "encajar", "estirar"], option_labels=["fill", "fit inside", "stretch"]),
        P("inicio", "float", 0.0, "Start (s)", 0, 600),
        P("reiniciar", "button", None, "Reset"),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self.lector, self._path, self.local_t, self._last_idx = None, None, 0.0, -1

    def on_button(self, name):
        if name == "reiniciar":
            self.local_t = 0.0

    def cook(self):
        path = self.p("archivo")
        if path != self._path:
            if self.lector:
                self.lector.close()
            self.lector, self._path = None, path
            if path:
                self.lector = _Lector(path)
            self.local_t = 0.0
        L = self.lector
        if L is None:
            self._fit()
            return
        if not self.p("pausa"):
            self.local_t += self.graph.dt * self.p("velocidad")
        idx = int((self.local_t + self.p("inicio")) * L.vfps)
        idx = idx % L.n if self.p("bucle") else max(0, min(idx, L.n - 1))
        if self.graph.offline:
            fr = L.get(idx)
        else:
            L.target = idx
            fr = L.frame
        if fr is not None and (L.frame_idx != self._last_idx or getattr(self, "src", None) is None):
            self._upload(fr)
            self._last_idx = L.frame_idx
        self._fit()

    def destroy(self):
        if self.lector:
            self.lector.close()
        super().destroy()
