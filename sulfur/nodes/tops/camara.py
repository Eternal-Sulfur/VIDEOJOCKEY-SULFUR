"""SULFUR - top.camara node."""
import sys, threading, time
from ...engine.core import P, register
from ._base import _VideoBase


@register
class Camara(_VideoBase):
    TYPE, LABEL, CAT = "top.camara", "Webcam", "Generators"
    BASE = "webcam"
    ORDER = 60
    HELP = "Webcam or capture card input."
    PARAMS = [
        P("dispositivo", "int", 0, "Device", 0, 8),
        P("resolucion", "menu", "1280x720", "Resolution", options=["640x480", "1280x720", "1920x1080"]),
        P("ajuste", "menu", "llenar", "Fit", options=["llenar", "encajar", "estirar"], option_labels=["fill", "fit inside", "stretch"]),
        P("espejo", "bool", True, "Mirror"),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self.cap, self._key, self.frame, self._new = None, None, None, False
        self.alive = False

    def _abrir(self, idx, res):
        import cv2
        self._cerrar()
        api = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(idx, api)
        w, h = map(int, res.split("x"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        if not cap.isOpened():
            raise IOError(f"camera {idx} not found")
        self.cap, self.alive = cap, True
        def loop():
            while self.alive:
                ok, fr = cap.read()
                if ok:
                    self.frame, self._new = fr, True
                else:
                    time.sleep(0.01)
        self.th = threading.Thread(target=loop, daemon=True)
        self.th.start()

    def _cerrar(self):
        self.alive = False
        if self.cap is not None:
            time.sleep(0.05)
            self.cap.release()
            self.cap = None

    def cook(self):
        key = (self.p("dispositivo"), self.p("resolucion"))
        if key != self._key:
            if time.time() < getattr(self, "_reintento", 0) and key == getattr(self, "_fallo", None):
                raise IOError(self._err)
            try:
                self._abrir(*key)
                self._key = key
            except Exception as ex:
                self._fallo, self._err, self._reintento = key, str(ex), time.time() + 3
                raise
        if self._new and self.frame is not None:
            self._new = False
            self._upload(self.frame)
        self._fit(espejo=self.p("espejo"))

    def destroy(self):
        self._cerrar()
        super().destroy()
