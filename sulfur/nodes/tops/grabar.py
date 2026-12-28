"""SULFUR - top.grabar node: TouchDesigner's Movie File Out."""
import os
import subprocess
import sys
import time

from ...engine.core import TOP, P, register
from ._base import TOPBase

# mismo orden que FORMATOS en sulfur/ui/comun.py (el motor de exportación)
FORMATOS_ID = ["h264", "nvenc", "h265", "prores422", "prores4444", "hap", "png"]
FORMATOS_ETQ = ["MP4 H.264 (high quality)", "MP4 H.264 NVIDIA (fast)", "MP4 H.265 / HEVC", "MOV ProRes 422 HQ",
                "MOV ProRes 4444 (with alpha)", "MOV HAP (Resolume)", "PNG sequence (with alpha)"]
RES_OPC = ["proyecto", "1280x720", "1920x1080", "2560x1440", "3840x2160", "1080x1920", "2160x3840", "personalizada"]
RES_ETQ = ["Project", "1280x720 (HD)", "1920x1080 (Full HD)", "2560x1440 (2K)", "3840x2160 (4K)",
           "1080x1920 (vertical)", "2160x3840 (vertical 4K)", "Custom"]


def carpeta_videos():
    d = os.path.join(os.path.expanduser("~"), "Videos", "SULFUR")
    os.makedirs(d, exist_ok=True)
    return d


@register
class Grabar(TOPBase):
    COMMON = False   # passes its input through, like a Null
    TYPE, LABEL, CAT = "top.grabar", "Movie File Out", "Output"
    BASE = "moviefileout"
    ORDER = 225
    HELP = ("Writes its input to a video file, like TD's Movie File Out. 'Render' makes a frame-exact video: "
            "the whole network is cooked again at the chosen resolution (4K too) and speed, so it never drops "
            "frames. 'Record' captures live what arrives here, as it plays. With no File it goes to "
            "Videos/SULFUR. Nodes set to Project resolution follow the chosen resolution while rendering.")
    INPUTS = [("Input", TOP)]
    PARAMS = [
        P("archivo", "file", "", "File", filetypes=["*.mp4", "*.mov"], save=True,
          help="Where to write. Empty: Videos/SULFUR/<node name>_<date>."),
        P("formato", "menu", "h264", "Video Codec", options=FORMATOS_ID, option_labels=FORMATOS_ETQ),
        P("resolucion", "menu", "proyecto", "Resolution", options=RES_OPC, option_labels=RES_ETQ),
        P("res", "wh", [3840, 2160], "Custom Resolution", enable_if=("resolucion", ["personalizada"])),
        P("fps", "float", 30.0, "FPS", 1, 120),
        P("duracion", "float", 10.0, "Duration (s)", 0.1, 3600, help="Length of the Render (offline)."),
        P("desde_cero", "bool", True, "Render from time 0"),
        P("renderizar", "button", None, "Render (offline, frame-exact)"),
        P("tomar", "button", None, "Perform a take (play live, then render)",
          help="Move knobs, press keys and play for a few seconds at normal speed; then the same performance is "
               "rendered at Resolution, frame by frame."),
        P("grabar", "bool", False, "Record (live)",
          help="Records while on. Live recording keeps the frames as they come: if the network runs slower "
               "than FPS the video plays faster. For a perfect video use Render."),
    ]

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._rec = None
        self.ultimo = ""

    def output_tex(self):
        return self.input_tex(0)

    def cook(self):
        pass

    # --- helpers ------------------------------------------------------------------------------
    def resolucion(self):
        r = self.p("resolucion")
        if r == "proyecto":
            return tuple(int(x) for x in self.graph.res)
        if r == "personalizada":
            return tuple(max(2, int(x)) // 2 * 2 for x in self.p("res"))
        w, h = r.split("x")
        return int(w), int(h)

    def ruta(self):
        from ...ui.comun import FORMATOS
        ext = FORMATOS[FORMATOS_ID.index(self.p("formato"))][1]
        r = str(self.p("archivo") or "").strip()
        if not r:
            r = os.path.join(carpeta_videos(), f"{self.name}_{time.strftime('%Y%m%d_%H%M%S')}{ext}")
        elif os.path.isdir(r):
            r = os.path.join(r, f"{self.name}_{time.strftime('%Y%m%d_%H%M%S')}{ext}")
        d = os.path.dirname(os.path.abspath(r))
        os.makedirs(d, exist_ok=True)
        return r

    # --- Render (offline): the app runs the export loop with this node as the source -----------
    def on_button(self, name):
        if name == "tomar":
            self.graph.pedido_toma = self
        elif name == "renderizar":
            self.graph.pedido_export = {"nodo": self, "ruta": self.ruta(),
                                        "fmt_i": FORMATOS_ID.index(self.p("formato")),
                                        "dur": float(self.p("duracion")), "fps": float(self.p("fps")),
                                        "res": self.resolucion(), "reiniciar": bool(self.p("desde_cero"))}
        else:
            super().on_button(name)

    # --- Record (live) ----------------------------------------------------------------------------
    def post_frame(self):
        if self.graph.offline:
            return
        if self.p("grabar"):
            if self._rec is None:
                try:
                    self._abrir()
                except Exception as ex:
                    self.error = f"Record: {ex}"
                    self.vals["grabar"] = False
                    return
            self._escribir()
        elif self._rec is not None:
            self._cerrar()

    def _abrir(self):
        from ...ui.comun import FORMATOS
        nombre, ext, args, alfa = FORMATOS[FORMATOS_ID.index(self.p("formato"))]
        res = self.resolucion()
        ruta = self.ruta()
        if not ruta.lower().endswith(ext):
            ruta = os.path.splitext(ruta)[0] + ext
        out = os.path.splitext(ruta)[0] + "_%05d.png" if ext == ".png" else ruta
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            exe = "ffmpeg"
        cmd = [exe, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
               "-s", f"{res[0]}x{res[1]}", "-r", str(self.p("fps")), "-i", "-"] + args + [out]
        flags = 0x08000000 if sys.platform == "win32" else 0
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags)
        ctx = self.graph.gpu.ctx
        tex = ctx.texture(res, 4, dtype="f1")
        self._rec = {"proc": proc, "tex": tex, "fbo": ctx.framebuffer([tex]), "alfa": alfa, "ruta": out, "n": 0}
        self.error = None

    def _escribir(self):
        from ...ui.comun import CONV_SRC
        r = self._rec
        gpu = self.graph.gpu
        src = self.input_tex(0)
        gpu.run(gpu.program(CONV_SRC), r["fbo"], [src or gpu.black], {"uAlfa": int(r["alfa"])})
        try:
            r["proc"].stdin.write(r["fbo"].read(components=4))
            r["n"] += 1
        except Exception:
            err = ""
            try:
                err = r["proc"].stderr.read().decode(errors="ignore")[-300:]
            except Exception:
                pass
            self.error = f"Record: ffmpeg stopped. {err}"
            self.vals["grabar"] = False
            self._cerrar()

    def _cerrar(self):
        r, self._rec = self._rec, None
        if r is None:
            return
        try:
            r["proc"].stdin.close()
            r["proc"].wait(30)
        except Exception:
            pass
        self.graph.gpu.idle()
        r["fbo"].release()
        r["tex"].release()
        self.ultimo = f"{r['n']} frames -> {r['ruta']}"
        self.graph.mensaje = f"Recorded {self.ultimo}"

    def release(self):
        self._cerrar()
        super().release()
