"""SULFUR - aplicación: ventana, editor de nodos, panel de parámetros, salida a proyector y exportación."""
import os, sys, time, json, math, subprocess, logging, traceback, glob
import numpy as np
import glfw
import moderngl
import OpenGL
OpenGL.ERROR_CHECKING = False
import OpenGL.GL as gl
from imgui_bundle import imgui, imgui_node_editor as ed
from imgui_bundle.python_backends.glfw_backend import GlfwRenderer
import imgui_bundle

from .engine.core import Graph, REGISTRY, FAMILIA_COLOR, acepta, TOP, VAL, GEO, PRT, CAM, LUZ, DAT
from .engine.gpu import GPU
from . import nodes  # noqa: registers nodes
from . import i18n

log = logging.getLogger("sulfur")
ImVec2, ImVec4 = imgui.ImVec2, imgui.ImVec4
AQUI = os.path.dirname(os.path.abspath(__file__))
DEMOS = os.path.join(os.path.dirname(AQUI), "demos")
ACENTO = (0.45, 1.0, 0.55, 1.0)  # verde fósforo


def appdata():
    base = os.environ.get("APPDATA") or os.path.expanduser("~/.config")
    d = os.path.join(base, "SULFUR")
    os.makedirs(d, exist_ok=True)
    return d


RESOLUCIONES = [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160), (1080, 1920), (2160, 3840),
                (1080, 1350), (1080, 1080), (1280, 1280)]

FORMATOS = [
    ("MP4 H.264 (high quality)", ".mp4", ["-c:v", "libx264", "-preset", "slow", "-crf", "14", "-pix_fmt", "yuv420p",
                                          "-movflags", "+faststart"], False),
    ("MP4 H.264 NVIDIA (fast)", ".mp4", ["-c:v", "h264_nvenc", "-preset", "p6", "-cq", "16", "-b:v", "0",
                                           "-pix_fmt", "yuv420p"], False),
    ("MP4 H.265 / HEVC", ".mp4", ["-c:v", "libx265", "-crf", "16", "-pix_fmt", "yuv420p", "-tag:v", "hvc1"], False),
    ("MOV ProRes 422 HQ", ".mov", ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"], False),
    ("MOV ProRes 4444 (with alpha)", ".mov", ["-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le"], True),
    ("MOV HAP (Resolume)", ".mov", ["-c:v", "hap", "-format", "hap_q"], False),
    ("PNG sequence (with alpha)", ".png", ["-c:v", "png"], True),
]

TECLAS = {**{chr(c): getattr(glfw, f"KEY_{chr(c).upper()}") for c in range(ord("a"), ord("z") + 1)},
          **{str(d): getattr(glfw, f"KEY_{d}") for d in range(10)},
          "space": glfw.KEY_SPACE, "up": glfw.KEY_UP, "down": glfw.KEY_DOWN, "left": glfw.KEY_LEFT,
          "right": glfw.KEY_RIGHT, "enter": glfw.KEY_ENTER}

CONV_SRC = """uniform int uAlfa; out vec4 fragColor;
void main(){ vec4 c = texture(sTD2DInputs[0], vec2(vUV.s, 1.0 - vUV.t));
 if(uAlfa==1){ fragColor = vec4(c.a > 1e-5 ? c.rgb/c.a : vec3(0.0), c.a); }
 else fragColor = vec4(c.rgb, 1.0); }"""

OUT_VS = """#version 330
in vec2 in_pos; out vec2 uv; uniform vec2 uEsc;
void main(){ uv = in_pos*0.5 + 0.5; gl_Position = vec4(in_pos*uEsc, 0.0, 1.0); }"""
OUT_FS = """#version 330
uniform sampler2D uTex; in vec2 uv; out vec4 f;
void main(){ vec4 c = texture(uTex, uv); f = vec4(c.rgb, 1.0); }"""


def pin_in(nid, i):
    return nid * 64 + i + 1


def pin_out(nid):
    return nid * 64 + 63


EJEMPLOS = [("Visualizer (start)", "start.sulfur"), ("Meditation (3D particles)", "meditation.sulfur"),
            ("Noise feedback", "noise_feedback.sulfur"), ("Webcam to particles", "webcam_to_particles.sulfur"),
            ("TouchDesigner-style GLSL", "td_style_glsl.sulfur"), ("3D model with lights", "3d_model_with_lights.sulfur")]

FAMILIAS = [("TOP", "Image"), ("CHOP", "Values"), ("3D", "Geometry & scene"), ("DAT", "Data")]
FAM_TIPO = {"TOP": TOP, "CHOP": VAL, "3D": GEO, "DAT": DAT}
ORDEN_CATS = ["Generators", "Filters", "Compositing", "3D", "Code", "Output", "Values", "Data"]


def familia(cls):
    return {TOP: "TOP", VAL: "CHOP", DAT: "DAT"}.get(cls.OUT, "3D")


def col4(c, a=1.0):
    return ImVec4(c[0], c[1], c[2], a)


class Exportacion:
    def __init__(self, app, ruta, fmt_i, dur, fps, res, reiniciar):
        self.app, self.ruta, self.fmt = app, ruta, FORMATOS[fmt_i]
        self.total = max(1, int(round(dur * fps)))
        self.i, self.fps, self.res = 0, fps, res
        g = app.graph
        self.prev = (g.res, g.fps, g.t, g.playing)
        g.set_res(*res)
        g.fps = fps
        if reiniciar:
            g.t = 0.0
        g.offline = True
        ctx = app.ctx
        self.tex = ctx.texture(res, 4, dtype="f1")
        self.fbo = ctx.framebuffer([self.tex])
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            exe = "ffmpeg"
        nombre, ext, args, alfa = self.fmt
        self.alfa = alfa
        out = ruta
        if ext == ".png":
            base = os.path.splitext(ruta)[0]
            out = base + "_%05d.png"
        elif not ruta.lower().endswith(ext):
            out = os.path.splitext(ruta)[0] + ext
        self.salida = out
        cmd = [exe, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
               "-s", f"{res[0]}x{res[1]}", "-r", str(fps), "-i", "-"] + args + [out]
        flags = 0x08000000 if sys.platform == "win32" else 0  # sin ventana de consola
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags)
        self.error = None
        self.t0 = time.time()

    def paso(self, presupuesto=0.05):
        g = self.app.graph
        t_end = time.time() + presupuesto
        while self.i < self.total and time.time() < t_end:
            g.advance()
            g.cook_all()
            src = g.out_tex()
            gpu = self.app.gpu
            gpu.run(gpu.program(CONV_SRC), self.fbo, [src or gpu.black], {"uAlfa": int(self.alfa)})
            try:
                self.proc.stdin.write(self.fbo.read(components=4))
            except Exception:
                self.error = self._stderr() or "ffmpeg closed"
                return True
            self.i += 1
        if self.i >= self.total:
            self.terminar()
            return True
        return False

    def _stderr(self):
        try:
            return self.proc.stderr.read().decode(errors="ignore")[-800:]
        except Exception:
            return ""

    def terminar(self, cancelar=False):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        rc = self.proc.wait()
        if rc != 0 and not cancelar and not self.error:
            self.error = self._stderr() or f"ffmpeg exited with code {rc}"
        g = self.app.graph
        res, fps, t, playing = self.prev
        g.offline = False
        g.set_res(*res)
        g.fps = fps
        g.t = t
        g._last_real = None
        self.fbo.release()
        self.tex.release()


class App:
    def __init__(self, archivo=None):
        if not glfw.init():
            raise RuntimeError("could not start GLFW")
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
        glfw.window_hint(glfw.MAXIMIZED, True)
        self.win = glfw.create_window(1600, 950, "SULFUR", None, None)
        if not self.win:
            raise RuntimeError("could not create an OpenGL 3.3 window")
        glfw.make_context_current(self.win)
        glfw.swap_interval(1)
        self.ctx = moderngl.create_context()
        log.info("GPU: %s | OpenGL %s", self.ctx.info.get("GL_RENDERER"), self.ctx.version_code)

        imgui.create_context()
        io = imgui.get_io()
        io.set_ini_filename(os.path.join(appdata(), "imgui.ini"))
        sx, sy = glfw.get_window_content_scale(self.win)
        self.scale = max(1.0, sx)
        fonts = os.path.join(os.path.dirname(imgui_bundle.__file__), "assets", "fonts")
        try:
            # letra monoespaciada como un terminal / equipo de laboratorio
            self.font = io.fonts.add_font_from_file_ttf(os.path.join(fonts, "Inconsolata-Medium.ttf"), 16 * self.scale)
            self.font_mono = self.font
        except Exception:
            self.font = self.font_mono = None
        self._estilo()
        self.impl = GlfwRenderer(self.win)

        self.gpu = GPU(self.ctx)
        self.graph = Graph(self.gpu)
        cfg = ed.Config()
        cfg.settings_file = ""
        # como en TouchDesigner: clic izquierdo mueve nodos y desplaza la vista,
        # clic derecho arrastrando selecciona, clic derecho en un conector tira un cable
        cfg.drag_button_index = 0
        cfg.navigate_button_index = 0
        cfg.select_button_index = 1
        cfg.context_menu_button_index = 1
        self.ed = ed.create_editor(cfg)
        self.crt = True
        self._estilo_editor()
        self.wire = None
        self.pin_pos = {}
        self._borrar_pend = []
        self.tab_fam = "TOP"
        self.add_to = None
        self.reiniciar_historial()
        self.pend_pos = {}
        self.selected = None
        self.viewer_lock = None
        self.add_pos = ImVec2(0, 0)
        self.add_from = None
        self.add_filter = ""
        self.navegar = 2
        self.status = ""
        self.status_t = 0
        self.fps_hist = []
        self.last_autosave = time.time()
        self.export = None
        self.exp_cfg = dict(dur=10.0, fps_i=3, res_i=0, fmt_i=0, ruta=os.path.join(os.path.expanduser("~"), "Desktop", "sulfur_export.mp4"), reiniciar=True)
        self.export_msg = None
        self.out_win = None
        self.out_estirar = False
        self.right_w = 430 * self.scale
        self.left_w = 175 * self.scale
        self.copiado = None
        self.panel_izq = False

        if archivo and os.path.exists(archivo):
            self.abrir(archivo)
        else:
            demo = os.path.join(DEMOS, "start.sulfur")
            if os.path.exists(demo):
                self.abrir(demo, como_demo=True)

    # ------------------------------------------------------------- estilo
    def _estilo(self):
        """Tema 'fósforo': fondo negro y verde de monitor CRT / osciloscopio."""
        imgui.style_colors_dark()
        st = imgui.get_style()
        st.window_rounding = 0
        st.child_rounding = 0
        st.frame_rounding = 2
        st.grab_rounding = 1
        st.tab_rounding = 2
        st.popup_rounding = 2
        st.scrollbar_rounding = 1
        st.window_border_size = 1
        st.child_border_size = 1
        st.frame_border_size = 1
        st.item_spacing = ImVec2(8, 5)
        V = lambda r, g, b, a=1.0: ImVec4(r, g, b, a)
        colores = {
            "text": V(0.55, 1.0, 0.62), "text_disabled": V(0.22, 0.55, 0.30),
            "window_bg": V(0.0, 0.012, 0.004), "child_bg": V(0.0, 0.022, 0.008), "popup_bg": V(0.0, 0.035, 0.012, 1.0),
            "border": V(0.10, 0.42, 0.18, 0.55), "border_shadow": V(0, 0, 0, 0),
            "frame_bg": V(0.01, 0.075, 0.03), "frame_bg_hovered": V(0.03, 0.16, 0.06), "frame_bg_active": V(0.05, 0.26, 0.10),
            "title_bg": V(0.0, 0.03, 0.01), "title_bg_active": V(0.0, 0.10, 0.04), "title_bg_collapsed": V(0.0, 0.03, 0.01),
            "menu_bar_bg": V(0.0, 0.03, 0.01),
            "scrollbar_bg": V(0.0, 0.02, 0.006), "scrollbar_grab": V(0.06, 0.28, 0.11),
            "scrollbar_grab_hovered": V(0.10, 0.45, 0.18), "scrollbar_grab_active": V(0.25, 0.85, 0.35),
            "check_mark": V(0.45, 1.0, 0.55), "slider_grab": V(0.20, 0.75, 0.32), "slider_grab_active": V(0.5, 1.0, 0.6),
            "button": V(0.01, 0.10, 0.04), "button_hovered": V(0.05, 0.26, 0.10), "button_active": V(0.12, 0.48, 0.20),
            "header": V(0.02, 0.14, 0.06), "header_hovered": V(0.05, 0.27, 0.11), "header_active": V(0.10, 0.42, 0.17),
            "separator": V(0.10, 0.40, 0.17, 0.7), "separator_hovered": V(0.3, 0.9, 0.4), "separator_active": V(0.5, 1.0, 0.6),
            "resize_grip": V(0.10, 0.4, 0.17, 0.3), "resize_grip_hovered": V(0.3, 0.9, 0.4, 0.6),
            "resize_grip_active": V(0.5, 1.0, 0.6, 0.9),
            "tab": V(0.01, 0.08, 0.03), "tab_hovered": V(0.06, 0.30, 0.12), "tab_selected": V(0.04, 0.22, 0.09),
            "plot_lines": V(0.4, 1.0, 0.5), "plot_lines_hovered": V(0.8, 1.0, 0.4), "plot_histogram": V(0.4, 1.0, 0.5),
            "text_selected_bg": V(0.15, 0.6, 0.25, 0.45), "nav_cursor": V(0.45, 1.0, 0.55),
            "modal_window_dim_bg": V(0.0, 0.0, 0.0, 0.6), "table_border_light": V(0.08, 0.32, 0.14),
            "table_border_strong": V(0.10, 0.42, 0.18), "table_header_bg": V(0.02, 0.12, 0.05),
        }
        for nombre, col in colores.items():
            idx = getattr(imgui.Col_, nombre, None)
            if idx is not None:
                st.set_color_(idx, col)
        if self.scale != 1.0:
            st.scale_all_sizes(self.scale)

    def _estilo_editor(self):
        ed.set_current_editor(self.ed)
        es = ed.get_style()
        V = lambda r, g, b, a=1.0: ImVec4(r, g, b, a)
        for nombre, col in {
            "bg": V(0.0, 0.018, 0.006), "grid": V(0.10, 0.50, 0.20, 0.16), "node_bg": V(0.0, 0.045, 0.016, 0.94),
            "node_border": V(0.12, 0.55, 0.22, 0.75), "hov_node_border": V(0.45, 1.0, 0.55),
            "sel_node_border": V(0.75, 1.0, 0.75), "node_sel_rect": V(0.2, 0.9, 0.35, 0.10),
            "node_sel_rect_border": V(0.4, 1.0, 0.5, 0.6), "hov_link_border": V(0.6, 1.0, 0.65),
            "sel_link_border": V(0.85, 1.0, 0.85), "highlight_link_border": V(0.6, 1.0, 0.65),
            "link_sel_rect": V(0.2, 0.9, 0.35, 0.1), "link_sel_rect_border": V(0.4, 1.0, 0.5, 0.6),
            "pin_rect": V(0.3, 1.0, 0.45, 0.25), "pin_rect_border": V(0.3, 1.0, 0.45, 0.5),
            "flow": V(0.5, 1.0, 0.6), "flow_marker": V(0.5, 1.0, 0.6),
        }.items():
            idx = getattr(ed.StyleColor, nombre, None)
            if idx is not None:
                es.set_color_(idx, col)
        es.node_rounding = 2.0
        es.node_border_width = 1.2
        es.hovered_node_border_width = 2.0
        es.selected_node_border_width = 2.5
        ed.set_current_editor(None)

    def lineas_crt(self, x0, y0, x1, y1, alfa=0.07, paso=3):
        """Líneas de escaneo tipo monitor CRT encima de una zona (solo en la interfaz, no en la salida)."""
        if not self.crt:
            return
        dl = imgui.get_window_draw_list()
        col = imgui.get_color_u32(ImVec4(0.0, 0.0, 0.0, alfa * 4))
        y = y0
        p = paso * self.scale
        while y < y1:
            dl.add_line(ImVec2(x0, y), ImVec2(x1, y), col, 1.0)
            y += p

    def aviso(self, txt):
        self.status, self.status_t = txt, time.time()
        log.info(txt)

    # ------------------------------------------------------------- archivo
    def nuevo(self):
        self.graph.clear()
        self.graph.path = None
        self.graph.res = (1920, 1080)
        self.selected = self.viewer_lock = None
        out = self.graph.add("top.salida", pos=(500, 100))
        self.pend_pos[out.id] = out.pos
        self.navegar = 2
        self.wire = None
        self.reiniciar_historial()

    def abrir(self, path, como_demo=False):
        try:
            self.graph.load(path)
        except Exception as ex:
            self.aviso(f"Could not open: {ex}")
            log.error(traceback.format_exc())
            return
        if como_demo:
            self.graph.path = None
        self.selected = self.viewer_lock = None
        for n in self.graph.nodes.values():
            self.pend_pos[n.id] = n.pos
        self.navegar = 2
        self.wire = None
        self.reiniciar_historial()
        self.aviso(f"Opened: {os.path.basename(path)}")

    def guardar(self, como=False):
        path = self.graph.path
        if como or not path:
            path = self.dialogo_guardar("Save project", "project.sulfur", ["SULFUR", "*.sulfur"])
            if not path:
                return
            if not path.lower().endswith(".sulfur"):
                path += ".sulfur"
        try:
            self.graph.save(path)
            self.aviso(f"Saved: {path}")
        except Exception as ex:
            self.aviso(f"Could not save: {ex}")

    def autosave(self, forzar=False):
        if (forzar or time.time() - self.last_autosave > 120) and self.graph.nodes:
            self.last_autosave = time.time()
            try:
                d = self.graph.to_dict()
                d["ruta_original"] = self.graph.path
                with open(os.path.join(appdata(), "autosave.sulfur"), "w", encoding="utf-8") as f:
                    json.dump(d, f, ensure_ascii=False)
                if self.graph.path:
                    with open(self.graph.path + ".autosave", "w", encoding="utf-8") as f:
                        json.dump(d, f, ensure_ascii=False)
            except Exception as ex:
                log.warning("autosave failed: %s", ex)

    def dialogo_abrir(self, titulo, filtros):
        try:
            from imgui_bundle import portable_file_dialogs as pfd
            r = pfd.open_file(titulo, "", filtros).result()
            return r[0] if r else None
        except Exception as ex:
            self.aviso(f"File dialog unavailable ({ex}); type the path by hand.")
            return None

    def dialogo_guardar(self, titulo, defecto, filtros):
        try:
            from imgui_bundle import portable_file_dialogs as pfd
            return pfd.save_file(titulo, defecto, filtros).result() or None
        except Exception as ex:
            self.aviso(f"File dialog unavailable ({ex})")
            return None

    # ------------------------------------------------------------- bucle
    def run(self):
        while not glfw.window_should_close(self.win):
            self.frame()
        self.autosave(forzar=True)
        self.cerrar_salida()
        self.impl.shutdown()
        glfw.terminate()

    def frame(self):
        glfw.poll_events()
        self.impl.process_inputs()
        io = imgui.get_io()
        if getattr(self, "_eventos", None):  # solo para pruebas automáticas
            for fn in self._eventos.pop(0):
                fn(io)
        g = self.graph
        # teclado para el nodo Teclado (si no se está escribiendo en un campo)
        prev = set(g.keys)
        g.keys = set()
        if not io.want_text_input:
            for name, k in TECLAS.items():
                if glfw.get_key(self.win, k) == glfw.PRESS:
                    g.keys.add(name)
            if self.out_win:
                for name, k in TECLAS.items():
                    if glfw.get_key(self.out_win, k) == glfw.PRESS:
                        g.keys.add(name)
        g.keys_pressed |= (g.keys - prev)

        if self.export:
            done = self.export.paso()
            if done:
                e = self.export
                self.export = None
                self.export_msg = (f"Export failed:\n{e.error}" if e.error else
                                   f"Done: {e.i} frames in {time.time() - e.t0:.1f} s\n{e.salida}")
        else:
            g.advance()
            g.cook_all()
        gl.glFlush()

        imgui.new_frame()
        try:
            self.ui()
        except Exception:
            log.error(traceback.format_exc())
            self.aviso("Interface error (see sulfur.log)")
        imgui.render()
        fbw, fbh = glfw.get_framebuffer_size(self.win)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        gl.glViewport(0, 0, fbw, fbh)
        gl.glClearColor(0.05, 0.05, 0.06, 1)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        self.impl.render(imgui.get_draw_data())
        if getattr(self, "_captura", None):
            from PIL import Image
            data = gl.glReadPixels(0, 0, fbw, fbh, gl.GL_RGB, gl.GL_UNSIGNED_BYTE)
            Image.frombytes("RGB", (fbw, fbh), data).transpose(Image.FLIP_TOP_BOTTOM).save(self._captura)
            self._captura = None
        shot = os.environ.get("SULFUR_CAPTURA")
        if shot:
            self._nf = getattr(self, "_nf", 0) + 1
            if self._nf == int(os.environ.get("SULFUR_CAPTURA_CUADRO", "40")):
                from PIL import Image
                data = gl.glReadPixels(0, 0, fbw, fbh, gl.GL_RGB, gl.GL_UNSIGNED_BYTE)
                Image.frombytes("RGB", (fbw, fbh), data).transpose(Image.FLIP_TOP_BOTTOM).save(shot)
                glfw.set_window_should_close(self.win, True)
        glfw.swap_buffers(self.win)
        self.dibujar_salida()
        self.autosave()
        self.registrar_historial()
        dt = g.dt if g.dt > 0 else 1 / 60
        self.fps_hist = (self.fps_hist + [time.perf_counter()])[-60:]
        name = os.path.basename(g.path) if g.path else "untitled"
        title = f"SULFUR — {name}{' *' if g.dirty else ''}"
        if getattr(self, "_title", None) != title:
            glfw.set_window_title(self.win, title)
            self._title = title

    def fps(self):
        h = self.fps_hist
        if len(h) < 2:
            return 0.0
        return (len(h) - 1) / max(1e-6, h[-1] - h[0])

    # ------------------------------------------------------------- salida a proyector
    def abrir_salida(self, monitor=None):
        self.cerrar_salida()
        glfw.window_hint(glfw.MAXIMIZED, False)
        if monitor is not None:
            mode = glfw.get_video_mode(monitor)
            x, y = glfw.get_monitor_pos(monitor)
            w, h = mode.size.width, mode.size.height
            glfw.window_hint(glfw.DECORATED, False)
            glfw.window_hint(glfw.FLOATING, True)
            win = glfw.create_window(w, h, "SULFUR output", None, self.win)
            glfw.set_window_pos(win, x, y)
        else:
            glfw.window_hint(glfw.DECORATED, True)
            glfw.window_hint(glfw.FLOATING, False)
            win = glfw.create_window(960, 540, "SULFUR output", None, self.win)
        glfw.default_window_hints()
        if not win:
            self.aviso("Could not open the output window")
            return
        glfw.make_context_current(win)
        self.octx = moderngl.create_context()
        self.oprog = self.octx.program(vertex_shader=OUT_VS, fragment_shader=OUT_FS)
        vbo = self.octx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
        self.ovao = self.octx.vertex_array(self.oprog, [(vbo, "2f", "in_pos")])
        self.oext = {}
        glfw.swap_interval(1)
        glfw.make_context_current(self.win)
        glfw.swap_interval(0)
        self.out_win = win
        self.aviso("Output open. Close it from the Output menu or with Esc in that window.")

    def cerrar_salida(self):
        if self.out_win:
            glfw.destroy_window(self.out_win)
            self.out_win = None
            glfw.make_context_current(self.win)
            glfw.swap_interval(1)

    def dibujar_salida(self):
        w = self.out_win
        if not w:
            return
        if glfw.window_should_close(w) or glfw.get_key(w, glfw.KEY_ESCAPE) == glfw.PRESS:
            self.cerrar_salida()
            return
        tex = self.graph.out_tex()
        glfw.make_context_current(w)
        fbw, fbh = glfw.get_framebuffer_size(w)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        gl.glViewport(0, 0, fbw, fbh)
        gl.glClearColor(0, 0, 0, 1)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        if tex is not None and fbw > 0 and fbh > 0:
            key = (tex.glo, tex.size, tex.dtype)
            ext = self.oext.get(key)
            if ext is None:
                if len(self.oext) > 16:
                    self.oext.clear()
                ext = self.octx.external_texture(tex.glo, tex.size, tex.components, 0, tex.dtype)
                ext.filter = (moderngl.LINEAR, moderngl.LINEAR)
                self.oext[key] = ext
            ext.use(0)
            ta, wa = tex.size[0] / tex.size[1], fbw / fbh
            esc = (1.0, 1.0) if self.out_estirar else ((ta / wa, 1.0) if ta < wa else (1.0, wa / ta))
            self.oprog["uEsc"].value = esc
            self.oprog["uTex"].value = 0
            self.octx.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
            self.ovao.render(moderngl.TRIANGLE_STRIP)
        glfw.swap_buffers(w)
        glfw.make_context_current(self.win)

    # ------------------------------------------------------------- interfaz
    def ui(self):
        io = imgui.get_io()
        vp = imgui.get_main_viewport()
        imgui.set_next_window_pos(vp.work_pos)
        imgui.set_next_window_size(vp.work_size)
        flags = (imgui.WindowFlags_.no_title_bar | imgui.WindowFlags_.no_resize | imgui.WindowFlags_.no_move |
                 imgui.WindowFlags_.no_collapse | imgui.WindowFlags_.menu_bar |
                 imgui.WindowFlags_.no_bring_to_front_on_focus | imgui.WindowFlags_.no_scrollbar |
                 imgui.WindowFlags_.no_saved_settings)
        imgui.push_style_var(imgui.StyleVar_.window_padding, ImVec2(4, 4))
        imgui.begin("SULFUR##main", None, flags)
        imgui.pop_style_var()
        self.menu()
        self.atajos()
        avail = imgui.get_content_region_avail()
        h = avail.y - imgui.get_frame_height() - 6
        lw = self.left_w if self.panel_izq else 22 * self.scale
        imgui.push_style_var(imgui.StyleVar_.window_padding, ImVec2(2, 4))
        imgui.begin_child("paleta", ImVec2(lw, h), imgui.ChildFlags_.borders)
        if self.panel_izq:
            if imgui.button("<", ImVec2(-1, 0)):
                self.panel_izq = False
            if imgui.is_item_hovered():
                imgui.set_tooltip("Close library")
            self.paleta()
        else:
            if imgui.button(">", ImVec2(-1, h - 10)):
                self.panel_izq = True
            if imgui.is_item_hovered():
                imgui.set_tooltip("Open effects library")
        imgui.end_child()
        imgui.pop_style_var()
        imgui.same_line()
        center_w = avail.x - lw - self.right_w - 16
        imgui.begin_child("editor", ImVec2(center_w, h), imgui.ChildFlags_.none,
                          imgui.WindowFlags_.no_scrollbar | imgui.WindowFlags_.no_scroll_with_mouse)
        self.editor()
        imgui.end_child()
        imgui.same_line()
        imgui.begin_child("derecha", ImVec2(self.right_w, h), imgui.ChildFlags_.borders)
        self.panel()
        imgui.end_child()
        self.barra_estado()
        imgui.end()
        self.ventana_exportar()
        self.ventana_mensaje()

    def atajos(self):
        """Atajos globales (los del editor de nodos están en atajos_editor)."""
        io = imgui.get_io()
        if io.want_text_input:
            return
        ctrl = io.key_ctrl
        if ctrl and imgui.is_key_pressed(imgui.Key.s):
            self.guardar(como=io.key_shift)
        elif ctrl and imgui.is_key_pressed(imgui.Key.o):
            p = self.dialogo_abrir("Open project", ["SULFUR", "*.sulfur"])
            if p:
                self.abrir(p)
        elif ctrl and imgui.is_key_pressed(imgui.Key.n):
            self.nuevo()
        elif ctrl and imgui.is_key_pressed(imgui.Key.space):
            self.graph.playing = not self.graph.playing
        elif ctrl and imgui.is_key_pressed(imgui.Key.z, False):
            if io.key_shift:
                self.rehacer()
            else:
                self.deshacer()
        elif ctrl and imgui.is_key_pressed(imgui.Key.y, False):
            self.rehacer()
        elif imgui.is_key_pressed(imgui.Key.f11):
            mons = glfw.get_monitors()
            if self.out_win:
                self.cerrar_salida()
            else:
                self.abrir_salida(mons[-1] if len(mons) > 1 else None)

    # ------------------------------------------------------------- deshacer / rehacer
    def reiniciar_historial(self):
        self.undo_stack, self.redo_stack = [], []
        self.committed = None
        self._undo_espera = 4

    def registrar_historial(self):
        """Guarda un paso de deshacer cuando el usuario termina un cambio (suelta el mouse o la perilla)."""
        if self.export is not None:
            return
        io = imgui.get_io()
        if imgui.is_any_item_active() or io.mouse_down[0] or io.mouse_down[1] or io.mouse_down[2]:
            return
        if self._undo_espera > 0:
            self._undo_espera -= 1
            return
        s = self.graph.snapshot()
        if self.committed is None:
            self.committed = s
        elif s != self.committed:
            self.undo_stack.append(self.committed)
            del self.undo_stack[:-150]
            self.redo_stack.clear()
            self.committed = s

    def _aplicar(self, snap):
        self.graph.apply_snapshot(snap)
        self.committed = snap
        for n in self.graph.nodes.values():
            self.pend_pos[n.id] = n.pos
        if self.selected not in self.graph.nodes.values():
            self.selected = None
        if self.viewer_lock not in self.graph.nodes.values():
            self.viewer_lock = None
        self.wire = None
        self._undo_espera = 2

    def deshacer(self):
        self.registrar_historial()
        if not self.undo_stack:
            self.aviso("Nothing to undo")
            return
        self.redo_stack.append(self.committed)
        self._aplicar(self.undo_stack.pop())
        self.aviso("Undo")

    def rehacer(self):
        if not self.redo_stack:
            self.aviso("Nothing to redo")
            return
        self.undo_stack.append(self.committed)
        self._aplicar(self.redo_stack.pop())
        self.aviso("Redo")

    def menu(self):
        if not imgui.begin_menu_bar():
            return
        g = self.graph
        if imgui.begin_menu("File"):
            if imgui.menu_item_simple("New", "Ctrl+N"):
                self.nuevo()
            if imgui.menu_item_simple("Open...", "Ctrl+O"):
                p = self.dialogo_abrir("Open project", ["SULFUR", "*.sulfur"])
                if p:
                    self.abrir(p)
            if imgui.menu_item_simple("Save", "Ctrl+S"):
                self.guardar()
            if imgui.menu_item_simple("Save as...", "Ctrl+Shift+S"):
                self.guardar(como=True)
            imgui.separator()
            if imgui.begin_menu("Examples"):
                for nombre, archivo in EJEMPLOS:
                    f = os.path.join(DEMOS, archivo)
                    if os.path.exists(f) and imgui.menu_item_simple(nombre):
                        self.abrir(f, como_demo=True)
                imgui.end_menu()
            ag = os.path.join(appdata(), "autosave.sulfur")
            if imgui.menu_item_simple("Recover autosave", "", False, os.path.exists(ag)):
                self.abrir(ag, como_demo=True)
                self.aviso("Autosave recovered: keep it with Save as.")
            imgui.separator()
            if imgui.menu_item_simple("Quit"):
                glfw.set_window_should_close(self.win, True)
            imgui.end_menu()
        if imgui.begin_menu("Project"):
            if imgui.begin_menu("Resolution"):
                for w, h in RESOLUCIONES:
                    tag = "  (portrait)" if h > w else ""
                    if imgui.menu_item_simple(f"{w} x {h}{tag}", "", tuple(g.res) == (w, h)):
                        g.set_res(w, h)
                imgui.end_menu()
            if imgui.begin_menu("Frames per second"):
                for f in (24, 25, 30, 50, 60):
                    if imgui.menu_item_simple(str(f), "", g.fps == f):
                        g.fps = f
                imgui.end_menu()
            if imgui.menu_item_simple("Play / pause", "Ctrl+Space", g.playing):
                g.playing = not g.playing
            if imgui.menu_item_simple("Back to second 0"):
                g.t = 0.0
            imgui.end_menu()
        if imgui.begin_menu("Output"):
            mons = glfw.get_monitors() or []
            for i, m in enumerate(mons):
                mode = glfw.get_video_mode(m)
                nm = glfw.get_monitor_name(m)
                nm = nm.decode(errors="ignore") if isinstance(nm, bytes) else str(nm)
                if imgui.menu_item_simple(f"Fullscreen on {i + 1}: {nm} ({mode.size.width}x{mode.size.height})"):
                    self.abrir_salida(m)
            if imgui.menu_item_simple("Floating window"):
                self.abrir_salida(None)
            if imgui.menu_item_simple("Close output", "Esc / F11", False, self.out_win is not None):
                self.cerrar_salida()
            imgui.separator()
            _, self.out_estirar = imgui.menu_item("Stretch to screen (no borders)", "", self.out_estirar)
            imgui.end_menu()
        if imgui.begin_menu("Export"):
            if imgui.menu_item_simple("Export video...", "", False, self.export is None):
                imgui.close_current_popup()
                self._abrir_export = True
            imgui.end_menu()
        if imgui.begin_menu("View"):
            _, self.crt = imgui.menu_item("CRT scanlines", "", self.crt)
            if imgui.menu_item_simple("Side library", "", self.panel_izq):
                self.panel_izq = not self.panel_izq
            imgui.end_menu()
        if imgui.begin_menu("Help"):
            imgui.text("Shortcuts")
            imgui.separator()
            for k, v in [("Tab / right-click background", "node box by family"),
                         ("Left-drag", "move nodes / pan the view"),
                         ("Right-click a connector", "pull a wire; click the target to join"),
                         ("Drag from a connector", "also joins (drop on a connector or a node)"),
                         ("Right-drag", "box select"),
                         ("Delete / Backspace", "delete selection"), ("Esc", "cancel wire / clear selection"),
                         ("Ctrl+Z / Ctrl+Y", "undo / redo"), ("Ctrl+A", "select all"),
                         ("Ctrl+C / Ctrl+X / Ctrl+V", "copy / cut / paste"), ("Ctrl+D", "duplicate"),
                         ("Double-click a node", "pin it to the viewer"), ("F / H", "frame selection / frame all"),
                         ("Ctrl+S / Ctrl+O / Ctrl+N", "save / open / new"),
                         ("Ctrl+Space", "play / pause"), ("F11", "open / close output"),
                         ("Right-click a parameter", "expression or link to a value")]:
                imgui.text_colored(ImVec4(*ACENTO), k)
                imgui.same_line(260 * self.scale)
                imgui.text(v)
            imgui.separator()
            imgui.text_disabled("SULFUR 0.1 - Phase 1 - open source")
            imgui.end_menu()
        imgui.end_menu_bar()

    # ------------------------------------------------------------- paleta
    def categorias(self):
        cats = {}
        for t, cls in REGISTRY.items():
            cats.setdefault(cls.CAT, []).append(cls)
        orden = ["Generators", "Filters", "Compositing", "3D", "Values", "Data", "Code", "Output"]
        return [(c, sorted(cats[c], key=lambda k: k.LABEL)) for c in orden if c in cats]

    def paleta(self):
        imgui.text_colored(ImVec4(*ACENTO), "LIBRARY")
        imgui.text_disabled("Click to add (or Tab)")
        for cat, clss in self.categorias():
            if imgui.collapsing_header(cat, imgui.TreeNodeFlags_.default_open):
                for cls in clss:
                    c = FAMILIA_COLOR.get(cls.OUT, (1, 1, 1))
                    imgui.push_style_color(imgui.Col_.text, col4(c))
                    if imgui.selectable(f"  {cls.LABEL}##{cls.TYPE}", False)[0]:
                        self.agregar(cls.TYPE, None)
                    imgui.pop_style_color()
                    if imgui.is_item_hovered() and cls.HELP:
                        imgui.set_tooltip(cls.HELP)

    def agregar(self, type_id, pos, conectar_desde=None, conectar_hacia=None):
        if pos is None:
            pos = getattr(self, "_centro", (0, 0))
            pos = (pos[0] + (len(self.graph.nodes) % 5) * 20, pos[1] + (len(self.graph.nodes) % 5) * 20)
        n = self.graph.add(type_id, pos=pos)
        self.pend_pos[n.id] = n.pos
        if conectar_desde is not None:
            self.auto_conectar(conectar_desde, n)
        if conectar_hacia is not None:
            dst, i = conectar_hacia
            if acepta(dst.INPUTS[i][1], n.OUT):
                self.graph.connect(n, dst, i)
        self.selected = n
        self._seleccionar = [n.id]
        return n

    def auto_conectar(self, src, dst):
        """Conecta src a la primera entrada libre compatible de dst (o reemplaza la primera compatible)."""
        libres = [i for i, (_, t) in enumerate(dst.INPUTS) if acepta(t, src.OUT) and dst.inputs[i] is None]
        compat = [i for i, (_, t) in enumerate(dst.INPUTS) if acepta(t, src.OUT)]
        i = (libres or compat or [None])[0]
        if i is None or src is dst:
            self.aviso(f"{dst.name} does not accept a {src.OUT} output")
            return False
        return self.graph.connect(src, dst, i)

    # --- copiar / pegar / duplicar --------------------------------------
    def seleccion(self):
        ids = [x.id() for x in ed.get_selected_nodes()]
        return [self.graph.nodes[i] for i in ids if i in self.graph.nodes]

    def copiar(self, nodos):
        if not nodos:
            return
        ids = {n.id for n in nodos}
        datos = [n.to_dict() for n in nodos]
        for d in datos:
            d["inputs"] = [s if s in ids else None for s in d["inputs"]]
        self.copiado = datos
        self.aviso(f"Copied: {len(datos)} node(s)")

    def pegar(self, datos, pos=None):
        if not datos:
            return
        if isinstance(datos, dict):
            datos = [datos]
        x0 = min(d["pos"][0] for d in datos)
        y0 = min(d["pos"][1] for d in datos)
        if pos is None:
            pos = getattr(self, "_mouse_canvas", None) or getattr(self, "_centro", (0, 0))
        mapa = {}
        for d in datos:
            n = self.graph.add(d["type"], pos=(pos[0] + d["pos"][0] - x0, pos[1] + d["pos"][1] - y0))
            for k, v in d["params"].items():
                if k in n.vals:
                    n.vals[k] = json.loads(json.dumps(v))
            n.exprs = dict(d.get("exprs", {}))
            mapa[d["id"]] = n
            self.pend_pos[n.id] = n.pos
        for d in datos:
            n = mapa[d["id"]]
            for i, sid in enumerate(d["inputs"]):
                if sid in mapa and i < len(n.inputs):
                    n.inputs[i] = mapa[sid]
        self._seleccionar = [n.id for n in mapa.values()]
        self.selected = list(mapa.values())[0]

    def duplicar(self, nodos):
        if not isinstance(nodos, list):
            nodos = [nodos]
        if not nodos:
            return
        ids = {n.id for n in nodos}
        datos = [n.to_dict() for n in nodos]
        for d in datos:
            # al duplicar se conservan también las conexiones que vienen de afuera
            d["inputs"] = [s for s in d["inputs"]]
        x0 = min(d["pos"][0] for d in datos)
        y0 = min(d["pos"][1] for d in datos)
        self.pegar(datos, (x0 + 40, y0 + 80))
        nuevos = [self.graph.nodes[i] for i in self._seleccionar]
        orig = {d["id"]: d for d in datos}
        for n, d in zip(nuevos, datos):
            for i, sid in enumerate(d["inputs"]):
                if sid is not None and sid not in ids and sid in self.graph.nodes and n.inputs[i] is None:
                    n.inputs[i] = self.graph.nodes[sid]

    # ------------------------------------------------------------- editor de nodos
    def editor(self):
        g = self.graph
        io = imgui.get_io()
        ed.set_current_editor(self.ed)
        ed.begin("grafo")
        _m = ed.get_mouse_pos_on_canvas()
        self._mouse_canvas = (_m.x, _m.y)
        for nid in self._borrar_pend:
            ed.delete_node(ed.NodeId(nid))
        self._borrar_pend = []
        W = 150 * self.scale
        self.pin_pos = {}
        for n in list(g.nodes.values()):
            if n.id in self.pend_pos:
                ed.set_node_position(ed.NodeId(n.id), ImVec2(*self.pend_pos.pop(n.id)))
            self.dibujar_nodo(n, W)
        for n in g.nodes.values():
            for i, src in enumerate(n.inputs):
                if src is not None:
                    c = FAMILIA_COLOR.get(src.OUT, (1, 1, 1))
                    ed.link(ed.LinkId(pin_in(n.id, i)), ed.PinId(pin_out(src.id)), ed.PinId(pin_in(n.id, i)),
                            col4(c, 0.85), 2.0)
        self.dibujar_cable_pendiente()
        self.crear_enlaces()
        self.borrar()
        self.atajos_editor()
        self.disparadores_menus()
        for n in g.nodes.values():
            p = ed.get_node_position(ed.NodeId(n.id))
            n.pos = (p.x, p.y)
        ed.end()
        wp, wsz = imgui.get_window_pos(), imgui.get_window_size()
        self.lineas_crt(wp.x, wp.y, wp.x + wsz.x, wp.y + wsz.y, 0.035)
        editor_hover = imgui.is_window_hovered(imgui.HoveredFlags_.child_windows |
                                               imgui.HoveredFlags_.allow_when_blocked_by_active_item)
        self.cables_click(editor_hover)
        # selección
        sel = ed.get_selected_nodes()
        if getattr(self, "_seleccionar", None):
            ed.clear_selection()
            for k, nid in enumerate(self._seleccionar):
                ed.select_node(ed.NodeId(nid), k > 0)
            self._seleccionar = None
        elif sel:
            self.selected = g.nodes.get(sel[0].id(), self.selected)
        elif editor_hover and imgui.is_mouse_clicked(0) and not ed.get_hovered_node().id():
            self.selected = None
            ed.clear_selection()
        dc = ed.get_double_clicked_node()
        if dc.id():
            self.viewer_lock = g.nodes.get(dc.id())
        if self.navegar:
            self.navegar -= 1
            if self.navegar == 0:
                ed.navigate_to_content(0.0)
        if editor_hover and not io.want_text_input and not io.key_ctrl:
            if imgui.is_key_pressed(imgui.Key.f) or imgui.is_key_pressed(imgui.Key.h):
                if ed.get_selected_object_count() and imgui.is_key_pressed(imgui.Key.f):
                    ed.navigate_to_selection(True)
                else:
                    ed.navigate_to_content()
        self.ventanas_editor()
        ed.set_current_editor(None)

    def atajos_editor(self):
        """Atajos que trabajan sobre la selección del editor (se llaman dentro del lienzo)."""
        io = imgui.get_io()
        if io.want_text_input or imgui.is_any_item_active():
            return
        ctrl = io.key_ctrl
        if imgui.is_key_pressed(imgui.Key.escape, False):
            if self.wire is not None:
                self.wire = None
            else:
                ed.clear_selection()
                self.selected = None
        if not ctrl and (imgui.is_key_pressed(imgui.Key.delete, False) or imgui.is_key_pressed(imgui.Key.backspace, False)):
            for x in ed.get_selected_nodes():
                ed.delete_node(x)
            for x in ed.get_selected_links():
                ed.delete_link(x)
        if ctrl and imgui.is_key_pressed(imgui.Key.a, False):
            for k, n in enumerate(self.graph.nodes.values()):
                ed.select_node(ed.NodeId(n.id), k > 0)
        if ctrl and imgui.is_key_pressed(imgui.Key.c, False):
            self.copiar(self.seleccion())
        if ctrl and imgui.is_key_pressed(imgui.Key.x, False):
            sel = self.seleccion()
            self.copiar(sel)
            for n in sel:
                ed.delete_node(ed.NodeId(n.id))
        if ctrl and imgui.is_key_pressed(imgui.Key.v, False) and self.copiado:
            self.pegar(self.copiado)
        if ctrl and imgui.is_key_pressed(imgui.Key.d, False):
            self.duplicar(self.seleccion())

    def dibujar_pin(self, pid, kind, tipo, linked):
        ed.begin_pin(ed.PinId(pid), kind)
        ed.pin_pivot_alignment(ImVec2(0.5, 0.5))
        ed.pin_pivot_size(ImVec2(0, 0))
        r = 5 * self.scale
        tl = imgui.get_cursor_screen_pos()
        imgui.dummy(ImVec2(2 * r, 2 * r))
        c = tipo[0] if isinstance(tipo, tuple) else tipo
        col = imgui.get_color_u32(col4(FAMILIA_COLOR.get(c, (1, 1, 1))))
        dl = imgui.get_window_draw_list()
        center = ImVec2(tl.x + r, tl.y + r)
        self.pin_pos[pid] = center
        resaltar = self.wire is not None and self.wire["pid"] == pid
        dl.add_circle(center, r, col, 0, 2.0)
        if linked or resaltar:
            dl.add_circle_filled(center, r * (0.8 if resaltar else 0.55), col)
        ed.end_pin()

    def dibujar_nodo(self, n, W):
        g = self.graph
        ed.begin_node(ed.NodeId(n.id))
        imgui.push_id(n.id)
        imgui.dummy(ImVec2(W, 0))
        c = FAMILIA_COLOR.get(n.OUT, (1, 1, 1))
        imgui.text_colored(col4(c), n.name)
        imgui.same_line()
        imgui.text_disabled(n.LABEL.split(" (")[0])
        if n.error:
            imgui.same_line()
            imgui.text_colored(ImVec4(1, 0.35, 0.3, 1), "(!)")
            if imgui.is_item_hovered():
                imgui.set_tooltip(n.error)
        for i, (lab, tipo) in enumerate(n.INPUTS):
            self.dibujar_pin(pin_in(n.id, i), ed.PinKind.input, tipo, n.inputs[i] is not None)
            imgui.same_line()
            src = n.inputs[i]
            imgui.text_disabled(lab if src is None else f"{lab}: {src.name}")
        # vista previa
        if n.OUT == TOP:
            tex = n.output_tex()
            w, h = g.res
            th = W * h / w
            if th > W * 0.9:
                tw, th = W * 0.9 * w / h, W * 0.9
            else:
                tw = W
            if tex is not None:
                imgui.image(imgui.ImTextureRef(tex.glo), ImVec2(tw, th), ImVec2(0, 1), ImVec2(1, 0))
            else:
                imgui.dummy(ImVec2(tw, th * 0.3))
        elif n.OUT == VAL:
            names = n.channel_names()
            for k, v in list(zip(names, n.channels()))[:5]:
                imgui.text(f"{k}: {v: .3f}")
        elif n.OUT == GEO:
            m = getattr(n, "mesh", None)
            imgui.text_disabled(f"{len(m.vertices)} vertices" if m is not None else "no mesh")
        elif n.OUT == PRT:
            imgui.text_disabled(f"{getattr(n, 'n', 0):,} particles")
        elif n.OUT == DAT:
            t = n.text().splitlines()
            imgui.text_disabled((t[0][:24] + "...") if t else "(empty)")
        else:
            imgui.text_disabled(n.LABEL)
        imgui.begin_horizontal("salida", ImVec2(W, 0))
        imgui.spring()
        if n.cook_ms > 2:
            imgui.text_disabled(f"{n.cook_ms:.1f} ms")
        self.dibujar_pin(pin_out(n.id), ed.PinKind.output, n.OUT,
                         any(src is n for m in g.nodes.values() for src in m.inputs))
        imgui.end_horizontal()
        imgui.pop_id()
        ed.end_node()

    def _pin(self, pid):
        nid, r = divmod(pid, 64)
        node = self.graph.nodes.get(nid)
        if node is None:
            return None
        if r == 63:
            return (node, "out", None)
        return (node, "in", r - 1)

    def conectar_pines(self, pa, pb):
        """Conecta dos pines (en cualquier orden). Devuelve True si quedó conectado."""
        if pa[1] == "in":
            pa, pb = pb, pa
        if not (pa[1] == "out" and pb[1] == "in") or pa[0] is pb[0]:
            return False
        if not acepta(pb[0].INPUTS[pb[2]][1], pa[0].OUT):
            self.aviso(f"Incompatible types: {pa[0].OUT} does not fit '{pb[0].INPUTS[pb[2]][0]}'")
            return False
        return self.graph.connect(pa[0], pb[0], pb[2])

    # --- cables: arrastrar con clic izquierdo o clic-clic con clic derecho ----
    def dibujar_cable_pendiente(self):
        w = self.wire
        if w is None:
            return
        p0 = self.pin_pos.get(w["pid"])
        if p0 is None:
            self.wire = None
            return
        p1 = ed.get_mouse_pos_on_canvas()
        dx = max(40.0, abs(p1.x - p0.x) * 0.5)
        s = 1 if w["kind"] == "out" else -1
        col = imgui.get_color_u32(ImVec4(*ACENTO))
        imgui.get_window_draw_list().add_bezier_cubic(p0, ImVec2(p0.x + dx * s, p0.y), ImVec2(p1.x - dx * s, p1.y),
                                                      p1, col, 2.5)

    def cables_click(self, hover):
        """Clic derecho en un conector inicia un cable; el siguiente clic (sobre un conector, un nodo
        o el fondo) lo termina. Clic derecho en una entrada conectada levanta ese cable."""
        if not hover or imgui.is_popup_open("", imgui.PopupFlags_.any_popup_id):
            return
        hp = ed.get_hovered_pin().id()
        hn = ed.get_hovered_node().id()
        der, izq = imgui.is_mouse_clicked(1), imgui.is_mouse_clicked(0)
        if self.wire is None:
            if der and hp:
                pp = self._pin(hp)
                if pp is None:
                    return
                node, kind, idx = pp
                if kind == "in" and node.inputs[idx] is not None:
                    src = node.inputs[idx]
                    self.graph.disconnect(node, idx)
                    self.wire = {"node": src, "kind": "out", "idx": None, "pid": pin_out(src.id)}
                else:
                    self.wire = {"node": node, "kind": kind, "idx": idx, "pid": hp}
                self._cable_t = time.time()
            return
        if not (der or izq):
            return
        w = self.wire
        self.wire = None
        self._cable_t = time.time()
        origen = (w["node"], w["kind"], w["idx"])
        if hp and hp != w["pid"]:
            pp = self._pin(hp)
            if pp:
                self.conectar_pines(origen, pp)
        elif hn and hn != w["node"].id:
            dst = self.graph.nodes.get(hn)
            if dst is not None:
                if w["kind"] == "out":
                    self.auto_conectar(w["node"], dst)
                else:
                    self.conectar_pines(origen, (dst, "out", None))
        elif not hp and not hn:
            # en el fondo: abrir el cuadro de nodos y conectar el nuevo
            self.abrir_dialogo(desde=w["node"] if w["kind"] == "out" else None,
                               hacia=(w["node"], w["idx"]) if w["kind"] == "in" else None)

    def crear_enlaces(self):
        if ed.begin_create(ImVec4(*ACENTO), 2.0):
            a, b = ed.PinId(), ed.PinId()
            if ed.query_new_link(a, b):
                pa, pb = self._pin(a.id()), self._pin(b.id())
                if pa and pb:
                    if pa[1] == "in":
                        pa, pb = pb, pa
                    ok = pa[1] == "out" and pb[1] == "in" and pa[0] is not pb[0]
                    if ok:
                        ok = acepta(pb[0].INPUTS[pb[2]][1], pa[0].OUT)
                    if not ok:
                        ed.reject_new_item(ImVec4(1, 0.3, 0.3, 1), 2.0)
                    elif ed.accept_new_item():
                        self.graph.connect(pa[0], pb[0], pb[2])
            p = ed.PinId()
            if ed.query_new_node(p):
                if ed.accept_new_item():
                    pp = self._pin(p.id())
                    hn = ed.get_hovered_node().id()
                    if pp and hn and hn != pp[0].id and hn in self.graph.nodes:
                        # soltar sobre el cuerpo de un nodo conecta a su primera entrada libre
                        dst = self.graph.nodes[hn]
                        if pp[1] == "out":
                            self.auto_conectar(pp[0], dst)
                        else:
                            self.conectar_pines(pp, (dst, "out", None))
                    elif pp:
                        self.abrir_dialogo(desde=pp[0] if pp[1] == "out" else None,
                                           hacia=(pp[0], pp[2]) if pp[1] == "in" else None)
            ed.end_create()

    def borrar(self):
        if ed.begin_delete():
            lid = ed.LinkId()
            while ed.query_deleted_link(lid):
                if ed.accept_deleted_item():
                    pp = self._pin(lid.id())
                    if pp and pp[1] == "in":
                        self.graph.disconnect(pp[0], pp[2])
            nid = ed.NodeId()
            while ed.query_deleted_node(nid):
                if ed.accept_deleted_item():
                    n = self.graph.nodes.get(nid.id())
                    if n is not None:
                        if self.selected is n:
                            self.selected = None
                        if self.viewer_lock is n:
                            self.viewer_lock = None
                        if self.wire is not None and self.wire["node"] is n:
                            self.wire = None
                        self.graph.remove(n)
        ed.end_delete()

    # --- cuadro de nodos (TAB), menús contextuales -----------------------
    def abrir_dialogo(self, desde=None, hacia=None, pos=None):
        self.add_from, self.add_to = desde, hacia
        if pos is None:
            pos = ed.screen_to_canvas(imgui.get_mouse_pos())
        self.add_pos = ImVec2(pos[0], pos[1]) if isinstance(pos, tuple) else pos
        self.add_filter = ""
        ref = desde.OUT if desde is not None else (hacia[0].INPUTS[hacia[1]][1] if hacia is not None else None)
        if isinstance(ref, tuple):
            ref = ref[0]
        if ref is not None:
            self.tab_fam = {TOP: "TOP", VAL: "CHOP", DAT: "DAT"}.get(ref, "3D")
            if not any(self._compatible(c) for c in self._clases(self.tab_fam, "")):
                for f, _ in FAMILIAS:
                    if any(self._compatible(c) for c in self._clases(f, "")):
                        self.tab_fam = f
                        break
        self._abrir_op = True

    def disparadores_menus(self):
        """Se llama dentro del lienzo: detecta qué menú abrir (los menús se dibujan fuera)."""
        io = imgui.get_io()
        reciente = time.time() - getattr(self, "_cable_t", 0) < 0.4
        hover = imgui.is_window_hovered(imgui.HoveredFlags_.child_windows |
                                        imgui.HoveredFlags_.allow_when_blocked_by_active_item)
        if self.wire is None and not reciente:
            if ed.show_background_context_menu():
                self.abrir_dialogo(pos=ed.get_mouse_pos_on_canvas())
            nid = ed.NodeId()
            if ed.show_node_context_menu(nid):
                self._menu_nodo = self.graph.nodes.get(nid.id())
                self._abrir_menu = "nodo"
            lid = ed.LinkId()
            if ed.show_link_context_menu(lid):
                self._menu_link = lid.id()
                self._abrir_menu = "enlace"
        if hover and imgui.is_key_pressed(imgui.Key.tab, False) and not io.want_text_input \
                and not imgui.is_any_item_active():
            w = self.wire
            self.wire = None
            self.abrir_dialogo(desde=w["node"] if w and w["kind"] == "out" else None,
                               hacia=(w["node"], w["idx"]) if w and w["kind"] == "in" else None,
                               pos=ed.get_mouse_pos_on_canvas())
        try:
            ws = imgui.get_window_pos()
            sz = imgui.get_window_size()
            c = ed.screen_to_canvas(ImVec2(ws.x + sz.x * 0.4, ws.y + sz.y * 0.4))
            self._centro = (c.x, c.y)
        except Exception:
            pass

    def _clases(self, fam, filtro):
        out = []
        for cls in REGISTRY.values():
            if filtro:
                txt = (cls.LABEL + " " + cls.CAT + " " + cls.TYPE + " " + familia(cls)).lower()
                if all(p in txt for p in filtro.lower().split()):
                    out.append(cls)
            elif familia(cls) == fam:
                out.append(cls)
        return sorted(out, key=lambda c: c.LABEL.lower())

    def _compatible(self, cls):
        if self.add_from is not None:
            return any(acepta(t, self.add_from.OUT) for _, t in cls.INPUTS)
        if getattr(self, "add_to", None) is not None:
            dst, i = self.add_to
            return acepta(dst.INPUTS[i][1], cls.OUT)
        return True

    def ventanas_editor(self):
        s = self.scale
        if getattr(self, "_abrir_op", False):
            imgui.open_popup("op_crear")
            self._abrir_op = False
        if getattr(self, "_abrir_menu", None):
            imgui.open_popup(self._abrir_menu)
            self._abrir_menu = None
        imgui.set_next_window_size(ImVec2(1080 * s, 0))
        imgui.set_next_window_bg_alpha(1.0)
        if imgui.begin_popup("op_crear"):
            self.dialogo_nodos()
            imgui.end_popup()
        imgui.set_next_window_bg_alpha(1.0)
        if imgui.begin_popup("nodo"):
            n = getattr(self, "_menu_nodo", None)
            if n is not None:
                imgui.text_disabled(n.name)
                if imgui.menu_item_simple("Pin to viewer"):
                    self.viewer_lock = n
                if imgui.menu_item_simple("Duplicate", "Ctrl+D"):
                    self.duplicar([n])
                if imgui.menu_item_simple("Copy", "Ctrl+C"):
                    self.copiar([n])
                if imgui.menu_item_simple("Disconnect inputs"):
                    for i in range(len(n.inputs)):
                        n.inputs[i] = None
                    self.graph.version += 1
                if imgui.menu_item_simple("Delete", "Del"):
                    self._borrar_pend.append(n.id)
            imgui.end_popup()
        imgui.set_next_window_bg_alpha(1.0)
        if imgui.begin_popup("enlace"):
            if imgui.menu_item_simple("Delete wire"):
                pp = self._pin(self._menu_link)
                if pp and pp[1] == "in":
                    self.graph.disconnect(pp[0], pp[2])
            imgui.end_popup()

    def dialogo_nodos(self):
        """Cuadro de creación estilo TouchDesigner: familias arriba, columnas por categoría."""
        s = self.scale
        if imgui.is_key_pressed(imgui.Key.escape, False):
            imgui.close_current_popup()
            return
        for f, etiqueta in FAMILIAS:
            col = FAMILIA_COLOR[FAM_TIPO[f]]
            activo = f == self.tab_fam and not self.add_filter
            imgui.push_style_color(imgui.Col_.button, col4(col, 0.55 if activo else 0.12))
            imgui.push_style_color(imgui.Col_.button_hovered, col4(col, 0.4))
            imgui.push_style_color(imgui.Col_.text, ImVec4(1, 1, 1, 1) if activo else col4(col))
            if imgui.button(f"  {f}  {etiqueta}  ##fam{f}"):
                self.tab_fam = f
                self.add_filter = ""
            imgui.pop_style_color(3)
            imgui.same_line()
        imgui.set_next_item_width(-1)
        if imgui.is_window_appearing():
            imgui.set_keyboard_focus_here()
        _, self.add_filter = imgui.input_text_with_hint("##buscar", "Type to search...", self.add_filter)
        if self.add_from is not None:
            imgui.text_disabled(f"Will connect to the output of {self.add_from.name}")
        elif getattr(self, "add_to", None) is not None:
            imgui.text_disabled(f"Will connect to input '{self.add_to[0].INPUTS[self.add_to[1]][0]}' of {self.add_to[0].name}")
        imgui.separator()
        clases = self._clases(self.tab_fam, self.add_filter.strip())
        cats = [c for c in ORDEN_CATS if any(k.CAT == c for k in clases)]
        cats += sorted({k.CAT for k in clases} - set(cats))
        ayuda = None
        primero = None
        if not cats:
            imgui.text_disabled("Nothing matches your search.")
        elif imgui.begin_table("cols", len(cats), imgui.TableFlags_.borders_inner_v | imgui.TableFlags_.sizing_stretch_same):
            imgui.table_next_row()
            for ci, cat in enumerate(cats):
                imgui.table_set_column_index(ci)
                imgui.text_colored(ImVec4(*ACENTO), cat.upper())
                imgui.spacing()
                for cls in [k for k in clases if k.CAT == cat]:
                    ok = self._compatible(cls)
                    if ok and primero is None:
                        primero = cls
                    col = FAMILIA_COLOR.get(cls.OUT, (1, 1, 1))
                    imgui.push_style_color(imgui.Col_.text, col4(col, 1.0 if ok else 0.3))
                    clic = imgui.selectable(f"{cls.LABEL}##{cls.TYPE}", False,
                                            imgui.SelectableFlags_.none if ok else imgui.SelectableFlags_.disabled)[0]
                    imgui.pop_style_color()
                    if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
                        ayuda = cls
                    if clic and ok:
                        self._crear_desde_dialogo(cls)
                        imgui.close_current_popup()
            imgui.end_table()
        imgui.separator()
        info = ayuda or primero
        if info is not None:
            imgui.text_colored(col4(FAMILIA_COLOR.get(info.OUT, (1, 1, 1))), info.LABEL)
            imgui.same_line()
            imgui.push_style_color(imgui.Col_.text, ImVec4(0.32, 0.72, 0.42, 1))
            imgui.text_wrapped(info.HELP or "")
            imgui.pop_style_color()
        imgui.text_disabled("Enter: create the first one   Esc: close   Click a family to switch")
        if imgui.is_key_pressed(imgui.Key.enter, False) and primero is not None:
            self._crear_desde_dialogo(primero)
            imgui.close_current_popup()

    def _crear_desde_dialogo(self, cls):
        self.agregar(cls.TYPE, (self.add_pos.x, self.add_pos.y), self.add_from, getattr(self, "add_to", None))
        self.add_from = self.add_to = None

    # ------------------------------------------------------------- panel derecho
    def panel(self):
        g = self.graph
        node = self.viewer_lock if self.viewer_lock in g.nodes.values() else None
        if node is None:
            sel = self.selected if self.selected in g.nodes.values() else None
            node = sel if (sel is not None and sel.OUT == TOP) else None
        tex = node.output_tex() if node is not None else g.out_tex()
        nombre = node.name if node is not None else "out"
        imgui.text_colored(ImVec4(*ACENTO), "VIEWER")
        imgui.same_line()
        imgui.text_disabled(f"{nombre}  {g.res[0]}x{g.res[1]}")
        if self.viewer_lock is not None:
            imgui.same_line()
            if imgui.small_button("unpin"):
                self.viewer_lock = None
        aw = imgui.get_content_region_avail().x
        w, h = g.res
        vh = min(aw * h / w, imgui.get_content_region_avail().y * 0.48)
        vw = vh * w / h
        p0 = imgui.get_cursor_screen_pos()
        dl = imgui.get_window_draw_list()
        dl.add_rect_filled(p0, ImVec2(p0.x + aw, p0.y + vh), imgui.get_color_u32(ImVec4(0, 0, 0, 1)))
        imgui.set_cursor_screen_pos(ImVec2(p0.x + (aw - vw) / 2, p0.y))
        if tex is not None:
            imgui.image(imgui.ImTextureRef(tex.glo), ImVec2(vw, vh), ImVec2(0, 1), ImVec2(1, 0))
        else:
            imgui.dummy(ImVec2(vw, vh))
        self.lineas_crt(p0.x, p0.y, p0.x + aw, p0.y + vh, 0.05)
        dl.add_rect(p0, ImVec2(p0.x + aw, p0.y + vh), imgui.get_color_u32(ImVec4(0.2, 0.8, 0.3, 0.6)))
        imgui.set_cursor_screen_pos(ImVec2(p0.x, p0.y + vh + 4))
        imgui.separator()
        imgui.begin_child("params", ImVec2(0, 0))
        self.parametros(self.selected if self.selected in g.nodes.values() else None)
        imgui.end_child()

    def parametros(self, n):
        if n is None:
            imgui.text_disabled("Select a node to see its parameters.")
            imgui.spacing()
            imgui.text_wrapped("Tab or right-click the background to add nodes. Right-click a connector, then "
                               "click the target to join them with a wire. Ctrl+Z undoes.")
            return
        c = FAMILIA_COLOR.get(n.OUT, (1, 1, 1))
        imgui.text_colored(col4(c), n.LABEL)
        imgui.set_next_item_width(-1)
        ch, nuevo = imgui.input_text("##nombre", n.name, imgui.InputTextFlags_.enter_returns_true)
        if ch:
            if not self.graph.rename(n, nuevo):
                self.aviso("That name already exists")
        if n.HELP:
            imgui.push_style_color(imgui.Col_.text, ImVec4(0.32, 0.72, 0.42, 1))
            imgui.text_wrapped(n.HELP)
            imgui.pop_style_color()
        if n.error:
            imgui.push_style_color(imgui.Col_.text, ImVec4(1, 0.45, 0.35, 1))
            imgui.text_wrapped(n.error)
            imgui.pop_style_color()
        if not n.PARAMS:
            return
        pages = []
        for p in n.PARAMS:
            if p.page not in pages:
                pages.append(p.page)
        if len(pages) > 1:
            if imgui.begin_tab_bar("pags"):
                for pg in pages:
                    if imgui.begin_tab_item(pg)[0]:
                        for p in n.PARAMS:
                            if p.page == pg:
                                self.widget(n, p)
                        imgui.end_tab_item()
                imgui.end_tab_bar()
        else:
            for p in n.PARAMS:
                self.widget(n, p)

    def widget(self, n, p):
        imgui.push_id(p.name)
        v = n.vals.get(p.name)
        expr = n.exprs.get(p.name)
        ch, nv = False, v
        k = p.kind
        lab = p.label
        if k == "button":
            if imgui.button(lab, ImVec2(-1, 0)):
                n.on_button(p.name)
            imgui.pop_id()
            return
        if expr is not None and k not in ("text", "code"):
            imgui.push_style_color(imgui.Col_.text, ImVec4(0.45, 0.95, 0.55, 1))
            imgui.set_next_item_width(imgui.get_content_region_avail().x * 0.62)
            ce, e2 = imgui.input_text(f"##expr", expr)
            imgui.pop_style_color()
            if ce:
                n.exprs[p.name] = e2
                self.graph.dirty = True
            imgui.same_line()
            if imgui.small_button("x"):
                n.exprs.pop(p.name, None)
            imgui.same_line()
            val = n.p(p.name)
            txt = f"{val:.3f}" if isinstance(val, float) else (", ".join(f"{x:.2f}" for x in val) if isinstance(val, list) else str(val))
            imgui.text_disabled(f"{lab} = {txt}")
        else:
            w = imgui.get_content_region_avail().x
            imgui.set_next_item_width(w * 0.62)
            if k == "float":
                ch, nv = imgui.slider_float(lab, float(v), p.lo, p.hi)
            elif k == "int":
                ch, nv = imgui.slider_int(lab, int(v), int(p.lo), int(p.hi))
            elif k == "bool":
                ch, nv = imgui.checkbox(lab, bool(v))
            elif k == "menu":
                idx = p.options.index(v) if v in p.options else 0
                ch, i = imgui.combo(lab, idx, [i18n.opt(o) for o in p.options])
                nv = p.options[i]
            elif k == "str":
                ch, nv = imgui.input_text(lab, str(v or ""))
            elif k == "file":
                imgui.set_next_item_width(w * 0.62 - 34 * self.scale)
                ch, nv = imgui.input_text(f"##f", str(v or ""))
                imgui.same_line()
                if imgui.button("..."):
                    r = self.dialogo_abrir(lab, ["Files", " ".join(p.filetypes) or "*"] + ["All", "*"])
                    if r:
                        ch, nv = True, r
                imgui.same_line()
                imgui.text(lab)
            elif k in ("text", "code"):
                imgui.text(lab)
                if k == "code" and self.font_mono is not None:
                    imgui.push_font(self.font_mono, 0.0)
                ch, nv = imgui.input_text_multiline("##t", str(v or ""), ImVec2(-1, (260 if k == "code" else 90) * self.scale),
                                                    imgui.InputTextFlags_.allow_tab_input)
                if k == "code" and self.font_mono is not None:
                    imgui.pop_font()
            elif k in ("rgb", "rgba"):
                fl = imgui.ColorEditFlags_.float | imgui.ColorEditFlags_.hdr
                if k == "rgb":
                    ch, nv = imgui.color_edit3(lab, list(v), fl)
                else:
                    ch, nv = imgui.color_edit4(lab, list(v), fl | imgui.ColorEditFlags_.alpha_bar)
                nv = list(nv)
            elif k in ("xy", "xyz", "xyzw"):
                sp = max(0.001, (p.hi - p.lo) / 300 if p.hi > p.lo else 0.01)
                fn = {"xy": imgui.drag_float2, "xyz": imgui.drag_float3, "xyzw": imgui.drag_float4}[k]
                ch, nv = fn(lab, list(v), sp)
                nv = list(nv)
        if p.help and imgui.is_item_hovered():
            imgui.set_tooltip(p.help)
        if k not in ("text", "code", "button") and imgui.begin_popup_context_item("ctx"):
            if expr is None and imgui.menu_item_simple("Write expression"):
                n.exprs[p.name] = repr(v) if not isinstance(v, list) else str([round(x, 4) for x in v])
            if expr is not None and imgui.menu_item_simple("Remove expression"):
                n.exprs.pop(p.name, None)
            if imgui.begin_menu("Link to a value"):
                vals = [m for m in self.graph.nodes.values() if m.OUT == VAL and m is not n]
                if not vals:
                    imgui.text_disabled("Add an LFO, Noise, Math...")
                for m in vals:
                    for ci, cn in enumerate(m.channel_names() or ["v"]):
                        if imgui.menu_item_simple(f"{m.name} [{cn}]"):
                            n.exprs[p.name] = f"op('{m.name}')['{cn}']"
                imgui.end_menu()
            if imgui.menu_item_simple("Default value"):
                n.exprs.pop(p.name, None)
                d = p.default
                n.vals[p.name] = list(d) if isinstance(d, (list, tuple)) else d
                n.on_param_change(p.name)
            imgui.text_disabled("e.g. op('lfo1')[0]*2, sin(t), key('a')")
            imgui.end_popup()
        if ch:
            n.vals[p.name] = nv
            n.on_param_change(p.name)
            self.graph.dirty = True
        imgui.pop_id()

    # ------------------------------------------------------------- barra de estado
    def barra_estado(self):
        g = self.graph
        if imgui.button("||" if g.playing else " > ", ImVec2(34 * self.scale, 0)):
            g.playing = not g.playing
        imgui.same_line()
        if imgui.button("|<"):
            g.t = 0.0
        imgui.same_line()
        imgui.text(f"{g.t:7.2f} s   {self.fps():5.1f} fps   {g.res[0]}x{g.res[1]} @ {g.fps}")
        imgui.same_line()
        h = self.fps_hist
        if len(h) > 3:
            dts = np.diff(np.array(h, "f4")) * 1000.0
            imgui.push_style_color(imgui.Col_.frame_bg, ImVec4(0.0, 0.03, 0.01, 1))
            imgui.plot_lines("##osc", dts, 0, "", 0.0, 50.0, ImVec2(160 * self.scale, imgui.get_frame_height()))
            imgui.pop_style_color()
            if imgui.is_item_hovered():
                imgui.set_tooltip(f"ms per frame (last: {dts[-1]:.1f} ms)")
            imgui.same_line()
        if self.out_win:
            imgui.text_colored(ImVec4(0.4, 1, 0.5, 1), "  OUTPUT LIVE")
            imgui.same_line()
        if self.export:
            e = self.export
            imgui.text_colored(ImVec4(1, 0.4, 0.3, 1), "  EXPORTING")
            imgui.same_line()
            imgui.progress_bar(e.i / e.total, ImVec2(200 * self.scale, 0), f"{e.i}/{e.total}")
            imgui.same_line()
            if imgui.small_button("Cancel"):
                e.terminar(cancelar=True)
                self.export = None
                self.aviso("Export cancelled")
            imgui.same_line()
        if self.status and time.time() - self.status_t < 8:
            imgui.text_disabled("  " + self.status)

    # ------------------------------------------------------------- exportar
    def ventana_exportar(self):
        if getattr(self, "_abrir_export", False):
            imgui.open_popup("Export video")
            self._abrir_export = False
        imgui.set_next_window_size(ImVec2(520 * self.scale, 0))
        if imgui.begin_popup_modal("Export video", None, imgui.WindowFlags_.always_auto_resize)[0]:
            c = self.exp_cfg
            g = self.graph
            imgui.text_wrapped("Renders frame by frame (no dropped frames) at the resolution you choose, "
                               "even if your PC cannot reach that fps live.")
            imgui.separator()
            _, c["dur"] = imgui.input_float("Duration (s)", c["dur"], 1, 10, "%.1f")
            c["dur"] = max(0.1, c["dur"])
            fps_ops = ["24", "25", "30", "60"]
            _, c["fps_i"] = imgui.combo("Frames per second", c["fps_i"], fps_ops)
            res_ops = [f"Project ({g.res[0]}x{g.res[1]})"] + [f"{w}x{h}" for w, h in RESOLUCIONES]
            _, c["res_i"] = imgui.combo("Resolution", c["res_i"], res_ops)
            _, c["fmt_i"] = imgui.combo("Format", c["fmt_i"], [f[0] for f in FORMATOS])
            imgui.set_next_item_width(380 * self.scale)
            _, c["ruta"] = imgui.input_text("##ruta", c["ruta"])
            imgui.same_line()
            if imgui.button("Browse..."):
                ext = FORMATOS[c["fmt_i"]][1]
                r = self.dialogo_guardar("Export to", "sulfur_export" + ext, ["Video", "*" + ext])
                if r:
                    c["ruta"] = r
            _, c["reiniciar"] = imgui.checkbox("Start from second 0", c["reiniciar"])
            res = tuple(g.res) if c["res_i"] == 0 else RESOLUCIONES[c["res_i"] - 1]
            fps = int(fps_ops[c["fps_i"]])
            imgui.text_disabled(f"{int(c['dur'] * fps)} frames at {res[0]}x{res[1]}")
            imgui.separator()
            if imgui.button("Export", ImVec2(140 * self.scale, 0)):
                try:
                    os.makedirs(os.path.dirname(os.path.abspath(c["ruta"])), exist_ok=True)
                    self.export = Exportacion(self, c["ruta"], c["fmt_i"], c["dur"], fps, res, c["reiniciar"])
                    self.aviso("Exporting...")
                except Exception as ex:
                    self.export_msg = f"Could not start the export:\n{ex}"
                imgui.close_current_popup()
            imgui.same_line()
            if imgui.button("Cancel", ImVec2(140 * self.scale, 0)):
                imgui.close_current_popup()
            imgui.end_popup()

    def ventana_mensaje(self):
        if self.export_msg:
            imgui.open_popup("Export")
        if imgui.begin_popup_modal("Export", None, imgui.WindowFlags_.always_auto_resize)[0]:
            imgui.text(self.export_msg or "")
            if imgui.button("OK", ImVec2(120 * self.scale, 0)):
                self.export_msg = None
                imgui.close_current_popup()
            imgui.end_popup()
