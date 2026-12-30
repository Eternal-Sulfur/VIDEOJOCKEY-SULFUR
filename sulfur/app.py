"""SULFUR - aplicación: ventana, editor de nodos, panel de parámetros, salida a proyector y exportación."""
import os, time, traceback
import glfw
import imgui_bundle
import moderngl
import OpenGL
OpenGL.ERROR_CHECKING = False  # on purpose (speed); must be set before OpenGL.GL is imported
import OpenGL.GL as gl
from imgui_bundle import imgui_node_editor as ed, imgui
from imgui_bundle.python_backends.glfw_backend import GlfwRenderer
from .engine.core import Graph
from .engine.gpu import GPU
from . import nodes  # noqa: F401  (importing it registers every node)
from .ui.comun import DEMOS, ImVec2, ImVec4, TECLAS, appdata, log  # appdata: used by __main__
from .ui.proyecto import ProyectoMixin
from .ui.historial import HistorialMixin
from .ui.proyector import ProyectorMixin
from .ui.menus import MenusMixin
from .ui.caja_nodos import CajaNodosMixin
from .ui.editor import EditorMixin
from .ui.parametros import ParametrosMixin
from .ui.exportar import ExportarMixin
from .ui.rack import RackMixin
from .ui.toma import TomaMixin


class App(ProyectoMixin, HistorialMixin, ProyectorMixin, MenusMixin, CajaNodosMixin, EditorMixin,
          ParametrosMixin, ExportarMixin, RackMixin, TomaMixin):
    """Main window. Methods are spread over the mixins in sulfur/ui/; all state lives here."""

    def __init__(self, archivo=None, visible=True):
        """visible=False: the window is created hidden (it loads behind the loading screen) and
        mostrar() shows it once the loading screen has finished."""
        if not glfw.init():
            raise RuntimeError("could not start GLFW")
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
        glfw.window_hint(glfw.MAXIMIZED, True)
        glfw.window_hint(glfw.VISIBLE, bool(visible))
        self.win = glfw.create_window(1600, 950, "SULFUR", None, None)
        if not self.win:
            raise RuntimeError("could not create an OpenGL 3.3 window")
        try:                            # ícono de la ventana y de la barra de tareas
            from PIL import Image
            ico = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "icono.png")
            base = Image.open(ico).convert("RGBA")
            imgs = [base.resize((t, t), Image.LANCZOS) for t in (256, 48, 32, 16)]
            glfw.set_window_icon(self.win, len(imgs), imgs)
        except Exception:
            pass
        glfw.make_context_current(self.win)
        glfw.swap_interval(1)
        # arrastrar archivos a la ventana (.sulfur = red de nodos; video/imagen = Movie File In)
        self._soltados = []             # [(ruta, x, y)] pendientes; los procesa editor.soltar_archivos
        def _al_soltar(win, rutas):
            x, y = glfw.get_cursor_pos(win)
            self._soltados.extend((r, x, y) for r in rutas)
        self._cb_soltar = _al_soltar    # glfw necesita que la función siga viva
        glfw.set_drop_callback(self.win, self._cb_soltar)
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
        # como en TouchDesigner: clic izquierdo arrastra nodos, saca cables de los conectores
        # y, sobre el fondo, desplaza la vista; clic derecho arrastrando selecciona.
        # navigate_button_index se cambia en cada cuadro (ver editor.boton_navegar).
        cfg.drag_button_index = 0
        cfg.navigate_button_index = 0
        cfg.select_button_index = 1
        cfg.context_menu_button_index = 1
        self.ed = ed.create_editor(cfg)
        self.crt = True
        self._estilo_editor()
        self.wire = None
        self._sobre_objeto = False      # el ratón estaba sobre un nodo/conector (decide qué hace el clic izquierdo)
        self._pin_apretado = None       # conector donde empezó el clic izquierdo (clic-clic para cables)
        self._tragar_der = False
        self._taps = []                 # momentos de los toques en TAP (BPM)
        self._rampa_sel = {}            # editor de rampas: clave seleccionada por nodo
        self._rampa_arrastre = None     # (id del nodo, clave que se arrastra)
        self._clic_valor = None         # deslizador apretado: {"clave", "movido"} (clic sin arrastrar = escribir)
        self._escribir_valor = None     # deslizador que pasa a modo texto en el próximo cuadro        # el clic derecho canceló un cable: no abrir menús al soltarlo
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
        self.grab = None                # take being recorded (engine/toma.Grabadora)
        self.toma = None                # the last take recorded or opened
        self.toma_cfg = dict(dur=20.0, pre=3.0, desde=0, vivo_i=0, res_i=0, fps_i=2, fmt_i=0, ruta="", suave=0.1,
                             auto=True, fuente=None, audio=True)
        self._toma_modo = "grabar"      # what the take window does: "grabar" (record) or "exportar" (render the last one)
        self._abrir_toma = False
        self._toma_pend = None          # settings of a take about to start (a "Preparing" frame is shown first)
        self.out_win = None
        self.out_estirar = False
        self.right_w = 430 * self.scale
        self.left_w = 175 * self.scale
        self.copiado = None
        self.panel_izq = False
        self.rack_visible = True        # Master FX bar at the bottom (sulfur/ui/rack.py)
        self.rack_h = 226 * self.scale
        self._perilla_texto = None      # knob being typed into (clave "id:param")
        self._perilla_pend = None       # (clave, time): a knob click waiting to see if a 2nd click comes
        self._pagina_fx = {}            # fx id -> page shown in its rack device (effects with PAGINAS_RACK)

        if archivo and os.path.exists(archivo):
            self.abrir(archivo)
        else:
            demo = os.path.join(DEMOS, "start.sulfur")
            if os.path.exists(demo):
                self.abrir(demo, como_demo=True)
        if nodes.FALLOS:
            self.aviso(f"{len(nodes.FALLOS)} node file(s) could not be loaded: {', '.join(list(nodes.FALLOS)[:3])} (see sulfur.log)")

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
            # the node plate, edges and tabs are drawn by editor.dibujar_nodo (TD tile, cyber finish); the editor
            # itself only draws the hover/selection frame (white-hot, so it reads over every family color)
            "bg": V(0.012, 0.016, 0.020), "grid": V(0.25, 0.55, 0.40, 0.10), "node_bg": V(0.0, 0.0, 0.0, 0.0),
            "node_border": V(0.0, 0.0, 0.0, 0.0), "hov_node_border": V(0.85, 1.0, 0.88, 0.45),
            "sel_node_border": V(0.93, 1.0, 0.95), "node_sel_rect": V(0.2, 0.9, 0.35, 0.10),
            "node_sel_rect_border": V(0.4, 1.0, 0.5, 0.6), "hov_link_border": V(0.6, 1.0, 0.65),
            "sel_link_border": V(0.85, 1.0, 0.85), "highlight_link_border": V(0.6, 1.0, 0.65),
            "link_sel_rect": V(0.2, 0.9, 0.35, 0.1), "link_sel_rect_border": V(0.4, 1.0, 0.5, 0.6),
            "pin_rect": V(0.3, 1.0, 0.45, 0.25), "pin_rect_border": V(0.3, 1.0, 0.45, 0.5),
            "flow": V(0.5, 1.0, 0.6), "flow_marker": V(0.5, 1.0, 0.6),
        }.items():
            idx = getattr(ed.StyleColor, nombre, None)
            if idx is not None:
                es.set_color_(idx, col)
        es.node_rounding = 0.0
        es.node_border_width = 0.0
        es.hovered_node_border_width = 1.5
        es.selected_node_border_width = 2.5
        es.node_padding = ImVec4(0, 0, 0, 0)
        es.selected_node_border_offset = 3.0
        es.hover_node_border_offset = 3.0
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

    # ------------------------------------------------------------- bucle
    def mostrar(self):
        """Shows the window created hidden (see __init__), maximized and in front."""
        if not glfw.get_window_attrib(self.win, glfw.VISIBLE):
            glfw.show_window(self.win)
            glfw.maximize_window(self.win)
            glfw.focus_window(self.win)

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

        self.revisar_pedidos()
        if self.export:
            done = self.export.paso(0.05 if self.export.rep is None else 0.2)
            if done:
                e = self.export
                self.export = None
                self.export_msg = (f"Export failed:\n{e.error}" if e.error else
                                   f"Done: {e.i} frames in {time.time() - e.t0:.1f} s"
                                   f"{', ' + e.audio_aviso if getattr(e, 'audio_aviso', '') else ''}\n{e.salida}")
        elif not self.cuadro_toma():       # recording a take: it watches the project just before it cooks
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
        if self.grab is None:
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
        if self.rack_visible:
            h -= self.rack_h + 4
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
        if self.rack_visible:
            self.rack(avail.x, self.rack_h)
        self.barra_estado()
        imgui.end()
        self.ventana_exportar()
        self.ventana_toma()
        self.letrero_toma()
        self.ventana_mensaje()
