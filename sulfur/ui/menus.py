"""SULFUR - Main menu bar, global shortcuts, status bar and message window."""
import os, time
import glfw
import numpy as np
from imgui_bundle import imgui
from .comun import ACENTO, DEMOS, EJEMPLOS, ImVec2, ImVec4, RESOLUCIONES, appdata, log


class MenusMixin:
    def aviso(self, txt):
        self.status, self.status_t = txt, time.time()
        log.info(txt)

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
        elif imgui.is_key_pressed(imgui.Key.space, False):      # Space (o Ctrl+Space): pausa / sigue
            self.graph.playing = not self.graph.playing
        elif ctrl and imgui.is_key_pressed(imgui.Key.z, False):
            if io.key_shift:
                self.rehacer()
            else:
                self.deshacer()
        elif ctrl and imgui.is_key_pressed(imgui.Key.y, False):
            self.rehacer()
        elif imgui.is_key_pressed(imgui.Key.f9, False):
            if self.grab is not None:
                self.parar_toma()
            elif self.export is None:
                self.abrir_toma("grabar")
        elif imgui.is_key_pressed(imgui.Key.f11):
            mons = glfw.get_monitors()
            if self.out_win:
                self.cerrar_salida()
            else:
                self.abrir_salida(mons[-1] if len(mons) > 1 else None)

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
            if imgui.menu_item_simple("Import network...", ""):
                p = self.dialogo_abrir("Import network (adds its nodes)", ["SULFUR", "*.sulfur"])
                if p:
                    self.importar_red(p)
            if imgui.is_item_hovered():
                imgui.set_tooltip("Adds the nodes of a .sulfur to this project, already connected.\n"
                                  "You can also drag a .sulfur, a video or an image onto the window.")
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
            if imgui.menu_item_simple("Play / pause", "Space", g.playing):
                g.playing = not g.playing
            if imgui.menu_item_simple("Back to second 0"):
                g.t = 0.0
            imgui.end_menu()
        if imgui.begin_menu("Output"):
            vivo = g.out_pantalla()
            imgui.separator_text("What goes to the screen")
            for n in g.outs():
                if imgui.menu_item_simple(f"{n.name}##vivo{n.id}", "", n is vivo):
                    self.poner_en_pantalla(n)
            if vivo is None:
                imgui.text_disabled("(add an Out node)")
            imgui.separator_text("Where")
            for m, txt in self.monitores():
                if imgui.menu_item_simple(f"Fullscreen on {txt}"):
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
                self.abrir_exportar()
            libre = self.export is None and self.grab is None
            if imgui.menu_item_simple("Perform a take...", "F9", False, libre):
                self.abrir_toma("grabar")
            if imgui.is_item_hovered():
                imgui.set_tooltip("Play your project live (knobs, keys, menus, wires) while SULFUR writes down what you do.\n"
                                  "Then it renders the same performance in 4K, frame by frame.")
            if imgui.menu_item_simple("Export the last take...", "", False, libre and self.toma is not None):
                self.abrir_toma("exportar")
            if imgui.menu_item_simple("Open a take...", "", False, libre):
                self.cargar_toma()
            imgui.separator()
            if imgui.menu_item_simple(f"Save image ({self.nombre_visor()})..."):
                self.guardar_imagen(self.nodo_visor())
            if imgui.is_item_hovered():
                imgui.set_tooltip("Saves what the viewer shows, at full resolution (PNG, 16-bit TIFF or JPEG).\n"
                                  "Also: right-click a node or the viewer > Save image...")
            imgui.end_menu()
        if imgui.begin_menu("View"):
            _, self.crt = imgui.menu_item("CRT scanlines", "", self.crt)
            if imgui.menu_item_simple("Side library", "", self.panel_izq):
                self.panel_izq = not self.panel_izq
            if imgui.menu_item_simple("Master FX bar", "", self.rack_visible):
                self.rack_visible = not self.rack_visible
            imgui.end_menu()
        if imgui.begin_menu("Help"):
            imgui.text("Shortcuts")
            imgui.separator()
            for k, v in [("Tab / right-click background", "node box by family"),
                         ("Left-drag", "on a node: move it / on the background: pan"),
                         ("Drag from a connector", "wire: drop on a connector, a node or the background"),
                         ("Click a connector", "pull a wire; click the target to join (right-click cancels)"),
                         ("Square on a node", "pin it to the main viewer"),
                         ("Space", "play / pause"),
                         ("Drop a file on the window", ".sulfur adds its nodes; video/image = Movie File In"),
                         ("Right-drag", "box select"),
                         ("Delete / Backspace", "delete selection"), ("Esc", "cancel wire / clear selection"),
                         ("Ctrl+Z / Ctrl+Y", "undo / redo"), ("Ctrl+A", "select all"),
                         ("Ctrl+C / Ctrl+X / Ctrl+V", "copy / cut / paste"), ("Ctrl+D", "duplicate"),
                         ("Double-click a node", "pin it to the viewer"), ("F / H", "frame selection / frame all"),
                         ("Ctrl+S / Ctrl+O / Ctrl+N", "save / open / new"),
                         ("F11", "open / close output"),
                         ("F9", "perform a take (play live, then export in 4K) / stop it"),
                         ("Right-click a parameter", "expression or link to a value")]:
                imgui.text_colored(ImVec4(*ACENTO), k)
                imgui.same_line(260 * self.scale)
                imgui.text(v)
            imgui.separator()
            imgui.text_disabled("SULFUR 0.1 - Phase 1 - open source")
            imgui.end_menu()
        imgui.end_menu_bar()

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
        self.controles_bpm()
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
        self.selector_pantalla()
        if self.out_win:
            imgui.text_colored(ImVec4(0.4, 1, 0.5, 1), "  OUTPUT LIVE")
            imgui.same_line()
        if self.export:
            e = self.export
            imgui.text_colored(ImVec4(1, 0.4, 0.3, 1), "  EXPORTING")
            imgui.same_line()
            k, txt = e.progreso()
            imgui.progress_bar(k, ImVec2(260 * self.scale, 0), txt)
            imgui.same_line()
            if imgui.small_button("Cancel"):
                e.terminar(cancelar=True)
                self.export = None
                self.aviso("Export cancelled")
            imgui.same_line()
        self.barra_toma()
        if self.status and time.time() - self.status_t < 8:
            imgui.text_disabled("  " + self.status)

    def controles_bpm(self):
        """Tempo del proyecto, como la barra de BPM de Resolume: valor, TAP, /2, x2 y RESYNC."""
        g = self.graph
        golpe = (g.beat % 1.0) < 0.15 and g.playing
        imgui.text_colored(ImVec4(*ACENTO) if golpe else ImVec4(0.2, 0.45, 0.25, 1), "*")
        imgui.same_line()
        imgui.set_next_item_width(84 * self.scale)
        ch, v = imgui.drag_float("##bpm", float(g.bpm), 0.1, 20.0, 400.0, "%.1f BPM")
        if ch:
            g.bpm = max(20.0, min(400.0, v)); g.dirty = True
        for etq, fn in (("/2", lambda b: b / 2), ("x2", lambda b: b * 2)):
            imgui.same_line()
            if imgui.small_button(etq):
                g.bpm = max(20.0, min(400.0, fn(g.bpm))); g.dirty = True
        imgui.same_line()
        if imgui.small_button("TAP"):
            self.tap_bpm()
        imgui.same_line()
        if imgui.small_button("RESYNC"):
            g.beat = 0.0
            for n in g.nodes.values():
                for a in n.anims.values():
                    a["b0"] = 0.0
        if imgui.is_item_hovered():
            imgui.set_tooltip("Puts beat 1 now (BPM Sync animations restart in time)")

    def tap_bpm(self):
        ahora = time.time()
        self._taps = [t for t in self._taps if ahora - t < 2.5] + [ahora]
        if len(self._taps) >= 2:
            d = np.diff(np.array(self._taps))
            self.graph.bpm = round(max(20.0, min(400.0, 60.0 / float(np.mean(d)))), 1)
            self.graph.dirty = True
        if len(self._taps) >= 3:
            self.graph.beat = float(round(self.graph.beat))     # el último toque cae justo en un pulso

    def ventana_mensaje(self):
        if self.export_msg:
            imgui.open_popup("Export")
        if imgui.begin_popup_modal("Export", None, imgui.WindowFlags_.always_auto_resize)[0]:
            imgui.text(self.export_msg or "")
            if imgui.button("OK", ImVec2(120 * self.scale, 0)):
                self.export_msg = None
                imgui.close_current_popup()
            imgui.end_popup()
