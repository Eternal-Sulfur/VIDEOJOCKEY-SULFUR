"""SULFUR - takes: the window, the count-in and the status of "play live, then render it in 4K" (engine/toma.py)."""
import os
import time
import traceback

from imgui_bundle import imgui

from .comun import FORMATOS, ImVec2, ImVec4, RESOLUCIONES, log
from .exportar import Exportacion, formato_rapido

FPS = [24, 25, 30, 50, 60]
VIVO = [("Project resolution", 1.0), ("Half (smoother to play)", 0.5), ("A third (weak PCs)", 1 / 3)]


def res_4k(res):
    """The project's own shape with 2160 lines on its short side (never smaller than the project)."""
    k = max(2160.0 / min(res), 1.0)
    return tuple(int(round(x * k / 2)) * 2 for x in res)


class TomaMixin:
    # ------------------------------------------------------------- window
    def abrir_toma(self, modo, nodo=None):
        self._toma_modo, self._abrir_toma = modo, True
        c, g = self.toma_cfg, self.graph
        if nodo is not None and nodo.TYPE == "top.salida":
            c["fuente"] = nodo.id
            nodo = None
        if nodo is not None:                     # from a Movie File Out: its length, format and resolution
            from ..nodes.tops.grabar import FORMATOS_ID
            c["fuente"] = nodo.id
            c["dur"] = float(nodo.p("duracion"))
            c["fmt_i"] = FORMATOS_ID.index(nodo.p("formato")) + 1
            c["fps_i"] = min(range(len(FPS)), key=lambda i: abs(FPS[i] - float(nodo.p("fps"))))
            c["res_nodo"] = nodo.resolucion()
            c["ruta"] = str(nodo.p("archivo") or "")
            c["res_i"] = -1
        elif c.get("res_i") == -1:
            c["res_i"], c["fuente"] = 0, None
        if c["fuente"] not in [i for i, _ in self._fuentes_toma()]:
            c["fuente"] = None

    def _fuentes_toma(self):
        """[(node id, label)] of what a take can film. None = whatever is on the screen: choosing another Out
        while playing is part of the performance."""
        if self._toma_modo == "exportar" and self.toma:
            nodos = [(n["id"], n["type"], n["name"]) for n in self.toma.proyecto["nodes"]]
        else:
            nodos = [(n.id, n.TYPE, n.name) for n in self.graph.nodes.values()]
        return ([(None, "What's on the screen")] + [(i, n) for i, t, n in nodos if t == "top.salida"]
                + [(i, f"{n}'s input") for i, t, n in nodos if t == "top.grabar"])

    def _opciones_res(self):
        g, c = self.graph, self.toma_cfg
        pr = tuple(self.toma.proyecto["res"]) if self._toma_modo == "exportar" and self.toma else tuple(g.res)
        a = res_4k(pr)
        ops = [(f"4K, project shape ({a[0]}x{a[1]})", a), (f"Project ({pr[0]}x{pr[1]})", pr)]
        if c.get("res_i") == -1 and c.get("res_nodo"):
            ops.append((f"The Movie File Out's ({c['res_nodo'][0]}x{c['res_nodo'][1]})", tuple(c["res_nodo"])))
            c["res_i"] = 2
        elif c.get("res_nodo"):
            ops.append((f"The Movie File Out's ({c['res_nodo'][0]}x{c['res_nodo'][1]})", tuple(c["res_nodo"])))
        return ops + [(f"{w}x{h}", (w, h)) for w, h in RESOLUCIONES]

    def ventana_toma(self):
        g, c, s = self.graph, self.toma_cfg, self.scale
        p = getattr(g, "pedido_toma", None)
        if p is not None:
            g.pedido_toma = None
            if self.export is None and self.grab is None:
                self.abrir_toma("grabar", p)
        grabar = self._toma_modo == "grabar"
        if self._abrir_toma:
            imgui.open_popup("Take###toma")
            self._abrir_toma = False
        imgui.set_next_window_size(ImVec2(560 * s, 0))
        if not imgui.begin_popup_modal(("Perform a take" if grabar else "Export the take") + "###toma", None,
                                       imgui.WindowFlags_.always_auto_resize)[0]:
            return
        if grabar:
            imgui.text_wrapped("Play live: knobs, keys, menus, wires, everything counts. SULFUR writes down what you do "
                               "while you see it at normal speed. Then it performs it again, frame by frame, at the "
                               "resolution below.")
            imgui.separator()
            imgui.push_item_width(330 * s)
            _, c["dur"] = imgui.input_float("Length (s)", c["dur"], 1, 10, "%.1f")
            c["dur"] = min(max(1.0, c["dur"]), 1800.0)
            _, c["pre"] = imgui.slider_float("Count-in (s)", c["pre"], 0.0, 10.0, "%.1f")
            if imgui.is_item_hovered():
                imgui.set_tooltip("Time to get ready. It isn't in the video, but feedbacks and particles already grow.")
            _, c["desde"] = imgui.combo("Start at", c["desde"], ["Second 0", f"Here ({g.t:.1f} s)"])
            _, c["vivo_i"] = imgui.combo("Play at", c["vivo_i"], [
                f"{n}  {int(g.res[0] * k)}x{int(g.res[1] * k)}" for n, k in VIVO])
            if imgui.is_item_hovered():
                imgui.set_tooltip("Only for playing. If it still feels slow, go lower: the video doesn't lose anything.")
            if any(n.TYPE == "top.camara" for n in g.nodes.values()):
                imgui.text_disabled("The webcam's pictures are recorded too.")
        else:
            t = self.toma
            imgui.text_wrapped(f"The last take: {t.dur:.1f} s, {t.cambios()} moves. Render it again at another "
                               "resolution, format or smoothness.")
        imgui.separator()
        imgui.text_disabled("THE VIDEO")
        if not grabar:
            imgui.push_item_width(330 * s)
        ops = self._opciones_res()
        c["res_i"] = min(max(c["res_i"], 0), len(ops) - 1)
        _, c["res_i"] = imgui.combo("Resolution", c["res_i"], [o[0] for o in ops])
        _, c["fps_i"] = imgui.combo("Frames per second", c["fps_i"], [str(f) for f in FPS])
        _, c["fmt_i"] = imgui.combo("Format", c["fmt_i"], ["MP4 H.264, fastest on this PC"] + [f[0] for f in FORMATOS])
        _, c["suave"] = imgui.slider_float("Smooth moves (s)", c["suave"], 0.0, 0.6, "%.2f")
        if imgui.is_item_hovered():
            imgui.set_tooltip("Softens the hand on the knobs, like a slow fader. Clicks and typed numbers stay as cuts.")
        fuentes = self._fuentes_toma()
        if len(fuentes) > 2:
            ids = [f[0] for f in fuentes]
            i = ids.index(c["fuente"]) if c["fuente"] in ids else 0
            _, i = imgui.combo("Record", i, [f[1] for f in fuentes])
            c["fuente"] = ids[i]
            if imgui.is_item_hovered():
                imgui.set_tooltip("What's on the screen: follows the Out you choose while you play.\n"
                                  "Or always the same Out, whatever is on the screen.")
        imgui.pop_item_width()
        imgui.set_next_item_width(380 * s)
        _, c["ruta"] = imgui.input_text_with_hint("##ruta_toma", "Videos/SULFUR/take_<date>", c["ruta"])
        imgui.same_line()
        if imgui.button("Browse..."):
            ext = self._formato_toma(False)[1]
            r = self.dialogo_guardar("Export to", "take" + ext, ["Video", "*" + ext])
            if r:
                c["ruta"] = r
        nodos = self.toma.proyecto["nodes"] if not grabar else [n.to_dict() for n in g.nodes.values()
                                                                if n.TYPE == "val.audio_archivo"]
        if any(n["type"] == "val.audio_archivo" and str(n["params"].get("archivo") or "") for n in nodos):
            _, c["audio"] = imgui.checkbox("Include the song", c["audio"])
        if grabar:
            _, c["auto"] = imgui.checkbox("Render as soon as I finish", c["auto"])
        imgui.separator()
        if imgui.button("Start playing" if grabar else "Export", ImVec2(160 * s, 0)):
            c["res"] = ops[c["res_i"]][1]
            if grabar:
                self._toma_pend = 2              # two frames with the "Preparing" sign before the project reloads
            else:
                self.exportar_toma()
            imgui.close_current_popup()
        imgui.same_line()
        if imgui.button("Cancel", ImVec2(140 * s, 0)):
            imgui.close_current_popup()
        imgui.end_popup()

    # ------------------------------------------------------------- recording
    def _con_nodos(self, fn):
        """Runs fn, which rebuilds the graph's nodes, and points the interface to the new ones."""
        g = self.graph
        sel, fijo = getattr(self.selected, "id", None), getattr(self.viewer_lock, "id", None)
        sucio, ruta = g.dirty, g.path
        try:
            return fn()
        finally:
            nuevo = lambda i: g.nodes.get(i) or next((f for f in g.fx if f.id == i), None)
            self.selected = nuevo(sel) if sel is not None else None
            self.viewer_lock = g.nodes.get(fijo) if fijo is not None else None
            self.wire = None
            g.dirty, g.path = sucio, ruta

    def _empezar_toma(self):
        from ..engine.toma import Grabadora
        c, g = self.toma_cfg, self.graph
        k = VIVO[c["vivo_i"]][1]
        self._toma_res = tuple(g.res)
        res = None if k == 1.0 else tuple(max(int(round(x * k / 2)) * 2, 16) for x in g.res)
        desde, beat = (0.0, 0.0) if c["desde"] == 0 else (float(g.t), float(g.beat))
        try:
            self.grab = self._con_nodos(lambda: Grabadora(g, c["dur"], c["pre"], desde, beat, res=res))
        except Exception as ex:
            log.error(traceback.format_exc())
            g.toma = None
            self.export_msg = f"Could not start the take:\n{ex}"

    def cuadro_toma(self):
        """The app's frame while a take is being recorded. Returns False when there is none (the app cooks as usual)."""
        if self._toma_pend is not None:
            self._toma_pend -= 1
            if self._toma_pend < 0:
                self._toma_pend = None
                self._empezar_toma()
            return True
        if self.grab is None:
            return False
        g = self.graph
        self.grab.antes()
        g.advance()
        try:
            fin = self.grab.captura()
        except Exception as ex:
            log.error(traceback.format_exc())
            self.export_msg = f"The take stopped:\n{ex}"
            self.parar_toma(cancelar=True)
            return True
        g.cook_all()
        if fin:
            self.parar_toma()
        return True

    def parar_toma(self, cancelar=False):
        """Ends the recording (F9, Stop, or the time is over) and renders it if asked to."""
        gr, self.grab = self.grab, None
        if gr is None:
            return
        rota = gr.rota
        toma = gr.terminar(cancelar)
        if not rota:
            self.graph.set_res(*self._toma_res)
        if toma is None:
            self.aviso("Take cancelled")
            return
        if self.toma is not None:
            self.toma.cerrar()
        self.toma = toma
        from ..nodes.tops.grabar import carpeta_videos
        try:
            d = os.path.join(carpeta_videos(), "takes")
            os.makedirs(d, exist_ok=True)
            ruta = toma.guardar(os.path.join(d, time.strftime("take_%Y%m%d_%H%M%S.take")))
            log.info("take saved: %s", ruta)
        except Exception as ex:
            log.warning("take not saved: %s", ex)
        if self.toma_cfg["auto"]:
            self.exportar_toma()
        else:
            self.aviso(f"Take ready: {toma.dur:.1f} s, {toma.cambios()} moves. Export > Export the last take")

    def cargar_toma(self):
        from ..engine.toma import Toma
        r = self.dialogo_abrir("Open a take", ["Take", "*.take"])
        if not r:
            return
        try:
            t = Toma.abrir(r)
        except Exception as ex:
            self.aviso(f"Could not open the take: {ex}")
            return
        if self.toma is not None:
            self.toma.cerrar()
        self.toma = t
        self.abrir_toma("exportar")

    # ------------------------------------------------------------- rendering
    def _formato_toma(self, probar=True):
        i = self.toma_cfg["fmt_i"]
        if i == 0:
            return formato_rapido() if probar else ("", ".mp4", [], False)
        return FORMATOS[i - 1]

    def exportar_toma(self):
        from ..nodes.tops.grabar import carpeta_videos
        c, t = self.toma_cfg, self.toma
        try:
            fmt = self._formato_toma()
            ruta = c["ruta"].strip()
            if not ruta:
                ruta = os.path.join(carpeta_videos(), time.strftime("take_%Y%m%d_%H%M%S") + fmt[1])
            os.makedirs(os.path.dirname(os.path.abspath(ruta)), exist_ok=True)

            class _Id:
                id = c["fuente"]
            self.export = Exportacion(self, ruta, fmt, t.dur, FPS[c["fps_i"]], c["res"], False,
                                      nodo=_Id if c["fuente"] is not None else None, audio=c["audio"], toma=t,
                                      suave=c["suave"])
            self.aviso(f"Rendering the take: {fmt[0]}")
        except Exception as ex:
            log.error(traceback.format_exc())
            self.export_msg = f"Could not render the take:\n{ex}\n\nIt is kept: Export > Export the last take"

    # ------------------------------------------------------------- signs
    def barra_toma(self):
        """In the status bar: the REC button, or the clock and the stop buttons."""
        if self.export is not None:
            return
        gr = self.grab
        if gr is None:
            imgui.push_style_color(imgui.Col_.text, ImVec4(1.0, 0.35, 0.3, 1))
            if imgui.small_button("TAKE"):
                self.abrir_toma("grabar")
            imgui.pop_style_color()
            if imgui.is_item_hovered():
                imgui.set_tooltip("Perform a take (F9): play live, then SULFUR renders the same performance in 4K")
            imgui.same_line()
            return
        v = gr.visible
        imgui.text_colored(ImVec4(1, 0.3, 0.25, 1) if v >= 0 else ImVec4(1, 0.8, 0.3, 1),
                           f" REC {v:5.1f} / {gr.toma.dur:.0f} s" if v >= 0 else f" READY IN {-v:3.1f}")
        imgui.same_line()
        imgui.progress_bar(max(v, 0.0) / gr.toma.dur, ImVec2(140 * self.scale, 0), "")
        imgui.same_line()
        if imgui.small_button("Stop here (F9)"):
            self.parar_toma()
        imgui.same_line()
        if imgui.small_button("Discard"):
            self.parar_toma(cancelar=True)
        imgui.same_line()

    def letrero_toma(self):
        """The count-in, big, and a red frame while it records."""
        gr = self.grab
        if gr is None and self._toma_pend is None:
            return
        dl = imgui.get_foreground_draw_list()
        vp = imgui.get_main_viewport()
        x0, y0 = vp.pos.x, vp.pos.y
        w, h = vp.size.x, vp.size.y
        s = self.scale
        if gr is not None and gr.visible >= 0:
            falta = gr.toma.dur - gr.visible
            a = 1.0 if falta > 5 or (falta * 2) % 1 > 0.4 else 0.35          # the frame blinks in the last 5 s
            dl.add_rect(ImVec2(x0 + 2, y0 + 2), ImVec2(x0 + w - 2, y0 + h - 2),
                        imgui.get_color_u32(ImVec4(1, 0.15, 0.1, a)), 0.0, thickness=3.0 * s)
            return
        txt = "Preparing the take..." if gr is None else f"{-gr.visible:.0f}" if -gr.visible > 0.5 else "GO"
        px = (30 if gr is None else 110) * s
        tam = imgui.calc_text_size(txt)
        k = px / imgui.get_font_size()
        cx, cy = x0 + w * 0.5, y0 + h * 0.3
        dl.add_rect_filled(ImVec2(cx - tam.x * k / 2 - 30 * s, cy - 10 * s),
                           ImVec2(cx + tam.x * k / 2 + 30 * s, cy + px + 14 * s), imgui.get_color_u32(ImVec4(0, 0, 0, 0.75)), 8.0)
        dl.add_text(imgui.get_font(), px, ImVec2(cx - tam.x * k / 2, cy), imgui.get_color_u32(ImVec4(1, 0.8, 0.3, 1)), txt)
