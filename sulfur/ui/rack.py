"""SULFUR - Master FX rack: the effects bar at the bottom (like Ableton's device chain).

The chain lives in graph.fx and is inserted right after one node, graph.fuente_fx(): screen 1's Out by
default, or any Null/Out/TOP picked in the bar's Input menu or with "Send to Master FX" (node right-click).
Everything that reads that node (Out, projector, Export, Movie File Out, viewer) gets the processed image. Each device
shows its knobs (float/int parameters), its menus and toggles, an On LED, and buttons to move or remove it.
An effect with PAGINAS_RACK = True (many knobs, e.g. Sand) shows tabs with its pages (the same as the right panel)
and only the current page's knobs and controls; Dry/Wet stays on every page.
Knobs: drag up/down (Shift = fine), double-click = default, click without dragging = type a value
(any number, like the sliders), mouse wheel = small steps. Clicking a device's name selects it: the right
panel then shows all its parameters (expressions, animation, Common page) and the viewer shows its output.
"""
import math

from imgui_bundle import imgui

from ..engine.core import REGISTRY, TOP
from .comun import ImVec2, ImVec4

VERDE = ImVec4(0.0, 1.0, 0.26, 1.0)
VERDE_OSC = ImVec4(0.0, 0.32, 0.09, 1.0)
GRIS = ImVec4(0.16, 0.2, 0.17, 1.0)
A0, A1 = math.radians(135), math.radians(405)          # la perilla recorre 270 grados


class RackMixin:
    def en_proyecto(self, n):
        """True if n is a node of the network or a master effect."""
        g = self.graph
        return n is not None and (n in g.nodes.values() or n in g.fx)

    def tipos_fx(self):
        return [cls for cls in REGISTRY.values() if getattr(cls, "CAT", "") == "FX"]

    # ------------------------------------------------------------------ barra
    def rack(self, w, h):
        g, s = self.graph, self.scale
        imgui.push_style_var(imgui.StyleVar_.window_padding, ImVec2(6 * s, 4 * s))
        imgui.begin_child("rack", ImVec2(w, h), imgui.ChildFlags_.borders,
                          imgui.WindowFlags_.horizontal_scrollbar)
        imgui.pop_style_var()
        # columna de la izquierda: título y agregar
        imgui.begin_group()
        imgui.text_colored(VERDE, "MASTER FX")
        self.selector_fuente(110 * s)
        if imgui.button("+ Add effect", ImVec2(110 * s, 0)):
            imgui.open_popup("##agregar_fx")
        if imgui.begin_popup("##agregar_fx"):
            for cls in self.tipos_fx():
                if imgui.selectable(cls.LABEL, False)[0]:
                    fx = g.add_fx(cls.TYPE)
                    self.seleccionar_fx(fx)
                if imgui.is_item_hovered() and getattr(cls, "HELP", ""):
                    imgui.set_tooltip(cls.HELP[:400])
            imgui.end_popup()
        if g.fx:
            todos = all(f.p("activo") for f in g.fx)
            if imgui.button("Bypass all" if todos else "Enable all", ImVec2(110 * s, 0)):
                for f in g.fx:
                    f.vals["activo"] = not todos
        imgui.end_group()
        alto = h - 14 * s
        for i, fx in enumerate(list(g.fx)):
            imgui.same_line(0, 8 * s)
            self.dispositivo(fx, i, alto)
        if not g.fx:
            imgui.same_line(0, 16 * s)
            imgui.begin_group()
            imgui.dummy(ImVec2(1, alto * 0.3))
            imgui.text_disabled("No effects yet. '+ Add effect' puts one on the final output,")
            imgui.text_disabled("like dropping a device on Ableton's master track.")
            imgui.end_group()
        imgui.end_child()

    def fuente_fx_a(self, n):
        """Inserts the rack after node n (None = back to automatic: screen 1's Out)."""
        g = self.graph
        g.fx_fuente = n.id if n is not None else None
        g.version += 1
        g.dirty = True
        if n is not None:
            self.aviso(f"Master FX now processes {n.name}")

    def selector_fuente(self, ancho):
        """Input menu: which node the rack processes. Null and Out nodes first, like TD's habit of
        ending a chain in a Null."""
        g = self.graph
        fuente = g.fuente_fx()
        auto = g.fx_fuente is None or g.nodes.get(g.fx_fuente) is None
        txt = ("auto: " if auto else "") + (fuente.name if fuente is not None else "(no Out)")
        imgui.set_next_item_width(ancho)
        if imgui.begin_combo("##fuente_fx", txt, imgui.ComboFlags_.height_large):
            if imgui.selectable("auto (screen 1 Out)", auto)[0]:
                self.fuente_fx_a(None)
            tops = sorted((n for n in g.nodes.values() if n.OUT == TOP), key=lambda n: n.name)
            finales = [n for n in tops if n.TYPE in ("top.null", "top.salida")]
            otros = [n for n in tops if n not in finales]
            for grupo, titulo in ((finales, "Null / Out"), (otros, "Other image nodes")):
                if grupo:
                    imgui.separator_text(titulo)
                for n in grupo:
                    if imgui.selectable(f"{n.name}##fx{n.id}", (not auto) and n is fuente)[0]:
                        self.fuente_fx_a(n)
            imgui.end_combo()
        if imgui.is_item_hovered():
            imgui.set_tooltip("Input: the node the effects process.\nAlso: right-click a node > Send to Master FX.")

    def seleccionar_fx(self, fx):
        self.selected = fx
        self._seleccionar = []          # el editor suelta su selección (si no, la vuelve a imponer)

    # ------------------------------------------------------------- dispositivo
    def paginas_rack(self, fx):
        """Pages of an effect with PAGINAS_RACK, in PARAMS order (FX and Common are not pages here)."""
        pags = []
        for p in list(fx.perillas()) + list(fx.controles()):
            if p.page not in ("FX", "Common") and p.page not in pags:
                pags.append(p.page)
        return pags

    def dispositivo(self, fx, i, alto):
        g, s = self.graph, self.scale
        perillas = fx.perillas()
        controles = fx.controles()
        paginas = self.paginas_rack(fx) if getattr(fx, "PAGINAS_RACK", False) else []
        pagina = None
        if paginas:
            pagina = self._pagina_fx.get(fx.id)
            if pagina not in paginas:
                pagina = paginas[0]
            perillas = [p for p in perillas if p.page == pagina or p.name == "mezcla"]
            perillas.sort(key=lambda p: p.name != "mezcla")          # Dry/Wet first, on every page
            controles = [p for p in controles if p.page == pagina]
            alto_pest = 22 * s
        else:
            alto_pest = 0
        filas = 2
        cols = max(1, math.ceil(len(perillas) / filas))
        celda = 76 * s
        # menus and toggles in as many columns as needed, so none falls below the device
        por_col = max(1, int((alto - 40 * s - alto_pest) // (46 * s)))
        cols_ctl = max(1, math.ceil(len(controles) / por_col)) if controles else 0
        ancho_ctl = 132 * s * cols_ctl
        ancho = cols * celda + ancho_ctl + 16 * s
        if paginas:
            ancho_pest = sum(imgui.calc_text_size(pg).x + 14 * s for pg in paginas) + 16 * s
            ancho = max(ancho, ancho_pest, 330 * s)
        sel = self.selected is fx
        borde = VERDE if sel else GRIS
        imgui.push_style_color(imgui.Col_.border, borde)
        imgui.push_style_var(imgui.StyleVar_.window_padding, ImVec2(6 * s, 4 * s))
        imgui.begin_child(f"##dev{fx.id}", ImVec2(ancho, alto), imgui.ChildFlags_.borders,
                          imgui.WindowFlags_.no_scrollbar)
        imgui.pop_style_var()
        imgui.pop_style_color()
        # barra de título: LED de encendido, nombre, mover, quitar (sobre una franja de color)
        on = bool(fx.p("activo"))
        dl = imgui.get_window_draw_list()
        p = imgui.get_cursor_screen_pos()
        wp = imgui.get_window_pos()
        dl.add_rect_filled(wp, ImVec2(wp.x + ancho, p.y + 18 * s),
                           imgui.get_color_u32(ImVec4(0.0, 0.30, 0.09, 1) if on else ImVec4(0.08, 0.1, 0.09, 1)))
        r = 6 * s
        if imgui.invisible_button(f"##led{fx.id}", ImVec2(2 * r + 4, 2 * r + 4)):
            fx.vals["activo"] = not on
        if imgui.is_item_hovered():
            imgui.set_tooltip("On / off (bypass)")
        c = ImVec2(p.x + r + 2, p.y + r + 2)
        dl.add_circle_filled(c, r, imgui.get_color_u32(VERDE if on else VERDE_OSC))
        dl.add_circle(c, r, imgui.get_color_u32(ImVec4(0, 0, 0, 1)), 0, 1.5)
        imgui.same_line()
        if imgui.selectable(f"{fx.LABEL}  ({fx.name})##t{fx.id}", sel, 0,
                            ImVec2(ancho - 110 * s, 0))[0]:
            self.seleccionar_fx(fx)
        if imgui.is_item_hovered():
            imgui.set_tooltip((fx.error or fx.HELP)[:500] + "\n\nClick: all its parameters in the right panel.")
        imgui.same_line(ancho - 92 * s)
        if imgui.small_button(f"<##{fx.id}") and i > 0:
            g.move_fx(fx, i - 1)
        imgui.same_line()
        if imgui.small_button(f">##{fx.id}") and i < len(g.fx) - 1:
            g.move_fx(fx, i + 1)
        imgui.same_line()
        if imgui.small_button(f"x##{fx.id}"):
            if self.selected is fx:
                self.selected = None
            g.remove_fx(fx)
            imgui.end_child()
            return
        if paginas:
            # pestañas de páginas, como en el panel derecho
            for k, pg in enumerate(paginas):
                if k:
                    imgui.same_line(0, 2 * s)
                activa = pg == pagina
                imgui.push_style_color(imgui.Col_.button, VERDE_OSC if activa else ImVec4(0.06, 0.09, 0.07, 1))
                imgui.push_style_color(imgui.Col_.text, VERDE if activa else ImVec4(0.5, 0.65, 0.55, 1))
                if imgui.small_button(f"{pg}##pg{fx.id}{k}"):
                    self._pagina_fx[fx.id] = pg
                imgui.pop_style_color(2)
        if fx.error:
            imgui.text_colored(ImVec4(1, 0.3, 0.3, 1), fx.error[:60])
        # perillas en dos filas
        imgui.begin_group()
        for k, pr in enumerate(perillas):
            if k % cols:
                imgui.same_line(0, 0)
            self.perilla(fx, pr, celda)
        imgui.end_group()
        for c in range(cols_ctl):
            imgui.same_line(0, 8 * s)
            imgui.begin_group()
            for pr in controles[c * por_col:(c + 1) * por_col]:
                self.control(fx, pr, 132 * s - 8 * s)
            imgui.end_group()
        imgui.end_child()

    def control(self, fx, p, w):
        v = fx.vals.get(p.name)
        imgui.text_disabled(p.label)
        if p.kind == "rgb":
            col = [float(x) for x in (v or [1, 1, 1])[:3]]
            ch, nc = imgui.color_edit3(f"##{fx.id}{p.name}", col,
                                       imgui.ColorEditFlags_.no_inputs | imgui.ColorEditFlags_.no_label)
            if ch:
                fx.vals[p.name] = [float(x) for x in nc]
                fx.on_param_change(p.name)
        elif p.kind == "menu":
            idx = p.options.index(v) if v in p.options else 0
            imgui.set_next_item_width(w)
            ch, ni = imgui.combo(f"##{fx.id}{p.name}", idx, p.option_labels)
            if ch:
                fx.vals[p.name] = p.options[ni]
                fx.on_param_change(p.name)
        else:
            if imgui.button(("ON" if v else "off") + f"##{fx.id}{p.name}", ImVec2(w, 0)):
                fx.vals[p.name] = not v
                fx.on_param_change(p.name)
        if p.help and imgui.is_item_hovered():
            imgui.set_tooltip(p.help)

    # ----------------------------------------------------------------- perilla
    def perilla(self, fx, p, celda):
        """A knob in Ableton style. Its value is the parameter's (an expression or animation shows and wins)."""
        s = self.scale
        clave = f"{fx.id}:{p.name}"
        v = fx.p(p.name)
        lo, hi = float(p.lo), float(p.hi)
        es_int = p.kind == "int"
        fijo = bool(fx.exprs.get(p.name)) or bool(fx.anims.get(p.name))
        imgui.begin_group()
        x0 = imgui.get_cursor_screen_pos().x
        etq = p.label if len(p.label) <= 10 else p.label[:9] + "."
        while len(etq) > 3 and imgui.calc_text_size(etq).x > celda - 4 * s:
            etq = etq[:-2] + "."
        tw = imgui.calc_text_size(etq).x
        imgui.set_cursor_screen_pos(ImVec2(x0 + (celda - tw) / 2, imgui.get_cursor_screen_pos().y))
        imgui.text_disabled(etq)
        d = 34 * s
        r = d / 2
        pos = imgui.get_cursor_screen_pos()
        pos = ImVec2(x0 + (celda - d) / 2, pos.y)
        imgui.set_cursor_screen_pos(pos)
        if self._escribir_valor == clave:
            # modo texto: se escribe cualquier número
            imgui.set_next_item_width(celda - 6 * s)
            imgui.set_keyboard_focus_here()
            self._escribir_valor = None
            self._perilla_texto = clave
        if getattr(self, "_perilla_texto", None) == clave:
            imgui.set_cursor_screen_pos(ImVec2(x0 + 3 * s, pos.y + r / 2))
            imgui.set_next_item_width(celda - 6 * s)
            ch, nv = imgui.input_float(f"##txt{clave}", float(v), 0, 0, "%.3f",
                                       imgui.InputTextFlags_.enter_returns_true)
            if ch:
                self._fijar(fx, p, int(round(nv)) if es_int else nv)
                self._perilla_texto = None
            elif imgui.is_item_deactivated() or imgui.is_key_pressed(imgui.Key.escape):
                self._perilla_texto = None
            imgui.set_cursor_screen_pos(ImVec2(x0, pos.y + d + 2 * s))
        else:
            imgui.invisible_button(f"##k{clave}", ImVec2(d, d))
            st = self._clic_valor
            if imgui.is_item_activated() and imgui.is_mouse_clicked(0):
                doble = imgui.is_mouse_double_clicked(0)
                st = self._clic_valor = {"clave": clave, "movido": False, "v0": float(v), "y": 0.0, "doble": doble}
                if doble:                                   # doble clic: valor por defecto, sin abrir el texto
                    self._perilla_pend = None
                    self._fijar(fx, p, p.default)
            if st is not None and st["clave"] == clave:
                if imgui.is_item_active():
                    dy = imgui.get_io().mouse_delta.y
                    if abs(dy) > 0 or st["movido"]:
                        st["y"] += dy
                        if abs(st["y"]) > 3 * s:
                            st["movido"] = True
                    if st["movido"] and not fijo:
                        fino = 0.2 if imgui.get_io().key_shift else 1.0
                        nv = st["v0"] - st["y"] / (180.0 * s) * (hi - lo) * fino
                        nv = min(hi, max(lo, nv))
                        self._fijar(fx, p, int(round(nv)) if es_int else nv)
                if imgui.is_item_deactivated():
                    if not st["movido"] and not st["doble"]:
                        self._perilla_pend = (clave, imgui.get_time())   # texto, si no llega un 2º clic
                    self._clic_valor = None
            pend = getattr(self, "_perilla_pend", None)
            if pend and pend[0] == clave and imgui.get_time() - pend[1] > imgui.get_io().mouse_double_click_time:
                self._perilla_pend = None
                self._escribir_valor = clave
            if imgui.is_item_hovered():
                rueda = imgui.get_io().mouse_wheel
                if rueda and not fijo:
                    paso = 1 if es_int else (hi - lo) / 100.0
                    self._fijar(fx, p, min(hi, max(lo, float(v) + rueda * paso)) if not es_int
                                else int(min(hi, max(lo, int(v) + int(rueda)))))
                imgui.set_tooltip(f"{p.label}: {v:.3f}" + (f"\n{p.help}" if p.help else "") +
                                  ("\n(driven by an expression/animation)" if fijo else "") +
                                  "\nDrag: change  Shift: fine  Click: type  Double-click: default")
            self.dibujar_perilla(pos, r, (float(v) - lo) / (hi - lo) if hi > lo else 0.0,
                                 lo < 0 < hi and abs(lo) > 1e-9, -lo / (hi - lo) if hi > lo else 0.0, fijo)
        txt = (f"{int(v)}" if es_int else (f"{v:.2f}" if abs(v) < 100 else f"{v:.0f}"))
        tw = imgui.calc_text_size(txt).x
        imgui.set_cursor_screen_pos(ImVec2(x0 + (celda - tw) / 2, imgui.get_cursor_screen_pos().y))
        imgui.text(txt)
        imgui.dummy(ImVec2(celda, 2 * s))
        imgui.end_group()

    def _fijar(self, fx, p, v):
        if fx.exprs.get(p.name) or fx.anims.get(p.name):
            return
        fx.vals[p.name] = v
        fx.on_param_change(p.name)

    def dibujar_perilla(self, c0, r, t, bipolar, t_cero, fijo):
        dl = imgui.get_window_draw_list()
        c = ImVec2(c0.x + r, c0.y + r)
        t = min(1.0, max(0.0, t))
        dl.add_circle_filled(c, r * 0.72, imgui.get_color_u32(ImVec4(0.05, 0.07, 0.06, 1)))
        dl.path_arc_to(c, r * 0.9, A0, A1, 32)
        dl.path_stroke(imgui.get_color_u32(GRIS), thickness=3.5 * self.scale)
        a_ini = A0 + (A1 - A0) * (t_cero if bipolar else 0.0)
        a_val = A0 + (A1 - A0) * t
        col = ImVec4(0.9, 0.75, 0.1, 1) if fijo else VERDE
        if abs(a_val - a_ini) > 1e-3:
            dl.path_arc_to(c, r * 0.9, min(a_ini, a_val), max(a_ini, a_val), 32)
            dl.path_stroke(imgui.get_color_u32(col), thickness=3.5 * self.scale)
        dl.add_line(ImVec2(c.x + math.cos(a_val) * r * 0.25, c.y + math.sin(a_val) * r * 0.25),
                    ImVec2(c.x + math.cos(a_val) * r * 0.7, c.y + math.sin(a_val) * r * 0.7),
                    imgui.get_color_u32(ImVec4(0.85, 1, 0.9, 1)), 2.0 * self.scale)
