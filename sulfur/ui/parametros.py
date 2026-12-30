"""SULFUR - Right panel: viewer and parameter widgets (with expressions and links)."""
from imgui_bundle import imgui
from ..engine import animacion
from ..nodes.tops import paletas
from ..engine.core import FAMILIA_COLOR, TOP, VAL
from .comun import ACENTO, ImVec2, ImVec4, col4


class ParametrosMixin:
    # ------------------------------------------------------------- panel derecho
    def nodo_visor(self):
        """El nodo que muestra el visor: el fijado, o el seleccionado si es de imagen (None = la salida)."""
        g = self.graph
        node = self.viewer_lock if self.viewer_lock in g.nodes.values() else None
        if node is None:
            sel = self.selected if self.en_proyecto(self.selected) else None
            node = sel if (sel is not None and sel.OUT == TOP) else None
        return node

    def tex_visor(self):
        node = self.nodo_visor()
        return self.graph.tex_de(node) if node is not None else self.graph.out_tex()

    def nombre_visor(self):
        node = self.nodo_visor()
        return node.name if node is not None else getattr(self.graph.out_pantalla(), "name", "out")

    def panel(self):
        g = self.graph
        node = self.nodo_visor()
        tex = g.tex_de(node) if node is not None else g.out_tex()
        nombre = node.name if node is not None else getattr(g.out_pantalla(), "name", "out")
        if self.export is not None and self.export.rep is not None:       # a take being rendered: show it
            tex, nombre = self.export.fuente() or tex, "RENDERING THE TAKE"
        w, h = tex.size if tex is not None else g.res
        fmt = {"f1": "8-bit", "f2": "16f", "f4": "32f"}.get(getattr(tex, "dtype", ""), "")
        imgui.text_colored(ImVec4(*ACENTO), "VIEWER")
        imgui.same_line()
        imgui.text_disabled(f"{nombre}  {w}x{h} {fmt}")
        if self.viewer_lock is not None:
            imgui.same_line()
            if imgui.small_button("unpin"):
                self.viewer_lock = None
        if tex is not None:
            imgui.same_line()
            if imgui.small_button("save"):
                self.guardar_imagen(node)
            if imgui.is_item_hovered():
                imgui.set_tooltip(f"Save image... ({w}x{h}, full resolution)")
        aw = imgui.get_content_region_avail().x
        vh = min(aw * h / w, imgui.get_content_region_avail().y * 0.48)
        vw = vh * w / h
        p0 = imgui.get_cursor_screen_pos()
        dl = imgui.get_window_draw_list()
        dl.add_rect_filled(p0, ImVec2(p0.x + aw, p0.y + vh), imgui.get_color_u32(ImVec4(0, 0, 0, 1)))
        imgui.set_cursor_screen_pos(ImVec2(p0.x + (aw - vw) / 2, p0.y))
        if tex is not None:
            imgui.image(imgui.ImTextureRef(tex.glo), ImVec2(vw, vh), ImVec2(0, 1), ImVec2(1, 0))
            if imgui.begin_popup_context_item("visor_menu"):      # clic derecho en el visor
                if imgui.menu_item_simple("Save image..."):
                    self.guardar_imagen(node)
                imgui.end_popup()
        else:
            imgui.dummy(ImVec2(vw, vh))
        self.lineas_crt(p0.x, p0.y, p0.x + aw, p0.y + vh, 0.05)
        dl.add_rect(p0, ImVec2(p0.x + aw, p0.y + vh), imgui.get_color_u32(ImVec4(0.2, 0.8, 0.3, 0.6)))
        imgui.set_cursor_screen_pos(ImVec2(p0.x, p0.y + vh + 4))
        imgui.separator()
        imgui.begin_child("params", ImVec2(0, 0))
        self.parametros(self.selected if self.en_proyecto(self.selected) else None)
        imgui.end_child()

    def parametros(self, n):
        if n is None:
            imgui.text_disabled("Select a node to see its parameters.")
            imgui.spacing()
            imgui.text_wrapped("Tab or right-click the background to add nodes. Drag from a connector (left "
                               "button) to a target to join them, or click the connector and then the target. "
                               "Space pauses, Ctrl+Z undoes. Drop a .sulfur, a video or an image on the window.")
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
        if n.TYPE == "top.salida":
            self.panel_out(n)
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
        apagado = False
        if p.enable_if:
            otro, permitidos = p.enable_if
            apagado = n.vals.get(otro) not in permitidos and otro not in n.exprs
        anim = n.anims.get(p.name) if p.kind in animacion.TIPOS and p.name not in n.exprs else None
        if p.kind in animacion.TIPOS and p.name not in n.exprs:
            self.boton_anim(n, p, anim)
            imgui.same_line(0, 4 * self.scale)
        if apagado or anim:
            imgui.begin_disabled()
        self._widget(n, p)
        if apagado or anim:
            imgui.end_disabled()
        if anim:
            self.ajustes_anim(n, p, anim)
        if p.name == "res" and hasattr(n, "out_size"):
            w, h = n.out_size()
            imgui.text_disabled(f"Current output: {w} x {h}")
        imgui.pop_id()

    def boton_anim(self, n, p, anim):
        """Botón a la izquierda del parámetro, como el de Resolume: elige cómo se anima."""
        letra = animacion.LETRA.get(anim["modo"], "o") if anim else "o"
        if anim:
            imgui.push_style_color(imgui.Col_.button, ImVec4(*ACENTO[:3], 0.55))
        if imgui.button(f"{letra}##anim", ImVec2(imgui.get_frame_height(), 0)):
            imgui.open_popup("anim_menu")
        if anim:
            imgui.pop_style_color()
        if imgui.is_item_hovered():
            imgui.set_tooltip("Animate this parameter (like Resolume): Timeline, BPM Sync, Clip Position"
                              if not anim else f"{animacion.MODOS_ETIQ[anim['modo']]} - click to change")
        if imgui.begin_popup("anim_menu"):
            actual = anim["modo"] if anim else "basico"
            for m in animacion.MODOS:
                if imgui.menu_item_simple(animacion.MODOS_ETIQ[m], "", actual == m):
                    if m == "basico":
                        n.anims.pop(p.name, None)
                    elif anim is None:
                        n.anims[p.name] = animacion.nueva(p, m, self.graph)
                    else:
                        anim["modo"] = m
                        animacion.reiniciar(anim, self.graph)
                    self.graph.dirty = True
            imgui.separator()
            imgui.begin_disabled()
            imgui.menu_item_simple("Audio FFT (needs the Audio node)")
            imgui.menu_item_simple("Envelope (coming soon)")
            imgui.end_disabled()
            imgui.end_popup()

    def ajustes_anim(self, n, p, a):
        """Ajustes de la animación, debajo del parámetro (como el panel que abre Resolume)."""
        g = self.graph
        imgui.push_id("anim")
        imgui.indent(imgui.get_frame_height() + 4 * self.scale)
        w = imgui.get_content_region_avail().x * 0.62
        cambio = False
        f = animacion.fase(n, a)
        imgui.progress_bar(f, ImVec2(w, 4 * self.scale), "")
        imgui.same_line()
        imgui.text_disabled(animacion.MODOS_ETIQ[a["modo"]])
        modo = a["modo"]
        if modo == "timeline":
            imgui.set_next_item_width(w)
            ch, v = imgui.drag_float("Duration (s)", float(a.get("dur", 4.0)), 0.05, 0.05, 600.0, "%.2f s")
            if ch:
                a["dur"] = max(0.05, v); cambio = True
        elif modo == "bpm":
            b = a.get("beats", 4)
            idx = min(range(len(animacion.BEATS)), key=lambda i: abs(animacion.BEATS[i] - b))
            imgui.set_next_item_width(w)
            ch, i = imgui.combo("Beats per cycle", idx, animacion.BEATS_ETIQ)
            if ch:
                a["beats"] = animacion.BEATS[i]; animacion.reiniciar(a, g); cambio = True
        elif modo == "clip":
            videos = [m.name for m in g.nodes.values() if m.TYPE == "top.video"]
            opciones = ["Auto (first Movie File In upstream)"] + videos
            idx = videos.index(a["fuente"]) + 1 if a.get("fuente") in videos else 0
            imgui.set_next_item_width(w)
            ch, i = imgui.combo("Clip", idx, opciones)
            if ch:
                a["fuente"] = "" if i == 0 else videos[i - 1]; cambio = True
        if modo != "clip":
            idx = animacion.PLAY.index(a.get("play", "adelante")) if a.get("play") in animacion.PLAY else 0
            imgui.set_next_item_width(w)
            ch, i = imgui.combo("Direction", idx, animacion.PLAY_ETIQ)
            if ch:
                a["play"] = animacion.PLAY[i]; animacion.reiniciar(a, g); cambio = True
        idx = animacion.CURVAS.index(a.get("curva", "lineal")) if a.get("curva") in animacion.CURVAS else 0
        imgui.set_next_item_width(w)
        ch, i = imgui.combo("Curve", idx, animacion.CURVAS_ETIQ)
        if ch:
            a["curva"] = animacion.CURVAS[i]; cambio = True
        sp = max(0.001, (p.hi - p.lo) / 300 if p.hi > p.lo else 0.01)
        imgui.set_next_item_width(w)
        ch, mm = imgui.drag_float2("Min / Max", [float(a.get("min", p.lo)), float(a.get("max", p.hi))], sp)
        if ch:
            a["min"], a["max"] = float(mm[0]), float(mm[1]); cambio = True
        if modo != "clip":
            imgui.set_next_item_width(w)
            ch, v = imgui.slider_float("Start offset", float(a.get("fase", 0.0)), 0.0, 1.0)
            if ch:
                a["fase"] = v; cambio = True
            if imgui.small_button("Restart"):
                animacion.reiniciar(a, g); cambio = True
            if imgui.is_item_hovered():
                imgui.set_tooltip("Start the cycle again now" + (" (on the beat)" if modo == "bpm" else ""))
        imgui.unindent(imgui.get_frame_height() + 4 * self.scale)
        imgui.pop_id()
        if cambio:
            g.dirty = True

    def widget_rampa(self, n, p, v):
        """Barra de colores como la del Ramp de TD: clic agrega una clave, arrastrar la mueve,
        clic derecho la borra; debajo se edita el color y la posición de la clave elegida."""
        s = self.scale
        cl = sorted([list(k) for k in (v or paletas.claves("blanco_negro"))], key=lambda k: k[0])
        cambio = False
        imgui.text(p.label)
        w = imgui.get_content_region_avail().x
        h, hm = 26 * s, 11 * s
        p0 = imgui.get_cursor_screen_pos()
        dl = imgui.get_window_draw_list()
        u32 = lambda c: imgui.get_color_u32(ImVec4(c[0], c[1], c[2], 1.0))
        dl.add_rect_filled(p0, ImVec2(p0.x + cl[0][0] * w, p0.y + h), u32(cl[0][1:]))
        for a, b in zip(cl, cl[1:]):
            dl.add_rect_filled_multi_color(ImVec2(p0.x + a[0] * w, p0.y), ImVec2(p0.x + b[0] * w, p0.y + h),
                                           u32(a[1:]), u32(b[1:]), u32(b[1:]), u32(a[1:]))
        dl.add_rect_filled(ImVec2(p0.x + cl[-1][0] * w, p0.y), ImVec2(p0.x + w, p0.y + h), u32(cl[-1][1:]))
        dl.add_rect(p0, ImVec2(p0.x + w, p0.y + h), imgui.get_color_u32(ImVec4(*ACENTO[:3], 0.5)))
        imgui.invisible_button("##barra", ImVec2(w, h + hm))
        sel = min(self._rampa_sel.get(n.id, 0), len(cl) - 1)
        mx = imgui.get_mouse_pos().x
        cerca = min(range(len(cl)), key=lambda i: abs(p0.x + cl[i][0] * w - mx))
        en_marca = abs(p0.x + cl[cerca][0] * w - mx) < 7 * s and imgui.get_mouse_pos().y > p0.y + h * 0.5
        if imgui.is_item_clicked(0):
            if en_marca:
                sel = cerca
            else:                                   # agregar una clave con el color que ya había ahí
                pos = min(max((mx - p0.x) / w, 0.0), 1.0)
                nueva = [pos] + paletas.muestra(cl, pos)
                cl.append(nueva)
                cl.sort(key=lambda k: k[0])
                sel = cl.index(nueva)
                cambio = True
            self._rampa_arrastre = (n.id, cl[sel])
        if (imgui.is_item_active() and self._rampa_arrastre and self._rampa_arrastre[0] == n.id
                and imgui.is_mouse_dragging(0, 2.0)):
            clave = next((k for k in cl if k == self._rampa_arrastre[1]), None)
            if clave is not None:
                clave[0] = min(max((mx - p0.x) / w, 0.0), 1.0)
                cl.sort(key=lambda k: k[0])
                sel = cl.index(clave)
                self._rampa_arrastre = (n.id, clave)
                cambio = True
        if not imgui.is_mouse_down(0):
            self._rampa_arrastre = None
        if imgui.is_item_hovered() and imgui.is_mouse_clicked(1) and en_marca and len(cl) > 2:
            cl.pop(cerca)
            sel = min(sel, len(cl) - 1)
            cambio = True
        if imgui.is_item_hovered():
            imgui.set_tooltip("Click: add a key   Drag a key: move it   Right-click a key: delete it")
        for i, k in enumerate(cl):                  # marcas debajo de la barra
            x = p0.x + k[0] * w
            y = p0.y + h + 1
            dl.add_triangle_filled(ImVec2(x, y), ImVec2(x - 5 * s, y + hm - 1), ImVec2(x + 5 * s, y + hm - 1), u32(k[1:]))
            col = ACENTO if i == sel else (0.5, 0.6, 0.5)
            dl.add_triangle(ImVec2(x, y), ImVec2(x - 5 * s, y + hm - 1), ImVec2(x + 5 * s, y + hm - 1),
                            imgui.get_color_u32(ImVec4(col[0], col[1], col[2], 1.0)), 1.5 if i == sel else 1.0)
        self._rampa_sel[n.id] = sel
        k = cl[sel]
        imgui.set_next_item_width(w * 0.62)
        c1, col = imgui.color_edit4(f"Key {sel + 1} color", list(k[1:5]),
                                    imgui.ColorEditFlags_.float | imgui.ColorEditFlags_.alpha_bar)
        if c1:
            k[1:5] = list(col)
            cambio = True
        imgui.set_next_item_width(w * 0.62)
        c2, pos = imgui.slider_float(f"Key {sel + 1} position", float(k[0]), 0.0, 1.0)
        if c2:
            k[0] = pos
            cl.sort(key=lambda q: q[0])
            self._rampa_sel[n.id] = cl.index(k)
            cambio = True
        if imgui.small_button("Reverse"):
            cl = [[1.0 - q[0]] + q[1:] for q in cl][::-1]
            cambio = True
        imgui.same_line()
        if len(cl) > 2 and imgui.small_button(f"Delete key {sel + 1}"):
            cl.pop(sel)
            self._rampa_sel[n.id] = max(0, sel - 1)
            cambio = True
        return cambio, cl

    def deslizador(self, clave, k, lab, v, lo, hi):
        """Slider like TD's number fields: drag to change the value; a click without dragging opens it
        to type any number (also outside the slider range). Enter accepts, Esc cancels."""
        if self._escribir_valor == clave:
            imgui.set_keyboard_focus_here()            # el deslizador se abre como campo de texto
            self._escribir_valor = None
        if k == "float":
            ch, nv = imgui.slider_float(lab, float(v), lo, hi)
        else:
            ch, nv = imgui.slider_int(lab, int(v), int(lo), int(hi))
        st = self._clic_valor
        if imgui.is_item_activated() and imgui.is_mouse_clicked(0):
            st = self._clic_valor = {"clave": clave, "movido": False}
        if st is not None and st["clave"] == clave:
            if imgui.is_item_active() and not st["movido"]:
                d = imgui.get_mouse_drag_delta(0, 0.0)
                st["movido"] = abs(d.x) + abs(d.y) > 3 * self.scale
                if not st["movido"]:
                    ch, nv = False, v                  # un clic solo no salta al punto donde se hizo
            if imgui.is_item_deactivated():
                if not st["movido"]:
                    self._escribir_valor = clave
                self._clic_valor = None
        if imgui.is_item_hovered() and not imgui.is_item_active():
            imgui.set_mouse_cursor(imgui.MouseCursor_.resize_ew)
        return ch, nv

    def _widget(self, n, p):
        v = n.vals.get(p.name)
        if p.name in n.anims and p.kind in animacion.TIPOS:
            v = n.p(p.name)          # mostrar el valor animado (el control queda en gris)
        expr = n.exprs.get(p.name)
        ch, nv = False, v
        k = p.kind
        lab = p.label
        if k == "button":
            if imgui.button(lab, ImVec2(-1, 0)):
                self.graph.pulsar(n, p.name)
            return
        if k == "rampa":
            ch, nv = self.widget_rampa(n, p, v)
            if ch:
                n.vals[p.name] = nv
                n.on_param_change(p.name)
                self.graph.dirty = True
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
            if k in ("float", "int"):
                ch, nv = self.deslizador(f"{n.id}:{p.name}", k, lab, v, p.lo, p.hi)
            elif k == "bool":
                ch, nv = imgui.checkbox(lab, bool(v))
            elif k == "menu":
                idx = p.options.index(v) if v in p.options else 0
                ch, i = imgui.combo(lab, idx, p.option_labels)
                nv = p.options[i]
            elif k == "str":
                ch, nv = imgui.input_text(lab, str(v or ""))
            elif k == "file":
                imgui.set_next_item_width(w * 0.62 - 34 * self.scale)
                ch, nv = imgui.input_text(f"##f", str(v or ""))
                imgui.same_line()
                if imgui.button("..."):
                    filtros = ["Files", " ".join(p.filetypes) or "*"] + ["All", "*"]
                    r = (self.dialogo_guardar(lab, str(v or ""), filtros) if getattr(p, "save", False)
                         else self.dialogo_abrir(lab, filtros))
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
            elif k == "wh":
                ch, nv = imgui.input_int2(lab, [int(v[0]), int(v[1])])
                nv = [max(1, min(16384, int(x))) for x in nv]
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
