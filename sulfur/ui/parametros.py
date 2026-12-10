"""SULFUR - Right panel: viewer and parameter widgets (with expressions and links)."""
from imgui_bundle import imgui
from ..engine.core import FAMILIA_COLOR, TOP, VAL
from .comun import ACENTO, ImVec2, ImVec4, col4


class ParametrosMixin:
    # ------------------------------------------------------------- panel derecho
    def panel(self):
        g = self.graph
        node = self.viewer_lock if self.viewer_lock in g.nodes.values() else None
        if node is None:
            sel = self.selected if self.selected in g.nodes.values() else None
            node = sel if (sel is not None and sel.OUT == TOP) else None
        tex = node.output_tex() if node is not None else g.out_tex()
        nombre = node.name if node is not None else "out"
        w, h = tex.size if tex is not None else g.res
        fmt = {"f1": "8-bit", "f2": "16f", "f4": "32f"}.get(getattr(tex, "dtype", ""), "")
        imgui.text_colored(ImVec4(*ACENTO), "VIEWER")
        imgui.same_line()
        imgui.text_disabled(f"{nombre}  {w}x{h} {fmt}")
        if self.viewer_lock is not None:
            imgui.same_line()
            if imgui.small_button("unpin"):
                self.viewer_lock = None
        aw = imgui.get_content_region_avail().x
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
        apagado = False
        if p.enable_if:
            otro, permitidos = p.enable_if
            apagado = n.vals.get(otro) not in permitidos and otro not in n.exprs
        if apagado:
            imgui.begin_disabled()
        self._widget(n, p)
        if apagado:
            imgui.end_disabled()
        if p.name == "res" and hasattr(n, "out_size"):
            w, h = n.out_size()
            imgui.text_disabled(f"Current output: {w} x {h}")
        imgui.pop_id()

    def _widget(self, n, p):
        v = n.vals.get(p.name)
        expr = n.exprs.get(p.name)
        ch, nv = False, v
        k = p.kind
        lab = p.label
        if k == "button":
            if imgui.button(lab, ImVec2(-1, 0)):
                n.on_button(p.name)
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
                ch, i = imgui.combo(lab, idx, p.option_labels)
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
