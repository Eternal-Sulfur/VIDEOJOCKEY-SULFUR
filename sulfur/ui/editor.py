"""SULFUR - Node editor canvas: nodes, pins, wires, selection, copy/paste and context menus.

Popups are drawn OUTSIDE ed.begin/ed.end (see disparadores_menus / ventanas_editor); inside the
canvas they would be drawn with the canvas zoom."""
import json, os, time
from imgui_bundle import imgui_node_editor as ed, imgui
from ..engine.core import CAM, DAT, GEO, LUZ, PRT, TOP, VAL, acepta
from .comun import ACENTO, ImVec2, ImVec4, col4, pin_in, pin_out

# node families in TouchDesigner's hues (TOP violet, CHOP green, DAT pink, 3D blue), pushed to neon
# SULFUR's own family colors (not TD's): an old-terminal set that sits on the green phosphor theme.
# Images are the theme's phosphor green, values amber (amber monitors), data ice-white text, 3D hologram cyan,
# particles ember, light sulfur yellow.
COLOR_NODO = {TOP: (0.0, 1.0, 0.255), VAL: (1.0, 0.69, 0.0), DAT: (0.72, 0.88, 1.0), GEO: (0.0, 0.84, 1.0),
              PRT: (1.0, 0.34, 0.12), CAM: (0.42, 1.0, 0.95), LUZ: (1.0, 0.94, 0.42)}


def color_familia(tipo):
    if isinstance(tipo, tuple):
        tipo = tipo[0]
    return COLOR_NODO.get(tipo, (0.8, 0.8, 0.8))


def u32(c, a=1.0):
    return imgui.get_color_u32(ImVec4(c[0], c[1], c[2], a))


class EditorMixin:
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

    # --- arrastrar archivos a la ventana -------------------------------------------------------
    def soltar_archivos(self):
        """Archivos soltados en la ventana: un .sulfur agrega su red de nodos (ya conectada) donde se
        soltó; un video o imagen crea un Movie File In, o se carga en el Movie File In de debajo; un modelo 3D
        crea un Model, o se carga en el Model de debajo."""
        from ..nodes.tops.video import IMAGENES, VIDEOS
        from ..nodes.scene3d.malla3d import FORMATOS
        MODELOS_3D = {f[1:] for f in FORMATOS}
        medios = set(IMAGENES) | {v[1:] for v in VIDEOS}
        soltados, self._soltados = self._soltados, []
        g = self.graph
        for i, (ruta, x, y) in enumerate(soltados):
            pos = ed.screen_to_canvas(ImVec2(float(x), float(y)))
            pos = (pos.x + 30 * i, pos.y + 30 * i)
            ext = os.path.splitext(ruta)[1].lower()
            if ext == ".sulfur":
                self.importar_red(ruta, pos)
            elif ext in medios:
                debajo = self._nodo_en(pos) if len(soltados) == 1 else None
                if debajo is not None and debajo.TYPE == "top.video":
                    debajo.vals["archivo"] = ruta
                    debajo.on_param_change("archivo")
                    self.aviso(f"{debajo.name}: {os.path.basename(ruta)}")
                else:
                    n = g.add("top.video", pos=pos)
                    n.vals["archivo"] = ruta
                    self.pend_pos[n.id] = n.pos
                    self._seleccionar = [n.id]
                    self.aviso(f"New Movie File In: {os.path.basename(ruta)}")
            elif ext in MODELOS_3D:
                debajo = self._nodo_en(pos) if len(soltados) == 1 else None
                if debajo is not None and debajo.TYPE == "geo.modelo":
                    debajo.vals["archivo"] = ruta
                    debajo.on_param_change("archivo")
                    self.aviso(f"{debajo.name}: {os.path.basename(ruta)}")
                else:
                    n = g.add("geo.modelo", pos=pos)
                    n.vals["archivo"] = ruta
                    self.pend_pos[n.id] = n.pos
                    self._seleccionar = [n.id]
                    self.aviso(f"New Model: {os.path.basename(ruta)}")
            else:
                self.aviso(f"Can't use {os.path.basename(ruta)} (drop a .sulfur, a video, an image or a 3D model)")
            g.dirty = True

    def _nodo_en(self, pos):
        for n in self.graph.nodes.values():
            p = ed.get_node_position(ed.NodeId(n.id)); s = ed.get_node_size(ed.NodeId(n.id))
            if p.x <= pos[0] <= p.x + s.x and p.y <= pos[1] <= p.y + s.y:
                return n
        return None

    def importar_red(self, ruta, pos=None):
        """Agrega los nodos de un .sulfur al proyecto abierto (sin cerrar nada), con sus conexiones."""
        try:
            with open(ruta, encoding="utf-8") as f:
                d = json.load(f)
            datos = d["nodes"]
        except Exception as ex:
            self.aviso(f"Could not read {os.path.basename(ruta)}: {ex}")
            return
        self.pegar(datos, pos)
        self.aviso(f"Imported {len(datos)} node(s) from {os.path.basename(ruta)}")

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
            nombre = d.get("name")       # se conserva el nombre si está libre (al importar una red)
            nombre = nombre if nombre and self.graph.find(nombre) is None else None
            n = self.graph.add(d["type"], nombre, pos=(pos[0] + d["pos"][0] - x0, pos[1] + d["pos"][1] - y0))
            for k, v in d["params"].items():
                if k in n.vals:
                    n.vals[k] = json.loads(json.dumps(v))
            n.exprs = dict(d.get("exprs", {}))
            n.anims = json.loads(json.dumps(d.get("anims", {})))
            mapa[d["id"]] = n
            self.pend_pos[n.id] = n.pos
        for d in datos:
            n = mapa[d["id"]]
            self.graph.set_inputs(n, [mapa.get(sid) for sid in d["inputs"]])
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
                if sid is not None and sid not in ids and sid in self.graph.nodes:
                    src = self.graph.nodes[sid]
                    if n.MULTI:
                        self.graph.connect(src, n, 0)
                    elif n.inputs[i] is None:
                        n.inputs[i] = src

    # ------------------------------------------------------------- editor de nodos
    def editor(self):
        g = self.graph
        io = imgui.get_io()
        ed.set_current_editor(self.ed)
        self.boton_navegar()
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
                    c = color_familia(src.OUT)
                    # el id del cable es el número de cable; llega al pin n.pin_of(i) (0 en una entrada múltiple)
                    ed.link(ed.LinkId(pin_in(n.id, i)), ed.PinId(pin_out(src.id)),
                            ed.PinId(pin_in(n.id, n.pin_of(i))), col4(c, 0.9), 2.2 * self.scale)
        self.dibujar_cable_pendiente()
        self.crear_enlaces()
        self.borrar()
        self.atajos_editor()
        self.disparadores_menus()
        for n in g.nodes.values():
            p = ed.get_node_position(ed.NodeId(n.id))
            n.pos = (p.x, p.y)
        ed.end()
        self._pin_hover = ed.get_hovered_pin().id()
        self._link_hover = ed.get_hovered_link().id()
        wp, wsz = imgui.get_window_pos(), imgui.get_window_size()
        self.lineas_crt(wp.x, wp.y, wp.x + wsz.x, wp.y + wsz.y, 0.035)
        editor_hover = imgui.is_window_hovered(imgui.HoveredFlags_.child_windows |
                                               imgui.HoveredFlags_.allow_when_blocked_by_active_item)
        self._sobre_objeto = bool(ed.get_hovered_node().id() or ed.get_hovered_pin().id())
        if self._soltados:
            self.soltar_archivos()
        self.cables_click(editor_hover)
        # selección
        sel = ed.get_selected_nodes()
        if getattr(self, "_seleccionar", None) is not None:      # [] = deselect all (e.g. an FX was clicked)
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

    # --- nodes: TouchDesigner's tile (viewer inside, icon strip on the left, input/output tabs on the edges,
    # name bar underneath) in a darker, neon "cyber" finish --------------------------------------------
    def dibujar_pin(self, pid, kind, tipo, linked, x, y, w, h):
        """A connector tab at (x, y, w, h) in screen space. The pin's hit area is a few pixels bigger than the
        tab, and wires attach to its outer edge (left for inputs, right for outputs)."""
        s = self.scale
        m = 4 * s
        imgui.set_cursor_screen_pos(ImVec2(x - m, y - m))
        ed.begin_pin(ed.PinId(pid), kind)
        ex = x if kind == ed.PinKind.input else x + w
        ed.pin_pivot_rect(ImVec2(ex, y + h * 0.5), ImVec2(ex, y + h * 0.5))
        ed.pin_rect(ImVec2(x - m, y - m), ImVec2(x + w + m, y + h + m))
        imgui.dummy(ImVec2(w + 2 * m, h + 2 * m))
        ed.end_pin()
        self.pin_pos[pid] = ImVec2(ex, y + h * 0.5)
        c = color_familia(tipo)
        dl = imgui.get_window_draw_list()
        caliente = (self.wire is not None and self.wire["pid"] == pid) or getattr(self, "_pin_hover", 0) == pid
        a, b = ImVec2(x, y), ImVec2(x + w, y + h)
        dl.add_rect(ImVec2(x - 1.5 * s, y - 1.5 * s), ImVec2(x + w + 1.5 * s, y + h + 1.5 * s),
                    u32(c, 0.35 if caliente else 0.16), 0.0, 2.0 * s)          # glow
        dl.add_rect_filled(a, b, u32(c, 0.95) if (linked or caliente) else u32((0.02, 0.03, 0.04), 1.0))
        dl.add_rect(a, b, u32(c, 1.0), 0.0, 1.2 * s)

    def dibujar_nodo(self, n, W):
        g = self.graph
        s = self.scale
        ed.begin_node(ed.NodeId(n.id))
        imgui.push_id(n.id)
        c = color_familia(n.OUT)
        TW, LS, RS, pad = W, 13 * s, 8 * s, 3 * s
        filas = self.filas_ranura(n) if n.MULTI else []
        k_in = len(filas) if n.MULTI else len(n.INPUTS)
        TH = max(84 * s, k_in * 13 * s + 12 * s)
        NB, gap = 15 * s, 3 * s
        _p = imgui.get_cursor_screen_pos()
        x0, y0 = _p.x, _p.y
        imgui.dummy(ImVec2(TW, TH + gap + NB))                 # the node's whole size
        dl = imgui.get_window_draw_list()
        x1, y1 = x0 + TW, y0 + TH
        # ---- body: dark plate with a cut corner, neon edge and a faint glow
        ch = 8 * s
        forma = [ImVec2(x0, y0), ImVec2(x1 - ch, y0), ImVec2(x1, y0 + ch), ImVec2(x1, y1), ImVec2(x0, y1)]
        dl.add_convex_poly_filled(forma, u32((0.030, 0.036, 0.046), 0.97))
        dl.add_polyline(forma, u32(c, 0.14), 4.0 * s, imgui.ImDrawFlags_.closed)
        dl.add_polyline(forma, u32(c, 0.65), 1.1 * s, imgui.ImDrawFlags_.closed)
        # ---- left strip (icons) and right strip (output)
        dl.add_rect_filled(ImVec2(x0, y0), ImVec2(x0 + LS, y1), u32(c, 0.16))
        dl.add_line(ImVec2(x0 + LS, y0), ImVec2(x0 + LS, y1), u32(c, 0.45), 1.0 * s)
        dl.add_line(ImVec2(x1 - RS, y0 + ch), ImVec2(x1 - RS, y1), u32(c, 0.25), 1.0 * s)
        # ---- viewer
        vx0, vy0, vx1, vy1 = x0 + LS + pad, y0 + pad, x1 - RS - pad, y1 - pad
        dl.add_rect_filled(ImVec2(vx0, vy0), ImVec2(vx1, vy1), u32((0.0, 0.0, 0.0), 1.0))
        self.vista_nodo(n, dl, vx0, vy0, vx1, vy1, c)
        L = 6 * s                                              # HUD corners
        for (cx, cy, sx, sy) in ((vx0, vy0, 1, 1), (vx1, vy0, -1, 1), (vx0, vy1, 1, -1), (vx1, vy1, -1, -1)):
            dl.add_line(ImVec2(cx, cy), ImVec2(cx + sx * L, cy), u32(c, 0.9), 1.2 * s)
            dl.add_line(ImVec2(cx, cy), ImVec2(cx, cy + sy * L), u32(c, 0.9), 1.2 * s)
        y = vy0 + 2 * s                                        # scanlines on the viewer
        while y < vy1:
            dl.add_line(ImVec2(vx0, y), ImVec2(vx1, y), u32((0.0, 0.0, 0.0), 0.22), 1.0)
            y += 3 * s
        self.iconos_nodo(n, dl, x0, y0, LS, c)
        # ---- inputs: tabs straddling the left edge (one tall slot for a multi-wire input, like TD)
        tw, th, paso = 6 * s, 9 * s, 13 * s
        yc = y0 + TH * 0.5 - (k_in - 1) * paso * 0.5
        if n.MULTI:
            tipo = n.INPUTS[0][1]
            ya, yb = yc - th * 0.5 - 2 * s, yc + (k_in - 1) * paso + th * 0.5 + 2 * s
            dl.add_rect_filled(ImVec2(x0 - tw * 0.5 - 2 * s, ya), ImVec2(x0 + tw * 0.5 + 2 * s, yb),
                               u32(color_familia(tipo), 0.10))
            dl.add_rect(ImVec2(x0 - tw * 0.5 - 2 * s, ya), ImVec2(x0 + tw * 0.5 + 2 * s, yb),
                        u32(color_familia(tipo), 0.8), 0.0, 1.2 * s)
            for kk, texto in enumerate(filas):
                pid = pin_in(n.id, kk)
                self.dibujar_pin(pid, ed.PinKind.input, tipo, kk < len(n.inputs),
                                 x0 - tw * 0.5, yc + kk * paso - th * 0.5, tw, th)
                self._ayuda_pin(pid, texto)
        else:
            for i, (lab, tipo) in enumerate(n.INPUTS):
                pid = pin_in(n.id, i)
                self.dibujar_pin(pid, ed.PinKind.input, tipo, n.inputs[i] is not None,
                                 x0 - tw * 0.5, yc + i * paso - th * 0.5, tw, th)
                self._ayuda_pin(pid, self.texto_entrada(n, i))
        # ---- output tab on the right edge
        conectada = any(src is n for m in g.nodes.values() for src in m.inputs)
        self.dibujar_pin(pin_out(n.id), ed.PinKind.output, n.OUT, conectada, x1 - tw * 0.5, y0 + TH * 0.5 - th * 0.5,
                         tw, th)
        # ---- name bar underneath: the name, the Display flag (pin to the main viewer) and the FX tag
        ny0, ny1 = y1 + gap, y1 + gap + NB
        bw = NB
        nx1 = x1 - (bw + 2 * s if n.OUT == TOP else 0)
        dl.add_rect_filled(ImVec2(x0, ny0), ImVec2(nx1, ny1), u32((0.02, 0.025, 0.032), 0.97))
        dl.add_line(ImVec2(x0, ny1), ImVec2(nx1, ny1), u32(c, 0.85), 1.4 * s)
        dl.add_rect_filled(ImVec2(x0, ny0), ImVec2(x0 + 2 * s, ny1), u32(c, 0.9))
        fh = imgui.get_font_size()
        dl.push_clip_rect(ImVec2(x0, ny0), ImVec2(nx1 - 2 * s, ny1), True)
        dl.add_text(ImVec2(x0 + 5 * s, ny0 + (NB - fh) * 0.5), u32((0.88, 0.97, 0.92), 1.0), n.name)
        dl.pop_clip_rect()
        if n.OUT == TOP:
            self.boton_visor(n, nx1 + 2 * s, ny0, bw)
        imgui.pop_id()
        ed.end_node()

    def _ayuda_pin(self, pid, texto):
        if getattr(self, "_pin_hover", 0) == pid and texto:
            ed.suspend()
            imgui.set_tooltip(texto)
            ed.resume()

    def vista_nodo(self, n, dl, x0, y0, x1, y1, c):
        """What a node shows inside its tile: the image (letterboxed like TD), bars for the channels, text."""
        g = self.graph
        s = self.scale
        f = imgui.get_font()
        chico = imgui.get_font_size() * 0.78
        w, h = x1 - x0, y1 - y0
        tenue = u32((0.55, 0.75, 0.65), 0.85)
        if n.OUT == TOP:
            tex = g.tex_de(n)
            if tex is not None:
                tw, th = tex.size
                k = min(w / max(tw, 1), h / max(th, 1))
                iw, ih = tw * k, th * k
                ix, iy = x0 + (w - iw) * 0.5, y0 + (h - ih) * 0.5
                dl.add_image(imgui.ImTextureRef(tex.glo), ImVec2(ix, iy), ImVec2(ix + iw, iy + ih),
                             ImVec2(0, 1), ImVec2(1, 0))
                info = f"{tw}x{th}"
            else:
                info = ""
            n._ms_vis = getattr(n, "_ms_vis", 0.0) * 0.9 + n.cook_ms * 0.1     # smoothed, with hysteresis
            if n._ms_vis > 2.5 or (n._ms_vis > 1.5 and getattr(n, "_ms_ver", False)):
                n._ms_ver = True
                info += f"  {n._ms_vis:.1f}ms"
            else:
                n._ms_ver = False
            if info:
                tz = imgui.calc_text_size(info).x * 0.78
                dl.add_rect_filled(ImVec2(x0, y1 - chico - 2 * s), ImVec2(x0 + tz + 4 * s, y1), u32((0, 0, 0), 0.65))
                dl.add_text(f, chico, ImVec2(x0 + 2 * s, y1 - chico - 1 * s), u32(c, 0.95), info)
        elif n.OUT == VAL:
            nombres = n.channel_names()
            vals = list(n.channels())[:5]
            fila = h / max(len(vals), 1)
            for k, (nom, v) in enumerate(zip(nombres, vals)):
                yy = y0 + k * fila
                bx0, bx1 = x0 + w * 0.42, x1 - 2 * s
                by0, by1 = yy + fila * 0.28, yy + fila * 0.72
                dl.add_rect_filled(ImVec2(bx0, by0), ImVec2(bx1, by1), u32(c, 0.10))
                vv = max(-1.0, min(1.0, float(v)))
                if vv >= 0:
                    dl.add_rect_filled(ImVec2(bx0, by0), ImVec2(bx0 + (bx1 - bx0) * vv, by1), u32(c, 0.85))
                else:
                    dl.add_rect_filled(ImVec2(bx0 + (bx1 - bx0) * (1 + vv), by0), ImVec2(bx1, by1), u32(c, 0.45))
                dl.add_text(f, chico, ImVec2(x0 + 2 * s, yy + (fila - chico) * 0.5), tenue, f"{nom[:6]} {v:.2f}")
        else:
            if n.OUT == GEO:
                m = getattr(n, "mesh", None)
                infof = getattr(n, "texto_info", None)
                lineas = [infof() if infof else (f"{len(m.vertices)} vertices" if m is not None else "no mesh")]
            elif n.OUT == PRT:
                lineas = [f"{getattr(n, 'n', 0):,} particles"]
            elif n.OUT == DAT:
                lineas = [t[:28] for t in n.text().splitlines()[:5]] or ["(empty)"]
            else:
                lineas = []
            dl.push_clip_rect(ImVec2(x0, y0), ImVec2(x1, y1), True)
            yy = y0 + 2 * s + chico * 1.4
            for t in lineas:
                dl.add_text(f, chico, ImVec2(x0 + 3 * s, yy), tenue, t)
                yy += chico * 1.25
            dl.pop_clip_rect()
        # the node's type, small, in the corner (TD names say it; ours often don't)
        tipo = n.LABEL.split(" (")[0]
        tz = imgui.calc_text_size(tipo).x * 0.78
        dl.add_rect_filled(ImVec2(x0, y0), ImVec2(x0 + tz + 6 * s, y0 + chico + 3 * s), u32((0, 0, 0), 0.6))
        dl.add_text(f, chico, ImVec2(x0 + 3 * s, y0 + 1.5 * s), u32(c, 0.9), tipo)

    def iconos_nodo(self, n, dl, x0, y0, LS, c):
        """The icon strip on the left: help, Send to Master FX (images) and the error mark."""
        s = self.scale
        lado = LS - 3 * s
        x = x0 + 1.5 * s
        y = y0 + 3 * s
        f = imgui.get_font()
        chico = imgui.get_font_size() * 0.72
        iconos = [("?", "help")]
        if n.OUT == TOP:
            iconos.append(("fx", "fx"))
        if n.TYPE == "top.salida":
            iconos.append(("", "pantalla"))
        if n.error:
            iconos.append(("!", "error"))
        for glifo, clave in iconos:
            imgui.set_cursor_screen_pos(ImVec2(x, y))
            pulsado = imgui.invisible_button(f"##ic_{clave}", ImVec2(lado, lado))
            hov = imgui.is_item_hovered()
            activo = (self.graph.out_pantalla() is n if clave == "pantalla" else
                      clave == "fx" and self.graph.fx and self.graph.fuente_fx() is n)
            col = (1.0, 0.35, 0.3) if clave == "error" else (0.3, 0.9, 1.0) if clave == "pantalla" and activo else ((1.0, 0.85, 0.15) if activo else c)
            dl.add_rect_filled(ImVec2(x, y), ImVec2(x + lado, y + lado), u32(col, 0.85 if (hov or activo) else 0.22))
            dl.add_rect(ImVec2(x, y), ImVec2(x + lado, y + lado), u32(col, 0.9), 0.0, 1.0 * s)
            tz = imgui.calc_text_size(glifo).x * 0.72
            dl.add_text(f, chico, ImVec2(x + (lado - tz) * 0.5, y + (lado - chico) * 0.5),
                        u32((0, 0, 0), 1.0) if (hov or activo) else u32(col, 1.0), glifo)
            if clave == "pantalla":                            # a little screen on its stand
                tinta = u32((0, 0, 0), 1.0) if (hov or activo) else u32(col, 1.0)
                dl.add_rect(ImVec2(x + lado * 0.18, y + lado * 0.22), ImVec2(x + lado * 0.82, y + lado * 0.64), tinta, 0.0, 1.0 * s)
                dl.add_line(ImVec2(x + lado * 0.32, y + lado * 0.80), ImVec2(x + lado * 0.68, y + lado * 0.80), tinta, 1.0 * s)
            if hov:
                ed.suspend()
                if clave == "help":
                    imgui.set_tooltip(f"{n.LABEL}\n{getattr(n, 'HELP', '')}")
                elif clave == "fx":
                    imgui.set_tooltip("Master FX processes this node's output" if activo else
                                      "Send to Master FX (the effects bar processes this node)")
                elif clave == "pantalla":
                    imgui.set_tooltip("This Out is the one on the screen" if activo else "Put this Out on the screen")
                else:
                    imgui.set_tooltip(n.error)
                ed.resume()
            if pulsado and clave == "fx":
                self.fuente_fx_a(None if activo else n)
            elif pulsado and clave == "pantalla":
                self.poner_en_pantalla(n)
            y += lado + 2 * s

    @staticmethod
    def texto_entrada(n, i):
        lab = n.INPUTS[i][0]
        src = n.inputs[i]
        return lab if src is None else f"{lab}: {src.name}"

    @staticmethod
    def filas_ranura(n):
        """Rows of the multi-wire input: one per wire and an empty one at the end to drop more."""
        filas = [f"{k}: {s.name}" for k, s in enumerate(n.inputs)]
        if len(n.inputs) < n.MAX_CABLES:
            filas.append(f"{n.INPUTS[0][0]}: drop wires here" if not n.inputs else "+ drop more wires")
        return filas

    def boton_visor(self, n, x, y, lado):
        """TD's Display flag, as a round button in the name bar: pins the node to the main viewer."""
        imgui.set_cursor_screen_pos(ImVec2(x, y))
        fijo = self.viewer_lock is n
        if imgui.invisible_button("##visor", ImVec2(lado, lado)):
            self.viewer_lock = None if fijo else n
            fijo = not fijo
        hov = imgui.is_item_hovered()
        dl = imgui.get_window_draw_list()
        s = self.scale
        dl.add_rect_filled(ImVec2(x, y), ImVec2(x + lado, y + lado), u32((0.02, 0.025, 0.032), 0.97))
        cen = ImVec2(x + lado * 0.5, y + lado * 0.5)
        col = (0.35, 0.75, 1.0)
        dl.add_circle(cen, lado * 0.32, u32(col, 1.0 if (fijo or hov) else 0.55), 0, 1.3 * s)
        if fijo:
            dl.add_circle_filled(cen, lado * 0.2, u32(col, 1.0))
        if hov:
            ed.suspend()
            imgui.set_tooltip("Shown in the main viewer (pinned). Click to unpin." if fijo else
                              "Display: pin to the main viewer (it stays there when you select other nodes)")
            ed.resume()

    def boton_navegar(self):
        """El editor desplaza la vista con el mismo botón con el que arrastra nodos (izquierdo) y le da
        prioridad a desplazar. Por eso, antes de cada clic, se decide: sobre un nodo o un conector el
        izquierdo arrastra el nodo o saca un cable (la vista se mueve con la rueda/botón del medio);
        sobre el fondo el izquierdo desplaza la vista. No se cambia mientras el botón está apretado."""
        if imgui.is_mouse_down(0):
            return
        ed.get_config().navigate_button_index = 2 if getattr(self, "_sobre_objeto", False) else 0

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
        if not acepta(pb[0].input_spec(pb[2])[1], pa[0].OUT):
            self.aviso(f"Incompatible types: {pa[0].OUT} does not fit '{pb[0].input_spec(pb[2])[0]}'")
            return False
        return self.graph.connect(pa[0], pb[0], pb[2])

    # --- cables: clic izquierdo en un conector (arrastrar y soltar, o clic y luego clic) ----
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
        """Como en TouchDesigner. Arrastrar desde un conector con el izquierdo y soltar lo maneja el
        editor (crear_enlaces). Un clic izquierdo sin arrastrar en un conector inicia un cable que
        sigue al ratón; el siguiente clic izquierdo (sobre un conector, un nodo o el fondo) lo termina.
        Clic en una entrada conectada levanta ese cable. Clic derecho o Esc lo cancelan."""
        if not hover or imgui.is_popup_open("", imgui.PopupFlags_.any_popup_id):
            return
        hp = ed.get_hovered_pin().id()
        hn = ed.get_hovered_node().id()
        izq = imgui.is_mouse_clicked(0)
        if self.wire is None:
            if izq:
                self._pin_apretado = hp or None
            soltado = imgui.is_mouse_released(0)
            corto = imgui.get_mouse_drag_delta(0, 0.0)
            corto = abs(corto.x) + abs(corto.y) < 6
            if soltado and hp and hp == getattr(self, "_pin_apretado", None) and corto:
                self._pin_apretado = None
                pp = self._pin(hp)
                if pp is None:
                    return
                node, kind, idx = pp
                if kind == "in" and node.inp(idx) is not None:
                    src = node.inputs[idx]
                    self.graph.disconnect(node, idx)
                    self.wire = {"node": src, "kind": "out", "idx": None, "pid": pin_out(src.id)}
                else:
                    self.wire = {"node": node, "kind": kind, "idx": idx, "pid": hp}
                self._cable_t = time.time()
            return
        if imgui.is_mouse_clicked(1):
            self.wire = None
            self._cable_t = time.time()
            self._tragar_der = True
            return
        if not izq:
            return
        w = self.wire
        self.wire = None
        self._pin_apretado = None
        self._cable_t = time.time()
        origen = (w["node"], w["kind"], w["idx"])
        hl = ed.get_hovered_link().id()
        if not hp and hl and self.soltar_sobre_cable(origen, hl):
            return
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

    def soltar_sobre_cable(self, origen, lid):
        """A wire dropped on another wire takes its place, like in TD: from an output, the new source replaces
        the old one on that input; from an input, that input gets the wire's source."""
        dst = self._pin(lid)
        if dst is None or dst[1] != "in":
            return False
        nodo, _, idx = dst
        if idx >= len(nodo.inputs):
            return False
        if origen[1] == "out":
            src = origen[0]
            if src is nodo or not acepta(nodo.input_spec(idx)[1], src.OUT):
                self.aviso(f"Incompatible types: {src.OUT} does not fit '{nodo.input_spec(idx)[0]}'")
                return True
            if nodo.MULTI:
                nodo.inputs[idx] = src            # replace that wire, keep its place in the order
                self.graph.version += 1
                self.graph.dirty = True
            else:
                self.graph.connect(src, nodo, idx)
            self.aviso(f"{src.name} -> {nodo.name} (replaced {nodo.name}'s wire)")
            return True
        src = nodo.inputs[idx]
        if src is not None:
            self.conectar_pines((src, "out", None), origen)
        return True

    def crear_enlaces(self):
        # A dragged wire released over another wire: imgui-node-editor reports nothing while the mouse is over
        # a link (no new link, no new node) and hides link hovering while a wire is being dragged, so the drop
        # is remembered here and resolved on the next frames, once the editor reports the link under the mouse.
        desde = getattr(self, "_cable_desde", None)
        if desde and imgui.is_mouse_released(0):
            self._cable_desde = None
            self._soltar_pend = [desde, 3]
        elif not imgui.is_mouse_down(0):
            self._cable_desde = None
        pend = getattr(self, "_soltar_pend", None)
        if pend and not imgui.is_mouse_released(0):
            pend[1] -= 1
            hl = ed.get_hovered_link().id()
            if hl and not ed.get_hovered_pin().id() and not ed.get_hovered_node().id():
                self._soltar_pend = None
                pp = self._pin(pend[0])
                if pp:
                    self.soltar_sobre_cable(pp, hl)
                    self._cable_t = time.time()
            elif pend[1] <= 0 or imgui.is_mouse_down(0):
                self._soltar_pend = None
        if ed.begin_create(ImVec4(*ACENTO), 2.0):
            a, b = ed.PinId(), ed.PinId()
            if ed.query_new_link(a, b):
                self._cable_desde = None
                pa, pb = self._pin(a.id()), self._pin(b.id())
                if pa and pb:
                    if pa[1] == "in":
                        pa, pb = pb, pa
                    ok = pa[1] == "out" and pb[1] == "in" and pa[0] is not pb[0]
                    if ok:
                        ok = acepta(pb[0].input_spec(pb[2])[1], pa[0].OUT)
                    if not ok:
                        ed.reject_new_item(ImVec4(1, 0.3, 0.3, 1), 2.0)
                    elif ed.accept_new_item():
                        self.graph.connect(pa[0], pb[0], pb[2])
            p = ed.PinId()
            if ed.query_new_node(p):
                self._cable_desde = p.id()
                if ed.accept_new_item():
                    pp = self._pin(p.id())
                    hn = ed.get_hovered_node().id()
                    self._cable_desde = self._soltar_pend = None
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

    def disparadores_menus(self):
        """Se llama dentro del lienzo: detecta qué menú abrir (los menús se dibujan fuera)."""
        io = imgui.get_io()
        reciente = time.time() - getattr(self, "_cable_t", 0) < 0.4
        hover = imgui.is_window_hovered(imgui.HoveredFlags_.child_windows |
                                        imgui.HoveredFlags_.allow_when_blocked_by_active_item)
        # tras cancelar un cable con clic derecho, el editor avisa del menú un cuadro DESPUÉS de soltar:
        # se ignoran los menús hasta 2 cuadros después de soltar el botón
        if self._tragar_der is True and not imgui.is_mouse_down(1) and not imgui.is_mouse_released(1):
            self._tragar_der = 2
        elif self._tragar_der is not True and self._tragar_der:
            self._tragar_der -= 1
        if self.wire is None and not reciente and not self._tragar_der:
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
                if n.TYPE == "top.salida":
                    if imgui.menu_item_simple("Put on the screen", "", self.graph.out_pantalla() is n):
                        self.poner_en_pantalla(n)
                    if imgui.menu_item_simple("Export this Out...", "", False, self.export is None and self.grab is None):
                        self.abrir_exportar(n)
                    imgui.separator()
                if n.OUT == TOP and imgui.menu_item_simple("Save image..."):
                    self.guardar_imagen(n)
                if imgui.menu_item_simple("Pin to viewer"):
                    self.viewer_lock = n
                if n.OUT == TOP:
                    aqui = self.graph.fuente_fx() is n
                    if imgui.menu_item_simple("Send to Master FX", "", aqui):
                        self.fuente_fx_a(n)
                if imgui.menu_item_simple("Duplicate", "Ctrl+D"):
                    self.duplicar([n])
                if imgui.menu_item_simple("Copy", "Ctrl+C"):
                    self.copiar([n])
                if imgui.menu_item_simple("Disconnect inputs"):
                    self.graph.set_inputs(n, [])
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
