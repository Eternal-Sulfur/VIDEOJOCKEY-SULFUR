"""SULFUR - Node editor canvas: nodes, pins, wires, selection, copy/paste and context menus.

Popups are drawn OUTSIDE ed.begin/ed.end (see disparadores_menus / ventanas_editor); inside the
canvas they would be drawn with the canvas zoom."""
import json, os, time
from imgui_bundle import imgui_node_editor as ed, imgui
from ..engine.core import DAT, FAMILIA_COLOR, GEO, PRT, TOP, VAL, acepta
from .comun import ACENTO, ImVec2, ImVec4, col4, pin_in, pin_out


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
        soltó; un video o imagen crea un Movie File In, o se carga en el Movie File In de debajo."""
        from ..nodes.tops.video import IMAGENES, VIDEOS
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
            else:
                self.aviso(f"Can't use {os.path.basename(ruta)} (drop a .sulfur, a video or an image)")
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
                    c = FAMILIA_COLOR.get(src.OUT, (1, 1, 1))
                    # el id del cable es el número de cable; llega al pin n.pin_of(i) (0 en una entrada múltiple)
                    ed.link(ed.LinkId(pin_in(n.id, i)), ed.PinId(pin_out(src.id)),
                            ed.PinId(pin_in(n.id, n.pin_of(i))), col4(c, 0.85), 2.0)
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

    def dibujar_pin(self, pid, kind, tipo, linked, circulo=True):
        ed.begin_pin(ed.PinId(pid), kind)
        ed.pin_pivot_alignment(ImVec2(0.5, 0.5))
        ed.pin_pivot_size(ImVec2(0, 0))
        r = 5 * self.scale
        m = 3 * self.scale          # margen extra: zona para agarrar el conector más grande que el círculo
        tl = imgui.get_cursor_screen_pos()
        imgui.dummy(ImVec2(2 * (r + m), 2 * (r + m)))
        c = tipo[0] if isinstance(tipo, tuple) else tipo
        col = imgui.get_color_u32(col4(FAMILIA_COLOR.get(c, (1, 1, 1))))
        dl = imgui.get_window_draw_list()
        center = ImVec2(tl.x + r + m, tl.y + r + m)
        self.pin_pos[pid] = center
        resaltar = self.wire is not None and self.wire["pid"] == pid
        if circulo:                 # en una ranura múltiple el contorno lo dibuja la ranura
            dl.add_circle(center, r, col, 0, 2.0)
        if linked or resaltar:
            dl.add_circle_filled(center, r * (0.8 if resaltar else 0.55), col)
        ed.end_pin()

    def dibujar_nodo(self, n, W):
        g = self.graph
        ed.begin_node(ed.NodeId(n.id))
        imgui.push_id(n.id)
        # ancho real del nodo (título y entradas pueden ser más anchos que la vista previa); se calcula
        # aquí, del contenido, para que el conector de salida quede en el borde y no cambie de un cuadro a otro
        esp = imgui.get_style().item_spacing.x
        lado = 2 * 8 * self.scale            # ancho de un conector con su margen (ver dibujar_pin)
        bv = imgui.get_text_line_height()    # botón "ver en el visor principal" (como la bandera Display de TD)
        Wn = max(W, imgui.calc_text_size(n.name).x + esp + imgui.calc_text_size(n.LABEL.split(" (")[0]).x
                 + (esp + imgui.calc_text_size("(!)").x if n.error else 0) + (2 * esp + bv if n.OUT == TOP else 0))
        fx_aqui = n.OUT == TOP and bool(g.fx) and n is g.fuente_fx()       # the Master FX rack sits after it
        if fx_aqui:
            Wn += esp + imgui.calc_text_size("FX").x
        textos = self.filas_ranura(n) if n.MULTI else [self.texto_entrada(n, i) for i in range(len(n.INPUTS))]
        for t in textos:
            Wn = max(Wn, lado + esp + imgui.calc_text_size(t).x)
        imgui.dummy(ImVec2(Wn, 0))
        _p = imgui.get_cursor_screen_pos()
        x0, y0 = _p.x, _p.y
        c = FAMILIA_COLOR.get(n.OUT, (1, 1, 1))
        imgui.text_colored(col4(c), n.name)
        imgui.same_line()
        imgui.text_disabled(n.LABEL.split(" (")[0])
        if fx_aqui:
            imgui.same_line()
            imgui.text_colored(ImVec4(1.0, 0.85, 0.1, 1) if g.fx_salida() is not None else ImVec4(0.5, 0.5, 0.4, 1), "FX")
            if imgui.is_item_hovered():
                imgui.set_tooltip("The Master FX bar processes this node's output: everything wired after it\n"
                                  "(Out, projector, Export, Movie File Out) gets the effects.")
        if n.error:
            imgui.same_line()
            imgui.text_colored(ImVec4(1, 0.35, 0.3, 1), "(!)")
            if imgui.is_item_hovered():
                imgui.set_tooltip(n.error)
        if n.OUT == TOP:
            self.boton_visor(n, x0 + Wn - bv, y0, bv)
        if n.MULTI:
            self.dibujar_ranura(n)
        else:
            for i, (lab, tipo) in enumerate(n.INPUTS):
                self.dibujar_pin(pin_in(n.id, i), ed.PinKind.input, tipo, n.inputs[i] is not None)
                imgui.same_line()
                imgui.text_disabled(self.texto_entrada(n, i))
        # vista previa
        if n.OUT == TOP:
            tex = g.tex_de(n)
            w, h = tex.size if tex is not None else g.res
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
            info = getattr(n, "texto_info", None)     # a GEO without a mesh (Particle Sheet) says what it draws
            imgui.text_disabled(info() if info else f"{len(m.vertices)} vertices" if m is not None else "no mesh")
        elif n.OUT == PRT:
            imgui.text_disabled(f"{getattr(n, 'n', 0):,} particles")
        elif n.OUT == DAT:
            t = n.text().splitlines()
            imgui.text_disabled((t[0][:24] + "...") if t else "(empty)")
        else:
            imgui.text_disabled(n.LABEL)
        # Fila de abajo: tamaño, tiempo de cocción y conector de salida. El conector va en una posición
        # FIJA (esquina derecha): si dependiera del ancho del texto, temblaría cada cuadro con un video
        # (los ms cambian) y no se podría agarrar para sacar un cable.
        x0 = imgui.get_cursor_screen_pos().x
        info = ""
        if n.OUT == TOP:
            tx = g.tex_de(n)
            if tx is not None:
                info = f"{tx.size[0]}x{tx.size[1]}"
        # ms suavizado y con histéresis para que no parpadee
        n._ms_vis = getattr(n, "_ms_vis", 0.0) * 0.9 + n.cook_ms * 0.1
        if n._ms_vis > 2.5 or (n._ms_vis > 1.5 and getattr(n, "_ms_ver", False)):
            n._ms_ver = True
            info += f" {n._ms_vis:5.1f} ms"
        else:
            n._ms_ver = False
        cab = max(1, int((Wn - lado - 4) / max(1.0, imgui.calc_text_size("0").x)))
        imgui.text_disabled(info[:cab] if info else " ")
        imgui.same_line(0, 0)
        y = imgui.get_cursor_screen_pos().y
        imgui.set_cursor_screen_pos(ImVec2(x0 + Wn - lado, y - 3 * self.scale))
        self.dibujar_pin(pin_out(n.id), ed.PinKind.output, n.OUT,
                         any(src is n for m in g.nodes.values() for src in m.inputs))
        imgui.pop_id()
        ed.end_node()

    @staticmethod
    def texto_entrada(n, i):
        lab = n.INPUTS[i][0]
        src = n.inputs[i]
        return lab if src is None else f"{lab}: {src.name}"

    @staticmethod
    def filas_ranura(n):
        """Textos de la entrada múltiple: una fila por cable y una vacía al final para soltar más."""
        filas = [f"{k}: {s.name}" for k, s in enumerate(n.inputs)]
        if len(n.inputs) < n.MAX_CABLES:
            filas.append(f"{n.INPUTS[0][0]}: drop wires here" if not n.inputs else "+ drop more wires")
        return filas

    def dibujar_ranura(self, n):
        """Entrada múltiple como en TD: una ranura alargada con una fila (y un pin) por cable, más una
        fila vacía al final donde se sueltan cables nuevos. Así se ve que caben varios."""
        tipo = n.INPUTS[0][1]
        filas = self.filas_ranura(n)
        for k, texto in enumerate(filas):
            self.dibujar_pin(pin_in(n.id, k), ed.PinKind.input, tipo, k < len(n.inputs), circulo=False)
            imgui.same_line()
            if k < len(n.inputs):
                imgui.text(texto)
            else:
                imgui.text_disabled(texto)
        a = self.pin_pos[pin_in(n.id, 0)]
        b = self.pin_pos[pin_in(n.id, len(filas) - 1)]
        r = 5 * self.scale
        c = tipo[0] if isinstance(tipo, tuple) else tipo
        col = col4(FAMILIA_COLOR.get(c, (1, 1, 1)))
        dl = imgui.get_window_draw_list()
        p0, p1 = ImVec2(a.x - r - 1, a.y - r - 1), ImVec2(a.x + r + 1, b.y + r + 1)
        dl.add_rect_filled(p0, p1, imgui.get_color_u32(ImVec4(col.x, col.y, col.z, 0.12)), r + 1)
        dl.add_rect(p0, p1, imgui.get_color_u32(col), rounding=r + 1, thickness=2.0)

    def boton_visor(self, n, x, y, lado):
        """Cuadrito en la esquina del nodo: lo deja fijo en el visor principal (clic otra vez lo suelta)."""
        imgui.same_line()
        imgui.set_cursor_screen_pos(ImVec2(x, y))
        fijo = self.viewer_lock is n
        if imgui.invisible_button("##visor", ImVec2(lado, lado)):
            self.viewer_lock = None if fijo else n
            fijo = not fijo
        hov = imgui.is_item_hovered()
        dl = imgui.get_window_draw_list()
        a, b = ImVec2(x + 1, y + 1), ImVec2(x + lado - 1, y + lado - 1)
        col = imgui.get_color_u32(ImVec4(*ACENTO[:3], 1.0 if (fijo or hov) else 0.45))
        if fijo:
            dl.add_rect_filled(a, b, col, 2.0)
            dl.add_rect_filled(ImVec2(x + lado * 0.32, y + lado * 0.32), ImVec2(x + lado * 0.68, y + lado * 0.68),
                               imgui.get_color_u32(ImVec4(0, 0.06, 0.02, 1)), 1.0)
        else:
            dl.add_rect(a, b, col, 2.0, 1.5)
        if hov:
            imgui.set_tooltip("Shown in the main viewer (pinned). Click to unpin." if fijo else
                              "Pin to the main viewer (it stays there when you select other nodes)")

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
                        ok = acepta(pb[0].input_spec(pb[2])[1], pa[0].OUT)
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
