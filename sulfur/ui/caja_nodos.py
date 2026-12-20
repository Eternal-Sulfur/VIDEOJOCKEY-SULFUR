"""SULFUR - The TD-style Tab 'OP create' box and the node palette."""
from imgui_bundle import imgui_node_editor as ed, imgui
from ..engine.core import DAT, FAMILIA_COLOR, REGISTRY, TOP, VAL, acepta
from .comun import ACENTO, FAMILIAS, FAM_TIPO, ImVec2, ImVec4, ORDEN_CATS, col4, familia


class CajaNodosMixin:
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
            if acepta(dst.input_spec(i)[1], n.OUT):
                self.graph.connect(n, dst, i)
        self.selected = n
        self._seleccionar = [n.id]
        return n

    def auto_conectar(self, src, dst):
        """Conecta src a la primera entrada libre compatible de dst (o reemplaza la primera compatible)."""
        libres = [i for i, (_, t) in enumerate(dst.INPUTS) if acepta(t, src.OUT) and (dst.MULTI or dst.inputs[i] is None)]
        compat = [i for i, (_, t) in enumerate(dst.INPUTS) if acepta(t, src.OUT)]
        i = (libres or compat or [None])[0]
        if i is None or src is dst:
            self.aviso(f"{dst.name} does not accept a {src.OUT} output")
            return False
        return self.graph.connect(src, dst, i)

    # --- cuadro de nodos (TAB), menús contextuales -----------------------
    def abrir_dialogo(self, desde=None, hacia=None, pos=None):
        self.add_from, self.add_to = desde, hacia
        if pos is None:
            pos = ed.screen_to_canvas(imgui.get_mouse_pos())
        self.add_pos = ImVec2(pos[0], pos[1]) if isinstance(pos, tuple) else pos
        self.add_filter = ""
        ref = desde.OUT if desde is not None else (hacia[0].input_spec(hacia[1])[1] if hacia is not None else None)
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

    def _clases(self, fam, filtro):
        out = []
        for cls in REGISTRY.values():
            if cls.CAT == "FX":                 # Master FX effects live in the bottom rack, not in the network
                continue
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
            return acepta(dst.input_spec(i)[1], cls.OUT)
        return True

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
            imgui.text_disabled(f"Will connect to input '{self.add_to[0].input_spec(self.add_to[1])[0]}' of {self.add_to[0].name}")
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
