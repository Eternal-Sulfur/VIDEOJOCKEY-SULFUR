"""SULFUR - Undo / redo with automatic snapshots of the graph."""
from imgui_bundle import imgui


class HistorialMixin:
    # ------------------------------------------------------------- deshacer / rehacer
    def reiniciar_historial(self):
        self.undo_stack, self.redo_stack = [], []
        self.committed = None
        self._undo_espera = 4

    def registrar_historial(self):
        """Guarda un paso de deshacer cuando el usuario termina un cambio (suelta el mouse o la perilla)."""
        if self.export is not None or self.grab is not None:      # a whole take is one undo step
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
        if not self.en_proyecto(self.selected):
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
