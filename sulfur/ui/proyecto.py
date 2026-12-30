"""SULFUR - New, open, save and autosave of .sulfur projects."""
import json, os, time, traceback
from .comun import appdata, log


class ProyectoMixin:
    # ------------------------------------------------------------- archivo
    def nuevo(self):
        self.graph.clear()
        self.graph.path = None
        self.graph.res = (1920, 1080)
        self.selected = self.viewer_lock = None
        out = self.graph.add("top.salida", pos=(500, 100))
        self.pend_pos[out.id] = out.pos
        self.navegar = 2
        self.wire = None
        self.reiniciar_historial()

    def abrir(self, path, como_demo=False):
        try:
            self.graph.load(path)
        except Exception as ex:
            self.aviso(f"Could not open: {ex}")
            log.error(traceback.format_exc())
            return
        if como_demo:
            self.graph.path = None
        self.selected = self.viewer_lock = None
        for n in self.graph.nodes.values():
            self.pend_pos[n.id] = n.pos
        self.navegar = 2
        self.wire = None
        self.reiniciar_historial()
        faltan = getattr(self.graph, "faltan", [])
        if faltan:
            self.graph.path = None      # Ctrl+S must not overwrite the file without those nodes
            self.aviso(f"Missing {', '.join(faltan[:3])}{'...' if len(faltan) > 3 else ''}: update SULFUR to open it whole (saving makes a copy)")
        else:
            self.aviso(f"Opened: {os.path.basename(path)}")

    def guardar(self, como=False):
        path = self.graph.path
        if como or not path:
            path = self.dialogo_guardar("Save project", "project.sulfur", ["SULFUR", "*.sulfur"])
            if not path:
                return
            if not path.lower().endswith(".sulfur"):
                path += ".sulfur"
        try:
            self.graph.save(path)
            self.aviso(f"Saved: {path}")
        except Exception as ex:
            self.aviso(f"Could not save: {ex}")

    def autosave(self, forzar=False):
        if (forzar or time.time() - self.last_autosave > 120) and self.graph.nodes:
            self.last_autosave = time.time()
            try:
                d = self.graph.to_dict()
                d["ruta_original"] = self.graph.path
                with open(os.path.join(appdata(), "autosave.sulfur"), "w", encoding="utf-8") as f:
                    json.dump(d, f, ensure_ascii=False)
                if self.graph.path:
                    with open(self.graph.path + ".autosave", "w", encoding="utf-8") as f:
                        json.dump(d, f, ensure_ascii=False)
            except Exception as ex:
                log.warning("autosave failed: %s", ex)

    def dialogo_abrir(self, titulo, filtros):
        try:
            from imgui_bundle import portable_file_dialogs as pfd
            r = pfd.open_file(titulo, "", filtros).result()
            return r[0] if r else None
        except Exception as ex:
            self.aviso(f"File dialog unavailable ({ex}); type the path by hand.")
            return None

    def dialogo_guardar(self, titulo, defecto, filtros):
        try:
            from imgui_bundle import portable_file_dialogs as pfd
            return pfd.save_file(titulo, defecto, filtros).result() or None
        except Exception as ex:
            self.aviso(f"File dialog unavailable ({ex})")
            return None
