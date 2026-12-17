"""SULFUR - top.banco_video node (Video Bank): many clips loaded at once, instant cuts.

Replaces the TD pattern "several Movie File In -> Switch, index from Beat -> Count". Every clip keeps its
own decoder open (only the clip on air decodes; the others just keep their last frame), so a cut shows a
frame right away. Clips come from up to 8 file slots and/or a whole folder.
"""
import os, random
from ...engine.core import P, register
from ._base import _VideoBase
from .video import IMAGENES, VIDEOS, _Imagen, _Lector

EXT_VIDEO = {v[1:] for v in VIDEOS}
SLOTS = 8
BEATS = [0.125, 0.25, 0.5, 1, 2, 4, 8, 16]
BEATS_ETIQ = ["1/8", "1/4", "1/2", "1", "2", "4", "8", "16"]


@register
class BancoVideo(_VideoBase):
    TYPE, LABEL, CAT = "top.banco_video", "Video Bank", "Generators"
    BASE = "videobank"
    ORDER = 52
    HELP = ("Several videos/images ready at once for instant cuts (like many Movie File In + Switch in TD). "
            "Pick a folder and/or up to 8 clips. Change: every N beats (sequential, random or ping-pong), "
            "by the Clip number (drive it with a key, the gamepad or an expression), or with the number keys 1-9. "
            "Channels: clip, clips, cut (1 on the frame of a cut), progress.")
    PARAMS = (
        [P("carpeta", "file", "", "Folder (pick any file inside)", page="Clips",
           filetypes=list(VIDEOS) + ["*" + e for e in IMAGENES] + ["*.*"],
           help="Every video/image in that folder is added after the slots, sorted by name.")] +
        [P(f"clip{i}", "file", "", f"Clip {i}", page="Clips",
           filetypes=list(VIDEOS) + ["*" + e for e in IMAGENES] + ["*.*"]) for i in range(1, SLOTS + 1)] +
        [P("modo", "menu", "pulsos", "Change", options=["pulsos", "manual"],
           option_labels=["Every N beats (BPM)", "By Clip number"]),
         P("cada", "menu", "1", "Every (beats)", options=[str(b) for b in BEATS], option_labels=BEATS_ETIQ,
           enable_if=("modo", ["pulsos"])),
         P("orden", "menu", "secuencial", "Order", options=["secuencial", "aleatorio", "pingpong"],
           option_labels=["Sequential", "Random", "Ping-pong"], enable_if=("modo", ["pulsos"])),
         P("clip", "int", 1, "Clip number", 1, 64, enable_if=("modo", ["manual"]),
           help="Which clip is on air (1 = first). Animate it or use an expression, e.g. a gamepad button."),
         P("teclas", "bool", True, "Number keys 1-9 jump to a clip"),
         P("al_cortar", "menu", "continuar", "On cut", options=["continuar", "reiniciar", "aleatorio"],
           option_labels=["Continue (each clip keeps playing)", "Restart from the start", "Random point"]),
         P("velocidad", "float", 1.0, "Speed", -4, 4),
         P("ajuste", "menu", "llenar", "Fit", options=["llenar", "encajar", "estirar"],
           option_labels=["Fill", "Fit Inside", "Stretch"]),
         P("semilla", "int", 0, "Seed", 0, 999, help="Changes the random order.")])

    def __init__(self, *a):
        super().__init__(*a)
        self.lectores = {}        # ruta -> _Lector / _Imagen (abiertos todos a la vez)
        self.rutas = []
        self._firma = None
        self.actual = 0           # índice del clip al aire
        self.cabezas = {}         # ruta -> posición en cuadros (cada clip sigue su propio tiempo)
        self.corte = 0.0
        self._paso = None         # último paso de pulsos visto
        self._pp = 1              # dirección del ping-pong
        self._ultimo = (None, -1)
        self._teclas_prev = set()

    def native_size(self):
        """Use Input = tamaño del proyecto: la salida no cambia de tamaño en cada corte (cada clip se ajusta
        con Fit). Con Custom Resolution en la página Common se fija otro."""
        return tuple(self.graph.res)

    # --- lista de clips -------------------------------------------------------------------------
    def _lista(self):
        rutas = [self.p(f"clip{i}") for i in range(1, SLOTS + 1)]
        rutas = [r for r in rutas if r]
        c = self.p("carpeta")
        if c:
            d = c if os.path.isdir(c) else os.path.dirname(c)
            try:
                for f in sorted(os.listdir(d), key=str.lower):
                    ext = os.path.splitext(f)[1].lower()
                    if ext in EXT_VIDEO or ext in IMAGENES:
                        r = os.path.join(d, f)
                        if r not in rutas:
                            rutas.append(r)
            except OSError as ex:
                self.error = f"Folder: {ex}"
        return rutas

    def _sincronizar(self):
        rutas = self._lista()
        if rutas == self._firma:
            return
        self._firma = list(rutas)
        for r in list(self.lectores):
            if r not in rutas:
                self.lectores.pop(r).close()
                self.cabezas.pop(r, None)
        malos = []
        for r in rutas:
            if r not in self.lectores:
                try:
                    es_img = os.path.splitext(r)[1].lower() in IMAGENES
                    self.lectores[r] = _Imagen(r) if es_img else _Lector(r)
                    self.cabezas[r] = 0.0
                except Exception as ex:
                    malos.append(f"{os.path.basename(r)} ({ex})")
        self.rutas = [r for r in rutas if r in self.lectores]
        self.error = ("Could not open: " + ", ".join(malos)) if malos else None
        self.actual = min(self.actual, max(0, len(self.rutas) - 1))

    # --- qué clip va al aire ----------------------------------------------------------------------
    def _elegir(self):
        n = len(self.rutas)
        if n == 0:
            return 0
        g = self.graph
        nuevo = self.actual
        if self.p("modo") == "manual":
            nuevo = (int(self.p("clip")) - 1) % n
        else:
            cada = float(self.p("cada"))
            paso = int(g.beat // cada)
            if self._paso is None:
                self._paso = paso
            if paso != self._paso:
                saltos = paso - self._paso
                self._paso = paso
                orden = self.p("orden")
                if orden == "aleatorio":
                    rnd = random.Random(paso * 7919 + int(self.p("semilla")))
                    nuevo = rnd.randrange(n - 1) if n > 1 else 0
                    if n > 1 and nuevo >= self.actual:
                        nuevo += 1                       # nunca repite el mismo clip
                elif orden == "pingpong" and n > 1:
                    for _ in range(abs(saltos)):
                        if not 0 <= nuevo + self._pp < n:
                            self._pp = -self._pp
                        nuevo += self._pp
                else:
                    nuevo = (self.actual + saltos) % n
        if self.p("teclas"):
            teclas = {k for k in g.keys if len(k) == 1 and k.isdigit() and k != "0"}
            for k in teclas - self._teclas_prev:
                if int(k) <= n:
                    nuevo = int(k) - 1
                    if self.p("modo") == "manual" and "clip" not in self.exprs and "clip" not in self.anims:
                        self.vals["clip"] = int(k)       # en manual la tecla cambia el número de clip
                    elif self.p("modo") == "pulsos":
                        self._paso = int(g.beat // float(self.p("cada")))   # la secuencia sigue desde ahí
            self._teclas_prev = teclas
        return nuevo

    def channels(self):
        n = len(self.rutas)
        L = self.lectores.get(self.rutas[self.actual]) if n else None
        prog = 0.0
        if L is not None and L.n > 1:
            prog = (self.cabezas.get(self.rutas[self.actual], 0.0) % L.n) / (L.n - 1)
        return [float(self.actual + 1), float(n), self.corte, prog]

    def channel_names(self):
        return ["clip", "clips", "cut", "progress"]

    # --- cocinar ------------------------------------------------------------------------------------
    def cook(self):
        self._sincronizar()
        g = self.graph
        if not self.rutas:
            self._fit()
            return
        nuevo = self._elegir()
        self.corte = 1.0 if nuevo != self.actual else 0.0
        if nuevo != self.actual:
            r = self.rutas[nuevo]
            L = self.lectores[r]
            modo = self.p("al_cortar")
            if modo == "reiniciar":
                self.cabezas[r] = 0.0
            elif modo == "aleatorio" and L.n > 1:
                self.cabezas[r] = random.random() * (L.n - 1)
            self.actual = nuevo
        vel = self.p("velocidad")
        # todos los clips siguen su tiempo (como Movie File In en TD); solo el del aire decodifica
        for r, L in self.lectores.items():
            if L.n > 1:
                self.cabezas[r] = (self.cabezas.get(r, 0.0) + g.dt * L.vfps * vel) % L.n
        r = self.rutas[self.actual]
        L = self.lectores[r]
        idx = int(self.cabezas[r]) % max(1, L.n)
        self._limitar(L)
        if g.offline:
            fr = L.get(idx)
        else:
            L.target = idx
            fr = L.frame
        if fr is not None and (self._ultimo != (r, L.frame_idx) or getattr(self, "src", None) is None):
            self._upload(fr)
            self._ultimo = (r, L.frame_idx)
        self._fit()

    def destroy(self):
        for L in self.lectores.values():
            L.close()
        self.lectores.clear()
        super().destroy()
