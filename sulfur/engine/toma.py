"""SULFUR - takes: play live at a comfortable resolution, then render the same performance in 4K (shared file).

A take is the project as it was when the recording started plus everything the person did to it, with its time: knobs,
menus, colours, keys, buttons, wires, nodes added or removed, tempo, a game controller and the webcam's pictures.
`Grabadora` watches the live graph once per frame (just before it cooks) and writes down what changed. `Reproductor`
builds a second Graph from the saved project, at the export's resolution, and does the same things to it at the same
moments with an exact clock, so the live project is never touched.

Both start from a freshly built graph, the same random seed and the same few seconds of warm-up (`pre`: the count-in,
not written to the video), so feedbacks, particles and simulations grow the same way in both.
"""
import bisect
import copy
import json
import os
import queue
import random
import tempfile
import threading
import zipfile

import numpy as np

from .core import Graph

SUAVES = ("float", "rgb", "rgba", "xyz", "xy", "xyzw")      # kinds that slide between two recorded values
SIN_GRABAR = ("top.grabar",)                                 # Movie File Out: its buttons are not part of the show
JUNTOS = 0.15                                                # s; changes closer than this are one movement of the hand


class Toma:
    """What was performed. `eventos` = [t_before, t, kind, ...] in take seconds (0 = start of the warm-up)."""
    def __init__(self, proyecto, t_ini, beat_ini, pre, dur, semilla):
        self.proyecto, self.t_ini, self.beat_ini = proyecto, t_ini, beat_ini
        self.pre, self.dur, self.semilla = pre, dur, semilla
        self.eventos = []
        self.camaras = {}            # node id -> {"ruta": file with the JPEGs, "indice": [[t, offset, size], ...]}
        self._temporales = []

    def guardar(self, ruta):
        """One .take file (a zip: the take, and the webcam's pictures if there was one)."""
        d = {"version": 1, "proyecto": self.proyecto, "t_ini": self.t_ini, "beat_ini": self.beat_ini, "pre": self.pre,
             "dur": self.dur, "semilla": self.semilla, "eventos": self.eventos,
             "camaras": {str(k): c["indice"] for k, c in self.camaras.items()}}
        with zipfile.ZipFile(ruta, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("take.json", json.dumps(d, ensure_ascii=False))
            for k, c in self.camaras.items():
                z.write(c["ruta"], f"cam_{k}.bin", zipfile.ZIP_STORED)
        return ruta

    @classmethod
    def abrir(cls, ruta):
        with zipfile.ZipFile(ruta) as z:
            d = json.loads(z.read("take.json").decode("utf-8"))
            t = cls(d["proyecto"], d["t_ini"], d["beat_ini"], d["pre"], d["dur"], d["semilla"])
            t.eventos = d["eventos"]
            for k, indice in d.get("camaras", {}).items():
                fd, tmp = tempfile.mkstemp(prefix="sulfur_cam_", suffix=".bin")
                with os.fdopen(fd, "wb") as f, z.open(f"cam_{int(k)}.bin") as origen:
                    while True:
                        b = origen.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
                t.camaras[int(k)] = {"ruta": tmp, "indice": indice}
                t._temporales.append(tmp)
        return t

    def cambios(self):
        """How many moves were recorded (for the message)."""
        return sum(1 for e in self.eventos if e[2] in ("v", "b", "k", "s", "e", "a"))

    def cerrar(self):
        for f in self._temporales:
            try:
                os.remove(f)
            except OSError:
                pass
        self._temporales = []


def _todos(g):
    return list(g.nodes.values()) + list(g.fx)


def preparar(g, toma):
    """Builds the take's project in g and leaves it ready at the first instant: files open, everything cooked once."""
    random.seed(toma.semilla)
    np.random.seed(toma.semilla & 0x7FFFFFFF)
    g.semilla_toma = toma.semilla                # nodes that pick their own seed from the clock use this one
    res, fps = g.res, g.fps
    d = copy.deepcopy(toma.proyecto)
    if g.offline:
        d["res"], d["fps"] = list(res), fps
    g.load_dict(d)
    if not g.offline and res != g.res:
        g.set_res(*res)
    g.t, g.beat, g.playing = toma.t_ini, toma.beat_ini, True
    for _ in range(3):                           # files open in threads: wait for them, then let the nodes take them
        g.dt = 0.0
        g.frame += 1
        g.cook_all()
        for n in _todos(g):
            for a in ("_hilo_carga", "_hilo"):
                h = getattr(n, a, None)
                if isinstance(h, threading.Thread) and h.is_alive():
                    h.join(30.0)
            if n.TYPE == "val.audio_archivo":
                n.esperar_carga(120.0)
    g.t, g.beat = toma.t_ini, toma.beat_ini
    g._last_real = None


# ------------------------------------------------------------------------------------------------- recording
class Grabadora:
    """Watches the live graph. Use: g.toma = Grabadora(g, ...); each frame antes() / g.advance() / captura() / cook."""
    repite = False

    def __init__(self, g, dur, pre=3.0, desde=0.0, beat=0.0, semilla=None, res=None):
        self.g = g
        semilla = random.SystemRandom().randrange(1, 0x7FFFFFFF) if semilla is None else semilla
        self.toma = Toma(json.loads(json.dumps(g.to_dict())), desde - pre, beat - pre * g.bpm / 60.0, pre, dur, semilla)
        if res is not None:
            g.res = tuple(res)
        preparar(g, self.toma)
        self.reloj = 0.0
        self._botones = []
        self._teclas = set()
        self._datos = {}
        self._beat, self._bpm = g.beat, g.bpm
        self._sombra = {}
        self._firma = self._estructura()
        for n in _todos(g):
            self._copiar(n)
        self._cola, self._hilo_cam, self._cams = None, None, {}
        self._frame = g.frame
        self.rota = False
        g.toma = self

    # --- state --------------------------------------------------------------
    def _copiar(self, n):
        self._sombra[n.id] = (copy.deepcopy(n.vals), dict(n.exprs), copy.deepcopy(n.anims))

    def _estructura(self):
        g = self.g
        return (g.version, g.fx_fuente, g.out_vivo, tuple(f.id for f in g.fx), tuple(n.name for n in g.nodes.values()))

    @property
    def total(self):
        return self.toma.pre + self.toma.dur

    @property
    def visible(self):
        """Seconds of video recorded so far (negative during the count-in)."""
        return self.reloj - self.toma.pre

    # --- hooks ----------------------------------------------------------------
    def boton(self, nodo, nombre):
        if nodo.TYPE not in SIN_GRABAR:
            self._botones.append((nodo.id, nombre))

    def dato(self, nodo, valor):
        """Something read from the outside world (a game controller): kept when it changes."""
        if self._datos.get(nodo.id) != valor:
            self._datos[nodo.id] = copy.deepcopy(valor)
            self.toma.eventos.append([self.reloj, self.reloj, "d", nodo.id, copy.deepcopy(valor)])
        return valor

    def cuadro(self, nodo, imagen):
        """A webcam picture that just arrived (BGR): compressed and written in a thread."""
        if self._cola is None:
            self._cola = queue.Queue(maxsize=12)
            self._hilo_cam = threading.Thread(target=self._escribe_camaras, daemon=True)
            self._hilo_cam.start()
        try:
            self._cola.put_nowait((nodo.id, self.reloj, imagen))
        except queue.Full:
            pass                                 # the disk or the CPU can't keep up: one picture less

    def _escribe_camaras(self):
        import cv2
        while True:
            x = self._cola.get()
            if x is None:
                break
            nid, t, im = x
            c = self._cams.get(nid)
            if c is None:
                fd, ruta = tempfile.mkstemp(prefix="sulfur_cam_", suffix=".bin")
                c = self._cams[nid] = {"f": os.fdopen(fd, "wb"), "ruta": ruta, "indice": [], "pos": 0}
            ok, b = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 93])
            if ok:
                b = b.tobytes()
                c["f"].write(b)
                c["indice"].append([t, c["pos"], len(b)])
                c["pos"] += len(b)

    # --- each frame ---------------------------------------------------------------
    def antes(self):
        self.g.playing = True                    # pausing would leave a hole in the video

    def captura(self):
        """After g.advance(), before cooking. Returns True when the take is complete."""
        g, ev = self.g, self.toma.eventos
        if g.frame <= self._frame:               # another project was opened
            self.rota = True
            return True
        self._frame = g.frame
        t0, self.reloj = self.reloj, self.reloj + g.dt
        t = self.reloj
        g.t = self.toma.t_ini + t                # nor can the timeline jump
        firma = self._estructura()
        if firma != self._firma:
            self._firma = firma
            ev.append([t0, t, "s", json.loads(g.snapshot())])
            for nid in list(self._sombra):
                if nid not in g.nodes and all(f.id != nid for f in g.fx):
                    del self._sombra[nid]
        for n in _todos(g):
            s = self._sombra.get(n.id)
            if s is None:                        # new: it came whole in the snapshot
                self._copiar(n)
                continue
            if n.TYPE in SIN_GRABAR:
                continue
            vals, exprs, anims = s
            if n.vals != vals:
                for k, v in n.vals.items():
                    if k not in vals or vals[k] != v:
                        v = copy.deepcopy(v)
                        ev.append([t0, t, "v", n.id, k, v])
                        vals[k] = copy.deepcopy(v)
            if n.exprs != exprs:
                ev.append([t0, t, "e", n.id, dict(n.exprs)])
                self._sombra[n.id] = (vals, dict(n.exprs), anims)
                exprs = self._sombra[n.id][1]
            if n.anims != anims:
                ev.append([t0, t, "a", n.id, copy.deepcopy(n.anims)])
                self._sombra[n.id] = (vals, exprs, copy.deepcopy(n.anims))
        for nid, nombre in self._botones:
            ev.append([t0, t, "b", nid, nombre])
        self._botones = []
        if g.keys != self._teclas:
            self._teclas = set(g.keys)
            ev.append([t0, t, "k", sorted(g.keys)])
        if g.keys_pressed:
            ev.append([t0, t, "p", sorted(g.keys_pressed)])
        if g.bpm != self._bpm:
            self._bpm = g.bpm
            ev.append([t0, t, "bpm", g.bpm])
        if abs(g.beat - (self._beat + g.dt * g.bpm / 60.0)) > 1e-4:
            ev.append([t0, t, "beat", g.beat])
        self._beat = g.beat
        return t >= self.total

    def terminar(self, cancelar=False):
        """Stops recording and returns the take (None if there is nothing to show)."""
        if self.g.toma is self:
            self.g.toma = None
        if self._cola is not None:
            self._cola.put(None)
            self._hilo_cam.join(30.0)
            for nid, c in self._cams.items():
                c["f"].close()
                self.toma._temporales.append(c["ruta"])
                self.toma.camaras[nid] = {"ruta": c["ruta"], "indice": c["indice"]}
        self.toma.dur = min(self.toma.dur, self.visible)
        if cancelar or self.rota or self.toma.dur < 0.1:
            self.toma.cerrar()
            return None
        return self.toma


# ------------------------------------------------------------------------------------------------- playing back
class _Pista:
    """One parameter's value along the take. The screen saw it in jumps (one per live frame); movements of the hand
    are drawn again as a line, softened over `suave` seconds; a lone change (a click, a typed number) stays a cut."""
    def __init__(self, inicial, eventos, continuo, suave):
        self.ev, self.suave = eventos, suave
        self.continuo = continuo and all(self._num(v) for _, _, v in eventos) and self._num(inicial)
        self.tiempos = [e[1] for e in eventos]
        self.ini = inicial
        if not self.continuo:
            return
        self.lista = isinstance(inicial, (list, tuple))
        arr = lambda v: np.atleast_1d(np.asarray(v, "f8"))
        self.tramos = [[-1e9, [-1e9], [arr(inicial)]]]          # [start, times, values]
        n = len(eventos)
        for i, (ta, t, v) in enumerate(eventos):
            cerca = (i > 0 and t - eventos[i - 1][1] < JUNTOS) or (i + 1 < n and eventos[i + 1][1] - t < JUNTOS)
            v = arr(v)
            tramo = self.tramos[-1]
            if not cerca or v.shape != tramo[2][-1].shape:
                self.tramos.append([t, [t], [v]])
                continue
            if ta > tramo[1][-1]:
                tramo[1].append(ta)
                tramo[2].append(tramo[2][-1])
            tramo[1].append(max(t, tramo[1][-1] + 1e-6))
            tramo[2].append(v)
        self.tramos = [(a, np.asarray(x), np.stack(y)) for a, x, y in self.tramos]
        self.inicios = [x[0] for x in self.tramos]

    @staticmethod
    def _num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) or (
            isinstance(v, (list, tuple)) and len(v) > 0 and all(isinstance(x, (int, float)) for x in v))

    def valor(self, t):
        if not self.continuo:
            i = int(np.searchsorted(self.tiempos, t + 1e-6, side="right")) - 1
            return self.ini if i < 0 else self.ev[i][2]
        i = max(int(np.searchsorted(self.inicios, t + 1e-6, side="right")) - 1, 0)
        a, x, y = self.tramos[i]
        fin = self.inicios[i + 1] - 1e-6 if i + 1 < len(self.inicios) else 1e9
        h = min(self.suave * 0.5, max(t - a, 0.0), max(fin - t, 0.0))      # shrinks at a cut, never crosses it
        ts = np.linspace(t - h, t + h, 9) if h > 1e-4 else np.array([t])
        w = 1.0 - np.abs(np.linspace(-0.9, 0.9, 9)) if h > 1e-4 else np.array([1.0])
        r = [float(np.dot(np.interp(ts, x, y[:, k]), w) / w.sum()) for k in range(y.shape[1])]
        return r if self.lista else r[0]


class Reproductor:
    """The take, performed again on its own Graph at another resolution and an exact frame rate."""
    repite = True

    def __init__(self, gpu, toma, res, fps, suave=0.1):
        self.toma, self.fps = toma, fps
        g = self.g = Graph(gpu)
        g.offline, g.res, g.fps = True, tuple(int(x) for x in res), fps
        g.toma = self
        self.reloj, self.k = 0.0, 0
        self.previos = int(round(toma.pre * fps))            # warm-up frames (cooked, not written)
        self._cam, self._dat = {}, {}
        for e in toma.eventos:
            if e[2] == "d":
                self._dat.setdefault(e[3], []).append((e[1], e[4]))
        preparar(g, toma)
        self._aplicado, self._i = {}, 0
        self._otros = [e for e in toma.eventos if e[2] not in ("v", "d")]
        self._pistas = self._hacer_pistas(suave)

    def _hacer_pistas(self, suave):
        tipos = {}
        ini = {}
        def anota(d):
            for nd in d.get("nodes", []) + d.get("fx", []):
                tipos.setdefault(nd["id"], nd["type"])
                for k, v in nd.get("params", {}).items():
                    ini.setdefault((nd["id"], k), v)
        anota(self.toma.proyecto)
        for e in self.toma.eventos:
            if e[2] == "s":
                anota(e[3])
        for n in _todos(self.g):                              # defaults of parameters an old project didn't have
            for k, v in n.vals.items():
                ini.setdefault((n.id, k), v)
        grupos = {}
        for e in self.toma.eventos:
            if e[2] == "v":
                grupos.setdefault((e[3], e[4]), []).append((e[0], e[1], e[5]))
        from .core import REGISTRY
        pistas = {}
        for (nid, k), ev in grupos.items():
            cls = REGISTRY.get(tipos.get(nid))
            spec = next((p for p in cls.PARAMS if p.name == k), None) if cls else None
            pistas[(nid, k)] = _Pista(ini.get((nid, k), ev[0][2]), ev, spec is not None and spec.kind in SUAVES, suave)
        return pistas

    def _nodo(self, nid):
        return self.g.nodes.get(nid) or next((f for f in self.g.fx if f.id == nid), None)

    # --- hooks (the nodes that read the outside world ask here instead) ----------
    def boton(self, nodo, nombre):
        pass

    def dato(self, nodo, valor):
        r = None
        for t, v in self._dat.get(nodo.id, []):
            if t > self.reloj + 1e-6:
                break
            r = v
        return copy.deepcopy(r)

    def dato_entre(self, nodo):
        """The recorded values around this moment and how far between them it is: (before, after, 0..1), or None."""
        d = self._dat.get(nodo.id)
        if not d:
            return None
        i = max(bisect.bisect_right(d, self.reloj + 1e-6, key=lambda e: e[0]) - 1, 0)
        j = min(i + 1, len(d) - 1)
        k = (self.reloj - d[i][0]) / max(d[j][0] - d[i][0], 1e-6)
        return d[i][1], d[j][1], min(max(k, 0.0), 1.0)

    def cuadro(self, nodo):
        """The webcam picture of this moment if it is a new one (BGR), else None."""
        import cv2
        c = self.toma.camaras.get(nodo.id)
        if not c or not c["indice"]:
            return None
        e = self._cam.setdefault(nodo.id, {"i": -1, "f": open(c["ruta"], "rb"), "t": [x[0] for x in c["indice"]]})
        i = max(int(np.searchsorted(e["t"], self.reloj + 1e-6, side="right")) - 1, 0)
        if i == e["i"]:
            return None
        e["i"] = i
        _, pos, tam = c["indice"][i]
        e["f"].seek(pos)
        return cv2.imdecode(np.frombuffer(e["f"].read(tam), np.uint8), cv2.IMREAD_COLOR)

    # --- each frame -----------------------------------------------------------------
    def paso(self):
        """Advances exactly one frame and cooks it."""
        g = self.g
        self.k += 1
        self.reloj = self.k / self.fps + (self.toma.pre - self.previos / self.fps)
        g.advance()
        g.t = self.toma.t_ini + self.reloj
        t, eps = self.reloj, 1e-6
        pulsadas, teclas, botones = set(), None, []
        while self._i < len(self._otros) and self._otros[self._i][1] <= t + eps:
            e = self._otros[self._i]
            self._i += 1
            tipo = e[2]
            if tipo == "s":
                d = dict(e[3], res=list(g.res), fps=g.fps, bpm=g.bpm)
                g.apply_snapshot(json.dumps(d))
                self._aplicado.clear()
            elif tipo in ("e", "a"):
                n = self._nodo(e[3])
                if n is not None:
                    if tipo == "e":
                        n.exprs = dict(e[4])
                    else:
                        n.anims = copy.deepcopy(e[4])
            elif tipo == "b":
                botones.append((e[3], e[4]))
            elif tipo == "k":
                teclas = (teclas or set()) | set(e[3])       # a tap between two frames still counts
                ultima = set(e[3])
            elif tipo == "p":
                pulsadas |= set(e[3])
            elif tipo == "bpm":
                g.bpm = e[3]
            elif tipo == "beat":
                g.beat = e[3] + (t - e[1]) * g.bpm / 60.0
        cambiados = []
        for (nid, k), p in self._pistas.items():
            v = p.valor(t)
            if self._aplicado.get((nid, k), p.ini) != v:
                self._aplicado[(nid, k)] = v
                n = self._nodo(nid)
                if n is not None and k in n.vals and n.vals[k] != v:
                    n.vals[k] = copy.deepcopy(v)
                    cambiados.append((n, k, v))
        for n, k, _ in cambiados:
            n.on_param_change(k)
        for n, k, v in cambiados:                            # one parameter's change may have moved another
            n.vals[k] = copy.deepcopy(v)
        for nid, nombre in botones:
            n = self._nodo(nid)
            if n is not None:
                n.on_button(nombre)
        if teclas is not None:
            g.keys = teclas
        g.keys_pressed |= pulsadas
        g.cook_all()
        if teclas is not None:
            g.keys = ultima

    def cerrar(self):
        for e in self._cam.values():
            e["f"].close()
        self._cam = {}
        self.g.toma = None
        self.g.gpu.idle()
        self.g.clear()
