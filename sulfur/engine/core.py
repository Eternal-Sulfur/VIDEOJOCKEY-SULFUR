"""SULFUR - núcleo: parámetros, nodos, grafo y evaluación."""
import math, time, random, json, traceback, logging
import copy
from . import animacion

log = logging.getLogger("sulfur")

# ---------------------------------------------------------------- tipos de puerto
TOP, VAL, GEO, PRT, CAM, LUZ, DAT = "TOP", "VAL", "GEO", "PRT", "CAM", "LUZ", "DAT"
OBJ3D = (GEO, PRT)

# tema fósforo: todo verde de monitor CRT, con ámbar y rojo como los LEDs del equipo
FAMILIA_COLOR = {
    TOP: (0.30, 1.00, 0.45), VAL: (0.72, 1.00, 0.25), GEO: (0.25, 0.95, 0.75),
    PRT: (1.00, 0.72, 0.20), CAM: (0.35, 0.90, 0.95), LUZ: (1.00, 0.88, 0.30), DAT: (1.00, 0.42, 0.30),
}


def acepta(tipo_entrada, tipo_salida):
    if isinstance(tipo_entrada, tuple):
        return tipo_salida in tipo_entrada
    return tipo_entrada == tipo_salida


# ---------------------------------------------------------------- parámetros
class P:
    """Definición de un parámetro.
    tipos: float int bool menu str text file rgb rgba xyz xy xyzw wh button
    (wh = width and height in pixels, two integers you type)

    label, page y option_labels son lo que ve el usuario (en inglés).
    options son los valores internos (en español) que se guardan en los .sulfur: no cambiarlos.
    option_labels va en el mismo orden que options; si se omite, se muestran los valores tal cual."""
    def __init__(self, name, kind, default=None, label=None, lo=0.0, hi=1.0, options=None,
                 page="Main", help="", clamp=False, filetypes=None, option_labels=None, enable_if=None,
                 save=False):
        self.name, self.kind, self.default = name, kind, default
        self.label = label or name
        self.lo, self.hi, self.options, self.page, self.help = lo, hi, options or [], page, help
        self.option_labels = list(option_labels) if option_labels else list(self.options)
        if len(self.option_labels) != len(self.options):
            raise ValueError(f"P('{name}'): option_labels needs one label per option")
        self.clamp = clamp
        self.filetypes = filetypes or []
        self.save = save          # kind "file": the "..." button opens a Save dialog (a file to write)
        # enable_if=("other_param", [values]): the widget is greyed out unless that parameter has one of
        # those values (like TD greys out Resolution until Output Resolution is Custom)
        self.enable_if = enable_if

    @property
    def size(self):
        return {"rgb": 3, "rgba": 4, "xyz": 3, "xy": 2, "xyzw": 4, "wh": 2}.get(self.kind, 1)


_EXPR_CACHE = {}


def _compilar(expr):
    c = _EXPR_CACHE.get(expr)
    if c is None:
        c = compile(expr, "<expresión>", "eval")
        _EXPR_CACHE[expr] = c
    return c


def _ruido1d(x, semilla=0):
    i = math.floor(x)
    f = x - i
    def h(n):
        n = (int(n) * 374761393 + semilla * 668265263) & 0xFFFFFFFF
        n = (n ^ (n >> 13)) * 1274126177 & 0xFFFFFFFF
        return ((n ^ (n >> 16)) & 0xFFFF) / 32767.5 - 1.0
    u = f * f * (3 - 2 * f)
    return h(i) * (1 - u) + h(i + 1) * u


# ---------------------------------------------------------------- nodo base
class Node:
    TYPE = "base"          # id estable para guardar
    LABEL = "Nodo"         # nombre visible
    CAT = "Otros"          # categoría en la paleta
    OUT = TOP              # tipo de salida
    INPUTS = []            # [(etiqueta, tipo)]
    PARAMS = []            # [P(...)]
    HELP = ""
    COOK_INPUTS = True     # Feedback pone False para romper ciclos
    # MULTI: una sola entrada (INPUTS[0]) que acepta varios cables, como el Composite de TD. Entonces
    # self.inputs es la lista de cables en orden (sin None) y puede estar vacía.
    MULTI = False
    MAX_CABLES = 32
    TIME_DEPENDENT = True

    def __init__(self, graph, nid, name):
        self.graph, self.id, self.name = graph, nid, name
        self.vals, self.exprs = {}, {}
        self.anims = {}     # parameter animations, Resolume-style (see engine/animacion.py)
        for p in self.PARAMS:
            self.vals[p.name] = copy.deepcopy(p.default) if isinstance(p.default, (list, tuple)) else p.default
        self.inputs = [] if self.MULTI else [None] * len(self.INPUTS)
        self.cooked_frame = -1
        self.error = None
        self.pos = (0.0, 0.0)
        self._cooking = False
        self.cook_ms = 0.0

    def on_load(self, params):
        """Se llama al cargar un proyecto, con los parámetros guardados (para migrar proyectos viejos)."""

    # --- parámetros ------------------------------------------------------
    def pspec(self, name):
        for p in self.PARAMS:
            if p.name == name:
                return p
        return None

    def p(self, name):
        """Valor evaluado (expresión si existe)."""
        spec = self.pspec(name)
        e = self.exprs.get(name)
        if e:
            try:
                v = eval(_compilar(e), self.graph.namespace(self))
                if spec is not None and spec.size > 1:
                    if isinstance(v, (int, float)):
                        v = [float(v)] * spec.size
                    else:
                        v = [float(x) for x in list(v)[:spec.size]]
                    if spec.kind == "wh":
                        v = [int(round(x)) for x in v]
                elif spec is not None and spec.kind == "int":
                    v = int(round(float(v)))
                elif spec is not None and spec.kind == "bool":
                    v = bool(v) and float(v) != 0.0
                elif spec is not None and spec.kind == "menu":
                    if isinstance(v, str):
                        pass
                    else:
                        opts = spec.options
                        v = opts[int(v) % len(opts)] if opts else v
                elif spec is not None and spec.kind == "float":
                    v = float(v)
                return v
            except Exception as ex:
                self.error = f"Expression '{name}': {ex}"
        a = self.anims.get(name)
        if a and spec is not None and spec.kind in animacion.TIPOS:
            try:
                return animacion.valor(self, spec, a)
            except Exception as ex:
                self.error = f"Animation '{name}': {ex}"
        return self.vals.get(name)

    def set(self, name, value):
        self.vals[name] = value

    def pi(self, name):
        """Índice de un parámetro menú."""
        spec = self.pspec(name)
        v = self.p(name)
        try:
            return spec.options.index(v)
        except Exception:
            return 0

    def on_button(self, name):
        pass

    def on_param_change(self, name):
        pass

    # --- entradas --------------------------------------------------------
    def inp(self, i):
        src = self.inputs[i] if i < len(self.inputs) else None
        return src

    def input_spec(self, i):
        """(label, type) of input/pin i. In a MULTI node every wire goes to the one input."""
        return self.INPUTS[0 if self.MULTI else i]

    def pin_of(self, i):
        """Pin where wire i arrives. A MULTI input is drawn as a long slot with one row (pin) per wire
        plus an empty row at the end for new wires, so wire i arrives at pin i too."""
        return i

    def input_tex(self, i):
        src = self.inp(i)
        if src is None or src.OUT != TOP:
            return None
        return self.graph.tex_de(src)

    # --- canales (VAL) --------------------------------------------------
    def channels(self):
        return []

    def channel_names(self):
        return []

    def __getitem__(self, k):
        self.graph.cook(self)
        ch = self.channels()
        if isinstance(k, str):
            names = self.channel_names()
            if k in names:
                return ch[names.index(k)]
            raise KeyError(k)
        if isinstance(k, tuple):
            return self.cell(*k)
        if not ch:
            return 0.0
        return ch[k] if k < len(ch) else ch[-1]

    def cell(self, r, c):
        return 0.0

    # --- ciclo de vida ---------------------------------------------------
    def cook(self):
        pass

    def post_frame(self):
        pass

    def output_tex(self):
        return getattr(self, "tex", None)

    def release(self):
        """Liberar recursos GPU (cambio de resolución o borrado)."""
        gpu = getattr(self.graph, "gpu", None)
        if gpu is not None:
            gpu.idle()
        for k in list(self.__dict__.keys()):
            v = self.__dict__[k]
            if hasattr(v, "release") and type(v).__module__.startswith("moderngl"):
                if gpu is None or not gpu.es_comun(v):   # what every node shares is never freed by one of them
                    try:
                        v.release()
                    except Exception:
                        pass
                self.__dict__[k] = None

    def on_resize(self):
        pass

    def destroy(self):
        gpu = getattr(self.graph, "gpu", None)
        if gpu is not None:
            gpu.idle()
        self.release()

    # --- guardar ---------------------------------------------------------
    def to_dict(self):
        return {
            "id": self.id, "type": self.TYPE, "name": self.name, "pos": list(self.pos),
            "params": {k: v for k, v in self.vals.items()},
            "exprs": {k: v for k, v in self.exprs.items() if v},
            "anims": {k: dict(v) for k, v in self.anims.items() if v},
            "inputs": [s.id if s is not None else None for s in self.inputs],
        }


# ---------------------------------------------------------------- registro
REGISTRY = {}


def register(cls):
    REGISTRY[cls.TYPE] = cls
    return cls


# ---------------------------------------------------------------- grafo
class Graph:
    def __init__(self, gpu):
        self.gpu = gpu
        self.nodes = {}
        self.next_id = 1
        self.res = (1920, 1080)
        self.fps = 60
        self.t = 0.0
        self.dt = 1 / 60
        self.bpm = 120.0     # project tempo (BPM Sync animations, `bpm`/`beat` in expressions)
        self.beat = 0.0      # beats since start; follows BPM changes without jumping
        self.frame = 0
        self.playing = True
        self.offline = False
        self.keys = set()
        self.keys_pressed = set()
        self._last_real = None
        self.version = 0  # cambia con la estructura (para la interfaz)
        self.path = None
        self.dirty = False
        # Master FX (Ableton-style rack at the bottom): effect nodes kept OUT of self.nodes, applied in order
        # to screen 1's Out. They are saved, undoable and recorded by Export, but not drawn in the editor.
        self.fx = []
        self.fx_fuente = None     # id of the node the Master FX rack sits after (None = screen 1 Out)
        self.out_vivo = None      # id of the Out on the screen (projector, viewer); None = the lowest 'Order'
        self.toma = None          # a take being recorded (Grabadora) or performed again (Reproductor): engine/toma.py
        self.semilla_toma = None  # its random seed

    def pulsar(self, node, name):
        """Presses one of a node's buttons (the interface always does it here, so takes can record it)."""
        if self.toma is not None:
            self.toma.boton(node, name)
        node.on_button(name)

    # --- nodos -----------------------------------------------------------
    def add(self, type_id, name=None, pos=(0, 0), nid=None):
        cls = REGISTRY[type_id]
        if nid is None:
            nid = self.next_id
        self.next_id = max(self.next_id, nid + 1)
        if not name:
            base = getattr(cls, "BASE", None) or cls.TYPE.split(".")[-1]
            n = 1
            names = {x.name for x in self.nodes.values()}
            while f"{base}{n}" in names:
                n += 1
            name = f"{base}{n}"
        node = cls(self, nid, name)
        node.pos = tuple(pos)
        self.nodes[nid] = node
        self.version += 1
        self.dirty = True
        return node

    def remove(self, node):
        for n in self.nodes.values():
            n.inputs = [s for s in n.inputs if s is not node] if n.MULTI else \
                [None if s is node else s for s in n.inputs]
        node.destroy()
        self.nodes.pop(node.id, None)
        self.version += 1
        self.dirty = True

    def find(self, name):
        for n in self.nodes.values():
            if n.name == name:
                return n
        return None

    def rename(self, node, new):
        new = "".join(ch for ch in new if ch.isalnum() or ch == "_") or node.name
        if self.find(new) not in (None, node):
            return False
        node.name = new
        self.dirty = True
        return True

    def connect(self, src, dst, i):
        """Connects src to input i of dst. In a MULTI node it adds one more wire (i is ignored)."""
        if src is dst:
            return False
        if not acepta(dst.input_spec(i)[1], src.OUT):
            return False
        if dst.MULTI:
            if len(dst.inputs) >= dst.MAX_CABLES:     # como en TD, el mismo nodo puede entrar dos veces
                return False
            dst.inputs.append(src)
        else:
            dst.inputs[i] = src
        self.version += 1
        self.dirty = True
        return True

    def set_inputs(self, n, fuentes):
        """Sets every input of n from a saved list (None = empty). A MULTI node keeps the wires in
        order and drops the empty ones (old Composite projects with 2 or 3 inputs load as wires)."""
        if n.MULTI:
            n.inputs = [s for s in fuentes if s is not None and s is not n][:n.MAX_CABLES]
        else:
            n.inputs = list(fuentes[:len(n.INPUTS)]) + [None] * max(0, len(n.INPUTS) - len(fuentes))

    def disconnect(self, dst, i):
        """Removes the wire going to input i (in a MULTI node, wire number i)."""
        if dst.MULTI:
            if 0 <= i < len(dst.inputs):
                dst.inputs.pop(i)
        else:
            dst.inputs[i] = None
        self.version += 1
        self.dirty = True

    # --- expresiones -----------------------------------------------------
    def namespace(self, me):
        g = self
        def op(name):
            n = g.find(name)
            if n is None:
                raise NameError(f"there is no node named '{name}'")
            g.cook(n)
            return n
        ns = {
            "op": op, "me": me, "t": self.t, "frame": self.frame, "fps": self.fps,
            "bpm": self.bpm, "beat": self.beat,
            "math": math, "sin": math.sin, "cos": math.cos, "tan": math.tan, "pi": math.pi,
            "abs": abs, "min": min, "max": max, "round": round, "int": int, "float": float,
            "floor": math.floor, "ceil": math.ceil, "sqrt": math.sqrt, "fract": lambda x: x - math.floor(x),
            "clamp": lambda x, a, b: max(a, min(b, x)),
            "lerp": lambda a, b, k: a + (b - a) * k,
            "fit": lambda x, a, b, c, d: c + (x - a) / ((b - a) or 1e-9) * (d - c),
            "noise": lambda x, s=0: _ruido1d(x, s),
            "random": random.random,
            "key": lambda k: 1.0 if k.lower() in self.keys else 0.0,
        }
        return ns

    # --- evaluación ------------------------------------------------------
    def cook(self, node):
        if node.cooked_frame == self.frame:
            return
        if node._cooking:
            return  # ciclo: se usa el valor anterior
        node._cooking = True
        try:
            if node.COOK_INPUTS:
                for src in node.inputs:
                    if src is not None:
                        self.cook(src)
            node.error = None
            t0 = time.perf_counter()
            node.cook()
            node.cook_ms = (time.perf_counter() - t0) * 1000
            if self.fx and node is self._fuente_cache:
                self.cook_fx()  # the rack runs right after its source, before anything downstream reads it
        except Exception as ex:
            node.error = f"{type(ex).__name__}: {ex}"
            log.debug(traceback.format_exc())
        finally:
            node._cooking = False
            node.cooked_frame = self.frame

    def advance(self, dt=None):
        """Avanza el reloj. En modo offline dt = 1/fps exacto."""
        now = time.perf_counter()
        if self.offline:
            dt = 1.0 / self.fps
        elif dt is None:
            dt = 0.0 if self._last_real is None else now - self._last_real
            dt = min(dt, 0.1)
        self._last_real = now
        if self.playing or self.offline:
            self.t += dt
            self.dt = dt
            self.beat += dt * self.bpm / 60.0
        else:
            self.dt = 0.0
        self.frame += 1

    def cook_all(self):
        for n in list(self.nodes.values()):
            self.cook(n)
        self.cook_fx()      # the chain normally already cooked right after its source (see cook)
        for n in list(self.nodes.values()) + list(self.fx):
            try:
                n.post_frame()
            except Exception as ex:
                n.error = f"{type(ex).__name__}: {ex}"
        self.keys_pressed.clear()

    # --- Master FX -------------------------------------------------------
    def _out_principal(self):
        outs = self.outs()
        for n in outs:
            if n.p("pantalla") == 1:
                return n
        return outs[0] if outs else None

    def fuente_fx(self):
        """Node the Master FX rack is inserted after: the chosen one (graph.fx_fuente) or screen 1's Out.
        Everything that reads that node (Out, projector, Export, Movie File Out, the viewer) gets the
        processed image."""
        n = self.nodes.get(self.fx_fuente) if self.fx_fuente is not None else None
        if n is None or n.OUT != TOP:
            n = self._out_principal()
        return n

    @property
    def _fuente_cache(self):
        f = self.__dict__.get("_fuente_frame")
        if f is None or f[0] != (self.frame, self.version, self.fx_fuente):
            f = ((self.frame, self.version, self.fx_fuente), self.fuente_fx())
            self.__dict__["_fuente_frame"] = f
        return f[1]

    def con_fx(self, node):
        """True when node's output goes through an enabled Master FX."""
        return bool(self.fx) and node is self._fuente_cache and self.fx_salida() is not None

    def tex_de(self, node):
        """Texture other nodes and the screens see for node: its own, or the rack's when it is the source."""
        if self.fx and node is self._fuente_cache:
            fx = self.fx_salida()
            if fx is not None:
                self.cook_fx()
                return fx.output_tex()
        return node.output_tex()

    def cook_fx(self):
        """Chains the enabled master effects after their source (each one's input is the one before)."""
        prev = self.fuente_fx()
        for fx in self.fx:
            if not fx.p("activo"):
                continue
            fx.inputs[0] = prev
            if prev is not None:
                self.cook(fx)
            prev = fx

    def fx_salida(self):
        """Last enabled master effect, or None."""
        act = [fx for fx in self.fx if fx.p("activo")]
        return act[-1] if act and self.fuente_fx() is not None else None

    def add_fx(self, type_id, index=None):
        cls = REGISTRY[type_id]
        nid = self.next_id
        self.next_id += 1
        base = getattr(cls, "BASE", None) or cls.TYPE.split(".")[-1]
        nombres = {f.name for f in self.fx}
        k = 1
        while f"{base}{k}" in nombres:
            k += 1
        fx = cls(self, nid, f"{base}{k}")
        self.fx.insert(len(self.fx) if index is None else index, fx)
        self.version += 1
        self.dirty = True
        return fx

    def remove_fx(self, fx):
        if fx in self.fx:
            self.fx.remove(fx)
            fx.destroy()
            self.version += 1
            self.dirty = True

    def move_fx(self, fx, index):
        if fx in self.fx:
            self.fx.remove(fx)
            self.fx.insert(max(0, min(index, len(self.fx))), fx)
            self.version += 1
            self.dirty = True

    def _cargar_fx(self, lista):
        """Rebuilds the master chain from saved dicts, keeping the effects that did not change type."""
        viejos = {f.id: f for f in self.fx}
        nuevos = []
        for d in lista:
            if d["type"] not in REGISTRY:
                log.warning("tipo de efecto desconocido %s", d["type"])
                continue
            fx = viejos.pop(d["id"], None)
            if fx is None or fx.TYPE != d["type"]:
                if fx is not None:
                    fx.destroy()
                fx = REGISTRY[d["type"]](self, d["id"], d["name"])
            self.next_id = max(self.next_id, d["id"] + 1)
            fx.name = d["name"]
            for k, v in d.get("params", {}).items():
                if k in fx.vals and fx.vals[k] != v:
                    fx.vals[k] = v
                    fx.on_param_change(k)
            fx.exprs = dict(d.get("exprs", {}))
            fx.anims = {k: dict(v) for k, v in d.get("anims", {}).items()}
            nuevos.append(fx)
        for f in viejos.values():
            f.destroy()
        self.fx = nuevos

    def set_res(self, w, h):
        w, h = int(w), int(h)
        if (w, h) == tuple(self.res):
            return
        self.res = (w, h)
        for n in list(self.nodes.values()) + list(self.fx):
            n.on_resize()
        self.dirty = True

    def outs(self):
        return sorted([n for n in self.nodes.values() if n.TYPE == "top.salida"],
                      key=lambda n: (n.p("pantalla"), n.id))

    def out_pantalla(self):
        """The Out on the screen: the chosen one (out_vivo), or the default one. The Master FX rack doesn't follow
        this choice (see fuente_fx): changing what the audience sees must not move the effects."""
        n = self.nodes.get(self.out_vivo) if self.out_vivo is not None else None
        return n if n is not None and n.TYPE == "top.salida" else self._out_principal()

    def out_tex(self, pantalla=None):
        """The image on the screen (pantalla: only for code written before Outs were chosen by hand; ignored)."""
        n = self.out_pantalla()
        return self.tex_de(n) if n is not None else None

    # --- guardar / abrir -------------------------------------------------
    def to_dict(self):
        return {
            "app": "SULFUR", "version": 1, "res": list(self.res), "fps": self.fps, "bpm": self.bpm,
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "fx": [f.to_dict() for f in self.fx],
            "fx_fuente": self.fx_fuente, "out_vivo": self.out_vivo,
        }

    def clear(self):
        for n in list(self.nodes.values()) + list(self.fx):
            n.destroy()
        self.nodes.clear()
        self.fx = []
        self.fx_fuente = self.out_vivo = None
        self.next_id = 1
        self.t = 0.0
        self.beat = 0.0
        self.frame = 0
        self.version += 1

    def load_dict(self, d):
        self.clear()
        # what this SULFUR doesn't know (made with a newer version, or a node file that failed): opened without it
        self.faltan = [f.get("name", f["type"]) for f in d.get("fx", []) if f["type"] not in REGISTRY]
        self.res = tuple(d.get("res", (1920, 1080)))
        self.fps = d.get("fps", 60)
        self.bpm = float(d.get("bpm", 120.0))
        pend = []
        for nd in d["nodes"]:
            if nd["type"] not in REGISTRY:
                log.warning("tipo desconocido %s", nd["type"])
                self.faltan.append(nd.get("name", nd["type"]))
                continue
            n = self.add(nd["type"], nd["name"], nd.get("pos", (0, 0)), nd["id"])
            for k, v in nd.get("params", {}).items():
                if k in n.vals:
                    n.vals[k] = v
            n.on_load(nd.get("params", {}))
            n.exprs = dict(nd.get("exprs", {}))
            n.anims = {k: dict(v) for k, v in nd.get("anims", {}).items()}
            pend.append((n, nd.get("inputs", [])))
        for n, ins in pend:
            self.set_inputs(n, [self.nodes.get(sid) if sid is not None else None for sid in ins])
        for n, _ in pend:
            for k in n.vals:
                n.on_param_change(k)
        self._cargar_fx(d.get("fx", []))
        self.fx_fuente = d.get("fx_fuente")
        self.out_vivo = d.get("out_vivo")
        self.version += 1
        self.dirty = False

    def snapshot(self):
        """Estado compacto para deshacer/rehacer."""
        d = self.to_dict()
        d["nodes"].sort(key=lambda nd: nd["id"])
        for nd in d["nodes"]:
            nd["pos"] = [round(nd["pos"][0], 1), round(nd["pos"][1], 1)]
        return json.dumps(d, sort_keys=True, ensure_ascii=False)

    def apply_snapshot(self, snap):
        """Restaura un estado sin reconstruir los nodos que no cambiaron (no se pierden videos ni partículas)."""
        d = json.loads(snap)
        want = {nd["id"]: nd for nd in d["nodes"]}
        for nid in list(self.nodes):
            if nid not in want or self.nodes[nid].TYPE != want[nid]["type"]:
                self.remove(self.nodes[nid])
        for nid, nd in want.items():
            n = self.nodes.get(nid)
            if n is None:
                if nd["type"] not in REGISTRY:
                    continue
                n = self.add(nd["type"], nd["name"], nd["pos"], nid)
            n.name = nd["name"]
            n.pos = tuple(nd["pos"])
            for k, v in nd.get("params", {}).items():
                if k in n.vals and n.vals[k] != v:
                    n.vals[k] = v
                    n.on_param_change(k)
            n.exprs = dict(nd.get("exprs", {}))
            n.anims = {k: dict(v) for k, v in nd.get("anims", {}).items()}
        for nid, nd in want.items():
            n = self.nodes.get(nid)
            if n is None:
                continue
            self.set_inputs(n, [self.nodes.get(i) if i is not None else None for i in nd.get("inputs", [])])
        self._cargar_fx(d.get("fx", []))
        self.fx_fuente = d.get("fx_fuente")
        self.out_vivo = d.get("out_vivo")
        self.set_res(*d.get("res", self.res))
        self.fps = d.get("fps", self.fps)
        self.bpm = float(d.get("bpm", self.bpm))
        self.version += 1
        self.dirty = True

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=1, ensure_ascii=False)
        self.path = path
        self.dirty = False

    def load(self, path):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        self.load_dict(d)
        self.path = path
