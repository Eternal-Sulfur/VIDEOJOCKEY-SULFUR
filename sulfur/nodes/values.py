"""SULFUR - nodos de valores (como los CHOP de TD) y de datos (DAT)."""
import math, random
import numpy as np
from ..engine.core import Node, P, register, VAL, TOP, DAT, _ruido1d


class ValBase(Node):
    OUT = VAL
    CAT = "Valores"
    NAMES = ["v"]

    def __init__(self, *a):
        super().__init__(*a)
        self.ch = [0.0] * len(self.NAMES)

    def channels(self):
        return self.ch

    def channel_names(self):
        return list(self.NAMES)[:len(self.ch)] + [f"c{i}" for i in range(len(self.NAMES), len(self.ch))]

    def in_chans(self, i):
        src = self.inp(i)
        if src is None or src.OUT != VAL:
            return None
        return list(src.channels())


@register
class ConstanteV(ValBase):
    TYPE, LABEL = "val.constante", "Constante"
    HELP = "Cuatro valores fijos (o expresiones)."
    NAMES = ["v1", "v2", "v3", "v4"]
    PARAMS = [P(f"v{i}", "float", 0.0, f"Valor {i}", -1, 1) for i in range(1, 5)]

    def cook(self):
        self.ch = [float(self.p(f"v{i}")) for i in range(1, 5)]


FORMAS = ["seno", "triángulo", "cuadrada", "sierra", "pulso"]


@register
class LFO(ValBase):
    TYPE, LABEL = "val.lfo", "LFO"
    HELP = "Oscilador de baja frecuencia: seno, triángulo, cuadrada, sierra o pulso."
    NAMES = ["lfo"]
    PARAMS = [
        P("forma", "menu", "seno", "Forma", options=FORMAS), P("frecuencia", "float", 0.5, "Frecuencia (Hz)", 0, 10),
        P("amplitud", "float", 1.0, "Amplitud", 0, 5), P("offset", "float", 0.0, "Offset", -5, 5),
        P("fase", "float", 0.0, "Fase", 0, 1), P("ancho", "float", 0.1, "Ancho de pulso", 0.01, 1),
        P("bipolar", "bool", True, "Bipolar (-1..1)"),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self.ph = 0.0

    def cook(self):
        self.ph = (self.ph + self.graph.dt * self.p("frecuencia")) % 1.0
        x = (self.ph + self.p("fase")) % 1.0
        f = self.pi("forma")
        if f == 0:
            v = math.sin(x * 2 * math.pi)
        elif f == 1:
            v = 1 - 4 * abs(x - 0.5)
        elif f == 2:
            v = 1.0 if x < 0.5 else -1.0
        elif f == 3:
            v = 2 * x - 1
        else:
            v = 1.0 if x < self.p("ancho") else -1.0
        if not self.p("bipolar"):
            v = v * 0.5 + 0.5
        self.ch = [v * self.p("amplitud") + self.p("offset")]


@register
class RuidoV(ValBase):
    TYPE, LABEL = "val.ruido", "Ruido (valor)"
    HELP = "Valor aleatorio suave que cambia en el tiempo."
    NAMES = ["noise"]
    PARAMS = [P("frecuencia", "float", 0.5, "Frecuencia", 0, 10), P("amplitud", "float", 1.0, "Amplitud", 0, 5),
              P("offset", "float", 0.0, "Offset", -5, 5), P("octavas", "int", 2, "Octavas", 1, 6),
              P("semilla", "int", 1, "Semilla", 0, 999), P("canales", "int", 1, "Canales", 1, 8)]

    def cook(self):
        t = self.graph.t * self.p("frecuencia")
        out = []
        for c in range(int(self.p("canales"))):
            s, a, n, f = 0.0, 1.0, 0.0, 1.0
            for _ in range(int(self.p("octavas"))):
                s += a * _ruido1d(t * f + c * 13.7, int(self.p("semilla")) + c)
                n += a
                a *= 0.5
                f *= 2.0
            out.append(s / n * self.p("amplitud") + self.p("offset"))
        self.ch = out


OPS = ["suma", "resta", "multiplicar", "dividir", "máximo", "mínimo", "potencia", "solo A"]


@register
class Math(ValBase):
    TYPE, LABEL = "val.math", "Math"
    HELP = "Opera A con B, y luego reescala: (x + pre) × ganancia + post, o de un rango a otro."
    INPUTS = [("A", VAL), ("B", VAL)]
    NAMES = ["m"]
    PARAMS = [
        P("op", "menu", "solo A", "Operación", options=OPS),
        P("pre", "float", 0.0, "Sumar antes", -5, 5), P("ganancia", "float", 1.0, "Multiplicar", -10, 10),
        P("post", "float", 0.0, "Sumar después", -5, 5),
        P("usar_rango", "bool", False, "Mapear rango", page="Rango"),
        P("de", "xy", [0, 1], "De (mín, máx)", page="Rango"), P("a", "xy", [0, 1], "A (mín, máx)", page="Rango"),
        P("recortar", "bool", False, "Recortar al rango", page="Rango"),
    ]

    def cook(self):
        A = self.in_chans(0) or [0.0]
        B = self.in_chans(1)
        op = self.pi("op")
        out = []
        for i, a in enumerate(A):
            b = (B[i] if i < len(B) else B[0]) if B else 0.0
            v = [a + b, a - b, a * b, a / b if b else 0.0, max(a, b), min(a, b),
                 math.copysign(abs(a) ** b, a) if a or b > 0 else 0.0, a][op]
            v = (v + self.p("pre")) * self.p("ganancia") + self.p("post")
            if self.p("usar_rango"):
                d0, d1 = self.p("de")
                a0, a1 = self.p("a")
                k = (v - d0) / ((d1 - d0) or 1e-9)
                if self.p("recortar"):
                    k = max(0.0, min(1.0, k))
                v = a0 + k * (a1 - a0)
            out.append(v)
        self.ch = out


@register
class Tiempo(ValBase):
    TYPE, LABEL = "val.tiempo", "Tiempo / BPM"
    HELP = "Segundos, cuadro y pulso al tempo (bpm)."
    NAMES = ["seconds", "frame", "pulse", "beat", "bar"]
    PARAMS = [P("bpm", "float", 120.0, "BPM", 40, 220), P("tiempos", "int", 4, "Tiempos por compás", 1, 16)]

    def cook(self):
        t = self.graph.t
        b = t * self.p("bpm") / 60.0
        self.ch = [t, float(self.graph.frame), b % 1.0, float(int(b)), float(int(b / max(1, self.p("tiempos"))))]


@register
class Contador(ValBase):
    TYPE, LABEL = "val.contador", "Contador"
    HELP = "Cuenta cada vez que la entrada (o la tecla) pasa de 0 a 1."
    INPUTS = [("Disparo", VAL)]
    NAMES = ["count"]
    PARAMS = [P("tecla", "str", "", "Tecla de disparo"), P("paso", "float", 1.0, "Paso", -10, 10),
              P("limite", "menu", "sin límite", "Límite", options=["sin límite", "bucle", "detener"]),
              P("maximo", "float", 8.0, "Máximo", 1, 100), P("reiniciar", "button", None, "Reiniciar")]

    def __init__(self, *a):
        super().__init__(*a)
        self.n, self.prev = 0.0, 0.0

    def on_button(self, name):
        self.n = 0.0

    def cook(self):
        c = self.in_chans(0)
        v = c[0] if c else 0.0
        k = (self.p("tecla") or "").strip().lower()
        hit = (v > 0.5 and self.prev <= 0.5) or (k and k in self.graph.keys_pressed)
        self.prev = v
        if hit:
            self.n += self.p("paso")
            m = self.p("maximo")
            if self.p("limite") == "bucle":
                self.n %= m
            elif self.p("limite") == "detener":
                self.n = min(self.n, m)
        self.ch = [self.n]


@register
class Velocidad(ValBase):
    TYPE, LABEL = "val.velocidad", "Velocidad (speed)"
    HELP = "Acumula: suma la entrada (o 'valor') por segundo. Útil para girar o avanzar sin saltos."
    INPUTS = [("Entrada", VAL)]
    NAMES = ["s"]
    PARAMS = [P("valor", "float", 1.0, "Valor/seg (sin entrada)", -10, 10), P("reiniciar", "button", None, "Reiniciar")]

    def __init__(self, *a):
        super().__init__(*a)
        self.acc = [0.0]

    def on_button(self, name):
        self.acc = [0.0] * len(self.acc)

    def cook(self):
        c = self.in_chans(0) or [self.p("valor")]
        if len(self.acc) != len(c):
            self.acc = [0.0] * len(c)
        self.acc = [a + v * self.graph.dt for a, v in zip(self.acc, c)]
        self.ch = list(self.acc)


@register
class Lag(ValBase):
    TYPE, LABEL = "val.lag", "Lag (suavizar)"
    HELP = "Suaviza los cambios bruscos, con tiempos de subida y bajada."
    INPUTS = [("Entrada", VAL)]
    NAMES = ["lag"]
    PARAMS = [P("subida", "float", 0.2, "Subida (s)", 0, 5), P("bajada", "float", 0.5, "Bajada (s)", 0, 5)]

    def cook(self):
        c = self.in_chans(0) or [0.0]
        if len(self.ch) != len(c):
            self.ch = list(c)
        dt = self.graph.dt
        out = []
        for y, x in zip(self.ch, c):
            tau = self.p("subida") if x > y else self.p("bajada")
            k = 1.0 if tau <= 1e-4 else 1 - math.exp(-dt / tau)
            out.append(y + (x - y) * k)
        self.ch = out


@register
class Limite(ValBase):
    TYPE, LABEL = "val.limite", "Límite"
    HELP = "Recorta, repite en bucle o rebota la entrada entre mínimo y máximo."
    INPUTS = [("Entrada", VAL)]
    NAMES = ["l"]
    PARAMS = [P("modo", "menu", "recortar", "Modo", options=["recortar", "bucle", "zigzag"]),
              P("minimo", "float", 0.0, "Mínimo", -10, 10), P("maximo", "float", 1.0, "Máximo", -10, 10)]

    def cook(self):
        a, b = self.p("minimo"), self.p("maximo")
        r = (b - a) or 1e-9
        out = []
        for x in (self.in_chans(0) or [0.0]):
            m = self.pi("modo")
            if m == 0:
                v = max(a, min(b, x))
            elif m == 1:
                v = a + ((x - a) % r)
            else:
                k = ((x - a) % (2 * r))
                v = a + (k if k <= r else 2 * r - k)
            out.append(v)
        self.ch = out


@register
class Teclado(ValBase):
    TYPE, LABEL = "val.teclado", "Teclado"
    HELP = "Un canal por tecla (letras, números, space, up, down, left, right)."
    PARAMS = [P("teclas", "str", "a s d f", "Teclas"),
              P("modo", "menu", "mantener", "Modo", options=["mantener", "alternar", "pulso"])]

    def __init__(self, *a):
        super().__init__(*a)
        self.state = {}

    def channel_names(self):
        return self._keys()

    def _keys(self):
        return [k.strip().lower() for k in str(self.p("teclas")).replace(",", " ").split() if k.strip()]

    def cook(self):
        out = []
        m = self.p("modo")
        for k in self._keys():
            if m == "mantener":
                v = 1.0 if k in self.graph.keys else 0.0
            elif m == "alternar":
                if k in self.graph.keys_pressed:
                    self.state[k] = 1.0 - self.state.get(k, 0.0)
                v = self.state.get(k, 0.0)
            else:
                v = 1.0 if k in self.graph.keys_pressed else 0.0
            out.append(v)
        self.ch = out or [0.0]


@register
class Analizar(ValBase):
    TYPE, LABEL = "val.analizar", "Analizar imagen"
    HELP = "Brillo promedio y color promedio de una imagen (para que el video controle parámetros)."
    INPUTS = [("Imagen", TOP)]
    NAMES = ["luma", "r", "g", "b", "alpha"]

    def cook(self):
        src = self.input_tex(0)
        if src is None:
            self.ch = [0.0] * 5
            return
        g = self.graph.gpu
        if getattr(self, "small", None) is None:
            self.small = g.texture((16, 16), "f4")
            self.small_fbo = g.ctx.framebuffer([self.small])
        prog = g.program("""out vec4 fragColor; void main(){ vec4 s = vec4(0.0);
 for(int y=0;y<4;y++) for(int x=0;x<4;x++) s += texture(sTD2DInputs[0], (floor(vUV.st*16.0) + (vec2(x,y)+0.5)/4.0)/16.0);
 fragColor = s/16.0; }""")
        g.run(prog, self.small_fbo, [src])
        a = np.frombuffer(self.small_fbo.read(components=4, dtype="f4"), "f4").reshape(-1, 4).mean(0)
        r, gg, b, al = (float(x) for x in a)
        self.ch = [0.2126 * r + 0.7152 * gg + 0.0722 * b, r, gg, b, al]


# ======================================================================= DAT
class DatBase(Node):
    OUT = DAT
    CAT = "Datos"
    TIME_DEPENDENT = False

    def text(self):
        return ""


@register
class TextoDAT(DatBase):
    TYPE, LABEL = "dat.texto", "Texto DAT"
    HELP = "Texto libre: para el nodo Texto, para shaders GLSL o notas."
    PARAMS = [P("texto", "code", "", "Contenido")]

    def text(self):
        return str(self.p("texto"))


@register
class TablaDAT(DatBase):
    TYPE, LABEL = "dat.tabla", "Tabla DAT"
    HELP = "Tabla separada por comas. En expresiones: op('tabla1')[fila, columna]."
    PARAMS = [P("texto", "code", "nombre,valor\nvelocidad,0.5\ncolor,1", "Filas (CSV)")]

    def rows(self):
        return [[c.strip() for c in ln.split(",")] for ln in str(self.p("texto")).splitlines() if ln.strip()]

    def text(self):
        return str(self.p("texto"))

    def cell(self, r, c):
        rows = self.rows()
        if isinstance(c, str):
            c = rows[0].index(c) if rows and c in rows[0] else 0
        if isinstance(r, str):
            r = next((i for i, row in enumerate(rows) if row and row[0] == r), 0)
        v = rows[r][c]
        try:
            return float(v)
        except ValueError:
            return v

    def __getitem__(self, k):
        if isinstance(k, tuple):
            return self.cell(*k)
        return self.rows()[k]
