"""SULFUR - nodos de imagen (TOP)."""
import os, sys, threading, time, math
import numpy as np
import moderngl
from ..engine.core import Node, P, register, TOP, DAT
from ..engine.gpu import limpiar_glsl


# ======================================================================= bases
class TOPBase(Node):
    OUT = TOP
    CAT = "Imagen"
    DTYPE = "f2"

    @property
    def gpu(self):
        return self.graph.gpu

    @property
    def ctx(self):
        return self.graph.gpu.ctx

    def target(self, size=None, attr="tex", dtype=None):
        size = tuple(size or self.graph.res)
        tex = getattr(self, attr, None)
        if tex is None or tex.size != size:
            self.gpu.idle()
            if tex is not None:
                tex.release()
                fb = getattr(self, attr + "_fbo", None)
                if fb is not None:
                    fb.release()
            tex = self.gpu.texture(size, dtype or self.DTYPE)
            setattr(self, attr, tex)
            setattr(self, attr + "_fbo", self.ctx.framebuffer([tex]))
            fb = getattr(self, attr + "_fbo")
            fb.use()
            self.ctx.clear(0, 0, 0, 0)
        return getattr(self, attr + "_fbo")

    def aspect(self):
        w, h = self.graph.res
        return w / h


class ShaderTOP(TOPBase):
    SRC = ""

    def uniforms(self):
        return {}

    def cook(self):
        fbo = self.target()
        prog = self.gpu.program(self.SRC)
        ins = [self.input_tex(i) for i in range(min(3, len(self.INPUTS)))]
        u = self.uniforms()
        u["uTDTime"] = self.graph.t
        self.gpu.run(prog, fbo, ins, u)


COPY_SRC = """
uniform vec2 uFlip;
out vec4 fragColor;
void main(){ vec2 uv = vUV.st; if(uFlip.y>0.5) uv.y = 1.0-uv.y; fragColor = texture(sTD2DInputs[0], uv); }
"""


def copiar(gpu, src, fbo, flip=False):
    gpu.run(gpu.program(COPY_SRC), fbo, [src], {"uFlip": (0.0, 1.0 if flip else 0.0)})


# ======================================================================= generadores
@register
class Constante(ShaderTOP):
    TYPE, LABEL, CAT = "top.constante", "Constante", "Generar"
    HELP = "Un color sólido."
    PARAMS = [P("color", "rgba", [0.1, 0.1, 0.1, 1.0], "Color")]
    SRC = """uniform vec4 uColor; out vec4 fragColor;
void main(){ fragColor = TDOutputSwizzle(vec4(uColor.rgb*uColor.a, uColor.a)); }"""

    def uniforms(self):
        return {"uColor": tuple(self.p("color"))}


@register
class Rampa(ShaderTOP):
    TYPE, LABEL, CAT = "top.rampa", "Rampa", "Generar"
    HELP = "Degradado lineal, radial o circular entre dos colores."
    PARAMS = [
        P("tipo", "menu", "lineal", "Tipo", options=["lineal", "radial", "circular"]),
        P("a", "rgba", [0, 0, 0, 1], "Color A"), P("b", "rgba", [1, 1, 1, 1], "Color B"),
        P("angulo", "float", 90.0, "Ángulo", -180, 180),
        P("centro", "xy", [0.5, 0.5], "Centro"),
        P("repetir", "float", 1.0, "Repetir", 1, 10), P("fase", "float", 0.0, "Fase", -1, 1),
    ]
    SRC = """uniform vec4 uA, uB; uniform int uTipo; uniform vec2 uCentro; uniform float uFase, uRep, uAng;
out vec4 fragColor;
void main(){ vec2 uv = vUV.st; float asp = uTDOutputInfo.res.z/uTDOutputInfo.res.w;
 vec2 p = uv-uCentro; p.x *= asp; float k;
 if(uTipo==0){ float a = radians(uAng); k = dot(uv-0.5, vec2(cos(a), sin(a)))+0.5; }
 else if(uTipo==1){ k = length(p)*2.0; }
 else { k = atan(p.y, p.x)/6.2831853+0.5; }
 k = k*uRep + uFase;
 k = (uRep > 1.0 || uFase != 0.0) ? fract(k) : clamp(k, 0.0, 1.0);
 vec4 a = vec4(uA.rgb*uA.a, uA.a), b = vec4(uB.rgb*uB.a, uB.a);
 fragColor = TDOutputSwizzle(mix(a, b, k)); }"""

    def uniforms(self):
        return {"uA": tuple(self.p("a")), "uB": tuple(self.p("b")), "uTipo": self.pi("tipo"),
                "uCentro": tuple(self.p("centro")), "uFase": self.p("fase"), "uRep": self.p("repetir"),
                "uAng": self.p("angulo")}


@register
class Ruido(ShaderTOP):
    TYPE, LABEL, CAT = "top.ruido", "Ruido", "Generar"
    HELP = "Ruido simplex fractal animado."
    PARAMS = [
        P("escala", "float", 3.0, "Escala", 0.1, 30), P("octavas", "int", 4, "Octavas", 1, 8),
        P("rugosidad", "float", 0.5, "Rugosidad", 0, 1), P("velocidad", "float", 0.2, "Velocidad", 0, 3),
        P("amplitud", "float", 1.0, "Amplitud", 0, 3), P("offset", "float", 0.5, "Offset", -1, 2),
        P("desplazar", "xy", [0, 0], "Desplazar"), P("semilla", "float", 0.0, "Semilla", 0, 100),
        P("color", "bool", False, "En color"),
    ]
    SRC = """uniform float uEsc, uVel, uAmp, uOff, uOct, uRug, uSem; uniform int uColor; uniform vec2 uDesp;
out vec4 fragColor;
float fbm(vec3 p){ float s=0.0, a=1.0, n=0.0; for(int i=0;i<8;i++){ if(float(i)>=uOct) break;
  s += a*TDSimplexNoise(p); n += a; a *= uRug; p = p*2.03 + 1.7; } return s/max(n,1e-4); }
void main(){ vec2 uv = vUV.st; uv.x *= uTDOutputInfo.res.z/uTDOutputInfo.res.w;
 vec3 p = vec3((uv+uDesp)*uEsc, uTDTime*uVel + uSem*17.13);
 vec3 v;
 if(uColor==1) v = vec3(fbm(p), fbm(p+vec3(31.7,11.1,0.0)), fbm(p+vec3(-7.3,47.3,0.0)));
 else v = vec3(fbm(p));
 v = v*0.5*uAmp + uOff;
 fragColor = TDOutputSwizzle(vec4(v, 1.0)); }"""

    def uniforms(self):
        return {"uEsc": self.p("escala"), "uVel": self.p("velocidad"), "uAmp": self.p("amplitud"),
                "uOff": self.p("offset"), "uOct": float(self.p("octavas")), "uRug": self.p("rugosidad"),
                "uSem": self.p("semilla"), "uColor": int(bool(self.p("color"))), "uDesp": tuple(self.p("desplazar"))}


def _buscar_fuente(path, size):
    from PIL import ImageFont
    cands = []
    if path:
        cands.append(path)
    cands += ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"]
    for c in cands:
        try:
            return ImageFont.truetype(c, size)
        except Exception:
            continue
    return ImageFont.load_default(size)


@register
class Texto(TOPBase):
    TYPE, LABEL, CAT = "top.texto", "Texto", "Generar"
    HELP = "Escribe texto. Conecta un DAT de texto para usar su contenido."
    INPUTS = [("Texto DAT", DAT)]
    DTYPE = "f1"
    PARAMS = [
        P("texto", "text", "SULFUR", "Texto"),
        P("fuente", "file", "", "Fuente (.ttf)", filetypes=["*.ttf", "*.otf"]),
        P("tamano", "float", 160.0, "Tamaño", 8, 800),
        P("color", "rgba", [1, 1, 1, 1], "Color"), P("fondo", "rgba", [0, 0, 0, 0], "Fondo"),
        P("posicion", "xy", [0.5, 0.5], "Posición"),
        P("alinear", "menu", "centro", "Alinear", options=["izquierda", "centro", "derecha"]),
        P("interlineado", "float", 1.1, "Interlineado", 0.5, 3),
    ]

    def cook(self):
        from PIL import Image, ImageDraw
        src = self.inp(0)
        txt = src.text() if src is not None and hasattr(src, "text") else str(self.p("texto"))
        w, h = self.graph.res
        size = max(4, int(self.p("tamano") * h / 1080))
        key = (txt, self.p("fuente"), size, tuple(self.p("color")), tuple(self.p("fondo")),
               tuple(self.p("posicion")), self.p("alinear"), self.p("interlineado"), w, h)
        if key == getattr(self, "_key", None) and getattr(self, "tex", None) is not None:
            return
        self._key = key
        bg = self.p("fondo")
        img = Image.new("RGBA", (w, h), tuple(int(c * 255) for c in bg))
        d = ImageDraw.Draw(img)
        font = _buscar_fuente(self.p("fuente"), size)
        al = {"izquierda": "left", "centro": "center", "derecha": "right"}[self.p("alinear")]
        anchor = {"left": "la", "center": "ma", "right": "ra"}[al]
        bbox = d.multiline_textbbox((0, 0), txt, font=font, align=al, spacing=int(size * (self.p("interlineado") - 1)))
        th = bbox[3] - bbox[1]
        px, py = self.p("posicion")
        x, y = px * w, (1 - py) * h - th / 2 - bbox[1]
        col = tuple(int(c * 255) for c in self.p("color"))
        d.multiline_text((x, y), txt, font=font, fill=col, align=al, anchor=anchor,
                         spacing=int(size * (self.p("interlineado") - 1)))
        a = np.asarray(img).astype("f4") / 255.0
        a[..., :3] *= a[..., 3:4]
        a = (a[::-1] * 255).astype("u1")
        self.target()
        self.tex.write(a.tobytes())


# ----------------------------------------------------------------------- video
FIT_SRC = """uniform int uModo; uniform vec2 uSrc; uniform int uEspejo; out vec4 fragColor;
void main(){ vec2 uv = vUV.st; vec2 o = uTDOutputInfo.res.zw; float ra = (uSrc.x/uSrc.y)/(o.x/o.y);
 vec2 s = vec2(1.0);
 if(uModo==0){ if(ra>1.0) s.x = 1.0/ra; else s.y = ra; }      // llenar (recorta)
 else if(uModo==1){ if(ra>1.0) s.y = ra; else s.x = 1.0/ra; } // encajar (bordes)
 vec2 p = (uv-0.5)*s+0.5;
 if(uEspejo==1) p.x = 1.0-p.x;
 if(any(lessThan(p, vec2(0.0))) || any(greaterThan(p, vec2(1.0)))) { fragColor = vec4(0.0); return; }
 vec3 c = texture(sTD2DInputs[0], vec2(p.x, 1.0-p.y)).rgb;
 fragColor = TDOutputSwizzle(vec4(c, 1.0)); }"""


class _Lector:
    """Decodifica video en un hilo; en exportación se lee sincrónico."""
    def __init__(self, path):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise IOError(f"could not open {path}")
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        self.vfps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.cur = -1
        self.frame = None
        self.frame_idx = -1
        self.target = 0
        self.lock = threading.Lock()
        self.alive = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def get(self, idx):
        with self.lock:
            if idx == self.cur and self.frame is not None:
                return self.frame
            if idx < self.cur or idx > self.cur + 12:
                self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, idx)
                self.cur = idx - 1
            f = None
            while self.cur < idx:
                ok, fr = self.cap.read()
                if not ok:
                    break
                self.cur += 1
                f = fr
            if f is not None:
                self.frame, self.frame_idx = f, self.cur
            return self.frame

    def _loop(self):
        while self.alive:
            t = self.target
            if t != self.frame_idx:
                try:
                    self.get(t)
                except Exception:
                    time.sleep(0.01)
            else:
                time.sleep(0.002)

    def close(self):
        self.alive = False
        try:
            self.th.join(0.5)
        except Exception:
            pass
        self.cap.release()


class _VideoBase(TOPBase):
    def _upload(self, fr):
        h, w = fr.shape[:2]
        src = getattr(self, "src", None)
        if src is None or src.size != (w, h):
            if src is not None:
                src.release()
            self.src = self.ctx.texture((w, h), 3, dtype="f1", alignment=1)
            self.src.swizzle = "BGR1"
            self.src.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.src.write(np.ascontiguousarray(fr).tobytes())

    def _fit(self, espejo=False):
        fbo = self.target()
        src = getattr(self, "src", None)
        if src is None:
            fbo.use()
            self.ctx.clear(0, 0, 0, 1)
            return
        modo = ["llenar", "encajar", "estirar"].index(self.p("ajuste"))
        self.gpu.run(self.gpu.program(FIT_SRC), fbo, [src],
                     {"uModo": modo, "uSrc": tuple(map(float, src.size)), "uEspejo": int(espejo)})


@register
class MovieIn(_VideoBase):
    TYPE, LABEL, CAT = "top.video", "Movie In (video)", "Generar"
    HELP = "Reproduce un archivo de video en bucle."
    PARAMS = [
        P("archivo", "file", "", "Archivo", filetypes=["*.mp4", "*.mov", "*.avi", "*.mkv", "*.webm", "*.*"]),
        P("velocidad", "float", 1.0, "Velocidad", -2, 4), P("bucle", "bool", True, "Bucle"),
        P("pausa", "bool", False, "Pausa"),
        P("ajuste", "menu", "llenar", "Ajuste", options=["llenar", "encajar", "estirar"]),
        P("inicio", "float", 0.0, "Inicio (s)", 0, 600),
        P("reiniciar", "button", None, "Reiniciar"),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self.lector, self._path, self.local_t, self._last_idx = None, None, 0.0, -1

    def on_button(self, name):
        if name == "reiniciar":
            self.local_t = 0.0

    def cook(self):
        path = self.p("archivo")
        if path != self._path:
            if self.lector:
                self.lector.close()
            self.lector, self._path = None, path
            if path:
                self.lector = _Lector(path)
            self.local_t = 0.0
        L = self.lector
        if L is None:
            self._fit()
            return
        if not self.p("pausa"):
            self.local_t += self.graph.dt * self.p("velocidad")
        idx = int((self.local_t + self.p("inicio")) * L.vfps)
        idx = idx % L.n if self.p("bucle") else max(0, min(idx, L.n - 1))
        if self.graph.offline:
            fr = L.get(idx)
        else:
            L.target = idx
            fr = L.frame
        if fr is not None and (L.frame_idx != self._last_idx or getattr(self, "src", None) is None):
            self._upload(fr)
            self._last_idx = L.frame_idx
        self._fit()

    def destroy(self):
        if self.lector:
            self.lector.close()
        super().destroy()


@register
class Camara(_VideoBase):
    TYPE, LABEL, CAT = "top.camara", "Cámara web", "Generar"
    HELP = "Entrada de cámara web o capturadora."
    PARAMS = [
        P("dispositivo", "int", 0, "Dispositivo", 0, 8),
        P("resolucion", "menu", "1280x720", "Resolución", options=["640x480", "1280x720", "1920x1080"]),
        P("ajuste", "menu", "llenar", "Ajuste", options=["llenar", "encajar", "estirar"]),
        P("espejo", "bool", True, "Espejo"),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self.cap, self._key, self.frame, self._new = None, None, None, False
        self.alive = False

    def _abrir(self, idx, res):
        import cv2
        self._cerrar()
        api = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(idx, api)
        w, h = map(int, res.split("x"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        if not cap.isOpened():
            raise IOError(f"camera {idx} not found")
        self.cap, self.alive = cap, True
        def loop():
            while self.alive:
                ok, fr = cap.read()
                if ok:
                    self.frame, self._new = fr, True
                else:
                    time.sleep(0.01)
        self.th = threading.Thread(target=loop, daemon=True)
        self.th.start()

    def _cerrar(self):
        self.alive = False
        if self.cap is not None:
            time.sleep(0.05)
            self.cap.release()
            self.cap = None

    def cook(self):
        key = (self.p("dispositivo"), self.p("resolucion"))
        if key != self._key:
            if time.time() < getattr(self, "_reintento", 0) and key == getattr(self, "_fallo", None):
                raise IOError(self._err)
            try:
                self._abrir(*key)
                self._key = key
            except Exception as ex:
                self._fallo, self._err, self._reintento = key, str(ex), time.time() + 3
                raise
        if self._new and self.frame is not None:
            self._new = False
            self._upload(self.frame)
        self._fit(espejo=self.p("espejo"))

    def destroy(self):
        self._cerrar()
        super().destroy()


# ======================================================================= filtros
@register
class Nivel(ShaderTOP):
    TYPE, LABEL, CAT = "top.nivel", "Nivel (color)", "Filtros"
    HELP = "Brillo, contraste, gamma, saturación, tono, invertir y opacidad."
    INPUTS = [("Entrada", TOP)]
    PARAMS = [
        P("brillo", "float", 1.0, "Brillo", 0, 3), P("contraste", "float", 1.0, "Contraste", 0, 3),
        P("gamma", "float", 1.0, "Gamma", 0.1, 4), P("saturacion", "float", 1.0, "Saturación", 0, 3),
        P("tono", "float", 0.0, "Tono", -0.5, 0.5), P("negro", "float", 0.0, "Nivel negro", 0, 1),
        P("blanco", "float", 1.0, "Nivel blanco", 0, 1), P("invertir", "bool", False, "Invertir"),
        P("opacidad", "float", 1.0, "Opacidad", 0, 1),
    ]
    SRC = """uniform float uB, uC, uG, uS, uH, uN, uW, uO; uniform int uInv; out vec4 fragColor;
void main(){ vec4 c = texture(sTD2DInputs[0], vUV.st); float a = c.a;
 vec3 rgb = a > 1e-5 ? c.rgb/a : c.rgb;
 rgb = (rgb - uN)/max(uW - uN, 1e-4);
 rgb *= uB; rgb = (rgb - 0.5)*uC + 0.5; rgb = pow(max(rgb, 0.0), vec3(1.0/uG));
 if(uS != 1.0 || uH != 0.0){ vec3 hsv = TDRGBToHSV(max(rgb, 0.0)); hsv.x = fract(hsv.x + uH); hsv.y *= uS; rgb = TDHSVToRGB(hsv); }
 if(uInv==1) rgb = 1.0 - rgb;
 a *= uO;
 fragColor = TDOutputSwizzle(vec4(rgb*a, a)); }"""

    def uniforms(self):
        return {"uB": self.p("brillo"), "uC": self.p("contraste"), "uG": self.p("gamma"), "uS": self.p("saturacion"),
                "uH": self.p("tono"), "uN": self.p("negro"), "uW": self.p("blanco"),
                "uInv": int(bool(self.p("invertir"))), "uO": self.p("opacidad")}


@register
class Umbral(ShaderTOP):
    TYPE, LABEL, CAT = "top.umbral", "Umbral (threshold)", "Filtros"
    HELP = "Separa claros y oscuros. Salida en blanco y negro o como recorte con alfa."
    INPUTS = [("Entrada", TOP)]
    PARAMS = [
        P("umbral", "float", 0.5, "Umbral", 0, 1), P("suavidad", "float", 0.02, "Suavidad", 0, 0.5),
        P("canal", "menu", "luma", "Canal", options=["luma", "rojo", "verde", "azul", "alfa"]),
        P("salida", "menu", "blanco y negro", "Salida", options=["blanco y negro", "recorte", "máscara alfa"]),
        P("invertir", "bool", False, "Invertir"),
    ]
    SRC = """uniform float uU, uS; uniform int uCanal, uSal, uInv; out vec4 fragColor;
void main(){ vec4 c = texture(sTD2DInputs[0], vUV.st); vec3 rgb = c.a > 1e-5 ? c.rgb/c.a : c.rgb;
 float v = uCanal==0 ? sf_luma(rgb) : uCanal==1 ? rgb.r : uCanal==2 ? rgb.g : uCanal==3 ? rgb.b : c.a;
 float m = smoothstep(uU - uS, uU + uS + 1e-5, v); if(uInv==1) m = 1.0 - m;
 vec4 o = uSal==0 ? vec4(vec3(m), 1.0) : uSal==1 ? c*m : vec4(vec3(m), m);
 fragColor = TDOutputSwizzle(o); }"""

    def uniforms(self):
        return {"uU": self.p("umbral"), "uS": self.p("suavidad"), "uCanal": self.pi("canal"),
                "uSal": self.pi("salida"), "uInv": int(bool(self.p("invertir")))}


@register
class Key(ShaderTOP):
    TYPE, LABEL, CAT = "top.key", "Key (croma / luma)", "Filtros"
    HELP = "Recorta por color (pantalla verde) o por brillo, dejando alfa limpio."
    INPUTS = [("Entrada", TOP)]
    PARAMS = [
        P("modo", "menu", "croma", "Modo", options=["croma", "luma"]),
        P("color", "rgb", [0.1, 0.8, 0.2], "Color a quitar"),
        P("tolerancia", "float", 0.15, "Tolerancia", 0, 1), P("suavidad", "float", 0.08, "Suavidad", 0, 0.5),
        P("despill", "float", 0.5, "Quitar reflejo", 0, 1), P("invertir", "bool", False, "Invertir"),
    ]
    SRC = """uniform vec3 uK; uniform float uT, uS, uD; uniform int uModo, uInv; out vec4 fragColor;
vec2 cbcr(vec3 c){ return vec2(-0.1687*c.r - 0.3313*c.g + 0.5*c.b, 0.5*c.r - 0.4187*c.g - 0.0813*c.b); }
void main(){ vec4 c = texture(sTD2DInputs[0], vUV.st); vec3 rgb = c.a > 1e-5 ? c.rgb/c.a : c.rgb; float a;
 if(uModo==0){ float d = distance(cbcr(rgb), cbcr(uK)); a = smoothstep(uT*0.5, (uT + uS)*0.5 + 1e-5, d);
   float l = sf_luma(rgb); vec3 kn = normalize(uK + 1e-4);
   float spill = max(0.0, dot(rgb, kn) - max(max(rgb.r*(1.0-kn.r), rgb.g*(1.0-kn.g)), rgb.b*(1.0-kn.b)));
   rgb = mix(rgb, rgb - kn*spill + vec3(spill)*0.33, uD*(1.0 - a*0.5)); rgb = max(rgb, 0.0); }
 else { a = smoothstep(uT, uT + uS + 1e-5, sf_luma(rgb)); }
 if(uInv==1) a = 1.0 - a; a *= c.a;
 fragColor = TDOutputSwizzle(vec4(rgb*a, a)); }"""

    def uniforms(self):
        return {"uK": tuple(self.p("color")), "uT": self.p("tolerancia"), "uS": self.p("suavidad"),
                "uD": self.p("despill"), "uModo": self.pi("modo"), "uInv": int(bool(self.p("invertir")))}


MODOS_COMP = ["sobre", "suma", "multiplicar", "pantalla", "diferencia", "resta", "aclarar", "oscurecer",
              "superponer", "mezcla"]


@register
class Composicion(ShaderTOP):
    TYPE, LABEL, CAT = "top.comp", "Composición", "Combinar"
    HELP = "Combina el Frente sobre el Fondo con modos de fusión (sobre, suma, multiplicar...)."
    INPUTS = [("Fondo", TOP), ("Frente", TOP)]
    PARAMS = [
        P("modo", "menu", "sobre", "Modo", options=MODOS_COMP),
        P("opacidad", "float", 1.0, "Opacidad frente", 0, 1),
        P("mezcla", "float", 0.5, "Mezcla (modo mezcla)", 0, 1),
    ]
    SRC = """uniform int uModo; uniform float uO, uM; out vec4 fragColor;
void main(){ vec4 A = texture(sTD2DInputs[0], vUV.st); vec4 B = texture(sTD2DInputs[1], vUV.st);
 if(uModo==9){ fragColor = TDOutputSwizzle(mix(A, B, uM)); return; }
 B *= uO;
 if(uModo==0){ fragColor = TDOutputSwizzle(B + A*(1.0 - B.a)); return; }
 if(uModo==1){ fragColor = TDOutputSwizzle(vec4(A.rgb + B.rgb, min(A.a + B.a, 1.0))); return; }
 float ab = A.a, as = B.a; vec3 cb = ab > 1e-5 ? A.rgb/ab : vec3(0.0); vec3 cs = as > 1e-5 ? B.rgb/as : vec3(0.0);
 vec3 r;
 if(uModo==2) r = cs*cb;
 else if(uModo==3) r = cs + cb - cs*cb;
 else if(uModo==4) r = abs(cb - cs);
 else if(uModo==5) r = max(cb - cs, 0.0);
 else if(uModo==6) r = max(cb, cs);
 else if(uModo==7) r = min(cb, cs);
 else r = mix(2.0*cb*cs, 1.0 - 2.0*(1.0 - cb)*(1.0 - cs), step(0.5, cb));
 vec3 co = (1.0 - ab)*as*cs + (1.0 - as)*ab*cb + as*ab*r;
 fragColor = TDOutputSwizzle(vec4(co, as + ab - as*ab)); }"""

    def uniforms(self):
        return {"uModo": self.pi("modo"), "uO": self.p("opacidad"), "uM": self.p("mezcla")}


@register
class Transformar(ShaderTOP):
    TYPE, LABEL, CAT = "top.transformar", "Transformar", "Filtros"
    HELP = "Mover, escalar y rotar la imagen."
    INPUTS = [("Entrada", TOP)]
    PARAMS = [
        P("trasladar", "xy", [0, 0], "Trasladar"), P("escala", "xy", [1, 1], "Escala"),
        P("rotar", "float", 0.0, "Rotar", -180, 180), P("pivote", "xy", [0.5, 0.5], "Pivote"),
        P("borde", "menu", "transparente", "Borde", options=["transparente", "repetir", "espejo", "estirar"]),
    ]
    SRC = """uniform vec2 uT, uS, uP; uniform float uR; uniform int uBorde; out vec4 fragColor;
void main(){ float asp = uTDOutputInfo.res.z/uTDOutputInfo.res.w; vec2 p = vUV.st - uP - uT; p.x *= asp;
 float a = -radians(uR); p = mat2(cos(a), sin(a), -sin(a), cos(a))*p; p.x /= asp; p /= max(abs(uS), vec2(1e-4))*sign(uS + 1e-9); p += uP;
 if(uBorde==0 && (any(lessThan(p, vec2(0.0))) || any(greaterThan(p, vec2(1.0))))){ fragColor = vec4(0.0); return; }
 if(uBorde==1) p = fract(p);
 if(uBorde==2) p = 1.0 - abs(mod(p, 2.0) - 1.0);
 fragColor = TDOutputSwizzle(texture(sTD2DInputs[0], clamp(p, 0.0, 1.0))); }"""

    def uniforms(self):
        return {"uT": tuple(self.p("trasladar")), "uS": tuple(self.p("escala")), "uR": self.p("rotar"),
                "uP": tuple(self.p("pivote")), "uBorde": self.pi("borde")}


@register
class Espejo(ShaderTOP):
    TYPE, LABEL, CAT = "top.espejo", "Espejo / caleidoscopio", "Filtros"
    HELP = "Refleja la imagen o la convierte en caleidoscopio."
    INPUTS = [("Entrada", TOP)]
    PARAMS = [
        P("modo", "menu", "horizontal", "Modo", options=["horizontal", "vertical", "cuatro", "caleidoscopio"]),
        P("lado", "bool", False, "Invertir lado"), P("segmentos", "int", 6, "Segmentos", 2, 24),
        P("rotar", "float", 0.0, "Rotar", -180, 180), P("centro", "xy", [0.5, 0.5], "Centro"),
    ]
    SRC = """uniform int uModo, uLado; uniform float uSeg, uRot; uniform vec2 uC; out vec4 fragColor;
void main(){ vec2 uv = vUV.st; float asp = uTDOutputInfo.res.z/uTDOutputInfo.res.w;
 if(uModo==0 || uModo==2){ float x = uv.x - uC.x; uv.x = uC.x + (uLado==1 ? abs(x) : -abs(x)); }
 if(uModo==1 || uModo==2){ float y = uv.y - uC.y; uv.y = uC.y + (uLado==1 ? abs(y) : -abs(y)); }
 if(uModo==3){ vec2 p = uv - uC; p.x *= asp; float r = length(p); float a = atan(p.y, p.x) + radians(uRot);
   float s = 6.2831853/uSeg; a = mod(a, s); a = abs(a - s*0.5); p = r*vec2(cos(a), sin(a)); p.x /= asp; uv = uC + p; }
 uv = 1.0 - abs(mod(uv, 2.0) - 1.0);
 fragColor = TDOutputSwizzle(texture(sTD2DInputs[0], uv)); }"""

    def uniforms(self):
        return {"uModo": self.pi("modo"), "uLado": int(bool(self.p("lado"))), "uSeg": float(self.p("segmentos")),
                "uRot": self.p("rotar"), "uC": tuple(self.p("centro"))}


BLUR_SRC = """uniform vec2 uDir; uniform float uRad; out vec4 fragColor;
void main(){ vec2 px = uTDOutputInfo.res.xy; vec4 s = vec4(0.0); float wsum = 0.0;
 float step_ = max(uRad/12.0, 0.0);
 for(int i=-12;i<=12;i++){ float x = float(i); float w = exp(-x*x/(2.0*36.0));
   s += texture(sTD2DInputs[0], vUV.st + uDir*px*x*step_)*w; wsum += w; }
 fragColor = s/wsum; }"""


@register
class Desenfoque(TOPBase):
    TYPE, LABEL, CAT = "top.desenfoque", "Desenfoque (blur)", "Filtros"
    HELP = "Desenfoque gaussiano."
    INPUTS = [("Entrada", TOP)]
    PARAMS = [P("radio", "float", 10.0, "Radio (px)", 0, 100), P("direccion", "menu", "ambas", "Dirección",
                                                                    options=["ambas", "horizontal", "vertical"])]

    def cook(self):
        src = self.input_tex(0)
        fbo = self.target()
        self.target(attr="tmp")
        prog = self.gpu.program(BLUR_SRC)
        r = self.p("radio") * self.graph.res[1] / 1080
        d = self.p("direccion")
        if d == "vertical":
            self.gpu.run(prog, fbo, [src], {"uDir": (0.0, 1.0), "uRad": r})
            return
        self.gpu.run(prog, self.tmp_fbo if d == "ambas" else fbo, [src], {"uDir": (1.0, 0.0), "uRad": r})
        if d == "ambas":
            self.gpu.run(prog, fbo, [self.tmp], {"uDir": (0.0, 1.0), "uRad": r})


BLOOM_PRE = """uniform float uU, uS; out vec4 fragColor;
void main(){ vec2 px = uTD2DInfos[0].res.xy; vec4 c = vec4(0.0);
 c += texture(sTD2DInputs[0], vUV.st + px*vec2(-0.5,-0.5)); c += texture(sTD2DInputs[0], vUV.st + px*vec2(0.5,-0.5));
 c += texture(sTD2DInputs[0], vUV.st + px*vec2(-0.5,0.5)); c += texture(sTD2DInputs[0], vUV.st + px*vec2(0.5,0.5)); c *= 0.25;
 float l = max(max(c.r, c.g), c.b); float k = smoothstep(uU - uS, uU + uS + 1e-5, l);
 fragColor = vec4(c.rgb*k, 1.0); }"""
BLOOM_DOWN = """uniform float uSpread; out vec4 fragColor;
void main(){ vec2 h = uTD2DInfos[0].res.xy*uSpread; vec2 uv = vUV.st; vec4 s = texture(sTD2DInputs[0], uv)*4.0;
 s += texture(sTD2DInputs[0], uv - h); s += texture(sTD2DInputs[0], uv + h);
 s += texture(sTD2DInputs[0], uv + vec2(h.x, -h.y)); s += texture(sTD2DInputs[0], uv - vec2(h.x, -h.y));
 fragColor = s/8.0; }"""
BLOOM_UP = """uniform float uSpread; out vec4 fragColor;
void main(){ vec2 h = uTD2DInfos[0].res.xy*uSpread; vec2 uv = vUV.st; vec4 s = vec4(0.0);
 s += texture(sTD2DInputs[0], uv + vec2(-h.x*2.0, 0.0)); s += texture(sTD2DInputs[0], uv + vec2(-h.x, h.y))*2.0;
 s += texture(sTD2DInputs[0], uv + vec2(0.0, h.y*2.0)); s += texture(sTD2DInputs[0], uv + vec2(h.x, h.y))*2.0;
 s += texture(sTD2DInputs[0], uv + vec2(h.x*2.0, 0.0)); s += texture(sTD2DInputs[0], uv + vec2(h.x, -h.y))*2.0;
 s += texture(sTD2DInputs[0], uv + vec2(0.0, -h.y*2.0)); s += texture(sTD2DInputs[0], uv + vec2(-h.x, -h.y))*2.0;
 fragColor = s/12.0 + texture(sTD2DInputs[1], uv); }"""
BLOOM_FIN = """uniform float uI; uniform vec3 uTinte; uniform int uSolo; out vec4 fragColor;
void main(){ vec4 c = texture(sTD2DInputs[0], vUV.st); vec3 b = texture(sTD2DInputs[1], vUV.st).rgb*uI*uTinte;
 if(uSolo==1){ fragColor = vec4(b, 1.0); return; }
 fragColor = TDOutputSwizzle(vec4(c.rgb + b, max(c.a, clamp(max(max(b.r, b.g), b.b), 0.0, 1.0)))); }"""


@register
class Bloom(TOPBase):
    TYPE, LABEL, CAT = "top.bloom", "Bloom (resplandor)", "Filtros"
    HELP = "Resplandor de las zonas brillantes, en coma flotante (no se quema)."
    INPUTS = [("Entrada", TOP)]
    PARAMS = [
        P("umbral", "float", 0.6, "Umbral", 0, 2), P("suavidad", "float", 0.2, "Suavidad", 0, 1),
        P("intensidad", "float", 1.0, "Intensidad", 0, 5), P("tamano", "int", 6, "Tamaño", 1, 8),
        P("difusion", "float", 1.0, "Difusión", 0.5, 2), P("tinte", "rgb", [1, 1, 1], "Tinte"),
        P("solo_bloom", "bool", False, "Ver solo el bloom"),
    ]

    def cook(self):
        src = self.input_tex(0) or self.gpu.black
        fbo = self.target()
        w, h = self.graph.res
        n = int(self.p("tamano"))
        sizes = []
        sw, sh = max(1, w // 2), max(1, h // 2)
        for i in range(n + 1):
            sizes.append((max(1, sw), max(1, sh)))
            sw, sh = sw // 2, sh // 2
        levels = getattr(self, "_lv", None)
        if levels is None or [t.size for t, _ in levels] != sizes:
            self.gpu.idle()
            if levels:
                for t, f in levels:
                    t.release(); f.release()
                for t, f in self._up:
                    t.release(); f.release()
            self._lv = [(lambda t: (t, self.ctx.framebuffer([t])))(self.gpu.texture(s)) for s in sizes]
            self._up = [(lambda t: (t, self.ctx.framebuffer([t])))(self.gpu.texture(s)) for s in sizes]
        g = self.gpu
        sp = self.p("difusion")
        g.run(g.program(BLOOM_PRE), self._lv[0][1], [src], {"uU": self.p("umbral"), "uS": self.p("suavidad")})
        down = g.program(BLOOM_DOWN)
        for i in range(1, len(sizes)):
            g.run(down, self._lv[i][1], [self._lv[i - 1][0]], {"uSpread": sp})
        up = g.program(BLOOM_UP)
        prev = self._lv[-1][0]
        for i in range(len(sizes) - 2, -1, -1):
            g.run(up, self._up[i][1], [prev, self._lv[i][0]], {"uSpread": sp})
            prev = self._up[i][0]
        g.run(g.program(BLOOM_FIN), fbo, [src, prev],
              {"uI": self.p("intensidad") * 1.5 / (n + 1), "uTinte": tuple(self.p("tinte")),
               "uSolo": int(bool(self.p("solo_bloom")))})

    def release(self):
        self.gpu.idle()
        for attr in ("_lv", "_up"):
            for t, f in (getattr(self, attr, None) or []):
                t.release(); f.release()
            setattr(self, attr, None)
        super().release()


RGBD_SRC = """uniform vec2 uOR, uOB; uniform float uMezcla; out vec4 fragColor;
void main(){ vec2 uv = vUV.st; vec2 px = uTDOutputInfo.res.xy;
 vec4 r = texture(sTD2DInputs[0], uv + uOR*px); vec4 g = texture(sTD2DInputs[1], uv); vec4 b = texture(sTD2DInputs[2], uv + uOB*px);
 vec4 o = vec4(r.r, g.g, b.b, max(max(r.a, g.a), b.a));
 vec4 c = texture(sTD2DInputs[1], uv);
 fragColor = TDOutputSwizzle(mix(c, o, uMezcla)); }"""


@register
class RGBRetraso(TOPBase):
    TYPE, LABEL, CAT = "top.rgbdelay", "RGB Delay", "Filtros"
    HELP = "Separa los canales rojo y azul en el tiempo y en el espacio."
    INPUTS = [("Entrada", TOP)]
    PARAMS = [
        P("retraso", "int", 4, "Retraso (cuadros)", 0, 15),
        P("desp_rojo", "xy", [6, 0], "Desplazar rojo (px)"), P("desp_azul", "xy", [-6, 0], "Desplazar azul (px)"),
        P("mezcla", "float", 1.0, "Mezcla", 0, 1),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self.ring, self.head = [], 0

    def cook(self):
        src = self.input_tex(0) or self.gpu.black
        d = int(self.p("retraso"))
        k = 2 * d + 1
        res = tuple(self.graph.res)
        if len(self.ring) != k or (self.ring and self.ring[0][0].size != res):
            self.gpu.idle()
            for t, f in self.ring:
                t.release(); f.release()
            self.ring = []
            for _ in range(k):
                t = self.gpu.texture(res, "f1")
                f = self.ctx.framebuffer([t])
                copiar(self.gpu, src, f)
                self.ring.append((t, f))
            self.head = 0
        self.head = (self.head + 1) % k
        copiar(self.gpu, src, self.ring[self.head][1])
        r = self.ring[self.head][0]
        g = self.ring[(self.head - d) % k][0]
        b = self.ring[(self.head - 2 * d) % k][0]
        s = self.graph.res[1] / 1080
        self.gpu.run(self.gpu.program(RGBD_SRC), self.target(), [r, g, b],
                     {"uOR": tuple(v * s for v in self.p("desp_rojo")), "uOB": tuple(v * s for v in self.p("desp_azul")),
                      "uMezcla": self.p("mezcla")})

    def release(self):
        self.gpu.idle()
        for t, f in self.ring:
            t.release(); f.release()
        self.ring = []
        super().release()


FB_SRC = """uniform float uDecay, uZoom, uRot; uniform vec2 uDesp; uniform vec3 uTinte; out vec4 fragColor;
void main(){ float asp = uTDOutputInfo.res.z/uTDOutputInfo.res.w; vec2 p = vUV.st - 0.5 - uDesp; p.x *= asp;
 float a = -radians(uRot); p = mat2(cos(a), sin(a), -sin(a), cos(a))*p; p.x /= asp; p = p/uZoom + 0.5;
 vec4 c = (any(lessThan(p, vec2(0.0))) || any(greaterThan(p, vec2(1.0)))) ? vec4(0.0) : texture(sTD2DInputs[0], p);
 fragColor = c*vec4(uTinte, 1.0)*uDecay; }"""


@register
class Feedback(TOPBase):
    TYPE, LABEL, CAT = "top.feedback", "Feedback", "Combinar"
    HELP = ("Devuelve el cuadro anterior de lo que le conectes. Úsalo dentro de un bucle: "
            "Composición(Fondo=video, Frente=feedback) → feedback. Trae zoom, giro y decaimiento integrados.")
    INPUTS = [("Fuente (cuadro anterior)", TOP)]
    COOK_INPUTS = False
    PARAMS = [
        P("decaimiento", "float", 0.92, "Decaimiento", 0, 1.0), P("zoom", "float", 1.01, "Zoom", 0.8, 1.2),
        P("rotar", "float", 0.0, "Rotar (°/cuadro)", -10, 10), P("desplazar", "xy", [0, 0], "Desplazar"),
        P("tinte", "rgb", [1, 1, 1], "Tinte"), P("reiniciar", "button", None, "Reiniciar"),
    ]

    def on_button(self, name):
        if name == "reiniciar":
            for f in (getattr(self, "tex_fbo", None), getattr(self, "back_fbo", None)):
                if f is not None:
                    f.use(); self.ctx.clear(0, 0, 0, 0)

    def cook(self):
        self.target()
        self.target(attr="back")

    def post_frame(self):
        src_node = self.inp(0)
        if src_node is None:
            return
        self.graph.cook(src_node)
        src = src_node.output_tex()
        if src is None or src is self.tex:
            return
        self.gpu.run(self.gpu.program(FB_SRC), self.back_fbo, [src],
                     {"uDecay": self.p("decaimiento"), "uZoom": self.p("zoom"), "uRot": self.p("rotar"),
                      "uDesp": tuple(self.p("desplazar")), "uTinte": tuple(self.p("tinte"))})
        self.tex, self.back = self.back, self.tex
        self.tex_fbo, self.back_fbo = self.back_fbo, self.tex_fbo


@register
class Bordes(ShaderTOP):
    TYPE, LABEL, CAT = "top.bordes", "Bordes (edge)", "Filtros"
    HELP = "Detecta contornos."
    INPUTS = [("Entrada", TOP)]
    PARAMS = [P("fuerza", "float", 2.0, "Fuerza", 0, 10), P("grosor", "float", 1.0, "Grosor", 0.5, 5),
              P("color", "rgb", [1, 1, 1], "Color"),
              P("mezcla", "float", 0.0, "Sobre original", 0, 1)]
    SRC = """uniform float uF, uG, uM; uniform vec3 uCol; out vec4 fragColor;
float L(vec2 o){ return sf_luma(texture(sTD2DInputs[0], vUV.st + o*uTDOutputInfo.res.xy*uG).rgb); }
void main(){ float gx = -L(vec2(-1,-1)) - 2.0*L(vec2(-1,0)) - L(vec2(-1,1)) + L(vec2(1,-1)) + 2.0*L(vec2(1,0)) + L(vec2(1,1));
 float gy = -L(vec2(-1,-1)) - 2.0*L(vec2(0,-1)) - L(vec2(1,-1)) + L(vec2(-1,1)) + 2.0*L(vec2(0,1)) + L(vec2(1,1));
 float e = clamp(length(vec2(gx, gy))*uF, 0.0, 1.0); vec4 c = texture(sTD2DInputs[0], vUV.st);
 fragColor = TDOutputSwizzle(vec4(c.rgb*uM + uCol*e, max(e, c.a*uM))); }"""

    def uniforms(self):
        return {"uF": self.p("fuerza"), "uG": self.p("grosor"), "uCol": tuple(self.p("color")), "uM": self.p("mezcla")}


@register
class Desplazar(ShaderTOP):
    TYPE, LABEL, CAT = "top.desplazar", "Desplazar (displace)", "Filtros"
    HELP = "Deforma la Fuente usando los canales rojo/verde del Mapa."
    INPUTS = [("Fuente", TOP), ("Mapa", TOP)]
    PARAMS = [P("cantidad", "float", 0.1, "Cantidad", -1, 1), P("centrado", "bool", True, "Mapa centrado en 0.5"),
              P("borde", "menu", "espejo", "Borde", options=["espejo", "repetir", "estirar"])]
    SRC = """uniform float uA; uniform int uCen, uBorde; out vec4 fragColor;
void main(){ vec2 m = texture(sTD2DInputs[1], vUV.st).rg; if(uCen==1) m -= 0.5; vec2 p = vUV.st + m*uA;
 if(uBorde==0) p = 1.0 - abs(mod(p, 2.0) - 1.0); else if(uBorde==1) p = fract(p); else p = clamp(p, 0.0, 1.0);
 fragColor = TDOutputSwizzle(texture(sTD2DInputs[0], p)); }"""

    def uniforms(self):
        return {"uA": self.p("cantidad"), "uCen": int(bool(self.p("centrado"))), "uBorde": self.pi("borde")}


@register
class Lookup(ShaderTOP):
    TYPE, LABEL, CAT = "top.lookup", "Lookup (colorear)", "Filtros"
    HELP = "Pinta la imagen según su brillo usando una Rampa conectada o dos colores."
    INPUTS = [("Entrada", TOP), ("Rampa", TOP)]
    PARAMS = [P("oscuro", "rgb", [0.05, 0.0, 0.2], "Color oscuro"), P("claro", "rgb", [1.0, 0.8, 0.3], "Color claro"),
              P("contraste", "float", 1.0, "Contraste", 0, 4), P("desplazar", "float", 0.0, "Desplazar", -1, 1)]
    SRC = """uniform vec3 uA, uB; uniform float uC, uD; uniform int uTieneRampa; out vec4 fragColor;
void main(){ vec4 c = texture(sTD2DInputs[0], vUV.st); float l = sf_luma(c.a > 1e-5 ? c.rgb/c.a : c.rgb);
 l = clamp((l - 0.5)*uC + 0.5 + uD, 0.0, 1.0);
 vec3 o = uTieneRampa==1 ? texture(sTD2DInputs[1], vec2(l, 0.5)).rgb : mix(uA, uB, l);
 fragColor = TDOutputSwizzle(vec4(o*c.a, c.a)); }"""

    def uniforms(self):
        return {"uA": tuple(self.p("oscuro")), "uB": tuple(self.p("claro")), "uC": self.p("contraste"),
                "uD": self.p("desplazar"), "uTieneRampa": int(self.inp(1) is not None)}


CANALES = ["rojo", "verde", "azul", "alfa", "luma", "0", "1"]


@register
class Canales(ShaderTOP):
    TYPE, LABEL, CAT = "top.canales", "Canales (reorder)", "Filtros"
    HELP = "Reordena o reemplaza los canales RGBA."
    INPUTS = [("Entrada", TOP)]
    PARAMS = [P("r", "menu", "rojo", "Rojo ←", options=CANALES), P("g", "menu", "verde", "Verde ←", options=CANALES),
              P("b", "menu", "azul", "Azul ←", options=CANALES), P("a", "menu", "alfa", "Alfa ←", options=CANALES)]
    SRC = """uniform ivec4 uSel; out vec4 fragColor;
float pick(vec4 c, int i){ return i==0?c.r: i==1?c.g: i==2?c.b: i==3?c.a: i==4?sf_luma(c.rgb): i==5?0.0: 1.0; }
void main(){ vec4 c = texture(sTD2DInputs[0], vUV.st);
 fragColor = TDOutputSwizzle(vec4(pick(c, uSel.x), pick(c, uSel.y), pick(c, uSel.z), pick(c, uSel.w))); }"""

    def uniforms(self):
        return {"uSel": (self.pi("r"), self.pi("g"), self.pi("b"), self.pi("a"))}


# ======================================================================= utilidades
@register
class Selector(TOPBase):
    TYPE, LABEL, CAT = "top.selector", "Selector (switch)", "Combinar"
    HELP = "Elige una de sus entradas por índice (se puede animar con una expresión)."
    INPUTS = [("0", TOP), ("1", TOP), ("2", TOP), ("3", TOP)]
    PARAMS = [P("indice", "int", 0, "Índice", 0, 3)]

    def cook(self):
        pass

    def output_tex(self):
        i = int(self.p("indice")) % 4
        return self.input_tex(i)


@register
class Null(TOPBase):
    TYPE, LABEL, CAT = "top.null", "Null", "Salida"
    HELP = "Pasa la imagen sin cambios (punto de referencia)."
    INPUTS = [("Entrada", TOP)]

    def output_tex(self):
        return self.input_tex(0)


@register
class Salida(TOPBase):
    TYPE, LABEL, CAT = "top.salida", "Salida (out)", "Salida"
    HELP = "Lo que llega aquí va al proyector y a la exportación. 'Pantalla' elige a qué salida va."
    INPUTS = [("Entrada", TOP)]
    PARAMS = [P("pantalla", "int", 1, "Pantalla", 1, 4)]

    def output_tex(self):
        return self.input_tex(0)


GLSL_DEFAULT = """// TouchDesigner-style GLSL: vUV, sTD2DInputs[], uTDOutputInfo and TDOutputSwizzle work the same.
// uTime is filled in automatically. u1..u4 are set on the Uniforms page.
uniform float uTime;
uniform vec4 u1;
out vec4 fragColor;
void main(){
    vec2 uv = vUV.st;
    vec4 c = texture(sTD2DInputs[0], uv);
    float onda = 0.5 + 0.5*sin(uv.x*20.0*u1.x + uTime*3.0);
    vec3 col = mix(c.rgb, vec3(uv, 0.5 + 0.5*sin(uTime)), onda*0.5);
    fragColor = TDOutputSwizzle(vec4(col, 1.0));
}
"""


@register
class GLSL(TOPBase):
    TYPE, LABEL, CAT = "top.glsl", "GLSL", "Código"
    HELP = "Shader de píxel propio. Pega tus GLSL de TouchDesigner casi sin cambios."
    INPUTS = [("Entrada 0", TOP), ("Entrada 1", TOP), ("Entrada 2", TOP), ("Código DAT", DAT)]
    PARAMS = [P("codigo", "code", GLSL_DEFAULT, "Código")] + [
        x for i in range(1, 5) for x in (P(f"n{i}", "str", f"u{i}", f"Nombre {i}", page="Uniforms"),
                                         P(f"v{i}", "xyzw", [1.0, 0.0, 0.0, 0.0], f"Valor {i}", -10, 10, page="Uniforms"))]

    def cook(self):
        dat = self.inp(3)
        code = dat.text() if dat is not None and hasattr(dat, "text") else self.p("codigo")
        src = limpiar_glsl(code)
        if src == getattr(self, "_bad", None):
            raise RuntimeError(self._bad_msg)
        try:
            prog = self.gpu.program(src)
        except Exception as ex:
            self._bad, self._bad_msg = src, "compile error:\n" + str(ex).strip()[-600:]
            raise RuntimeError(self._bad_msg)
        u = {"uTime": self.graph.t, "uTDTime": self.graph.t}
        for i in range(1, 5):
            name = (self.p(f"n{i}") or "").strip()
            if name and name in prog:
                v = list(self.p(f"v{i}"))
                n = getattr(prog[name], "dimension", 4)
                u[name] = v[0] if n == 1 else tuple(v[:n])
        ins = [self.input_tex(i) for i in range(3)]
        self.gpu.run(prog, self.target(), ins, u)
