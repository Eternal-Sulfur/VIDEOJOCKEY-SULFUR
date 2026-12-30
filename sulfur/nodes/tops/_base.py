"""SULFUR - 2D image nodes (TOP). Shared bases and helpers for this family."""
import copy
import moderngl
import numpy as np
from ...engine.core import Node, P, TOP


# ----------------------------------------------------------------------- Common page (like TD)
RES_MODOS = ["entrada", "proyecto", "octavo", "cuarto", "mitad", "2x", "4x", "8x", "personalizada"]
RES_ETIQUETAS = ["Use Input", "Project", "Eighth", "Quarter", "Half", "2X", "4X", "8X", "Custom Resolution"]
RES_FACTOR = {"entrada": 1.0, "proyecto": 1.0, "octavo": 0.125, "cuarto": 0.25, "mitad": 0.5,
              "2x": 2.0, "4x": 4.0, "8x": 8.0}
RES_MENU = ["-", "256x256", "512x512", "1024x1024", "1280x720", "1920x1080", "2560x1440", "3840x2160",
            "1080x1920", "2160x3840", "1080x1350", "1080x1080", "1280x1280"]
FORMATOS = ["entrada", "8", "16f", "32f"]
FORMATO_DTYPE = {"8": "f1", "16f": "f2", "32f": "f4"}
MAX_RES = 16384

COMMON_PARAMS = [
    P("res_modo", "menu", "entrada", "Output Resolution", options=RES_MODOS, option_labels=RES_ETIQUETAS,
      page="Common", help="Use Input: same size as the first input (or the project if it has none)."),
    P("res", "wh", [1920, 1080], "Resolution", 1, MAX_RES, page="Common",
      help="Width and height in pixels. Used when Output Resolution is Custom Resolution.",
      enable_if=("res_modo", ["personalizada"])),
    P("res_menu", "menu", "-", "Resolution Menu", options=RES_MENU,
      option_labels=["Choose a preset..."] + RES_MENU[1:], page="Common"),
    P("formato", "menu", "entrada", "Pixel Format", options=FORMATOS,
      option_labels=["Use Input", "8-bit fixed (RGBA8)", "16-bit float (RGBA16F)", "32-bit float (RGBA32F)"],
      page="Common"),
    P("suavizado", "menu", "lineal", "Input Smoothness", options=["lineal", "cercano", "mipmap"],
      option_labels=["Interpolate Pixels", "Nearest Pixel", "Mipmap Pixels"], page="Common"),
    P("extender", "menu", "sostener", "Input Extend", options=["sostener", "cero", "repetir", "espejo"],
      option_labels=["Hold", "Zero", "Repeat", "Mirror"], page="Common",
      help="What a node sees when it reads outside its inputs (edges, displace, transform...)."),
]


class TOPBase(Node):
    OUT = TOP
    CAT = "Imagen"
    DTYPE = "f2"
    COMMON = True
    RES_DEFECTO = None      # (ancho, alto): resolución con la que nace el nodo, como en TD; None = Use Input   # False for pass-through nodes (Null, Out, Switch): they have no image of their own

    def __init_subclass__(cls, **kw):
        """Every TOP gets the Common page (resolution, pixel format, input smoothness and extend)."""
        super().__init_subclass__(**kw)
        if cls.COMMON and not any(p.name == "res_modo" for p in cls.PARAMS):
            comunes = COMMON_PARAMS
            if cls.RES_DEFECTO:
                # como en TD: este generador nace con su propia resolución (Noise: 256x256), no la del proyecto
                comunes = [copy.copy(p) for p in COMMON_PARAMS]
                for p in comunes:
                    if p.name == "res_modo":
                        p.default = "personalizada"
                    elif p.name == "res":
                        p.default = list(cls.RES_DEFECTO)
            cls.PARAMS = list(cls.PARAMS) + comunes

    def on_load(self, params):
        """Proyectos guardados antes de la página Common: conservan el tamaño del proyecto."""
        if self.COMMON and self.RES_DEFECTO and "res_modo" not in params:
            self.vals["res_modo"] = "entrada"

    @property
    def gpu(self):
        return self.graph.gpu

    @property
    def ctx(self):
        return self.graph.gpu.ctx

    # --- Common page ------------------------------------------------------
    def on_param_change(self, name):
        if name == "res_menu" and self.vals.get("res_menu", "-") != "-":
            try:
                w, h = (int(x) for x in self.vals["res_menu"].split("x"))
                self.vals["res"] = [w, h]
                self.vals["res_modo"] = "personalizada"
                self.exprs.pop("res", None)
                self.exprs.pop("res_modo", None)
            except ValueError:
                pass
            self.vals["res_menu"] = "-"

    def ref_tex(self):
        """The first connected image input (TD's 'input' for Use Input)."""
        for i, (_, t) in enumerate(self.INPUTS):
            if t == TOP or (isinstance(t, tuple) and TOP in t):
                tx = self.input_tex(i)
                if tx is not None:
                    return tx
        return None

    def native_size(self):
        """Size of the node's own source (a video file, a camera). None for everything else."""
        return None

    def out_size(self):
        """Output resolution from the Common page."""
        if not self.COMMON:
            return tuple(self.graph.res)
        modo = self.p("res_modo")
        if modo == "personalizada":
            w, h = self.p("res")
        else:
            if modo == "proyecto":
                w, h = self.graph.res
            else:
                ref = self.native_size()
                if ref is None:
                    tx = self.ref_tex()
                    ref = tx.size if tx is not None else self.graph.res
                w, h = ref
            f = RES_FACTOR.get(modo, 1.0)
            w, h = w * f, h * f
        return (max(1, min(MAX_RES, int(round(w)))), max(1, min(MAX_RES, int(round(h)))))

    def out_dtype(self):
        if not self.COMMON:
            return self.DTYPE
        f = self.p("formato")
        if f in FORMATO_DTYPE:
            return FORMATO_DTYPE[f]
        tx = self.ref_tex()
        if tx is not None and tx.dtype in ("f1", "f2", "f4"):
            # SULFUR keeps its float pipeline: Use Input never drops below 16-bit float
            return "f4" if tx.dtype == "f4" else "f2"
        return self.DTYPE

    def sampler(self):
        if not self.COMMON:
            return None
        return self.gpu.sampler(self.p("suavizado"), self.p("extender"))

    def inputs_for_shader(self, n=3):
        """Input textures ready to be sampled (builds mipmaps when Input Smoothness is Mipmap)."""
        ins = [self.input_tex(i) for i in range(min(n, len(self.INPUTS)))]
        if self.COMMON and self.p("suavizado") == "mipmap":
            for t in ins:
                if t is not None:
                    t.build_mipmaps()
        return ins

    # --- output textures ---------------------------------------------------
    def target(self, size=None, attr="tex", dtype=None):
        size = tuple(size or self.out_size())
        dtype = dtype or self.out_dtype()
        tex = getattr(self, attr, None)
        if tex is None or tex.size != size or tex.dtype != dtype:
            self.gpu.idle()
            if tex is not None:
                tex.release()
                fb = getattr(self, attr + "_fbo", None)
                if fb is not None:
                    fb.release()
            tex = self.gpu.texture(size, dtype)
            setattr(self, attr, tex)
            setattr(self, attr + "_fbo", self.ctx.framebuffer([tex]))
            fb = getattr(self, attr + "_fbo")
            fb.use()
            self.ctx.clear(0, 0, 0, 0)
        return getattr(self, attr + "_fbo")

    def aspect(self):
        w, h = self.out_size()
        return w / h


class ShaderTOP(TOPBase):
    SRC = ""

    def uniforms(self):
        return {}

    def _clave_cache(self, u):
        """What the image depends on. None = always draw it (it uses time, or an input can change unseen).
        A ShaderTOP draws only when this changes: a still Ramp or a Reorder of still images costs nothing."""
        if "uTDTime" in self.SRC:
            return None
        versiones = []
        for i in range(len(self.INPUTS)):
            src = self.inp(i)
            if src is None:
                versiones.append(None)
                continue
            v = getattr(src, "_version", None)    # only ShaderTOPs keep one; anything else may change every frame
            if v is None or self.graph.con_fx(src):   # behind the Master FX it changes every frame
                return None
            versiones.append((src.id, v))
        return (id(self.SRC), repr(sorted(u.items())), tuple(self.out_size()), self.out_dtype(),
                self.p("suavizado") if self.COMMON else None, self.p("extender") if self.COMMON else None,
                tuple(versiones))

    def cook(self):
        ins = self.inputs_for_shader()
        u = self.uniforms()
        clave = self._clave_cache(u)
        if clave is not None and clave == getattr(self, "_clave", None) and getattr(self, "tex", None) is not None:
            return                                # nothing changed: last frame's image is still right
        fbo = self.target()
        prog = self.gpu.program(self.SRC)
        u["uTDTime"] = self.graph.t
        self.gpu.run(prog, fbo, ins, u, sampler=self.sampler())
        self._clave = clave
        self._version = getattr(self, "_version", 0) + 1


COPY_SRC = """
uniform vec2 uFlip;
out vec4 fragColor;
void main(){ vec2 uv = vUV.st; if(uFlip.y>0.5) uv.y = 1.0-uv.y; fragColor = texture(sTD2DInputs[0], uv); }
"""


def copiar(gpu, src, fbo, flip=False):
    gpu.run(gpu.program(COPY_SRC), fbo, [src], {"uFlip": (0.0, 1.0 if flip else 0.0)})


# ----------------------------------------------------------------------- video
FIT_SRC = """uniform int uModo; uniform vec2 uSrc; uniform int uEspejo; out vec4 fragColor;
void main(){ vec2 uv = vUV.st; vec2 o = uTDOutputInfo.res.zw; float ra = (uSrc.x/uSrc.y)/(o.x/o.y);
 vec2 s = vec2(1.0);
 if(uModo==0){ if(ra>1.0) s.x = 1.0/ra; else s.y = ra; }      // llenar (recorta)
 else if(uModo==1){ if(ra>1.0) s.y = ra; else s.x = 1.0/ra; } // encajar (bordes)
 vec2 p = (uv-0.5)*s+0.5;
 if(uEspejo==1) p.x = 1.0-p.x;
 if(any(lessThan(p, vec2(0.0))) || any(greaterThan(p, vec2(1.0)))) { fragColor = vec4(0.0); return; }
 fragColor = TDOutputSwizzle(texture(sTD2DInputs[0], vec2(p.x, 1.0-p.y))); }  // alfa: 1 en video, real en PNG"""


class _VideoBase(TOPBase):
    def native_size(self):
        L = getattr(self, "lector", None)
        if getattr(L, "w", 0) and getattr(L, "h", 0):
            return (L.w, L.h)            # el tamaño del archivo, aunque se suba reducido
        src = getattr(self, "src", None)
        return src.size if src is not None else None

    def _limitar(self, L):
        """Si la salida del nodo es bastante más chica que el video (p. ej. un clip 4K en un proyecto de
        1280x720), el hilo del video lo reduce antes de subirlo: cubre la salida a su resolución real,
        así que la imagen no pierde nada y se suben muchos menos datos por cuadro."""
        if not hasattr(L, "escala_a") or not L.w or not L.h:
            return
        ow, oh = self.out_size()
        ajuste = self.vals.get("ajuste", "llenar")
        if ajuste == "estirar":
            L.escala_a = (ow, oh) if ow < 0.8 * L.w and oh < 0.8 * L.h else None
            return
        k = (min if ajuste == "encajar" else max)(ow / L.w, oh / L.h)
        L.escala_a = (max(1, round(L.w * k)), max(1, round(L.h * k))) if k < 0.8 else None

    def _upload(self, fr):
        h, w = fr.shape[:2]
        c = fr.shape[2] if fr.ndim == 3 else 1
        if c == 1:
            fr = np.repeat(fr.reshape(h, w, 1), 3, axis=2)
            c = 3
        src = getattr(self, "src", None)
        if src is None or src.size != (w, h) or src.components != c:
            if src is not None:
                self.gpu.idle()
                src.release()
            self.src = self.ctx.texture((w, h), c, dtype="f1", alignment=1)
            self.src.swizzle = "BGRA" if c == 4 else "BGR1"
            self.src.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.src.write(np.ascontiguousarray(fr))      # sin .tobytes(): una copia menos por cuadro

    def _fit(self, espejo=False):
        fbo = self.target()
        src = getattr(self, "src", None)
        if src is None:                 # sin archivo: transparente (deja ver lo que haya detrás en un Composite)
            fbo.use()
            self.ctx.clear(0, 0, 0, 0)
            return
        modo = ["llenar", "encajar", "estirar"].index(self.p("ajuste"))
        self.gpu.run(self.gpu.program(FIT_SRC), fbo, [src],
                     {"uModo": modo, "uSrc": tuple(map(float, src.size)), "uEspejo": int(espejo)})
