"""SULFUR - neural models (shared file: announce changes).

Open models run with onnxruntime (DirectML on the GPU in Windows, else the CPU), downloaded once on first use
(sha256 checked) to %APPDATA%/SULFUR/modelos (or ~/.sulfur/modelos; SULFUR_MODELOS overrides it).

A node registers its models with `registrar(key, ...)`, giving how to turn an RGB uint8 image (top row first)
into the network's input and its output back into a float32 map. A `Motor` runs one frame at a time in its own
thread: live nodes `pedir()` a frame and `tomar()` the last result (the previous one is used meanwhile);
exports call `sincrono()` so every frame gets its own result. If a model can't be loaded (no onnxruntime, no
internet, damaged file) the Motor remembers it in `fallo` and the node falls back to whatever it does without
it.

GLSL helpers used by those nodes live here too (joint bilateral upsampling, temporal blend, blur).
"""
import hashlib
import importlib
import os
import subprocess
import sys
import threading
import time
import urllib.request

import numpy as np

MODELOS = {}
_INSTALAR = threading.Lock()
_intento_instalar = [False]


def asegurar_onnxruntime(motor=None):
    """Makes sure onnxruntime is installed in SULFUR's own Python (pip, no window, the first time it is missing),
    so the neural nodes work even if INSTALL.bat was not run again after updating. It is only imported by the
    worker process (engine/trabajador.py)."""
    import importlib.util
    if importlib.util.find_spec("onnxruntime") is not None:
        return
    with _INSTALAR:
        importlib.invalidate_caches()
        if importlib.util.find_spec("onnxruntime") is not None:
            return
        paquete = "onnxruntime-directml" if sys.platform == "win32" else "onnxruntime"
        if getattr(sys, "frozen", False) or _intento_instalar[0]:
            raise RuntimeError(f"{paquete} is not installed: run INSTALL.bat and restart SULFUR")
        _intento_instalar[0] = True
        if motor is not None:
            motor.estado = f"{motor.tema}: installing {paquete} (first time only, about a minute)..."
        r = subprocess.run([_python(), "-m", "pip", "install", "--disable-pip-version-check", paquete],
                           capture_output=True, text=True, creationflags=_SIN_VENTANA)
        if r.returncode != 0:
            ultima = (r.stderr or r.stdout or "").strip().splitlines()[-1:] or ["pip failed"]
            raise RuntimeError(f"could not install {paquete} ({ultima[0][:120]}): run INSTALL.bat")
        importlib.invalidate_caches()


_SIN_VENTANA = 0x08000000 if sys.platform == "win32" else 0      # CREATE_NO_WINDOW


def _python():
    """python.exe next to pythonw.exe (pip and the worker want real std streams)."""
    exe = sys.executable
    if os.path.basename(exe).lower() == "pythonw.exe":
        consola = os.path.join(os.path.dirname(exe), "python.exe")
        if os.path.exists(consola):
            return consola
    return exe


def _ajustes_ruta():
    return os.path.join(os.path.dirname(carpeta_modelos()), "neuronal.json")


def _gpu_permitida():
    if os.environ.get("SULFUR_NEURONAL_CPU"):
        return False
    try:
        import json
        with open(_ajustes_ruta()) as f:
            return bool(json.load(f).get("gpu", True))
    except Exception:
        return True


def _prohibir_gpu():
    try:
        import json
        with open(_ajustes_ruta(), "w") as f:
            json.dump({"gpu": False, "motivo": "the GPU inference worker crashed (graphics driver)"}, f)
    except Exception:
        pass


class _Proceso:
    """An inference worker process. Each Motor has its own, so a slow model (depth, ~100-300 ms) never makes a
    fast one (the person mask, a few ms) wait behind it: that queue was the effects' latency."""

    def __init__(self):
        self.lock = threading.Lock()
        self.p = None
        self.gpu = None
        self.aviso = ""
        self.aviso_t = 0.0

    def _arrancar(self):
        self.gpu = _gpu_permitida()
        guion = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trabajador.py")
        try:
            log = open(os.path.join(os.path.dirname(carpeta_modelos()), "trabajador.log"), "ab")
        except Exception:
            log = subprocess.DEVNULL
        self.p = subprocess.Popen([_python(), "-u", guion, "gpu" if self.gpu else "cpu"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=log, creationflags=_SIN_VENTANA)

    def _pedir(self, msg):
        from .trabajador import escribir, leer
        if self.p is None or self.p.poll() is not None:
            self._arrancar()
        escribir(self.p.stdin, msg)
        r = leer(self.p.stdout)
        if r is None:
            raise BrokenPipeError("the inference worker stopped")
        return r

    def correr(self, ruta, x):
        with self.lock:
            try:
                r = self._pedir(("run", ruta, x))
            except (BrokenPipeError, OSError):
                # the worker died (a driver crash on the GPU): never again on the GPU, retry on the CPU
                if self.p is not None:
                    try:
                        self.p.kill()
                    except Exception:
                        pass
                self.p = None
                if self.gpu:
                    _prohibir_gpu()
                    self.aviso = "GPU inference crashed (graphics driver): using the CPU from now on"
                    self.aviso_t = time.time()
                    r = self._pedir(("run", ruta, x))
                else:
                    raise RuntimeError("the inference worker crashed")
        if r[0] != "ok":
            raise RuntimeError(r[1])
        return r[1]


PROCESOS = []


def aviso():
    """A recent worker notice for the node's error line (shown for 10 s), or ''."""
    for p in PROCESOS:
        if time.time() - p.aviso_t < 10.0:
            return p.aviso
    return ""


def registrar(clave, archivo, nombre, url, sha, preparar, terminar):
    """preparar(rgb uint8 HxWx3 top-first) -> (input array, extra); terminar(output array, extra) -> float32 map.
    The network itself runs in the worker process; preparing and finishing run here."""
    MODELOS[clave] = {"archivo": archivo, "nombre": nombre, "url": url, "sha": sha,
                      "preparar": preparar, "terminar": terminar}


def carpeta_modelos():
    d = os.environ.get("SULFUR_MODELOS")
    if not d:
        if os.environ.get("APPDATA"):
            d = os.path.join(os.environ["APPDATA"], "SULFUR", "modelos")
        else:
            d = os.path.join(os.path.expanduser("~"), ".sulfur", "modelos")
    os.makedirs(d, exist_ok=True)
    return d


class Motor:
    """One background worker: downloads and loads its models, runs one frame at a time."""

    def __init__(self, tema="model"):
        self.tema = tema                # for the status text: "Depth", "Background"...
        self.lock = threading.Lock()
        self.evento = threading.Event()
        self.hilo = None
        self.pedido = None              # (dueno, modelo, rgb)
        self.resultados = {}            # dueno -> (modelo, map)
        self.sesiones = {}
        self.estado = ""                # text for the UI while downloading / loading
        self.fallo = {}                 # modelo -> error text (not retried)
        self.ms = {}                    # modelo -> inference time (ms, eased)
        self.proceso = _Proceso()       # its own worker process (started on the first run)
        PROCESOS.append(self.proceso)

    # ---- models ----
    def _descargar(self, modelo):
        m = MODELOS[modelo]
        ruta = os.path.join(carpeta_modelos(), m["archivo"])
        if os.path.exists(ruta):
            return ruta
        tmp = ruta + ".parcial"
        self.estado = f"{self.tema}: downloading the {m['nombre']} model..."
        with urllib.request.urlopen(m["url"], timeout=30) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            h, hecho = hashlib.sha256(), 0
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
                h.update(b)
                hecho += len(b)
                if total:
                    self.estado = f"{self.tema}: downloading the {m['nombre']} model {100 * hecho // total}%"
        if h.hexdigest() != m["sha"]:
            os.remove(tmp)
            raise RuntimeError(f"the downloaded {m['nombre']} model is damaged (checksum)")
        os.replace(tmp, ruta)
        return ruta

    def correr(self, modelo, rgb):
        """Runs the model now (this thread waits for the worker process). Raises on failure."""
        asegurar_onnxruntime(self)
        ruta = self._descargar(modelo)
        if modelo not in self.sesiones:
            self.estado = f"{self.tema}: loading the {MODELOS[modelo]['nombre']} model..."
        m = MODELOS[modelo]
        x, extra = m["preparar"](rgb)
        t0 = time.perf_counter()
        y = self.proceso.correr(ruta, np.ascontiguousarray(x, np.float32))
        ms = (time.perf_counter() - t0) * 1000.0
        if modelo in self.sesiones:      # the first run includes loading the model
            self.ms[modelo] = ms if modelo not in self.ms else self.ms[modelo] * 0.8 + ms * 0.2
        self.sesiones[modelo] = True
        self.estado = ""
        return m["terminar"](y, extra)

    def motivo(self, modelo):
        """Why a model is not available (short text for the node), or ''."""
        return self.fallo.get(modelo, "")

    def libre(self):
        return self.pedido is None

    def pedir(self, dueno, modelo, rgb):
        with self.lock:
            if self.pedido is not None:
                return False
            self.pedido = (dueno, modelo, rgb)
        if self.hilo is None or not self.hilo.is_alive():
            self.hilo = threading.Thread(target=self._bucle, daemon=True)
            self.hilo.start()
        self.evento.set()
        return True

    def tomar(self, dueno):
        with self.lock:
            return self.resultados.pop(dueno, None)

    def _bucle(self):
        while True:
            self.evento.wait(1.0)
            self.evento.clear()
            with self.lock:
                p = self.pedido
            if p is None:
                continue
            dueno, modelo, rgb = p
            try:
                if modelo not in self.fallo:
                    d = self.correr(modelo, rgb)
                    with self.lock:
                        self.resultados[dueno] = (modelo, d)
            except Exception as e:
                self.fallo[modelo] = str(e)
                self.estado = ""
            with self.lock:
                self.pedido = None

    def sincrono(self, modelo, rgb):
        """For exports: waits for the worker to be free, then runs in this thread. None on failure."""
        while not self.libre():
            time.sleep(0.002)
        if modelo in self.fallo:
            return None
        try:
            return self.correr(modelo, rgb)
        except Exception as e:
            self.fallo[modelo] = str(e)
            self.estado = ""
            return None


def leer_rgb(tex):
    """An 8-bit RGBA texture read back as RGB uint8, top row first."""
    a = np.frombuffer(tex.read(), np.uint8).reshape(tex.height, tex.width, 4)
    return np.ascontiguousarray(a[::-1, :, :3])


def subir_mapa(ctx, gpu, tex, mapa):
    """Uploads a float32 map (top row first) to a 1-channel float texture, (re)created when its size changes."""
    n = np.ascontiguousarray(mapa[::-1], np.float32)
    size = (n.shape[1], n.shape[0])
    if tex is None or tex.size != size:
        if tex is not None:
            gpu.idle()
            tex.release()
        tex = ctx.texture(size, 1, dtype="f4")
    tex.write(n.tobytes())
    return tex


GLSL_COMUN = """
float luma(vec3 c){ return dot(c, vec3(0.299, 0.587, 0.114)); }
vec3 despremult(vec4 c){ return c.a > 1e-4 ? c.rgb / c.a : vec3(0.0); }
// integer hash (PCG) on the float's bits: the usual fract(sin(...)) hash loses precision on real GPUs with big
// arguments (pixel coordinates x 300) and draws diagonal stripes; this one is exact everywhere
uint _pcg(uint v){ uint s = v*747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s)*277803737u;
                   return (w >> 22u) ^ w; }
float h21(vec2 p){ uvec2 q = floatBitsToUint(p); return float(_pcg(q.x ^ _pcg(q.y + 0x9E3779B9u)))/4294967295.0; }
vec2 h22(vec2 p){ uvec2 q = floatBitsToUint(p); uint a = _pcg(q.x ^ _pcg(q.y + 0x9E3779B9u));
                  return vec2(float(a), float(_pcg(a)))/4294967295.0; }
"""

# the input, unpremultiplied and clamped, at a model's size (8-bit target, then read back)
COPIA_SRC = GLSL_COMUN + """out vec4 fragColor;
void main(){ fragColor = vec4(clamp(despremult(texture(sTD2DInputs[0], vUV.st)), 0.0, 1.0), 1.0); }"""

# like COPIA_SRC, but only the box uCaja (u0, v0, u1, v1) of the input
COPIA_CAJA_SRC = GLSL_COMUN + """uniform vec4 uCaja; out vec4 fragColor;
void main(){ vec2 uv = mix(uCaja.xy, uCaja.zw, vUV.st);
             fragColor = vec4(clamp(despremult(texture(sTD2DInputs[0], uv)), 0.0, 1.0), 1.0); }"""

# joint bilateral upsampling (Kopf et al.): a low-res map (input 0), weights from distance and from how close
# each low-res guide color (input 1) is to this pixel's full-res color (input 2), so the map's edges snap to
# the picture's edges. uNitidez: how strictly colors must match.
JBU_SRC = GLSL_COMUN + """uniform float uNitidez; uniform vec4 uCaja; out vec4 fragColor;
void main(){
 vec2 bs = vec2(textureSize(sTD2DInputs[0], 0));
 // uCaja: the box of the picture the low-res map covers (0,0,1,1 = all of it); outside it the map is 0
 vec2 cuv = (vUV.st - uCaja.xy)/max(uCaja.zw - uCaja.xy, vec2(1e-5));
 if(any(lessThan(cuv, vec2(0.0))) || any(greaterThan(cuv, vec2(1.0)))){ fragColor = vec4(0.0, 0.0, 0.0, 1.0); return; }
 vec2 p = cuv*bs - 0.5;
 vec2 b = floor(p);
 vec3 gc = clamp(despremult(texture(sTD2DInputs[2], vUV.st)), 0.0, 1.0);
 float sw = 0.0, sd = 0.0;
 for(int j = -1; j <= 2; j++) for(int i = -1; i <= 2; i++){
   vec2 q = b + vec2(i, j);
   vec2 uvq = (q + 0.5)/bs;
   float d = texelFetch(sTD2DInputs[0], ivec2(clamp(q, vec2(0.0), bs - 1.0)), 0).r;
   vec3 g = texture(sTD2DInputs[1], uvq).rgb;
   vec2 dq = p - q;
   vec3 dg = gc - g;
   float w = exp(-dot(dq, dq)*0.5)*exp(-dot(dg, dg)*uNitidez) + 1e-5;
   sw += w; sd += w*d;
 }
 fragColor = vec4(sd/sw, 0.0, 0.0, 1.0);
}"""

# temporal blend of a map: small changes are flicker (eased by uK), big ones are motion (taken at once)
TEMPORAL_SRC = """uniform float uK, uReinicio; out vec4 fragColor;
void main(){
 float n = texture(sTD2DInputs[0], vUV.st).r;
 float v = texture(sTD2DInputs[1], vUV.st).r;
 float k = mix(uK, 1.0, smoothstep(0.04, 0.15, abs(n - v)));
 fragColor = vec4(uReinicio > 0.5 ? n : mix(v, n, k), 0.0, 0.0, 1.0);
}"""

DESENFOQUE_SRC = """uniform vec2 uDir; out vec4 fragColor;
void main(){
 vec2 tx = uDir/vec2(textureSize(sTD2DInputs[0], 0));
 const float w[5] = float[5](0.227, 0.195, 0.122, 0.054, 0.016);
 vec4 c = texture(sTD2DInputs[0], vUV.st)*w[0];
 for(int i = 1; i < 5; i++){
   c += texture(sTD2DInputs[0], vUV.st + tx*float(i))*w[i];
   c += texture(sTD2DInputs[0], vUV.st - tx*float(i))*w[i];
 }
 fragColor = c;
}"""
