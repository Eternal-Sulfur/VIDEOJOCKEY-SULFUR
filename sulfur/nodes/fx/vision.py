"""SULFUR - fx.vision: thermal camera, night vision and X-ray, driven by a depth map estimated from the image.

Depth: a neural monocular depth model run with onnxruntime in a background thread (DirectML on the GPU in
Windows, else the CPU). Two models, both free and downloaded once on first use:
  - Fast: MiDaS v2.1 small, 256x256 (MIT, Intel ISL). ~66 MB.
  - Quality: Depth Anything V2 Small, any size multiple of 14 (Apache-2.0; ONNX export by fabio-sim). ~99 MB.
Auto uses Quality (Fast live if this computer needs more than ~220 ms per frame for it); exports always use
Quality and wait for every frame's depth, so they are exact.
Without onnxruntime or a model the effect still works with a rough depth guessed from the image.

GPU passes:
  1. model input: the input at the model's size (8-bit), read back for the worker.
  2. joint bilateral upsampling: the model's low-res depth to half res, guided by the full-res colors (edges of
     the depth snap to the edges of the picture), then a temporal blend (Depth Smooth).
  3. signal (half res): heat / intensified light / density, plus the depth and a subject mask.
  4. glow: two separable blurs at quarter res (halos, bloom, X-ray thickness).
  5. output: palette, phosphor or film, sensor noise, tube, HUD.
"""
import hashlib
import math
import os
import threading
import time
import urllib.request

import numpy as np

from ...engine.core import P, register
from ._base import FXBase

MODELOS = {
    "rapido": {"archivo": "midas_v21_small_256.onnx", "nombre": "Fast",
               "url": "https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx",
               "sha": "2d8c6cb8f415229daf1eb041024208e2608c9f98e17c81cc7c6ecb449c56fd58"},
    "calidad": {"archivo": "depth_anything_v2_vits_dynamic.onnx", "nombre": "Quality",
                "url": "https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/"
                       "depth_anything_v2_vits_dynamic.onnx",
                "sha": "46c4e8eeda3a27f34701831b6a2ec7753d7b38779b215acb5633424703deed8f"},
}
MEDIA = np.array([0.485, 0.456, 0.406], np.float32)
DESV = np.array([0.229, 0.224, 0.225], np.float32)


def carpeta_modelos():
    d = os.environ.get("SULFUR_MODELOS")
    if not d:
        base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".sulfur")
        d = os.path.join(base, "SULFUR", "modelos") if os.environ.get("APPDATA") else os.path.join(base, "modelos")
    os.makedirs(d, exist_ok=True)
    return d


def tamano_modelo(modelo, aspecto, export):
    """Model input size (w, h)."""
    if modelo == "rapido":
        return (228, 228)          # + the 14 px margins = the model's 256x256
    alto = 364 if export else 196
    ancho = int(round(alto * aspecto / 14.0)) * 14
    return (max(14, min(ancho, 924)), alto)


class _Motor:
    """One depth worker for every Vision effect: downloads and loads the models, runs one frame at a time."""

    def __init__(self):
        self.lock = threading.Lock()
        self.evento = threading.Event()
        self.hilo = None
        self.pedido = None              # (dueno, modelo, rgb uint8 top-first)
        self.resultados = {}            # dueno -> (modelo, disparity float32 top-first)
        self.sesiones = {}
        self.estado = ""                # text for the UI while downloading / loading / on error
        self.fallo = {}                 # modelo -> error text (not retried every frame)
        self.ms = {}                    # modelo -> last inference time (ms)

    # ---- models ----
    def _descargar(self, modelo):
        m = MODELOS[modelo]
        ruta = os.path.join(carpeta_modelos(), m["archivo"])
        if os.path.exists(ruta):
            return ruta
        tmp = ruta + ".parcial"
        self.estado = f"Depth: downloading the {m['nombre']} model..."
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
                    self.estado = f"Depth: downloading the {m['nombre']} model {100 * hecho // total}%"
        if h.hexdigest() != m["sha"]:
            os.remove(tmp)
            raise RuntimeError("the downloaded depth model is damaged (checksum)")
        os.replace(tmp, ruta)
        return ruta

    def _sesion(self, modelo):
        s = self.sesiones.get(modelo)
        if s is not None:
            return s
        import onnxruntime as ort
        ruta = self._descargar(modelo)
        self.estado = f"Depth: loading the {MODELOS[modelo]['nombre']} model..."
        disp = ort.get_available_providers()
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, (os.cpu_count() or 2) - 1)
        s = None
        if "DmlExecutionProvider" in disp:
            try:
                so.enable_mem_pattern = False
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                s = ort.InferenceSession(ruta, so, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
            except Exception:
                s = None
        if s is None:
            s = ort.InferenceSession(ruta, so, providers=["CPUExecutionProvider"])
        self.sesiones[modelo] = s
        self.estado = ""
        return s

    def correr(self, modelo, rgb):
        """Disparity (bigger = nearer), top-first, same size as rgb. Raises on failure."""
        s = self._sesion(modelo)
        # a mirrored margin: the models invent a bright band along the frame's edges, it lands in the margin
        m = 14
        rgb = np.pad(rgb, ((m, m), (m, m), (0, 0)), mode="reflect")
        if modelo == "rapido":
            import cv2
            h0, w0 = rgb.shape[:2]
            rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
        x = (rgb.astype(np.float32) / 255.0 - MEDIA) / DESV
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        t0 = time.perf_counter()
        y = s.run(None, {s.get_inputs()[0].name: x})[0]
        ms = (time.perf_counter() - t0) * 1000.0
        self.ms[modelo] = ms if modelo not in self.ms else self.ms[modelo] * 0.8 + ms * 0.2
        d = np.asarray(y, np.float32).reshape(y.shape[-2], y.shape[-1])
        if modelo == "rapido":
            import cv2
            d = cv2.resize(d, (w0, h0), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(d[m:-m, m:-m])

    # ---- background ----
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
            except Exception as e:     # no onnxruntime, no internet, bad file: fall back to the rough depth
                self.fallo[modelo] = str(e)
                self.estado = ""
            with self.lock:
                self.pedido = None

    def sincrono(self, modelo, rgb):
        """For exports: wait for the worker to be free, then run in this thread."""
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


MOTOR = _Motor()

COMUN = """
float luma(vec3 c){ return dot(c, vec3(0.299, 0.587, 0.114)); }
vec3 despremult(vec4 c){ return c.a > 1e-4 ? c.rgb / c.a : vec3(0.0); }
float h21(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7)))*43758.5453); }
"""

COPIA_SRC = COMUN + """out vec4 fragColor;
void main(){ fragColor = vec4(clamp(despremult(texture(sTD2DInputs[0], vUV.st)), 0.0, 1.0), 1.0); }"""

# rough depth when there is no model: lower in the frame = nearer, dark and saturated = a bit nearer
FALSA_SRC = COMUN + """out vec4 fragColor;
void main(){
 vec3 c = texture(sTD2DInputs[0], vUV.st).rgb;
 float mx = max(max(c.r, c.g), c.b), mn = min(min(c.r, c.g), c.b);
 float n = 0.6*(1.0 - vUV.t) + 0.25*(1.0 - luma(c)) + 0.15*(mx - mn);
 fragColor = vec4(n, 0.0, 0.0, 1.0);
}"""

# joint bilateral upsampling (Kopf et al.): low-res depth, weights from distance and from how close each low-res
# guide color is to this pixel's full-res color, so depth edges follow the picture's edges
JBU_SRC = COMUN + """uniform float uK, uReinicio; out vec4 fragColor;
void main(){
 vec2 bs = vec2(textureSize(sTD2DInputs[0], 0));
 vec2 p = vUV.st*bs - 0.5;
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
   float w = exp(-dot(dq, dq)*0.5)*exp(-dot(dg, dg)*40.0) + 1e-5;
   sw += w; sd += w*d;
 }
 fragColor = vec4(sd/sw, 0.0, 0.0, 1.0);
}"""

TEMPORAL_SRC = """uniform float uK, uReinicio; out vec4 fragColor;
void main(){
 float n = texture(sTD2DInputs[0], vUV.st).r;
 float v = texture(sTD2DInputs[1], vUV.st).r;
 // small changes are flicker (smoothed), big ones are motion (taken at once: no ghost trails)
 float k = mix(uK, 1.0, smoothstep(0.04, 0.15, abs(n - v)));
 fragColor = vec4(uReinicio > 0.5 ? n : mix(v, n, k), 0.0, 0.0, 1.0);
}"""

# signal: r = heat / light / density, g = halo source, b = nearness, a = subject mask
SENAL_SRC = COMUN + """uniform int uModo; uniform float uProf, uPiel, uGanancia, uIR, uABC; out vec4 fragColor;
void main(){
 vec3 c = clamp(despremult(texture(sTD2DInputs[0], vUV.st)), 0.0, 4.0);
 float l = luma(c);
 float n = texture(sTD2DInputs[1], vUV.st).r;
 // subject mask: near AND upright. The ground also gets near towards the bottom of the frame, but its depth
 // changes fast going up; people, posts and walls keep the same depth along their height.
 vec2 tx = 1.0/vec2(textureSize(sTD2DInputs[1], 0));
 float n1 = texture(sTD2DInputs[1], vUV.st + vec2(0.0, 6.0*tx.y)).r;
 float n0 = texture(sTD2DInputs[1], vUV.st - vec2(0.0, 6.0*tx.y)).r;
 float dy = 2.0*max(abs(n1 - n), abs(n - n0));     // one-sided too, so the frame's edge rows are not "upright"
 float erguido = 1.0 - smoothstep(0.02, 0.06, dy);
 float mascara = smoothstep(0.3, 0.65, n)*erguido;
 float s = 0.0, halo = 0.0;
 if(uModo == 0){                        // thermal base: light and skin (depth is added in the output pass)
   float y = l, cb = 0.5 - 0.169*c.r - 0.331*c.g + 0.5*c.b, cr = 0.5 + 0.5*c.r - 0.419*c.g - 0.081*c.b;
   float piel = smoothstep(0.02, 0.0, abs(cb - 0.40) - 0.08)*smoothstep(0.02, 0.0, abs(cr - 0.60) - 0.07)
              * smoothstep(0.12, 0.3, y);
   s = 0.1 + 0.42*l*(1.0 - 0.4*uProf);
   s += piel*uPiel*0.45*(0.35 + 0.65*n);
   s += smoothstep(0.88, 1.0, l)*0.35;            // lamps and lit windows burn
   halo = max(s - 0.6, 0.0);
 } else if(uModo == 1){                 // night vision: intensified light plus an IR lamp that falls off with depth
   vec2 d = (vUV.st - 0.5)*vec2(1.6, 1.0);
   float cono = exp(-dot(d, d)*2.2);
   float gan = uGanancia*uABC;              // automatic brightness control: dark scenes get more gain
   s = l*gan + uIR*n*n*cono*(0.6 + 0.6*uGanancia);
   halo = max(l*gan - 0.75, 0.0);
 } else if(uModo == 2){                 // X-ray: dark cloth and shadows read dense
   s = 1.0 - clamp(l, 0.0, 1.0);
   halo = mascara;
 } else {
   s = n;
 }
 fragColor = vec4(s, halo, n, mascara);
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

SALIDA_SRC = COMUN + """uniform int uModo, uPaleta, uFosforo, uTubo, uHud, uInvertir;
uniform float uPielBlanca, uProf, uGanancia, uContraste, uDetalle, uBrillo, uRuido, uResol, uNiebla, uFrame, uTmin, uTmax;
out vec4 fragColor;
vec2 RES; vec2 TX;
const int GLIFOS[14] = int[14](31599, 11415, 29671, 29647, 23497, 31183, 31215, 29257, 31727, 31695, 2, 31015,
                               27648, 448);

vec3 paleta(float t){
 t = clamp(t, 0.0, 1.0);
 if(uInvertir > 0) t = 1.0 - t;
 vec3 k[7];
 if(uPaleta == 0) return vec3(t);
 if(uPaleta == 1) return vec3(1.0 - t);
 if(uPaleta == 2){ k[0]=vec3(0.0); k[1]=vec3(0.10,0.0,0.36); k[2]=vec3(0.50,0.0,0.56); k[3]=vec3(0.86,0.16,0.20);
   k[4]=vec3(0.98,0.50,0.0); k[5]=vec3(1.0,0.86,0.20); k[6]=vec3(1.0,1.0,0.92); }
 else if(uPaleta == 3){ k[0]=vec3(0.0); k[1]=vec3(0.0,0.0,0.75); k[2]=vec3(0.0,0.75,1.0); k[3]=vec3(0.0,0.9,0.2);
   k[4]=vec3(1.0,0.95,0.0); k[5]=vec3(1.0,0.15,0.0); k[6]=vec3(1.0,1.0,1.0); }
 else if(uPaleta == 4){ k[0]=vec3(0.0,0.02,0.10); k[1]=vec3(0.0,0.12,0.40); k[2]=vec3(0.05,0.40,0.80);
   k[3]=vec3(0.35,0.80,1.0); k[4]=vec3(0.85,0.75,0.40); k[5]=vec3(1.0,0.62,0.10); k[6]=vec3(1.0,0.95,0.80); }
 else { k[0]=vec3(0.0); k[1]=vec3(0.25,0.0,0.0); k[2]=vec3(0.62,0.02,0.0); k[3]=vec3(0.92,0.18,0.0);
   k[4]=vec3(1.0,0.48,0.0); k[5]=vec3(1.0,0.80,0.25); k[6]=vec3(1.0,1.0,0.95); }
 float x = t*6.0; int i = int(min(floor(x), 5.0));
 return mix(k[i], k[i + 1], smoothstep(0.0, 1.0, x - float(i)));
}

// one 3x5 glyph cell: px in glyph pixels from its top-left
float glifo(int g, vec2 px){
 if(px.x < 0.0 || px.y < 0.0 || px.x >= 3.0 || px.y >= 5.0) return 0.0;
 int bit = 14 - (int(px.y)*3 + int(px.x));
 return float((GLIFOS[g] >> bit) & 1);
}
// a temperature like 36.4 C at top-left o (pixels, y down), glyphs s pixels big
float temperatura(float v, vec2 frag, vec2 o, float s){
 vec2 p = (frag - o)/s;
 int g[7]; int n = 0;
 float a = abs(v);
 int d10 = int(floor(a/10.0)) % 10, d1 = int(floor(a)) % 10, d01 = int(floor(a*10.0)) % 10;
 if(v < 0.0) g[n++] = 13;
 if(d10 > 0) g[n++] = d10;
 g[n++] = d1; g[n++] = 10; g[n++] = d01; g[n++] = 12; g[n++] = 11;
 float c = 0.0;
 for(int i = 0; i < 7; i++){ if(i < n) c = max(c, glifo(g[i], p - vec2(float(i)*4.0, 0.0))); }
 return c;
}

// skin by color (YCbCr), on a slightly blurred sample, only where the depth says there is a subject
// (beige walls and wood have skin colors too)
float pielBlanca(vec2 uv, float sujeto){
 vec3 c = vec3(0.0);
 for(int k = 0; k < 4; k++){
   vec2 o = vec2(k == 0 ? 2.0 : (k == 1 ? -2.0 : 0.0), k == 2 ? 2.0 : (k == 3 ? -2.0 : 0.0))*TX;
   c += clamp(despremult(texture(sTD2DInputs[0], uv + o)), 0.0, 1.0);
 }
 c *= 0.25;
 float y = luma(c), cb = 0.5 - 0.169*c.r - 0.331*c.g + 0.5*c.b, cr = 0.5 + 0.5*c.r - 0.419*c.g - 0.081*c.b;
 float piel = smoothstep(0.025, 0.0, abs(cb - 0.40) - 0.07)*smoothstep(0.025, 0.0, abs(cr - 0.60) - 0.065)
            * smoothstep(0.1, 0.25, y);
 return piel*smoothstep(0.05, 0.35, sujeto);
}

float calor(vec2 uv){
 // thermal sensor: soft low resolution (Sensor Res), halo around hot things
 vec4 g = texture(sTD2DInputs[2], uv);
 vec4 s = texture(sTD2DInputs[1], uv);
 s.rg = mix(s.rg, g.rg, 0.75*uResol);        // a small sensor: soft, not blocky
 // what stands out in depth is warm: the subject mask, or anything nearer than its surroundings
 float objeto = max(s.a, smoothstep(0.02, 0.12, s.b - g.b));
 float h = s.r + uProf*(0.6*objeto + 0.12*s.b);
 h += (g.g + 0.35*g.a*uProf)*uBrillo*0.9;
 h = (h - 0.45)*uContraste + 0.45 + (uGanancia - 1.0)*0.2;
 return h;
}

void main(){
 RES = uTDOutputInfo.res.zw; TX = uTDOutputInfo.res.xy;
 vec2 uv = vUV.st;
 vec2 frag = vec2(gl_FragCoord.x, RES.y - gl_FragCoord.y);
 vec3 c;
 // visible-light detail (high-pass of the input), used by every mode
 float lc = luma(despremult(texture(sTD2DInputs[0], uv)));
 float lv = 0.25*(luma(despremult(texture(sTD2DInputs[0], uv + vec2(2.0, 0.0)*TX)))
                + luma(despremult(texture(sTD2DInputs[0], uv - vec2(2.0, 0.0)*TX)))
                + luma(despremult(texture(sTD2DInputs[0], uv + vec2(0.0, 2.0)*TX)))
                + luma(despremult(texture(sTD2DInputs[0], uv - vec2(0.0, 2.0)*TX))));
 float hp = lc - lv;
 float grano = h21(floor(frag) + vec2(uFrame*0.618, uFrame*1.37)) - 0.5;

 if(uModo == 0){
   float h = calor(uv);
   h += abs(hp)*uDetalle*2.2;                                       // MSX-style visible edges
   h += (h21(vec2(floor(frag.x), 7.0)) - 0.5)*0.025*uRuido;         // fixed-pattern column noise
   h += grano*0.07*uRuido;
   c = paleta(h);
   if(uHud > 0){
     // crosshair and spot temperature at the center, palette bar with the range on the right
     vec2 m = RES*0.5;
     vec2 d = abs(frag - m);
     float s = max(1.0, floor(RES.y/360.0));
     float cruz = (d.y < 0.75*s && d.x > 5.0*s && d.x < 20.0*s) || (d.x < 0.75*s && d.y > 5.0*s && d.y < 20.0*s)
                ? 1.0 : 0.0;
     float hc = 0.0;
     for(int j = -1; j <= 1; j++) for(int i = -1; i <= 1; i++) hc += calor(vec2(0.5) + vec2(i, j)*TX*6.0);
     hc /= 9.0;
     float tc = mix(uTmin, uTmax, clamp(hc, 0.0, 1.0));
     float txt = temperatura(tc, frag, m + vec2(24.0, 8.0)*s, 2.0*s);
     float x0 = RES.x - 30.0*s, x1 = RES.x - 22.0*s, y0 = RES.y*0.18, y1 = RES.y*0.82;
     if(frag.x > x0 && frag.x < x1 && frag.y > y0 && frag.y < y1) c = paleta(1.0 - (frag.y - y0)/(y1 - y0));
     float marco = (frag.x > x0 - s && frag.x < x1 + s && frag.y > y0 - s && frag.y < y1 + s)
                 && !(frag.x > x0 && frag.x < x1 && frag.y > y0 && frag.y < y1) ? 1.0 : 0.0;
     txt = max(txt, temperatura(uTmax, frag, vec2(x0 - 34.0*s, y0 - 2.0*s), 1.5*s));
     txt = max(txt, temperatura(uTmin, frag, vec2(x0 - 34.0*s, y1 - 6.0*s), 1.5*s));
     float hud = max(max(cruz, txt), marco);
     // a dark outline so the HUD reads on any palette
     float sombra = 0.0;
     for(int k = 0; k < 4; k++){
       vec2 o = vec2(k == 0 ? s : (k == 1 ? -s : 0.0), k == 2 ? s : (k == 3 ? -s : 0.0));
       sombra = max(sombra, temperatura(tc, frag + o, m + vec2(24.0, 8.0)*s, 2.0*s));
     }
     c = mix(c, vec3(0.0), sombra*0.6);
     c = mix(c, vec3(1.0), hud);
   }
 } else if(uModo == 1){
   // tube optics: slight barrel distortion
   vec2 dc = uv - 0.5;
   vec2 uvd = 0.5 + dc*(1.0 - 0.06*dot(dc, dc)*4.0);
   vec4 s = texture(sTD2DInputs[1], uvd);
   vec4 g = texture(sTD2DInputs[2], uvd);
   float L = s.r + g.g*uBrillo*2.2 + hp*uDetalle*2.0;
   float niebla = 0.10*uGanancia;
   L = mix(L, niebla, uNiebla*(1.0 - s.b)*0.85);                     // the far distance fades into glow
   L = max((L - 0.5)*uContraste + 0.5, 0.0);
   if(uInvertir > 0) L = max(1.1 - L, 0.0);                           // negative, still in the phosphor's color
   L += grano*uRuido*(0.10 + 0.35*(1.0 - clamp(L, 0.0, 1.0)));      // scintillation, worse in the dark
   if(h21(floor(frag) + uFrame*3.1) < 0.0006*uRuido) L += 1.5;        // sparkles
   L = L/(1.0 + 0.35*L)*1.35;
   vec3 fosforo = uFosforo == 0 ? vec3(0.16, 1.0, 0.34) : vec3(0.82, 0.93, 1.0);
   c = fosforo*L + vec3(0.6, 0.55, 0.6)*pow(max(L - 0.75, 0.0), 2.0);
   // skin glows white over the phosphor (with Invert too), the rest keeps the effect
   float pb = pielBlanca(uvd, g.a)*uPielBlanca;
   c = mix(c, vec3(1.0)*(0.85 + 0.2*grano), pb);
   // fiber-optic honeycomb, very faint
   vec2 hx = frag/(3.0*max(1.0, RES.y/720.0));
   c *= 0.97 + 0.03*sin(hx.x*6.283)*sin((hx.y + 0.5*hx.x)*6.283);
   // tube: one or two circles
   float v = 1.0;
   if(uTubo == 0){ vec2 q = (uv - 0.5)*vec2(RES.x/RES.y, 1.0); v = smoothstep(0.49, 0.44, length(q)); }
   else if(uTubo == 1){ vec2 q = (uv - 0.5)*vec2(RES.x/RES.y, 1.0);
     float r = 0.42; float a = smoothstep(r + 0.02, r - 0.03, length(q - vec2(-0.3, 0.0)));
     float b = smoothstep(r + 0.02, r - 0.03, length(q - vec2(0.3, 0.0))); v = max(a, b); }
   else { vec2 q = uv - 0.5; v = 1.0 - dot(q, q)*0.9; }
   c *= v;
 } else if(uModo == 2){
   vec4 s = texture(sTD2DInputs[1], uv);
   vec4 g = texture(sTD2DInputs[2], uv);
   // thickness = how deep inside a near subject (blurred mask); rim = depth edges
   float grueso = g.a;
   vec2 e = TX*3.0;
   float gx = texture(sTD2DInputs[1], uv + vec2(e.x, 0.0)).b - texture(sTD2DInputs[1], uv - vec2(e.x, 0.0)).b;
   float gy = texture(sTD2DInputs[1], uv + vec2(0.0, e.y)).b - texture(sTD2DInputs[1], uv - vec2(0.0, e.y)).b;
   float borde = smoothstep(0.03, 0.14, length(vec2(gx, gy)));
   float dens = mix(s.r*0.55, s.r*0.3 + grueso*1.1 + s.r*s.a*0.35, uProf) + abs(hp)*uDetalle*3.0 + borde*0.35*uProf;
   dens *= uGanancia*0.85;
   dens = pow(clamp(dens, 0.0, 1.6), 1.0/max(uContraste, 0.1));
   if(uInvertir > 0) dens = 1.05 - min(dens, 1.05);
   dens = max(dens, pielBlanca(uv, g.a)*uPielBlanca*1.1);
   c = mix(vec3(0.005, 0.012, 0.03), vec3(0.78, 0.92, 1.0), clamp(dens, 0.0, 1.0)) + vec3(0.6, 0.85, 1.0)*max(dens - 1.0, 0.0);
   c += vec3(0.25, 0.5, 0.8)*g.a*uBrillo*0.25;
   c += grano*0.05*uRuido;
   vec2 q = uv - 0.5; c *= 1.0 - dot(q, q)*0.8;
 } else {
   float n = texture(sTD2DInputs[1], uv).b;
   c = vec3(uInvertir > 0 ? 1.0 - clamp(n, 0.0, 1.0) : clamp(n, 0.0, 1.0));
 }
 fragColor = TDOutputSwizzle(vec4(max(c, 0.0), 1.0));
}"""


@register
class Vision(FXBase):
    TYPE, LABEL = "fx.vision", "Vision"
    BASE = "vision"
    ORDER = 600
    HELP = ("Thermal camera, night vision or X-ray, built on a depth map estimated from the picture by a neural "
            "network (MiDaS v2.1 small, MIT, or Depth Anything V2 Small, Apache-2.0; downloaded once, 66 / 99 MB). "
            "Thermal: near things and skin are warm, the far distance cold, with a palette, sensor blur and noise, "
            "visible edges (Detail, like FLIR MSX) and a HUD. Night Vision: intensified light plus an IR lamp "
            "that falls off with depth, phosphor, tube, scintillation and halos. X-Ray: subjects become "
            "translucent, thicker inside, with depth edges. Depth Map shows the estimated depth (white = near). "
            "Depth Model Auto uses Quality, or Fast live if the computer is too slow for it; exports always use "
            "Quality, frame by frame.")
    KNOBS = ["profundidad", "ganancia", "contraste", "detalle", "brillo", "ruido", "resolucion", "calor_piel",
             "iluminador", "niebla", "piel_blanca", "suave_prof", "mezcla"]
    PARAMS = [
        P("modo", "menu", "termica", "Mode", options=["termica", "nocturna", "rayosx", "profundidad"],
          option_labels=["Thermal", "Night Vision", "X-Ray", "Depth Map"]),
        P("paleta", "menu", "hierro", "Palette", options=["blanco", "negro", "hierro", "arcoiris", "artico", "lava"],
          option_labels=["White Hot", "Black Hot", "Ironbow", "Rainbow", "Arctic", "Lava"],
          help="Thermal colors, from cold to hot."),
        P("fosforo", "menu", "verde", "Phosphor", options=["verde", "blanco"], option_labels=["Green", "White"],
          help="Night vision tube: classic green (P43) or white phosphor (P45)."),
        P("tubo", "menu", "mono", "Tube", options=["mono", "binocular", "ninguno"],
          option_labels=["Mono", "Binocular", "None"], help="Night vision eyepiece shape."),
        P("modelo", "menu", "auto", "Depth Model", options=["auto", "rapido", "calidad", "ninguno"],
          option_labels=["Auto", "Fast", "Quality", "Off"],
          help="Auto = Quality, or Fast live if this computer takes over ~220 ms for it (exports always Quality, "
               "frame by frame). Fast: MiDaS small (light, blurry). Quality: Depth Anything V2 Small (sharp; live "
               "it updates as often as the computer allows). Off: a rough depth from the picture, no network."),
        P("invertir", "bool", False, "Invert",
          help="Negative image that keeps the effect: night vision stays in its phosphor color, thermal swaps hot and "
               "cold, X-ray turns into a negative. Combine with Skin Glow so people's skin still reads white."),
        P("hud", "bool", True, "HUD", help="Thermal: crosshair, spot temperature and the palette's range."),
        P("profundidad", "float", 0.8, "Depth", 0, 1,
          help="How much the depth map drives the effect (heat of near things, IR lamp falloff, X-ray thickness)."),
        P("ganancia", "float", 1.0, "Gain", 0, 4, help="Exposure / tube gain."),
        P("contraste", "float", 1.2, "Contrast", 0.2, 3),
        P("detalle", "float", 0.35, "Detail", 0, 1, help="Visible-light edges laid into the image."),
        P("brillo", "float", 0.5, "Bloom", 0, 1, help="Halos around hot or bright things."),
        P("ruido", "float", 0.4, "Noise", 0, 1, help="Sensor noise, scintillation and grain."),
        P("resolucion", "float", 0.35, "Sensor Res", 0, 1, help="Thermal: lower sensor resolution as it grows."),
        P("calor_piel", "float", 0.7, "Skin Heat", 0, 1, help="Thermal: faces and hands glow hotter."),
        P("iluminador", "float", 0.4, "IR Light", 0, 1, help="Night vision: an infrared lamp lighting near things."),
        P("niebla", "float", 0.3, "Depth Fog", 0, 1, help="Night vision: the far distance fades into the tube's glow."),
        P("piel_blanca", "float", 0.0, "Skin Glow", 0, 1,
          help="Night vision / X-ray: skin glows white on top of the effect (found by color, only on near subjects; "
               "needs color footage)."),
        P("suave_prof", "float", 0.3, "Depth Smooth", 0, 1, help="Smooths the depth over time (less flicker, more lag)."),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self._lo = self._hi = None
        self._prof_baja = None
        self._t_pedido = None
        self._reiniciar = True
        self._abc = 1.0
        self._t_abc = None

    # the rack shows only what the current mode uses (the right panel still shows everything)
    _SOLO = {"termica": {"resolucion", "calor_piel", "paleta", "hud"},
             "nocturna": {"iluminador", "niebla", "fosforo", "tubo", "piel_blanca"},
             "rayosx": {"piel_blanca"}, "profundidad": set()}
    _DE_MODO = {"resolucion", "calor_piel", "paleta", "hud", "iluminador", "niebla", "fosforo", "tubo", "piel_blanca"}

    def _visible(self, p):
        return p.name not in self._DE_MODO or p.name in self._SOLO.get(self.p("modo"), set())

    def perillas(self):
        if self.p("modo") == "profundidad":
            return [p for p in super().perillas() if p.name in ("suave_prof", "mezcla")]
        return [p for p in super().perillas() if self._visible(p)]

    def controles(self):
        return [p for p in super().controles() if self._visible(p)]

    def _modelo(self):
        m = self.p("modelo")
        if m == "ninguno":
            return None
        if m == "auto":
            # Quality, unless this computer takes too long for it live (then Fast); exports always Quality
            lento = MOTOR.ms.get("calidad", 0.0) > 220.0 and "rapido" not in MOTOR.fallo
            m = "rapido" if (lento and not self.graph.offline) else "calidad"
        return None if m in MOTOR.fallo else m

    def _buf(self, attr, size, dtype):
        tex = getattr(self, attr, None)
        nuevo = tex is None or tex.size != tuple(size) or tex.dtype != dtype
        fbo = self.target(size=size, attr=attr, dtype=dtype)
        if nuevo:
            fbo.clear(0, 0, 0, 0)
        return getattr(self, attr), fbo

    def _subir(self, disp):
        """Normalize the disparity to 0..1 nearness (robust range, eased over time) and upload it."""
        sub = disp[::4, ::4]
        lo, hi = (float(x) for x in np.percentile(sub, [2.0, 98.0]))
        if self._lo is None:
            self._lo, self._hi = lo, hi
        else:
            self._lo += (lo - self._lo) * 0.3
            self._hi += (hi - self._hi) * 0.3
        # not clipped at 1: the nearest ground keeps its slope (a flat clipped band would read as upright)
        n = np.clip((disp - self._lo) / max(self._hi - self._lo, 1e-6), 0.0, 1.6)[::-1]
        size = (n.shape[1], n.shape[0])
        t = self._prof_baja
        if t is None or t.size != size:
            if t is not None:
                self.gpu.idle()
                t.release()
            t = self._prof_baja = self.ctx.texture(size, 1, dtype="f4")
        t.write(np.ascontiguousarray(n, np.float32).tobytes())

    def _leer(self, tex):
        a = np.frombuffer(tex.read(), np.uint8).reshape(tex.height, tex.width, 4)
        return np.ascontiguousarray(a[::-1, :, :3])

    def procesar(self):
        g, gpu = self.graph, self.gpu
        src = self.input_tex(0)
        if src is None:
            return
        w, h = (int(x) for x in self.out_size())
        modelo = self._modelo()
        tam = tamano_modelo(modelo or "calidad", w / float(h), g.offline)
        if modelo is None:
            tam = (max(16, w // 8), max(16, h // 8))
        guia, guia_fbo = self._buf("_guia", tam, "f1")
        gpu.run(gpu.program(COPIA_SRC), guia_fbo, [src])

        # depth: exact per frame while exporting, in the background live (the last result is used meanwhile)
        if modelo is not None:
            if g.offline:
                d = MOTOR.sincrono(modelo, self._leer(guia))
                if d is not None:
                    self._subir(d)
            else:
                r = MOTOR.tomar(id(self))
                if r is not None:
                    self._subir(r[1])
                if MOTOR.libre() and (self._t_pedido != g.t or self._prof_baja is None):
                    if MOTOR.pedir(id(self), modelo, self._leer(guia)):
                        self._t_pedido = g.t
        self.error = MOTOR.estado or None
        baja = self._prof_baja
        if modelo is None or baja is None:
            _, falsa_fbo = self._buf("_falsa", tam, "f2")
            gpu.run(gpu.program(FALSA_SRC), falsa_fbo, [guia])
            baja = self._falsa
        medio = (max(1, w // 2), max(1, h // 2))
        _, jbu_fbo = self._buf("_jbu", medio, "f2")
        gpu.run(gpu.program(JBU_SRC), jbu_fbo, [baja, guia, src])
        prev, _ = self._buf("_prof_a", medio, "f2")
        _, nuevo_fbo = self._buf("_prof_b", medio, "f2")
        k = 1.0 - math.exp(-max(g.dt if hasattr(g, "dt") else 1 / 30.0, 1e-3) /
                           (0.01 + 0.45 * float(self.p("suave_prof")) ** 2))
        gpu.run(gpu.program(TEMPORAL_SRC), nuevo_fbo, [self._jbu, prev],
                {"uK": k, "uReinicio": 1.0 if self._reiniciar else 0.0})
        self._reiniciar = False
        self._prof_a, self._prof_b = self._prof_b, self._prof_a
        self._prof_a_fbo, self._prof_b_fbo = self._prof_b_fbo, self._prof_a_fbo

        modo = ["termica", "nocturna", "rayosx", "profundidad"].index(self.p("modo"))
        if modo == 1 and (self._t_abc is None or abs(g.t - self._t_abc) > 0.1 or g.offline):
            # night vision ABC from the small copy: aims the average at mid-gray, eased like a real tube
            self._t_abc = g.t
            media = float(self._leer(guia).mean()) / 255.0
            meta = min(6.0, max(0.25, 0.42 / max(media, 0.01)))
            self._abc += (meta - self._abc) * (0.5 if self._abc != 1.0 else 1.0)
        senal, senal_fbo = self._buf("_senal", medio, "f2")
        gpu.run(gpu.program(SENAL_SRC), senal_fbo, [src, self._prof_a],
                {"uModo": modo, "uProf": float(self.p("profundidad")), "uPiel": float(self.p("calor_piel")),
                 "uGanancia": float(self.p("ganancia")), "uIR": float(self.p("iluminador")), "uABC": self._abc})
        cuarto = (max(1, w // 4), max(1, h // 4))
        ga, ga_fbo = self._buf("_glow_a", cuarto, "f2")
        gb, gb_fbo = self._buf("_glow_b", cuarto, "f2")
        blur = gpu.program(DESENFOQUE_SRC)
        gpu.run(blur, ga_fbo, [senal], {"uDir": (2.0, 0.0)})
        gpu.run(blur, gb_fbo, [ga], {"uDir": (0.0, 2.0)})
        gpu.run(blur, ga_fbo, [gb], {"uDir": (4.0, 0.0)})
        gpu.run(blur, gb_fbo, [ga], {"uDir": (0.0, 4.0)})

        fbo = self.target()
        gpu.run(gpu.program(SALIDA_SRC), fbo, [src, senal, gb], {
            "uModo": modo, "uPaleta": ["blanco", "negro", "hierro", "arcoiris", "artico", "lava"].index(self.p("paleta")),
            "uFosforo": 0 if self.p("fosforo") == "verde" else 1,
            "uTubo": ["mono", "binocular", "ninguno"].index(self.p("tubo")), "uHud": 1 if self.p("hud") else 0,
            "uInvertir": 1 if self.p("invertir") else 0, "uPielBlanca": float(self.p("piel_blanca")),
            "uProf": float(self.p("profundidad")), "uGanancia": float(self.p("ganancia")),
            "uContraste": float(self.p("contraste")), "uDetalle": float(self.p("detalle")),
            "uBrillo": float(self.p("brillo")), "uRuido": float(self.p("ruido")),
            "uResol": float(self.p("resolucion")), "uNiebla": float(self.p("niebla")),
            "uFrame": float(int(round(g.t * 60.0)) % 100000), "uTmin": 16.0, "uTmax": 40.0})
