"""Genera demos/blob_track.sulfur: el efecto Blob Track (Master FX) listo para tocar en vivo.

Red (1920x1080): scene1 (GLSL: esferas de vidrio y metal que derivan; no necesita archivos) -> null1 -> out1 y
moviefileout1. El Master FX va después de null1 con track1 (Blob Track).
  movie1 (Movie File In suelto): el segundo video, para Inside = Second Video; track1 lo encuentra solo
  keys1 (Keyboard In 'n') -> looks1 (Count) -> track1.look: la tecla N pasa al siguiente look
  keys2 (Keyboard In 'j f x') -> lag1 -> expresiones: J tiembla, F destellos, X cajas grandes
  audio1 (Audio File In: pon tu canción; página Audio)

Uso: python herramientas/crear_blobs.py [video] [salida.sulfur]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import moderngl
from sulfur.engine.core import Graph
from sulfur.engine.gpu import GPU
import sulfur.nodes  # noqa: F401
from sulfur.nodes.fx.blobs import LOOKS

ESCENA = r"""// Drifting spheres over a dark floor: something to track without any file
uniform float uTime; out vec4 fragColor;
float h1(float n){ return fract(sin(n*12.9898)*4375.85); }
void main(){
 vec2 r = uTDOutputInfo.res.zw; vec2 p = (vUV.st - 0.5)*vec2(r.x/r.y, 1.0);
 vec3 c = mix(vec3(0.030, 0.034, 0.045), vec3(0.10, 0.11, 0.13), smoothstep(0.75, 0.0, length(p - vec2(0.0, -0.1))));
 vec2 g = abs(fract(p*8.0) - 0.5); c += 0.02*smoothstep(0.485, 0.5, max(g.x, g.y));
 for(int i = 0; i < 16; i++){
   float n = float(i) + 1.0, R = mix(0.03, 0.125, pow(h1(n), 1.6)), v = mix(0.10, 0.32, h1(n + 7.0));
   vec2 o = vec2(0.92*sin(uTime*v + 6.28*h1(n + 3.0)) , 0.42*sin(uTime*v*1.37 + 6.28*h1(n + 5.0)));
   vec2 d = (p - o)/R; float q = dot(d, d);
   c *= 1.0 - 0.45*smoothstep(1.9, 0.6, length(d - vec2(0.35, -0.45)));
   if(q < 1.1){
     float z = sqrt(max(1.0 - q, 0.0)); vec3 N = vec3(d, z), L = normalize(vec3(-0.5, 0.75, 0.6));
     vec3 base = 0.5 + 0.5*cos(6.28*(h1(n + 9.0) + vec3(0.0, 0.33, 0.67))); base = mix(vec3(0.82), base, step(0.45, h1(n + 2.0)));
     float a = uTime*(0.4 + h1(n)) + n, u = atan(N.x*cos(a) + N.z*sin(a), N.z*cos(a) - N.x*sin(a));
     base *= mix(1.0, 0.25, smoothstep(-0.1, 0.1, sin(u*4.0)*sin(N.y*7.0))*step(0.35, h1(n + 4.0)));
     vec3 s = base*(0.10 + 0.95*max(dot(N, L), 0.0)) + pow(max(dot(reflect(vec3(0, 0, -1), N), L), 0.0), 40.0)*0.9 + 0.25*pow(1.0 - z, 3.0)*vec3(0.5, 0.7, 1.0);
     c = mix(c, s, smoothstep(1.0, 1.0 - 3.0/(R*r.y), q)); } }
 fragColor = TDOutputSwizzle(vec4(c, 1.0)); }
"""

NOTA = """BLOB TRACK (a Master FX on null1; click the canvas first)
N    next look (14 of them)
J    hold: the boxes shake
F    hold: flashes
X    hold: the boxes swell
To choose the look by hand, clear the expression of track1 > Look.
Your video: wire a Movie File In to null1 instead of scene1.
If it finds too much or too little: track1 > Detect > Show Mask, move Threshold, turn it off.
A second video inside the boxes: load it in movie1, then Inside = Second Video.
Put a song in audio1 and raise the knobs of the Audio page."""


def crear(gpu=None, video=None):
    gpu = gpu or GPU(moderngl.create_context(standalone=True, backend="egl"))
    g = Graph(gpu)
    g.res = (1920, 1080)
    g.fps = 30
    g.bpm = 120.0

    def nodo(clase, nombre, x, y, entradas=(), **vals):
        n = g.add(clase, nombre, (x * 250.0, y * 240.0))
        for k, val in vals.items():
            assert k in n.vals, (clase, k)
            n.vals[k] = val
            n.on_param_change(k)
        for i, src in enumerate(entradas):
            if src is not None:
                g.connect(src, n, i)
        return n

    fuente = nodo("top.glsl", "scene1", -1, 1, codigo=ESCENA)
    if video:
        fuente = nodo("top.video", "clip1", -1, 0, archivo=video, res_modo="proyecto", ajuste="llenar")
    nodo("top.video", "movie1", -1, 2, res_modo="proyecto")
    nodo("val.audio_archivo", "audio1", -1, 3)
    k1 = nodo("val.teclado", "keys1", -3.2, 0, teclas="n", modo="mantener")
    nodo("val.contador", "looks1", -2.1, 0, [k1])
    k2 = nodo("val.teclado", "keys2", -3.2, 1, teclas="j f x", modo="mantener")
    nodo("val.lag", "lag1", -2.1, 1, [k2], subida=0.03, bajada=0.3)
    null1 = nodo("top.null", "null1", 0.3, 1, [fuente])
    nodo("top.salida", "out1", 1.5, 0.7, [null1])
    nodo("top.grabar", "moviefileout1", 1.5, 1.8, [null1], formato="h264", resolucion="personalizada",
         res=[3840, 2160], fps=30.0, duracion=20.0)
    g.fx_fuente = null1.id
    fx = g.add_fx("fx.blobs")
    fx.name = "track1"
    ids = [k for k, _, _ in LOOKS]
    fx.exprs.update(look=f"{ids!r}[int(op('looks1')[0]) % {len(ids)}]", sacude="op('lag1')[0]",
                    destello="op('lag1')[1]", margen="0.05 + 0.6*op('lag1')[2]")
    nodo("dat.texto", "controls", -2.1, 2).vals["texto"] = NOTA
    return g


if __name__ == "__main__":
    video = sys.argv[1] if len(sys.argv) > 1 else None
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    destino = sys.argv[2] if len(sys.argv) > 2 else os.path.join(raiz, "demos", "blob_track.sulfur")
    d = crear(video=video).to_dict()
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    print("listo:", destino)
