"""Genera demos/video_synth.sulfur: el efecto Video Synth (Master FX) sobre un busto 3D, a la manera de "NEXUS" de
toadsignal, listo para cambiar el busto por tus videos.

Red (1080x1920): bust1 (GLSL: un maniquí dibujado con raymarching, no necesita archivos) -> null1 -> out1 y
moviefileout1. El Master FX va después de null1 con synth1 (Video Synth).
  movie1 (Movie File In suelto): pon ahí el segundo video; synth1 lo encuentra solo (página Mix > Second Video)
  keys1 (Keyboard In 's l r') -> lag1 -> expresiones en synth1: S franjas (Break), L goteo (Melt), R las líneas ruedan
  audio1 (Audio File In: pon tu canción; página Audio)

Uso: python herramientas/crear_sinte.py [video] [salida.sulfur]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import moderngl
from sulfur.engine.core import Graph
from sulfur.engine.gpu import GPU
import sulfur.nodes  # noqa: F401

BUSTO = r"""// A mannequin bust, raymarched: a clean, bright 3D head to feed the synth
uniform float uTime; out vec4 fragColor;
float smin(float a, float b, float k){ float h = clamp(0.5 + 0.5*(b - a)/k, 0.0, 1.0); return mix(b, a, h) - k*h*(1.0 - h); }
float smax(float a, float b, float k){ return -smin(-a, -b, k); }
float elip(vec3 p, vec3 r){ float k = length(p/r); return k*(k - 1.0)/length(p/(r*r)); }
float cap(vec3 p, vec3 a, vec3 b, float r){ vec3 q = p - a, d = b - a; return length(q - d*clamp(dot(q, d)/dot(d, d), 0.0, 1.0)) - r; }
float mapa(vec3 p){
 vec3 q = vec3(abs(p.x), p.yz);
 float d = elip(p - vec3(0.0, 0.26, -0.10), vec3(0.60, 0.66, 0.74));                  // skull
 d = smin(d, elip(p - vec3(0.0, -0.20, 0.14), vec3(0.44, 0.62, 0.52)), 0.18);         // face
 d = smin(d, elip(p - vec3(0.0, -0.66, 0.40), vec3(0.17, 0.13, 0.17)), 0.16);         // chin
 d = smin(d, elip(q - vec3(0.27, -0.16, 0.44), vec3(0.15, 0.13, 0.14)), 0.12);        // cheekbones
 d = smin(d, elip(q - vec3(0.17, 0.14, 0.60), vec3(0.17, 0.045, 0.07)), 0.09);        // brow
 d = smax(d, -elip(q - vec3(0.22, 0.02, 0.73), vec3(0.14, 0.085, 0.13)), 0.07);       // sockets
 d = smin(d, elip(q - vec3(0.21, 0.01, 0.55), vec3(0.105, 0.06, 0.09)), 0.02);        // eyes
 d = smin(d, cap(p, vec3(0.0, 0.10, 0.63), vec3(0.0, -0.20, 0.80), 0.045), 0.07);     // nose
 d = smin(d, elip(q - vec3(0.065, -0.23, 0.70), vec3(0.055, 0.045, 0.07)), 0.04);
 d = smin(d, elip(p - vec3(0.0, -0.405, 0.63), vec3(0.15, 0.035, 0.07)), 0.03);       // lips
 d = smin(d, elip(p - vec3(0.0, -0.475, 0.62), vec3(0.12, 0.04, 0.07)), 0.03);
 d = smax(d, -elip(p - vec3(0.0, -0.44, 0.72), vec3(0.16, 0.010, 0.07)), 0.015);
 float o = elip(q - vec3(0.60, -0.02, -0.08), vec3(0.06, 0.19, 0.12));                // ears
 o = smax(o, -elip(q - vec3(0.66, 0.0, -0.05), vec3(0.05, 0.12, 0.07)), 0.03);
 d = smin(d, o, 0.03);
 d = smin(d, cap(p, vec3(0.0, -0.5, -0.12), vec3(0.0, -1.35, -0.22), 0.30), 0.12);    // neck
 float s = cap(q, vec3(0.0, -1.62, -0.25), vec3(1.05, -1.78, -0.28), 0.34);           // shoulders
 s = smin(s, elip(p - vec3(0.0, -2.1, -0.12), vec3(1.0, 0.75, 0.48)), 0.25);
 return smin(d, s, 0.22); }
vec3 nor(vec3 p){ vec2 e = vec2(0.002, 0.0); return normalize(vec3(mapa(p + e.xyy) - mapa(p - e.xyy), mapa(p + e.yxy) - mapa(p - e.yxy), mapa(p + e.yyx) - mapa(p - e.yyx))); }
void main(){
 vec2 r = uTDOutputInfo.res.zw, uv = (vUV.st - 0.5)*r/min(r.x, r.y);
 float a = sin(uTime*0.45)*1.25, b = 0.10*sin(uTime*0.31);
 vec3 ro = vec3(0.0, 0.0, 5.2), rd = normalize(vec3(uv*1.02, -2.05));
 mat3 Y = mat3(cos(a), 0.0, -sin(a), 0.0, 1.0, 0.0, sin(a), 0.0, cos(a)), X = mat3(1.0, 0.0, 0.0, 0.0, cos(b), sin(b), 0.0, -sin(b), cos(b));
 mat3 M = Y*X; vec3 off = vec3(0.0, -0.45, 0.0); ro = M*ro + off; rd = M*rd;
 float t = 3.0; bool hit = false;
 vec3 ce = vec3(0.0, -1.0, -0.1); float bb = dot(rd, ce - ro);          // rays that miss the figure stop here
 if(dot(ro + rd*bb - ce, ro + rd*bb - ce) < 4.4) for(int i = 0; i < 90; i++){ float d = mapa(ro + rd*t); if(d < 0.0012*t){ hit = true; break; } t += d*0.85; if(t > 9.0) break; }
 vec3 c = vec3(0.015, 0.012, 0.03)*(1.0 + 1.5*vUV.t);
 if(hit){
   vec3 p = ro + rd*t, n = nor(p), l = normalize(M*vec3(0.45, 0.9, 0.65)), l2 = normalize(M*vec3(-0.9, -0.15, 0.25)), l3 = normalize(M*vec3(0.8, -0.5, -0.2));
   float som = 1.0, s = 0.03; for(int i = 0; i < 22; i++){ float d = mapa(p + l*s); som = min(som, 9.0*d/s); s += clamp(d, 0.02, 0.15); if(som < 0.01 || s > 2.5) break; }
   som = clamp(som, 0.0, 1.0);
   float oc = clamp(mapa(p + n*0.12)/0.12, 0.0, 1.0);
   c = vec3(0.98, 0.95, 1.0)*max(dot(n, l), 0.0)*som*1.05
     + vec3(0.95, 0.10, 0.06)*pow(max(dot(n, l2), 0.0), 1.3)*0.85*oc + vec3(0.05, 0.35, 0.8)*max(dot(n, l3), 0.0)*0.5*oc
     + vec3(0.10, 0.10, 0.16)*oc + pow(max(dot(reflect(rd, n), l), 0.0), 24.0)*0.35*som; }
 fragColor = TDOutputSwizzle(vec4(c, 1.0)); }
"""

NOTA = """VIDEO SYNTH (a Master FX on null1; click the canvas first)
S    hold: slabs of the frame jump to other patches
L    hold: the light leaks down the lines
R    hold: the stripes roll
Your video: wire a Movie File In to null1 instead of bust1.
Two videos: load the second one in movie1, then synth1 > Mix > Second Video (In the darks,
In the lights, Difference or Bends the lines).
synth1 > Look: nine patches. Auto Looks jumps between them in time, on the beat or on the kicks.
Put a song in audio1 and raise the knobs of the Audio page."""


def crear(gpu=None, video=None):
    gpu = gpu or GPU(moderngl.create_context(standalone=True, backend="egl"))
    g = Graph(gpu)
    g.res = (1080, 1920)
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

    busto = nodo("top.glsl", "bust1", -1, 1, codigo=BUSTO, res_modo="personalizada", res=[432, 768])
    fuente = busto
    if video:
        fuente = nodo("top.video", "clip1", -1, 0, archivo=video, res_modo="proyecto", ajuste="llenar")
    nodo("top.video", "movie1", -1, 2, res_modo="proyecto")
    nodo("val.audio_archivo", "audio1", -1, 3)
    teclas = nodo("val.teclado", "keys1", -2.1, 0, teclas="s l r", modo="mantener")
    nodo("val.lag", "lag1", -2.1, 1, [teclas], subida=0.03, bajada=0.35)
    null1 = nodo("top.null", "null1", 0.3, 1, [fuente])
    nodo("top.salida", "out1", 1.5, 0.7, [null1])
    nodo("top.grabar", "moviefileout1", 1.5, 1.8, [null1], formato="h264", resolucion="personalizada",
         res=[2160, 3840], fps=30.0, duracion=20.0)
    g.fx_fuente = null1.id
    fx = g.add_fx("fx.video_synth")
    fx.name = "synth1"
    fx.vals.update(res_modo="proyecto", auto="beat", auto_vel=0.5)
    L = "op('lag1')"
    fx.exprs.update(romper=f"{L}[0]", derretir=f"{L}[1]", rueda=f"3*{L}[2]")
    nodo("dat.texto", "controls", -2.1, 2).vals["texto"] = NOTA
    return g


if __name__ == "__main__":
    video = sys.argv[1] if len(sys.argv) > 1 else None
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    destino = sys.argv[2] if len(sys.argv) > 2 else os.path.join(raiz, "demos", "video_synth.sulfur")
    d = crear(video=video).to_dict()
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    print("listo:", destino)
