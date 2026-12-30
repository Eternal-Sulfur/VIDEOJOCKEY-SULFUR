"""Genera demos/old_tv.sulfur: el efecto Old TV (Master FX) listo para tocar o para renderizar un video.

Red (1920x1080): switch1 (bars1: carta de ajuste, scene1: esferas; no necesitan archivos) -> null1 -> out1 y
moviefileout1 (3840x2160). El Master FX va después de null1 con tv1 (Old TV).
  keys1 (Keyboard In 'n') -> looks1 (Count) -> tv1.look: la tecla N pasa al siguiente look
  keys2 (Keyboard In 'z p b') -> lag1 -> expresiones: Z golpe de interferencia, P apaga la TV, B carta de ajuste
  audio1 (Audio File In: pon tu canción; página Audio)

Uso: python herramientas/crear_tv.py [video] [salida.sulfur]     (con un video, el video reemplaza a scene1)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import moderngl
from sulfur.engine.core import Graph
from sulfur.engine.gpu import GPU
import sulfur.nodes  # noqa: F401
from sulfur.nodes.fx.old_tv import LOOKS
from crear_blobs import ESCENA

BARRAS = r"""// A test card: colour bars, grey steps, fine lines and something that moves
uniform float uTime; out vec4 fragColor;
void main(){
 vec2 r = uTDOutputInfo.res.zw, uv = vUV.st, p = (uv - 0.5)*vec2(r.x/r.y, 1.0); vec3 c;
 float i = floor(uv.x*7.0);
 vec3 barra = 0.75*vec3(i < 1.0 || i == 1.0 || i == 4.0 || i == 5.0, i < 4.0, mod(i, 2.0) < 0.5);
 if(uv.y > 0.34) c = barra;
 else if(uv.y > 0.25) c = vec3(floor(uv.x*11.0)/10.0);
 else c = vec3(0.06) + 0.75*step(0.5, fract(uv.x*mix(20.0, 150.0, floor(uv.x*5.0)/4.0)))*step(0.05, uv.y)*step(uv.y, 0.20);
 float d = length(p - vec2(0.0, 0.05)), a = 0.005; vec2 q = p - vec2(0.0, 0.05);
 c = mix(c, vec3(0.08), smoothstep(0.335, 0.33, d)); c = mix(c, vec3(0.9), smoothstep(a, 0.0, abs(d - 0.32)));
 float g = atan(q.x, q.y)/6.2832 + 0.5, t = fract(uTime*0.2);
 c = mix(c, vec3(0.85, 0.12, 0.10), step(d, 0.30)*step(0.24, d)*step(fract(g - 0.5), t));
 for(int k = 0; k < 3; k++){ vec2 o = 0.13*vec2(sin(uTime*(0.9 + 0.4*float(k)) + float(k)*2.1), cos(uTime*(1.1 + 0.3*float(k)) + float(k)));
   vec3 w = vec3(k == 0, k == 1, k == 2)*0.8 + 0.15; c = mix(c, w, smoothstep(0.062, 0.057, length(q - o))); }
 fragColor = TDOutputSwizzle(vec4(c, 1.0)); }
"""

NOTA = """OLD TV (a Master FX on null1; click the canvas first)
N    next look (32: tape, grain, subtle TV, interference, static, other machines)
Z    hold: a hit of interference
P    hold: the picture switches off like a TV; let go and it comes back
B    hold: test card
To choose the look by hand, clear the expression of tv1 > Look.
Your video: wire a Movie File In to switch1 in the place of scene1.
Too much or too little: tv1 > Look > Damage.
To render: moviefileout1 > Render (4K), or Perform a take to play the keys and render it afterwards."""


def crear(gpu=None, video=None):
    gpu = gpu or GPU(moderngl.create_context(standalone=True, backend="egl"))
    g = Graph(gpu)
    g.res, g.fps, g.bpm = (1920, 1080), 30, 120.0

    def nodo(clase, nombre, x, y, entradas=(), **vals):
        n = g.add(clase, nombre, (x * 250.0, y * 240.0))
        for k, val in vals.items():
            assert k in n.vals, (clase, k)
            n.vals[k] = val
            n.on_param_change(k)
        for i, src in enumerate(entradas):
            g.connect(src, n, i)
        return n

    if video:
        fuente = nodo("top.video", "clip1", -2, 0.4, archivo=video, res_modo="proyecto", ajuste="llenar")
    else:
        fuente = nodo("top.glsl", "scene1", -2, 0.4, codigo=ESCENA)
    barras = nodo("top.glsl", "bars1", -2, 1.4, codigo=BARRAS)
    nodo("val.audio_archivo", "audio1", -2, 3.4)
    k1 = nodo("val.teclado", "keys1", -4.2, 0, teclas="n", modo="mantener")
    nodo("val.contador", "looks1", -3.1, 0, [k1])
    k2 = nodo("val.teclado", "keys2", -4.2, 1, teclas="z p b", modo="mantener")
    nodo("val.lag", "lag1", -3.1, 1, [k2], subida=0.12, bajada=0.25)
    sw = nodo("top.selector", "switch1", -0.9, 0.9, [fuente, barras])
    sw.exprs["indice"] = "op('keys2')[2]"
    null1 = nodo("top.null", "null1", 0.3, 0.9, [sw])
    nodo("top.salida", "out1", 1.5, 0.5, [null1])
    nodo("top.grabar", "moviefileout1", 1.5, 1.6, [null1], formato="h264", resolucion="personalizada",
         res=[3840, 2160], fps=30.0, duracion=20.0)
    g.fx_fuente = null1.id
    fx = g.add_fx("fx.tv")
    fx.name = "tv1"
    ids = [k for k, _, _ in LOOKS]
    fx.exprs.update(look=f"{ids!r}[int(op('looks1')[0]) % {len(ids)}]", zap="op('lag1')[0]", encendido="1 - op('lag1')[1]")
    nodo("dat.texto", "controls", -2, 2.4).vals["texto"] = NOTA
    return g


if __name__ == "__main__":
    video = sys.argv[1] if len(sys.argv) > 1 else None
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    destino = sys.argv[2] if len(sys.argv) > 2 else os.path.join(raiz, "demos", "old_tv.sulfur")
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(crear(video=video).to_dict(), f, ensure_ascii=False, indent=1)
    print("listo:", destino)
