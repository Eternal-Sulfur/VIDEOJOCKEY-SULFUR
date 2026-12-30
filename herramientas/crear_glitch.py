"""Genera demos/glitch.sulfur: el efecto Glitch (Master FX) listo para tocar o para renderizar un video.

Red (1920x1080): scene1 (GLSL: esferas que derivan; no necesita archivos) -> null1 -> out1 y moviefileout1 (3840x2160).
El Master FX va después de null1 con glitch1 (Glitch).
  keys1 (Keyboard In 'g') -> glitch1.hit: G golpe a mano. Look y Pulse quedan libres para elegirlos en la barra
  audio1 (Audio File In: pon tu canción y elige Pulse > On the kick)

Uso: python herramientas/crear_glitch.py [video] [salida.sulfur]     (con un video, el video reemplaza a scene1)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import moderngl
from sulfur.engine.core import Graph
from sulfur.engine.gpu import GPU
import sulfur.nodes  # noqa: F401
from crear_blobs import ESCENA

NOTA = """GLITCH (a Master FX on null1; click the canvas first)
G    hold: a glitch right now
Look     which glitch (19 of them, then 8 mixes)
Pulse    when it comes: constant, per second, on the beat, on the kick, now and then, by hand
Auto Looks changes the glitch by itself, every so many hits.
Your video: wire a Movie File In to null1 instead of scene1.
With music: put a song in audio1 and set Pulse to On the kick."""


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
        fuente = nodo("top.video", "clip1", -1, 0.9, archivo=video, res_modo="proyecto", ajuste="llenar")
    else:
        fuente = nodo("top.glsl", "scene1", -1, 0.9, codigo=ESCENA)
    nodo("val.audio_archivo", "audio1", -1, 3)
    nodo("val.teclado", "keys1", -2.1, 0.9, teclas="g", modo="mantener")
    null1 = nodo("top.null", "null1", 0.3, 0.9, [fuente])
    nodo("top.salida", "out1", 1.5, 0.5, [null1])
    nodo("top.grabar", "moviefileout1", 1.5, 1.6, [null1], formato="h264", resolucion="personalizada",
         res=[3840, 2160], fps=30.0, duracion=20.0)
    g.fx_fuente = null1.id
    fx = g.add_fx("fx.glitch")
    fx.name = "glitch1"
    fx.vals["cuando"] = "beat"
    fx.exprs["hit"] = "op('keys1')[0]"
    nodo("dat.texto", "controls", -2.1, 2).vals["texto"] = NOTA
    return g


if __name__ == "__main__":
    video = sys.argv[1] if len(sys.argv) > 1 else None
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    destino = sys.argv[2] if len(sys.argv) > 2 else os.path.join(raiz, "demos", "glitch.sulfur")
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(crear(video=video).to_dict(), f, ensure_ascii=False, indent=1)
    print("listo:", destino)
