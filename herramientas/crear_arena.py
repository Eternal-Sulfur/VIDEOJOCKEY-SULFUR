"""Genera demos/arena.sulfur: cualquier imagen convertida en arena 3D (efecto Sand del Master FX), a la manera de "Substance 1.0"
de be.of.dao: un golpe de viento la rompe en granos, el humo y el viento los llevan y vuelven a casa; se toca con
el teclado y con la música.

Red (4:5, 1080x1350, como los videos de Substance):
  picture1 (Movie File In: el logo dorado de SULFUR; suelta encima cualquier foto o video) -> null1 -> out1 y
  moviefileout1 (2160x2700). El Master FX va después de null1 (así el Movie File Out también graba la arena) con
  el efecto sand1 (Sand).
  audio1 (Audio File In: pon tu canción): sand1 lo encuentra solo (Audio Node vacío = el primer Audio File In;
  página Resonance: kick -> Blow, snare -> Smoke, hats -> E Glow, graves -> Depth, medios -> Flow, agudos -> Sparkle)
  keys1 (Keyboard In 'b w x') -> lag1 -> expresiones en sand1: B ráfaga, W viento, X cierra la sala

Uso: python herramientas/crear_arena.py [imagen_o_video] [salida.sulfur]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import moderngl
from sulfur.engine.core import Graph
from sulfur.engine.gpu import GPU
import sulfur.nodes  # noqa: F401

RES = [1080, 1350]


def crear(gpu=None, imagen="sulfur/assets/logo_fuente.png", **extra):
    gpu = gpu or GPU(moderngl.create_context(standalone=True, backend="egl"))
    g = Graph(gpu)
    g.res = tuple(RES)
    g.fps = 60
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

    pic = nodo("top.video", "picture1", -1, 1, archivo=imagen, res_modo="proyecto", ajuste="encajar")
    nodo("val.audio_archivo", "audio1", -1, 2.2)
    teclas = nodo("val.teclado", "keys1", -2, -0.2, teclas="b w x", modo="mantener")
    nodo("val.lag", "lag1", -1, -0.2, [teclas], subida=0.05, bajada=0.6)
    null1 = nodo("top.null", "null1", 0.5, 1, [pic])
    nodo("top.salida", "out1", 1.7, 0.7, [null1])
    nodo("top.grabar", "moviefileout1", 1.7, 1.7, [null1], formato="h264", resolucion="personalizada",
         res=[2160, 2700], fps=60.0, duracion=20.0)
    g.fx_fuente = null1.id                    # the rack processes null1: Out and Movie File Out both get the sand
    sand = g.add_fx("fx.arena")
    sand.name = "sand1"
    for k, val in dict(dict(deambular=0.25), **extra).items():
        assert k in sand.vals, k
        sand.vals[k] = val
        sand.on_param_change(k)
    L = "op('lag1')"
    exprs = {
        "soplo": f"0.7*{L}[0]",               # B = a gust: the picture breaks into grains (they fly home after Linger)
        "viento": f"1.5*{L}[1]",              # W = wind blows the loose sand to the right
        "sala_tam": f"1.25 - 0.6*{L}[2]",     # X = the room closes and squeezes the sand (Chamber)
    }
    sand.exprs.update({k: v for k, v in exprs.items() if k not in extra})
    nota = nodo("dat.texto", "controls", -2, 0.9)
    nota.vals["texto"] = ("SAND (a Master FX on null1; click the canvas first)\n"
                          "B        hold: a gust breaks the picture into grains (they fly home after Linger)\n"
                          "W        hold: wind\n"
                          "X        hold: the room closes and squeezes the sand\n"
                          "A..L     hold: colored light (red to violet)\n"
                          "Drop any photo or video on picture1. Put a song in audio1: the kick blows, the snare\n"
                          "smokes, the hats light the embers (sand1 > Resonance tab: route any band to any knob).\n"
                          "Your body can push the sand: a Webcam with Remove Background, Mode = Mask Only, and\n"
                          "its name in sand1 > Play > Push Node.")
    return g


if __name__ == "__main__":
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    imagen = sys.argv[1] if len(sys.argv) > 1 else "sulfur/assets/logo_fuente.png"
    ruta = sys.argv[2] if len(sys.argv) > 2 else os.path.join(raiz, "demos", "arena.sulfur")
    g = crear(imagen=imagen)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(g.to_dict(), f, indent=1, ensure_ascii=False)
    print("guardado", ruta, len(g.nodes), "nodos")
