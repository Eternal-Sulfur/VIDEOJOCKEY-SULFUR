"""Genera demos/rgb_corrupt.sulfur: el efecto RGB Corrupt (Master FX) listo para tocar o para renderizar un video.

Red (1920x1080): scene1 (GLSL: esferas que derivan; no necesita archivos) -> null1 -> out1 y moviefileout1 (3840x2160).
El Master FX va después de null1 con rgbcorrupt1 (RGB Corrupt), glitch1 (Glitch) y oldtv1 (Old TV / VHS); los dos últimos
nacen apagados, para mezclarlos cuando se quiera.
  keys1 (Keyboard In 'g') -> rgbcorrupt1.hit y glitch1.hit: G golpe a mano
  audio1 (Audio File In: pon tu canción y elige Pulse > On the kick)

Uso: python herramientas/crear_rgb_corrupto.py [video] [salida.sulfur]     (con un video, el video reemplaza a scene1)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crear_glitch import crear as crear_glitch

NOTA = """RGB CORRUPT (a Master FX on null1; click the canvas first)
G    hold: a hit right now
Look      which damage (18 of them)
Colours   the palette the colour falls into
Pulse     when it comes: constant, per second, on the beat, on the kick, now and then, by hand
Speed / Hold   how fast the colour changes, and how uneven the rhythm is
Glitch and Old TV / VHS wait behind it, turned off: switch them on (the round light) to mix them.
Your video: wire a Movie File In to null1 instead of scene1.
It flashes a lot: lower Speed or raise Hold if the audience may be sensitive."""


def crear(gpu=None, video=None):
    g = crear_glitch(gpu, video)
    glitch = g.fx[0]
    glitch.vals["activo"] = False
    fx = g.add_fx("fx.rgb_corrupto", 0)
    fx.name = "rgbcorrupt1"
    fx.exprs["hit"] = "op('keys1')[0]"
    tv = g.add_fx("fx.tv")
    tv.name = "oldtv1"
    tv.vals["activo"] = False
    g.find("controls").vals["texto"] = NOTA
    return g


if __name__ == "__main__":
    video = sys.argv[1] if len(sys.argv) > 1 else None
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    destino = sys.argv[2] if len(sys.argv) > 2 else os.path.join(raiz, "demos", "rgb_corrupt.sulfur")
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(crear(video=video).to_dict(), f, ensure_ascii=False, indent=1)
    print("listo:", destino)
