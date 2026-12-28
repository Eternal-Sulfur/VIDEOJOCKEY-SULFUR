"""Genera demos/feedback_analogo.sulfur: un bucle de feedback de video analógico (cámara -> monitor -> cámara por
video composite SD) sembrado con un noise trabajado, a la manera de los "feedback loops" de studio.kono.

Red (1440x1080, 4:3 como el video SD): feedback1 (Analog Feedback) -> null1 -> out1 y moviefileout1 (2880x2160).
audio1 (Audio File In: pon tu canción y sube feedback1 > Audio > Kick Zoom para que el kick empuje el zoom).

Uso: python herramientas/crear_feedback.py [salida.sulfur]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import moderngl
from sulfur.engine.core import Graph
from sulfur.engine.gpu import GPU
import sulfur.nodes  # noqa: F401


def crear(gpu=None):
    gpu = gpu or GPU(moderngl.create_context(standalone=True, backend="egl"))
    g = Graph(gpu)
    g.res = (1440, 1080)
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

    fb = nodo("top.feedback_analogo", "feedback1", 0, 1)
    nodo("val.audio_archivo", "audio1", 0, 2.2)
    null1 = nodo("top.null", "null1", 1.2, 1, [fb])
    nodo("top.salida", "out1", 2.4, 0.7, [null1])
    nodo("top.grabar", "moviefileout1", 2.4, 1.7, [null1], formato="h264", resolucion="personalizada",
         res=[2880, 2160], fps=30.0, duracion=20.0)
    nota = nodo("dat.texto", "controls", -1.4, 0.4)
    nota.vals["texto"] = ("ANALOG FEEDBACK\n"
                          "Noise = the seed (shapes, billow, flow). Motion = the virtual hand-held camera.\n"
                          "Monitor: Gain / Contrast / Edge = how aggressive; Auto Level keeps it alive.\n"
                          "Signal: Notch lower = more zig-zag; Enhance / Line Jitter / Tears.\n"
                          "Output: Tint and Out Saturation for the color (0 = black and white texture).\n"
                          "Audio: put a song in audio1 and raise Kick Zoom.")
    return g


if __name__ == "__main__":
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ruta = sys.argv[1] if len(sys.argv) > 1 else os.path.join(raiz, "demos", "feedback_analogo.sulfur")
    g = crear()
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(g.to_dict(), f, indent=1, ensure_ascii=False)
    print("guardado", ruta, len(g.nodes), "nodos")
