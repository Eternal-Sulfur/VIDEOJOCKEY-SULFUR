"""Genera demos/lamina_fuego.sulfur: una esfera de partículas que se abre con un anillo y se pliega como humo,
con material tipo PBR y fuego por dentro (el look de "primary fear" de incrprl.dsgn, hecho en TD con PBR y luces).

Red (vertical 1080x1920, como el reel):
  sheet1 (Particle Sheet: 1.5M partículas en 3 láminas, sin simulación) + cam1 (fija)
  -> render1 -> bloom1 (resplandor del fuego) -> grain1 (grano fino) -> level1 -> null1 -> out1
  y moviefileout1 (2160x3840 H.264). El fuego pulsa con el BPM del proyecto (barra de estado).

Uso: python herramientas/crear_lamina.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import moderngl
from sulfur.engine.core import Graph
from sulfur.engine.gpu import GPU
import sulfur.nodes  # noqa: F401

RES = [1080, 1920]


def crear(gpu=None, **extra):
    gpu = gpu or GPU(moderngl.create_context(standalone=True, backend="egl"))
    g = Graph(gpu)
    g.res = tuple(RES)
    g.fps = 60
    g.bpm = 70.0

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

    sheet = nodo("geo.lamina", "sheet1", 0, 1, **dict(dict(pulso=0.0), **extra))
    # ---- the music: load your song in audio1 (File); its channels move the sphere through expressions
    nodo("val.audio_archivo", "audio1", -2, -1.2)
    # ---- live play: keys -> Lag (gestures come and go smoothly) -> expressions on sheet1
    teclas = nodo("val.teclado", "keys1", -2, 0, teclas="t e g c", modo="mantener")
    nodo("val.lag", "lag1", -1, 0, [teclas], subida=0.7, bajada=1.6)
    L, A = "op('lag1')", "op('audio1')"
    exprs = {
        # it twists on itself with the bass (T = full tornado); Spin is integrated, so it never jumps
        "remolino": f"0.6*noise(t*0.12, 3) + 1.2*{A}['bass'] + 4.0*{L}[0]",
        "embudo": f"0.75*{L}[0]",
        "giro": f"0.02 + 0.15*{A}['level'] + 0.35*{L}[0]",
        # and outward: the bass swells it, every hit throws dust out (E = explode)
        "expandir": f"0.12 + 0.3*{A}['bass'] + 0.55*{L}[1]",
        "spray": f"0.18 + 0.25*{A}['beat'] + 0.7*{L}[1]",
        "turb": f"(1.0 + 0.5*{A}['bass'])*(1 - 0.6*{L}[3]) + 0.7*{L}[1]",
        # the particles vibrate with the bass and the hits
        "temblor": f"0.1 + 1.5*{A}['bass'] + 1.5*{A}['beat']",
        # slow chaos: the folds curl more and less on their own
        "plegar": "1.35 + 0.5*noise(t*0.07, 5)",
        # the fire inside follows the loudness and flashes on the hits (G = flare); the key light follows the
        # mids and the treble adds sparkle. The fire still ignites with the opening (R = replay it)
        "fuego": f"1.0 + 5.0*{A}['level'] + 3.0*{A}['beat'] + 4.0*{L}[2]",
        "luz_int": f"1.4 + 0.8*{A}['mid']",
        "exposicion": f"0.95 + 0.4*{A}['treble']",
        "disparo": "key('r')",
    }
    sheet.exprs.update({k: v for k, v in exprs.items() if k not in extra})   # values passed in win (tests)
    nota = nodo("dat.texto", "controls", -2, 1.2)
    nota.vals["texto"] = ("AUDIO: load your song in audio1 (File). Bass = twist, swell and vibration;\n"
                          "loudness and hits = the fire inside; mids = key light; treble = sparkle.\n"
                          "Space pauses image and sound together; exports react exactly like the preview.\n"
                          "LIVE CONTROLS (click the canvas first, then hold the key)\n"
                          "T  tornado (twist + funnel + spin)\n"
                          "E  explode into dust\n"
                          "G  fire flare\n"
                          "C  calm the smoke\n"
                          "R  replay the opening (the fire ignites again)\n"
                          "Edit the expressions on sheet1 to change the amounts.")
    cam = nodo("geo.camara", "cam1", 0, 2.2, modo="orbita", distancia=15.0, elevacion=4.0, azimut=0.0,
               girar=0.0, fov=40.0)
    render1 = nodo("top.render", "render1", 1, 1.5, fondo=[0.0, 0.0, 0.0, 1.0], antialias=True, res_modo="proyecto")
    g.connect(sheet, render1, 0)
    g.connect(cam, render1, 4)
    bloom1 = nodo("top.bloom", "bloom1", 2, 1.5, [render1], umbral=0.45, suavidad=0.35, intensidad=0.7, tamano=7)
    grain1 = nodo("top.grano", "grain1", 3, 1.5, [bloom1], cantidad=0.05, tamano=1.0, respuesta=0.8)
    level1 = nodo("top.nivel", "level1", 4, 1.5, [grain1], orden="td")
    null1 = nodo("top.null", "null1", 5, 1.5, [level1])
    nodo("top.salida", "out1", 6, 1.2, [null1])
    nodo("top.grabar", "moviefileout1", 6, 2.2, [null1], formato="h264", resolucion="2160x3840",
         fps=60.0, duracion=20.0)
    return g


if __name__ == "__main__":
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    g = crear()
    ruta = os.path.join(raiz, "demos", "lamina_fuego.sulfur")
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(g.to_dict(), f, indent=1, ensure_ascii=False)
    print("guardado", ruta, len(g.nodes), "nodos")
