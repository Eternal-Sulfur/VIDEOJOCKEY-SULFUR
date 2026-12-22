"""Genera demos/entidad_polvo.sulfur: una entidad de polvo viva (nodo Dust Entity) que se toca en vivo con el
teclado: imán, explosión, remolinos internos, cambios de forma (esfera, humo, toro, maniquí, texto).

Red (vertical 1080x1920):
  geo1 (maniquí, oculto: solo da la forma) y text1 (texto: forma de imagen) -> entity1 (Dust Entity)
  keys1 (Keyboard In) -> lag1 (Lag) -> expresiones en entity1
  entity1 + cam1 -> render1 -> bloom1 -> grain1 -> level1 -> null1 -> out1 y moviefileout1 (2160x3840)

Uso: python herramientas/crear_entidad.py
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
    g.bpm = 100.0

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

    geo = nodo("geo.geometria", "geo1", -1, 0.4, fuente="maniquí de pie", modo="oculto")
    texto = nodo("top.texto", "text1", -1, 1.6, texto="SULFUR", tamano=330.0,
                 res_modo="personalizada", res=[1920, 1080])
    ent = nodo("geo.entidad", "entity1", 0, 1, [geo, texto], **extra)
    # ---- live play: keys -> Lag (each gesture comes and goes smoothly) -> expressions on entity1
    teclas = nodo("val.teclado", "keys1", -2, -0.6, teclas="m s t g c", modo="mantener")
    nodo("val.lag", "lag1", -1, -0.6, [teclas], subida=0.25, bajada=0.8)
    L = "op('lag1')"
    exprs = {
        "iman_extra": f"{L}[0]",                              # M = magnet: pulls together hard
        "dispersar": f"{L}[1]",                               # S = scatter: lets go and drifts out
        "remolinos": f"1.0 + 4.0*{L}[2]",                     # T = the inner swirls go wild
        "fuego": f"1.8 + 4.0*{L}[3]",                         # G = fire flare
        "caos": f"0.6*(1 - 0.8*{L}[4])",                      # C = calm (less chaos and less life)
        "vida": f"0.6*(1 - {L}[4])",
        "explotar": "key('e')",                               # E = explode, the magnet brings it back
        "renacer": "key('r')",                                # R = born again from the center
    }
    ent.exprs.update({k: v for k, v in exprs.items() if k not in extra})
    nota = nodo("dat.texto", "controls", -2, 0.6)
    nota.vals["texto"] = ("LIVE CONTROLS (click the canvas first)\n"
                          "1-5  shape: sphere, smoke, torus, mesh (geo1), image (text1)\n"
                          "E    explode (the magnet brings it back)\n"
                          "R    born again from the center\n"
                          "M    hold: magnet, pulls together hard\n"
                          "S    hold: scatter, lets go\n"
                          "T    hold: the inner swirls go wild\n"
                          "G    hold: fire flare\n"
                          "C    hold: calm\n"
                          "Life (Life page) makes it act on its own on the beat: TAP the BPM in the status bar.\n"
                          "Change geo1 to your own .glb/.obj (e.g. an angel) or text1 to any image.")
    cam = nodo("geo.camara", "cam1", 0, 2.2, modo="orbita", distancia=15.0, elevacion=4.0, azimut=0.0,
               girar=0.0, fov=40.0)
    render1 = nodo("top.render", "render1", 1, 1.5, fondo=[0.0, 0.0, 0.0, 1.0], antialias=True, res_modo="proyecto")
    g.connect(ent, render1, 0)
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
    ruta = os.path.join(raiz, "demos", "entidad_polvo.sulfur")
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(g.to_dict(), f, indent=1, ensure_ascii=False)
    print("guardado", ruta, len(g.nodes), "nodos")
