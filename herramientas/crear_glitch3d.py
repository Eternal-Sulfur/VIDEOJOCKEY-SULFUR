"""Genera demos/glitch_3d.sulfur: un modelo 3D que se derrite en hilos verticales con glitch de vértices, con
look de película (luz cálida de un lado, fría del otro, resplandor, grano, casi blanco y negro).

Red (vertical 1080x1920):
  model1 (Model: carga aquí tu .glb/.fbx/.obj; mientras tanto va el maniquí de geo1)
  -> vglitch1 (Vertex Glitch) -> render1 (cam1 en órbita lenta, key1 cálida, fill1 fría)
  -> bloom1 -> level1 (saturación baja) -> grain1 -> null1 -> out1

En vivo (teclado): M derrite más (Drip Length), G golpe de glitch (cortes y bloques), S astillas (Shatter).

Uso: python herramientas/crear_glitch3d.py [modelo] [salida.sulfur]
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


def crear(gpu=None, modelo=""):
    gpu = gpu or GPU(moderngl.create_context(standalone=True, backend="egl"))
    g = Graph(gpu)
    g.res = tuple(RES)
    g.fps = 30
    g.bpm = 90.0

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

    # with a model file: model1 -> vglitch1; without one, the mannequin stands in (wire model1 in instead)
    model = nodo("geo.modelo", "model1", -1, 1.8, archivo=modelo, borde=0.5, saturacion=0.6, girar=[0.0, 6.0, 0.0])
    geo = model
    if not modelo:
        geo = nodo("geo.geometria", "geo1", -1, 0.6, fuente="maniquí de pie", tamano=2.0,
                   color=[0.78, 0.76, 0.74, 1.0], especular=0.15)
    teclas = nodo("val.teclado", "keys1", -1, -0.8, teclas="m g s", modo="mantener")
    lag = nodo("val.lag", "lag1", 0, -0.8, [teclas], subida=0.4, bajada=1.5)
    vg = nodo("geo.glitch_vertices", "vglitch1", 0, 1, [geo], ritmo="bpm", vel_glitch=4.0, densidad=0.5)
    L = "op('lag1')"
    vg.exprs["largo"] = f"0.4 + 0.9*{L}[0]"                 # M: melt
    vg.exprs["cortes"] = f"0.12 + 0.7*{L}[1]"               # G: glitch hit
    vg.exprs["bloques"] = f"0.08 + 0.5*{L}[1]"
    vg.exprs["astillas"] = f"0.9*{L}[2]"                    # S: shatter
    nota = nodo("dat.texto", "controls", 0, -1.8)
    nota.vals["texto"] = ("MODEL: load your .glb / .fbx / .obj in model1 (3D File) and wire it into vglitch1\n"
                          "(instead of geo1). Big scans look best (they have many vertices to melt).\n"
                          "KEYS (hold):\n"
                          "M  melt (longer drips)\n"
                          "G  glitch hit (slices + blocks)\n"
                          "S  shatter\n"
                          "Slices / blocks change on the beat (status bar BPM).")
    cam = nodo("geo.camara", "cam1", 1, 2.1, modo="orbita", distancia=3.9, elevacion=6.0, azimut=-20.0,
               objetivo=[0.0, 0.05, 0.0], fov=38.0, girar=5.0)
    key = nodo("geo.luz", "key1", 1, 3.0, color=[1.0, 0.84, 0.68], intensidad=0.55, azimut=-45.0, elevacion=25.0)
    fill = nodo("geo.luz", "fill1", 2, 3.0, color=[0.55, 0.66, 0.9], intensidad=0.3, azimut=150.0, elevacion=8.0)
    render = nodo("top.render", "render1", 1, 1, [vg], fondo=[0.0, 0.0, 0.0, 1.0], ambiente=[0.04, 0.04, 0.05],
                  res_modo="proyecto")
    g.connect(cam, render, 4)
    g.connect(key, render, 5)
    g.connect(fill, render, 6)
    bloom = nodo("top.bloom", "bloom1", 2, 1, [render], umbral=0.5, intensidad=0.9, tamano=7, difusion=1.4)
    level = nodo("top.nivel", "level1", 3, 1, [bloom], saturacion=0.35, contraste=1.1, gamma=1.0, brillo=0.8)
    grain = nodo("top.grano", "grain1", 4, 1, [level], cantidad=0.14, tamano=1.4)
    null = nodo("top.null", "null1", 5, 1, [grain])
    nodo("top.salida", "out1", 6, 1, [null])
    return g


if __name__ == "__main__":
    # python herramientas/crear_glitch3d.py [model file] [output .sulfur]
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    g = crear(modelo=sys.argv[1] if len(sys.argv) > 1 else "")
    ruta = sys.argv[2] if len(sys.argv) > 2 else os.path.join(raiz, "demos", "glitch_3d.sulfur")
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(g.to_dict(), f, indent=1, ensure_ascii=False)
    print("guardado", ruta, len(g.nodes), "nodos")
