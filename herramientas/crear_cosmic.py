"""Genera demos/cosmic_particles.sulfur: la red de Cosmic Particles.toe (TouchDesigner) en SULFUR, lista para 4K.

Como en el .toe:
  particlesGpu (Palette) -> null1 -> transform1 (sobre negro) -> bloom1 (Bloom TOP) -> level1 -> bloom (Palette)
  -> level2 (gamma 1.52, contrast 1.02) -> rgbkey1 -> null2 -> moviefileout1
Aquí:
  particlesgpu1 (geo.particulas_gpu, mismos parámetros) + cam1 (la cámara del .toe, con pivote)
  -> render1 (fondo negro = el transform1 sobre negro) -> null1 -> bloom1 -> level1 -> bloom2 -> level2 -> null2
  -> out1 y moviefileout1 (4K H.264).
Diferencias: el rgbkey1 del .toe quedó con sus valores por defecto y no se incluye; el Bloom TOP de TD y el bloom
de la Palette se aproximan con el Bloom de SULFUR. El .toe usa Color Type = Source sin imagen conectada: aquí las
partículas salen blancas (Color 1) hasta que le conectes una imagen en 'Color source'.
Para que se vea 4K de verdad, todo va a la resolución del proyecto: al exportar a 3840x2160 el render se hace a
4K (los puntos son círculos con borde suave calculado, no una imagen agrandada).

Uso: python herramientas/crear_cosmic.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import moderngl
from sulfur.engine.core import Graph
from sulfur.engine.gpu import GPU
import sulfur.nodes  # noqa: F401

RES = [1920, 1080]          # particlesGpu del .toe: Resolution 1920x1080


def crear(gpu=None):
    gpu = gpu or GPU(moderngl.create_context(standalone=True, backend="egl"))
    g = Graph(gpu)
    g.res = tuple(RES)
    g.fps = 60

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

    # particlesGpu: los valores por defecto del nodo ya son los del .toe (Create per Frame, Birth 751,
    # rectángulo 4x4 en YZ a (0, 3, 0), viento (0.3, 1, 0) x 0.757, turbulencia 0.258 periodo 2.11, drag 1.3,
    # tamaño 0.05-0.2, vida 10 ± 2 s, fade in 0.452, círculo de radio 0.3 con alpha 0.321)
    part = nodo("geo.particulas_gpu", "particlesgpu1", 0, 1)
    cam = nodo("geo.camara", "cam1", 0, 2.2, modo="td", t=[-9.3839, 3.92207, -3.93623],
               r=[-4.37252, 120.002, 0.0], pivote=[8.34958, -7.53263, -6.30235],
               fov=45.0, fov_eje="horizontal", cerca=0.1, lejos=1000.0)
    render1 = nodo("top.render", "render1", 1, 1.5, fondo=[0.0, 0.0, 0.0, 1.0], antialias=True,
                   res_modo="proyecto")
    g.connect(part, render1, 0)
    g.connect(cam, render1, 4)
    null1 = nodo("top.null", "null1", 2, 1.5, [render1])
    # Bloom TOP del .toe: pre black level 0.18, threshold 0.05, fill 0.65, intensity 0.71
    bloom1 = nodo("top.bloom", "bloom1", 3, 1.5, [null1], umbral=0.18, suavidad=0.1, intensidad=0.71, tamano=6)
    level1 = nodo("top.nivel", "level1", 4, 1.5, [bloom1], orden="td")
    # bloom de la Palette: blur 32 (hanning), threshold 0, intensity 0.24
    bloom2 = nodo("top.bloom", "bloom2", 5, 1.5, [level1], umbral=0.0, suavidad=0.05, intensidad=0.24, tamano=5)
    level2 = nodo("top.nivel", "level2", 6, 1.5, [bloom2], gamma=1.52, contraste=1.02, orden="td")
    null2 = nodo("top.null", "null2", 7, 1.5, [level2])
    nodo("top.salida", "out1", 8, 1.2, [null2])
    # moviefileout1 del .toe (allá mpeg4): aquí 4K H.264, botón Render
    nodo("top.grabar", "moviefileout1", 8, 2.2, [null2], formato="h264", resolucion="3840x2160",
         fps=60.0, duracion=10.0)
    return g


if __name__ == "__main__":
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    g = crear()
    ruta = os.path.join(raiz, "demos", "cosmic_particles.sulfur")
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(g.to_dict(), f, indent=1, ensure_ascii=False)
    print("guardado", ruta, len(g.nodes), "nodos")
