"""Genera demos/esfera_pop.sulfur: una esfera de partículas movida por una textura ('lookup texture'), al estilo del
'POP Test' de zoon_works (TouchDesigner): tinta que se mueve sobre una esfera, con luz de luna y fibras.

Red:
  noise1 (Noise de color animado = el mapa de velocidades) -> particlesgpu1 (entrada 'Flow lookup')
  particlesgpu1: nacen sobre la superficie de una esfera; cada una lee su velocidad del Noise según su latitud y
  longitud (Lookup), se desliza sobre la esfera y algunas salen como fibras (Radial Spray); un resorte (Hold Shape)
  mantiene la bola. Se dibujan como puntos de polvo, con luz direccional (Sphere Light):
  el lado de la luz brilla y el otro queda en sombra, y al girar la cámara se ven las fases, como una luna.
  Calidad tipo polvo: Draw As = Points (cada partícula del tamaño real en pantalla, sub-píxel = más tenue), sombra
  volumétrica (Self Shadow: el polvo que hay entre cada partícula y la luz la oscurece), desenfoque de profundidad
  (Depth Blur) y render al doble de resolución reducido al tamaño del proyecto (supersampling).
  cam1 (órbita lenta) -> render1 -> bloom1 (suave) -> level1 -> null1 -> out1 y moviefileout1 (2160x2160).

Uso: python herramientas/crear_esfera_pop.py [particulas]   (por defecto 2.000.000)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import moderngl
from sulfur.engine.core import Graph
from sulfur.engine.gpu import GPU
import sulfur.nodes  # noqa: F401

RES = [1080, 1080]


def crear(gpu=None, particulas=2000000):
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

    # el mapa de velocidades: Noise de color (R, G, B = X, Y, Z) que cambia lento
    noise1 = nodo("top.ruido", "noise1", 0, 0.6, color=True, escala=2.2, octavas=3, rugosidad=0.55,
                  velocidad=0.12, amplitud=1.0, offset=0.5)
    part = nodo("geo.particulas_gpu", "particlesgpu1", 1, 1, [None, None, noise1],
                crear="total", maximo=particulas, forma="esfera_sup", radio=[2.0, 2.0, 2.0], centro=[0.0, 0.0, 0.0],
                tipo_vida="constante", vida=4.0, vida_var=2.5, tipo_tam="aleatorio", tam_min=0.03, tam_max=0.12,
                viento=[0.0, 0.0, 0.0], viento_mag=0.0, turb=[1.0, 1.0, 1.0], turb_mag=0.12, turb_periodo=0.9,
                turb_deriva=[0.0, 0.05, 0.03], arrastre=1.2, lim_pos=[50.0, 50.0, 50.0], lim_neg=[-50.0, -50.0, -50.0],
                tipo_color="constante", color1=[0.86, 0.88, 0.92], opacidad=1.0, fade_in=0.4, fade_out=1.2,
                mezcla="aditiva", sombra="esfera", luz=[-1.0, 0.45, 0.75], ambiente=0.1,
                dibujar="puntos", desenfoque=1.2, foco=9.5, sombra_vol=0.6, sombra_area=6.0,
                lookup_modo="esfera", lookup_fuerza=2.2, tangente=True, radial=0.6, sujetar=0.6)
    cam = nodo("geo.camara", "cam1", 1, 2.2, modo="orbita", distancia=9.5, elevacion=12.0, azimut=0.0,
               girar=7.0, fov=38.0)
    # supersampling: se renderiza al doble y el bloom lo reduce al tamaño del proyecto (cada píxel promedia 4)
    render1 = nodo("top.render", "render1", 2, 1.5, fondo=[0.0, 0.0, 0.0, 1.0], antialias=True,
                   res_modo="2x")
    g.connect(part, render1, 0)
    g.connect(cam, render1, 4)
    bloom1 = nodo("top.bloom", "bloom1", 3, 1.5, [render1], umbral=0.6, suavidad=0.3, intensidad=0.15, tamano=5,
                  res_modo="proyecto")
    level1 = nodo("top.nivel", "level1", 4, 1.5, [bloom1], brillo=2.2, gamma=1.0, contraste=1.08, orden="td")
    null1 = nodo("top.null", "null1", 5, 1.5, [level1])
    nodo("top.salida", "out1", 6, 1.2, [null1])
    nodo("top.grabar", "moviefileout1", 6, 2.2, [null1], formato="h264", resolucion="2160x2160",
         fps=60.0, duracion=12.0)
    return g


if __name__ == "__main__":
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 640000
    g = crear(particulas=n)
    ruta = os.path.join(raiz, "demos", "esfera_pop.sulfur")
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(g.to_dict(), f, indent=1, ensure_ascii=False)
    print("guardado", ruta, len(g.nodes), "nodos")
