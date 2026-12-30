"""Genera demos/dementor.sulfur: la red de Dementor.toe (TouchDesigner) en SULFUR, a 1920x1080, lista para arrastrar.

Cómo funciona (igual que en el .toe):
  ramp1 (horizontal) + ramp2 (vertical) -> reorder1: una cuadrícula UV de 1280x1280 en 32 bits
  -> noise1 muestrea el ruido en esas coordenadas (rojo y verde: una deformación suave que se mueve)
  -> reorder2 toma el azul de ramp3 (circular, en espejo, girando) -> math1 lo lleva a posiciones X, Y, Z
  -> pointcloud1 dibuja un punto por píxel (1.6 millones), blanco casi transparente (0.091)
  -> render1 con la cámara copiada del .toe, a 1920x1080
  -> comp1 = render + feedback * 0.599 (estelas) -> level2 invertido con Black Level 0.78 y Contrast 1.53
  -> out. Para el video: Export > Export movie, 1920x1080.
Diferencias con el .toe: el Blob Track (las cajas rojas) y el RGB Key quedaron fuera; el giro de cámara por
joystick (select5) no existe en el .toe, así que la cámara queda fija como en él.

Uso: python herramientas/crear_dementor.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import moderngl
from sulfur.engine.core import Graph
from sulfur.engine.gpu import GPU
import sulfur.nodes  # noqa: F401

PUNTOS = 1280            # constant1 del .toe: lado de la cuadrícula (1280 x 1280 = 1.6 millones de puntos)
RES = [1920, 1080]


def crear(gpu=None):
    gpu = gpu or GPU(moderngl.create_context(standalone=True, backend="egl"))
    g = Graph(gpu)
    g.res = tuple(RES)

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

    cuad = dict(res_modo="personalizada", res=[PUNTOS, PUNTOS], formato="32f")
    f32 = dict(res_modo="entrada", formato="32f")
    ramp1 = nodo("top.rampa", "ramp1", 0, 0, tipo="lineal", angulo=0.0, **cuad)       # horizontal
    ramp2 = nodo("top.rampa", "ramp2", 0, 1, tipo="lineal", angulo=90.0, **cuad)      # vertical
    reorder1 = nodo("top.canales", "reorder1", 1, 0.5, [ramp1, ramp2], r="rojo", g="verde2", b="0", a="1", **f32)
    # Noise de TD: perlin, period 2, 6 harmonics (7 octavas), gain 0.1, amp 0.9, color; se traslada con el tiempo
    # Harmonic Spread 6 con gain 0.1 es lo que da las fibras (pelo / humo) del tutorial
    noise1 = nodo("top.ruido", "noise1", 2, 0.5, [reorder1], tipo="2d", escala=0.5, octavas=7, rugosidad=0.1,
                  espaciado=6.0, velocidad=0.0, amplitud=1.8, offset=0.5, semilla=53.42, color=True, azul=False,
                  **f32)   # TD amp 0.9: su rango es el doble; el azul lo pone ramp3, no hace falta calcularlo
    noise1.exprs["desplazar"] = "[t*0.2, t*0.2]"
    ramp3 = nodo("top.rampa", "ramp3", 2, 1.5, tipo="circular", repetir=1 / 0.75, extender="espejo",
                 res_modo="personalizada", res=[256, 256])
    ramp3.exprs["fase"] = "t*-0.2"
    reorder2 = nodo("top.canales", "reorder2", 3, 1, [noise1, ramp3], r="rojo", g="verde", b="azul2", a="1", **f32)
    math1 = nodo("top.matematica", "math1", 4, 1, [reorder2], desde=[-0.5, 1.0], hasta=[0.3, 1.0],
                 desde_r=[0.5, 1.0], hasta_r=[0.0, 1.0], desde_g=[0.5, 1.0], hasta_g=[0.0, 0.6],
                 desde_b=[0.5, 1.0], hasta_b=[-1.0, 1.0], **f32)
    null2 = nodo("top.null", "null2", 5, 1, [math1])
    nube = nodo("geo.nube", "pointcloud1", 6, 1, [null2], tamano=1.0, opacidad=0.091, color=[1.0, 1.0, 1.0])
    cam = nodo("geo.camara", "cam1", 6, 2.2, modo="td", t=[1.01499, 0.475327, -0.552584],
               r=[7.59513, -142.589, 0.000215512], pivote=[-0.519437, -0.621274, -0.470212],
               fov=45.0, fov_eje="horizontal", cerca=0.1, lejos=1000.0)
    # Project: al exportar a 4K el render se hace de verdad a 4K (los puntos crecen con la resolución)
    render1 = nodo("top.render", "render1", 7, 1.5, fondo=[0.0, 0.0, 0.0, 1.0], antialias=False,
                   res_modo="proyecto")
    g.connect(nube, render1, 0)
    g.connect(cam, render1, 4)
    # estelas: comp1 = render1 + feedback(comp1) * 0.599 (8 bits como en TD: se recorta en 1)
    fb = nodo("top.feedback", "feedback1", 8, 2.6, decaimiento=1.0, zoom=1.0, rotar=0.0, desplazar=[0.0, 0.0])
    level1 = nodo("top.nivel", "level1", 9, 2.6, [fb], opacidad=0.599, orden="td", formato="8")
    comp1 = nodo("top.comp", "comp1", 10, 1.5, [render1, level1], modo="suma", formato="8")
    g.connect(comp1, fb, 0)
    level2 = nodo("top.nivel", "level2", 11, 1.5, [comp1], invertir=True, negro=0.78, contraste=1.53,
                  orden="td", formato="8")
    null4 = nodo("top.null", "null4", 12, 1.5, [level2])
    nodo("top.salida", "out_dementor", 13, 1.5, [null4])
    # moviefileout1 del .toe (allá a 1920x1080 mpeg4): aquí 4K H.264, botón Render
    nodo("top.grabar", "moviefileout1", 13, 2.7, [null4], formato="h264", resolucion="3840x2160",
         fps=30.0, duracion=10.0)
    return g


if __name__ == "__main__":
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    g = crear()
    ruta = os.path.join(raiz, "demos", "dementor.sulfur")
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(g.to_dict(), f, indent=1, ensure_ascii=False)
    print("guardado", ruta, len(g.nodes), "nodos")
