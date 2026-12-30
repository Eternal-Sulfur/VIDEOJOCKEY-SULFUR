"""Genera demos/m4gico.sulfur: la red de M4GICO.4.toe (TouchDesigner) hecha en SULFUR, lista para arrastrar.

Original (TD, 1280x720): 5 videos en un Switch que cambia cada 0.5 s (Beat -> Count) -> Level (brillo =
slider 1 del control) -> Composite "luminance difference" con [Thunder x3 o un loop, umbralizados; el
botón B5 elige] y drako -> Threshold canal verde -> Switch (botón B6) -> Feedback (la tecla 1 lo reinicia)
-> Displace (el feedback deformado por el comp) -> Level invertido (brillo = slider 2) -> Composite
difference -> RGB Key -> Lookup con Ramp -> Level -> RGB Key -> Spout.

En SULFUR: cada video es su propio Movie File In, como en TD; el Beat + Count es la expresión
floor(beat) % 5 en el índice del Switch (cambia cada pulso a 120 BPM = 0.5 s), el control
de videojuego es un Gamepad In y la salida es un Out (sin Spout ni Resolume). La paleta del Ramp es Abyss (cian
medida en el video final, _0001-1250.mp4); la violeta original del .toe es Deep violet, en el mismo menú.
Todos los TOP van en 8 bits (Pixel Format), como el default de TD. Las RGB Key quedan fuera: solo tocan la transparencia y no cambian la imagen final.

Uso: python herramientas/crear_m4gico.py            (rutas de Fabián en Windows)
     python herramientas/crear_m4gico.py RAIZ       (cambia C:/Users/cibor/OneDrive/Escritorio por RAIZ)
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import moderngl
from sulfur.engine.core import Graph
from sulfur.engine.gpu import GPU
import sulfur.nodes  # noqa: F401

ESCRITORIO = "C:/Users/cibor/OneDrive/Escritorio"
VIDEOS = {
    "crystal": "Resolume Arena/Farra/Crystal Noise/28067-367411324.mp4",
    "neuron": "Resolume Arena/Farra/Crystal Noise/Neuron.mp4",
    "blender": "Resolume Arena/Farra/Blender/0001-0350.mp4",
    "away": "Resolume Arena/Farra/Cosmic/Away - ft.  Mordem and Space Engine.mp4",
    "drako": "Núcleo-Fractal/drako0001-0051.mp4",
    "thunder": "Resolume Arena/Farra/Crystal Noise/Thunder.mp4",
    "loop": "Resolume Arena/Farra/Loop/youtube video #tLUJI2W2gtQ.mp4",
}
RES = [1280, 720]


def crear(raiz=ESCRITORIO, gpu=None):
    gpu = gpu or GPU(moderngl.create_context(standalone=True, backend="egl"))
    g = Graph(gpu)
    g.res, g.bpm = tuple(RES), 120.0
    v = {k: f"{raiz}/{r}" for k, r in VIDEOS.items()}
    td = dict(res_modo="personalizada", res=list(RES))

    def nodo(tipo, nombre, x, y, entradas=(), **vals):
        n = g.add(tipo, nombre, (x * 250.0, y * 240.0))
        for k, val in vals.items():
            assert k in n.vals, (tipo, k)
            n.vals[k] = val
            n.on_param_change(k)
        for i, src in enumerate(entradas):
            if src is not None:
                g.connect(src, n, i)
        return n

    control = nodo("val.gamepad", "gamepad1", 2, -3.2)
    # los 5 videos del switch1, cada uno su propio Movie File In (como en TD)
    crystal = nodo("top.video", "moviefilein7", -1, -4, archivo=v["crystal"], **td)
    transform6 = nodo("top.transformar", "transform6", 0, -4, [crystal], escala=[2.0, 2.0])
    neuron = nodo("top.video", "moviefilein8", -1, -3, archivo=v["neuron"], **td)
    level4 = nodo("top.nivel", "level4", 0, -3, [neuron], invertir=True, orden="td")
    blender = nodo("top.video", "moviefilein9", -1, -2, archivo=v["blender"], **td)
    away = nodo("top.video", "moviefilein10", -1, -1, archivo=v["away"], **td)
    drako = nodo("top.video", "moviefilein11", -1, 0, archivo=v["drako"], ajuste="encajar", **td)   # cuadrado: Fit Best como TD
    # switch1 + beat3 + count3 de TD: cambia de video en cada pulso (0.5 s a 120 BPM), en orden
    switch1 = nodo("top.selector", "switch1", 1, -2, [transform6, level4, blender, away, drako])
    switch1.exprs["indice"] = "floor(beat) % 5"
    level3 = nodo("top.nivel", "level3", 2, -1, [switch1], orden="td")
    level3.exprs["brillo"] = "1 - op('gamepad1')['slider1']"          # math1: slider1 de 0..1 a 1..0
    thunder = nodo("top.video", "thunder", 0, 1, archivo=v["thunder"], velocidad=3.0, **td)
    loop = nodo("top.video", "loop", 0, 2, archivo=v["loop"], **td)
    # Threshold de TD: Comparator "Less" por defecto = Invert aquí; Soften 1 = la máxima suavidad
    thresh2 = nodo("top.umbral", "thresh2", 1, 1, [thunder], umbral=0.621, suavidad=0.5, invertir=True)
    thresh4 = nodo("top.umbral", "thresh4", 1, 2, [loop], umbral=0.199, suavidad=0.5, invertir=True)
    switch3 = nodo("top.selector", "switch3", 2, 1.5, [thresh2, thresh4])
    switch3.exprs["indice"] = "op('gamepad1')['b5']"
    comp4 = nodo("top.comp", "comp4", 3, 0, [level3, switch3, drako], modo="dif_luma")
    thresh1 = nodo("top.umbral", "thresh1", 4, -0.5, [comp4], canal="verde", umbral=0.528, suavidad=0.5,
                   invertir=True)
    thresh3 = nodo("top.umbral", "thresh3", 4, 0.5, [comp4], canal="verde", umbral=0.528, suavidad=0.5)
    switch2 = nodo("top.selector", "switch2", 5, 0, [thresh1, thresh3])
    switch2.exprs["indice"] = "op('gamepad1')['b6']"
    # Feedback de TD (Target TOP = comp1): aquí el Feedback toma comp1 y da su cuadro anterior
    fb = nodo("top.feedback", "feedback1", 6, 1, decaimiento=1.0, zoom=1.0, rotar=0.0, desplazar=[0.0, 0.0])
    fb.exprs["reinicio"] = "key('1')"
    displace = nodo("top.desplazar", "displace1", 7, 0.5, [fb, comp4], cantidad=1.0, centrado=True,
                    medio=[0.0, 1.0], borde="estirar")
    level2 = nodo("top.nivel", "level2", 8, 0.5, [displace], invertir=True, brillo=1.08, gamma=1.24,
                  contraste=1.5, opacidad=0.921, orden="td")
    level2.exprs["brillo"] = "1.08 + op('gamepad1')['slider2']"
    comp1 = nodo("top.comp", "comp1", 9, 0, [level2, switch2], modo="diferencia")
    g.connect(comp1, fb, 0)
    rampa = nodo("top.rampa", "ramp1", 9, -1.2, paleta="abismo", angulo=0.0, res_modo="personalizada",
                 res=[256, 16])
    lookup = nodo("top.lookup", "lookup1", 10, 0, [comp1, rampa])
    level1 = nodo("top.nivel", "level1", 11, 0, [lookup], gamma=0.8, orden="td")
    null1 = nodo("top.null", "null1", 12, 0, [level1])
    nodo("top.salida", "out_m4gico", 13, 0, [null1])
    # TD trabaja en 8 bits por defecto: cada nodo recorta a 0..1. El glitch depende de eso
    # (Level invertido + Difference + Feedback); en float los negativos y los >1 lo vuelven gris.
    for n in g.nodes.values():
        if "formato" in n.vals and n.TYPE != "top.rampa":
            n.vals["formato"] = "8"
    return g


if __name__ == "__main__":
    raiz_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    g = crear(sys.argv[1] if len(sys.argv) > 1 else ESCRITORIO)
    ruta = os.path.join(raiz_repo, "demos", "m4gico.sulfur")
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(g.to_dict(), f, indent=1, ensure_ascii=False)
    print("guardado", ruta, len(g.nodes), "nodos")
