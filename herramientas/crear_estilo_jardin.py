"""Genera demos/estilo_jardin.sulfur: red lista para arrastrar a SULFUR.

Estilo: franja apaisada dentro de un video vertical, ventana enmarcada sobre un paisaje, rastros de
feedback, rayas tipo Blow en un sector que salta con el BPM, paleta fría (Tint), glow, grano y
apagones secos. Los dos Movie File In están vacíos: suelta un video encima de cada uno.
Uso: python herramientas/crear_estilo_jardin.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import moderngl
from sulfur.engine.core import Graph
from sulfur.engine.gpu import GPU
from sulfur.engine import animacion
import sulfur.nodes  # noqa: F401


def crear(gpu=None):
    gpu = gpu or GPU(moderngl.create_context(standalone=True, backend="egl"))
    g = Graph(gpu)
    g.res, g.bpm = (1080, 1920), 120.0

    def nodo(tipo, nombre, x, y, entradas=(), **vals):
        n = g.add(tipo, nombre, (x * 270.0, y * 300.0))
        for k, v in vals.items():
            assert k in n.vals, (tipo, k)
            n.vals[k] = v
        for i, src in enumerate(entradas):
            if src is not None:
                g.connect(src, n, i)
        return n

    def anim(n, param, modo, **ajustes):
        a = animacion.nueva(n.pspec(param), modo, g)
        a.update(ajustes)
        n.anims[param] = a

    hd = dict(res_modo="personalizada", res=[1920, 1080])
    # paisaje: tu video (vacío) sobre un ruido fractal tipo polvo / nube de puntos
    ruido_p = nodo("top.ruido", "paisaje_ruido", 0, 0, escala=13.0, octavas=7, rugosidad=0.72, velocidad=0.02,
                   amplitud=1.9, offset=0.28, res_modo="personalizada", res=[1280, 720])
    video_p = nodo("top.video", "paisaje_video", 0, 1)
    comp_p = nodo("top.comp", "paisaje", 1, 0, [ruido_p, video_p], **hd)
    # ventana: otro video (vacío) sobre otro ruido, más chica y con marco fino
    ruido_v = nodo("top.ruido", "ventana_ruido", 0, 2, escala=5.0, octavas=7, rugosidad=0.78, velocidad=0.05,
                   amplitud=1.7, offset=0.38, semilla=41.0, res_modo="personalizada", res=[960, 540])
    video_v = nodo("top.video", "ventana_video", 0, 3)
    comp_v = nodo("top.comp", "ventana", 1, 2, [ruido_v, video_v], **hd)
    nivel_v = nodo("top.nivel", "ventana_nivel", 2, 2, [comp_v], contraste=1.5, saturacion=0.0, brillo=1.15)
    mover_v = nodo("top.transformar", "ventana_pos", 3, 2, [nivel_v], escala=[0.48, 0.48], trasladar=[0.07, 0.0])
    marco = nodo("top.rectangulo", "ventana_marco", 4, 2, [mover_v], tamano=[0.48, 0.48], centro=[0.57, 0.5],
                 relleno=False, borde=2.0, suave=1.0, color_borde=[0.95, 0.98, 1.0, 0.9])
    escena = nodo("top.comp", "escena", 5, 0, [comp_p, marco])
    anim(escena, "opacidad", "bpm", beats=8, play="aleatorio", min=0.2, max=1.6)   # la ventana aparece y se va
    # rastros de feedback (loop: feedback lee el resultado de 'rastros')
    fb = nodo("top.feedback", "rastros_fb", 6, 1, decaimiento=0.86, zoom=1.0, desplazar=[0.0025, 0.0])
    rastros = nodo("top.comp", "rastros", 6, 0, [escena, fb], modo="aclarar", opacidad=0.7)
    g.connect(rastros, fb, 0)
    # rayas: Blow vertical (una fila estirada) solo en un sector de la derecha que salta con el BPM
    blow = nodo("top.soplido", "rayas_blow", 7, 1, [rastros], direccion="vertical", alto=0.0)
    anim(blow, "y", "timeline", dur=16.0, play="rebote", curva="suave", min=0.3, max=0.7)
    sector = nodo("top.recortar", "rayas_sector", 8, 1, [blow], salida="ventana", izq=0.75, der=1.0)
    anim(sector, "izq", "bpm", beats=2, play="aleatorio", min=0.5, max=0.92)
    con_rayas = nodo("top.comp", "con_rayas", 9, 0, [rastros, sector])
    # color: monocromo frío, glow, línea de barrido y grano
    nivel = nodo("top.nivel", "contraste", 10, 0, [con_rayas], saturacion=0.0, contraste=1.5, brillo=1.05)
    tinte = nodo("top.tinte", "tinte_frio", 11, 0, [nivel])
    glow = nodo("top.bloom", "glow", 12, 0, [tinte], umbral=0.7, intensidad=0.6)
    barrido = nodo("top.rectangulo", "barrido", 13, 0, [glow], tamano=[1.0, 0.0025], suave=1.5,
                   color=[0.75, 0.9, 1.0, 0.55])
    barrido.exprs["centro"] = "[0.5, 1.0 - (t*0.07) % 1.0]"
    grano = nodo("top.grano", "grano", 14, 0, [barrido], cantidad=0.1, tamano=1.5, polvo=0.25, parpadeo=0.05)
    # apagones secos: el Switch elige negro (entrada 3 vacía) de vez en cuando
    cortes = nodo("top.selector", "cortes", 15, 0, [grano, grano, grano])
    anim(cortes, "indice", "bpm", beats=2, play="aleatorio", min=0, max=3)
    # franja 16:9 dentro de un video vertical 1080x1920
    franja = nodo("top.transformar", "franja_vertical", 16, 0, [cortes], escala=[1.0, 1080 * 1080 / 1920 / 1920],
                  res_modo="personalizada", res=[1080, 1920])
    nodo("top.salida", "salida_jardin", 17, 0, [franja])
    return g


if __name__ == "__main__":
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    g = crear()
    ruta = os.path.join(raiz, "demos", "estilo_jardin.sulfur")
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(g.to_dict(), f, indent=1, ensure_ascii=False)
    print("guardado", ruta, len(g.nodes), "nodos")
