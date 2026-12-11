"""Genera demos/estilo_jardin.sulfur: red lista para arrastrar a SULFUR (1920x1080).

Estilo (de un reel de referencia): una ventana fija con el video en monocromo que se invierte de golpe
varias veces por segundo (blanco quemado <-> negativo azul), una nube de puntos brillante del mismo video,
rayas tipo Blow en un sector que salta, bloques de color y líneas de luz que destellan, rastros cortos,
glow, grano fino y apagones secos. Todo va con el BPM del proyecto.
Lo pesado trabaja a 1280x720 por dentro (Intel UHD); la salida es 1920x1080.
Suelta un video encima de 'fuente_video' (sin video se ve un ruido de respaldo, chico y barato).
Uso: python herramientas/crear_estilo_jardin.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import moderngl
from sulfur.engine.core import Graph
from sulfur.engine.gpu import GPU
from sulfur.engine import animacion
import sulfur.nodes  # noqa: F401

INTERNA = [1280, 720]


def crear(gpu=None):
    gpu = gpu or GPU(moderngl.create_context(standalone=True, backend="egl"))
    g = Graph(gpu)
    g.res, g.bpm = (1920, 1080), 120.0

    def nodo(tipo, nombre, x, y, entradas=(), **vals):
        n = g.add(tipo, nombre, (x * 250.0, y * 290.0))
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

    hd = dict(res_modo="personalizada", res=list(INTERNA))
    # --- fuente: tu video sobre un respaldo chico (256x256, casi no cuesta)
    respaldo = nodo("top.ruido", "respaldo", 0, 0, escala=3.0, octavas=5, rugosidad=0.6, velocidad=0.35,
                    amplitud=1.7, offset=0.45)
    video = nodo("top.video", "fuente_video", 0, 1)
    fuente = nodo("top.comp", "fuente", 1, 0, [respaldo, video], **hd)
    mono = nodo("top.nivel", "mono", 2, 0, [fuente], saturacion=0.0, contraste=1.45, brillo=1.05, gamma=0.95)
    # --- inversión estroboscópica: blanco quemado <-> negativo, cada 1/4 de pulso al azar
    estrobo = nodo("top.nivel", "estrobo_invertir", 3, 0, [mono])
    anim(estrobo, "invertir", "bpm", beats=0.25, play="aleatorio")
    tinte = nodo("top.tinte", "tinte_frio", 4, 0, [estrobo], sombras=[0.0, 0.0, 0.02],
                 medios=[0.05, 0.28, 0.95], luces=[0.93, 0.98, 1.0], contraste=1.2, balance=0.45)
    # --- ventana fija con marco fino
    ventana = nodo("top.transformar", "ventana", 5, 0, [tinte], escala=[0.6, 0.6], trasladar=[0.04, 0.0])
    marco = nodo("top.rectangulo", "marco", 6, 0, [ventana], tamano=[0.6, 0.6], centro=[0.54, 0.5],
                 relleno=False, borde=1.5, suave=1.0, color_borde=[0.85, 0.95, 1.0, 0.8], **hd)
    # --- destellos detrás de la ventana: nada / nada / bloque cian / flash blanco (cambia cada 1/2 pulso)
    bloque = nodo("top.rectangulo", "bloque_cian", 5, 2, tamano=[0.42, 0.78], centro=[0.24, 0.5],
                  color=[0.0, 0.72, 1.0, 1.0], suave=0.0, **hd)
    bloque.exprs["centro"] = "[0.15 + 0.7*abs(noise(floor(t*4), 7)), 0.5 + 0.3*noise(floor(t*4), 10)]"
    bloque.exprs["tamano"] = "[0.06 + 0.3*abs(noise(floor(t*4), 8)), 0.04 + 0.6*abs(noise(floor(t*4), 9))]"
    bloque.exprs["color"] = "[0.0, 0.25 + 0.5*abs(noise(floor(t*4), 13)), 1.0, 1.0]"
    flash = nodo("top.constante", "flash_blanco", 5, 3, color=[0.55, 0.62, 0.7, 1.0], **hd)
    destellos = nodo("top.selector", "destellos", 6, 2, [None, None, bloque, flash])
    anim(destellos, "indice", "bpm", beats=0.5, play="aleatorio", min=0, max=2.7)   # bloque ~1/3, flash ~1/14
    escena = nodo("top.comp", "escena", 7, 0, [destellos, marco], **hd)
    # --- nube de puntos del mismo video (partículas) con cámara errática
    puntos = nodo("geo.particulas", "nube_puntos", 3, 3, [None, mono], fuente="imagen", cantidad=90000,
                  profundidad=0.6, tam_imagen=2.2, umbral=0.12, dibujo="puntos", tamano=1.4, mezcla="aditiva",
                  opacidad=0.75, color_imagen=False, color=[0.55, 0.8, 1.0], color2=[0.9, 0.97, 1.0],
                  retorno=30.0, turbulencia=2.2, vibracion=0.3, viento=[0.0, 0.1, 0.4], vida=2.0,
                  desde=0.0, suavidad=0.0)
    anim(puntos, "desprender", "bpm", beats=8, play="rebote", curva="suave", min=0.0, max=0.7)
    camara = nodo("geo.camara", "camara", 3, 4, distancia=3.0, elevacion=4.0)
    camara.exprs["azimut"] = "sin(t*0.8)*22 + noise(floor(t*4), 3)*10"
    camara.exprs["distancia"] = "2.6 + 0.5*noise(t*1.3, 5)"
    render = nodo("top.render", "render_puntos", 4, 3, [puntos], fondo=[0, 0, 0, 0], antialias=False, **hd)
    g.connect(camara, render, 4)
    con_puntos = nodo("top.comp", "con_puntos", 8, 0, [escena, render], modo="suma")
    anim(con_puntos, "opacidad", "bpm", beats=4, play="adelante", curva="seno", min=0.15, max=1.0)
    # --- rastros cortos (hipnótico)
    fb = nodo("top.feedback", "rastros_fb", 9, 1, decaimiento=0.72, zoom=1.004, desplazar=[0.0, 0.0])
    rastros = nodo("top.comp", "rastros", 9, 0, [con_puntos, fb], modo="aclarar", opacidad=0.6)
    g.connect(rastros, fb, 0)
    # --- rayas: Blow vertical (una fila estirada) en un sector que salta rápido
    blow = nodo("top.soplido", "rayas_blow", 10, 1, [rastros], direccion="vertical", alto=0.0)
    anim(blow, "y", "timeline", dur=3.0, play="rebote", min=0.25, max=0.75)
    sector = nodo("top.recortar", "rayas_sector", 11, 1, [blow], salida="ventana", izq=0.7, der=0.9)
    anim(sector, "izq", "bpm", beats=0.5, play="aleatorio", min=0.08, max=0.82)
    sector.exprs["der"] = "min(1.0, me.p('izq') + 0.12 + 0.12*abs(noise(floor(t*4), 14)))"
    con_rayas = nodo("top.comp", "con_rayas", 12, 0, [rastros, sector], opacidad=0.9)
    # --- líneas de luz que saltan
    linea = nodo("top.rectangulo", "lineas", 13, 0, [con_rayas], tamano=[1.0, 0.003], suave=1.0,
                 color=[0.8, 0.93, 1.0, 0.7])
    linea.exprs["centro"] = "[0.5, 0.5 + 0.45*noise(floor(t*6), 11)]"
    linea.exprs["tamano"] = "[0.3 + 0.7*abs(noise(floor(t*6), 12)), 0.003]"
    glow = nodo("top.bloom", "glow", 14, 0, [linea], umbral=0.7, intensidad=0.75, tamano=5)
    grano = nodo("top.grano", "grano", 15, 0, [glow], cantidad=0.05, tamano=1.2, velocidad=30.0,
                 res_modo="personalizada", res=[1920, 1080])
    # --- apagones secos y cortos: negro (entrada 3 vacía) en ~1 de cada 12 medios pulsos
    cortes = nodo("top.selector", "cortes", 16, 0, [grano, grano, grano])
    anim(cortes, "indice", "bpm", beats=0.5, play="aleatorio", min=0, max=2.75)
    nodo("top.salida", "salida_jardin", 17, 0, [cortes])
    return g


if __name__ == "__main__":
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    g = crear()
    ruta = os.path.join(raiz, "demos", "estilo_jardin.sulfur")
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(g.to_dict(), f, indent=1, ensure_ascii=False)
    print("guardado", ruta, len(g.nodes), "nodos")
