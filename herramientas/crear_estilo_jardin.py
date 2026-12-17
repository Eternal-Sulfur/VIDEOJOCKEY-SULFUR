"""Genera demos/estilo_jardin.sulfur: red lista para arrastrar a SULFUR (1920x1080).

Estilo (de un reel de referencia, techno e hipnótico): todo son partículas. Una nube de puntos hecha de tu
video (o de un terreno de ruido si no hay video) dentro de una ventana que salta, cambia de tamaño y se
invierte a golpes (blanco <-> negativo azul); la cámara da golpes de zoom y la turbulencia explota en cada
pulso. Detrás, las mismas partículas en grande con feedback en túnel. Rayas Blow que saltan, bloques y
líneas de luz, glow, grano y apagones cortos. Todo va con el BPM del proyecto.
Lo pesado trabaja a 1280x720 por dentro (Intel UHD); la salida es 1920x1080.
Suelta un video encima de 'fuente_video' (sin video, las partículas salen de un ruido chico).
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
    golpe = "(1 - fract(beat))"            # envolvente de bombo: 1 en cada pulso y cae
    # --- fuente de las partículas: tu video; sin video, un ruido chico que hace de terreno (no se ve)
    respaldo = nodo("top.ruido", "terreno", 0, 0, escala=3.5, octavas=6, rugosidad=0.62, velocidad=0.12,
                    amplitud=1.8, offset=0.42)
    video = nodo("top.video", "fuente_video", 0, 1)
    fuente = nodo("top.comp", "fuente", 1, 0, [respaldo, video], res_modo="personalizada", res=[640, 360])
    mono = nodo("top.nivel", "mono", 2, 0, [fuente], saturacion=0.0, contraste=1.5, brillo=1.05)
    # --- nube de puntos: la forma del video/terreno, con golpes de turbulencia en cada pulso
    puntos = nodo("geo.particulas", "nube_puntos", 3, 0, [None, mono], fuente="imagen", cantidad=130000,
                  profundidad=0.9, tam_imagen=2.4, umbral=0.1, dibujo="puntos", tamano=2.2, mezcla="aditiva",
                  opacidad=0.9, color_imagen=False, color=[0.62, 0.85, 1.0], color2=[1.0, 1.0, 1.0],
                  retorno=35.0, vibracion=0.3, viento=[0.0, 0.15, 0.6], vida=1.6, desde=0.0, suavidad=0.0)
    puntos.exprs["turbulencia"] = f"0.8 + 6*{golpe}**4"
    puntos.exprs["vibracion"] = "0.15 + 1.8*(1 - fract(beat*2))**6"
    anim(puntos, "desprender", "bpm", beats=8, play="rebote", curva="suave", min=0.0, max=0.65)
    camara = nodo("geo.camara", "camara", 3, 1, distancia=2.6, elevacion=6.0)
    camara.exprs["azimut"] = "40*noise(floor(beat), 3) + 15*sin(t*0.9)"
    camara.exprs["elevacion"] = "14*noise(floor(beat/2), 4)"
    camara.exprs["distancia"] = f"2.5 - 0.7*{golpe}**3 + 0.3*noise(t*0.7, 5)"
    render = nodo("top.render", "render_puntos", 4, 0, [puntos], fondo=[0, 0, 0, 1], antialias=False, **hd)
    g.connect(camara, render, 4)
    # --- ventana: las partículas, invertidas a golpes y en azul frío; salta y cambia de tamaño con el pulso
    estrobo = nodo("top.nivel", "estrobo_invertir", 5, 0, [render])
    anim(estrobo, "invertir", "bpm", beats=0.25, play="aleatorio")
    tinte = nodo("top.tinte", "tinte_frio", 6, 0, [estrobo], sombras=[0.0, 0.0, 0.03],
                 medios=[0.05, 0.3, 1.0], luces=[0.8, 0.88, 0.97], contraste=1.4, balance=0.4)
    mover = "[0.04*noise(floor(beat*2), 21), 0.04*noise(floor(beat*2), 22)]"
    tam = "[0.56 + 0.12*noise(floor(beat*2), 23), 0.56 + 0.12*noise(floor(beat*2), 24)]"
    ventana = nodo("top.transformar", "ventana", 7, 0, [tinte])
    ventana.exprs["trasladar"] = mover
    ventana.exprs["escala"] = tam
    ventana.exprs["rotar"] = "3*noise(floor(beat*4), 25)"
    marco = nodo("top.rectangulo", "marco", 8, 0, [ventana], relleno=False, borde=1.5, suave=1.0,
                 color_borde=[0.85, 0.95, 1.0, 0.85], **hd)
    marco.exprs["centro"] = ("[0.5 + 0.04*noise(floor(beat*2), 21), "
                             "0.5 + 0.04*noise(floor(beat*2), 22)]")
    marco.exprs["tamano"] = tam
    marco.exprs["rotar"] = "3*noise(floor(beat*4), 25)"
    # --- fondo: las mismas partículas en grande y tenues, con feedback en túnel (hipnótico)
    grande = nodo("top.transformar", "fondo_grande", 5, 2, [render], escala=[1.35, 1.35])
    grande.exprs["rotar"] = "t*6"
    tenue = nodo("top.nivel", "fondo_tenue", 6, 2, [grande], brillo=0.45, saturacion=0.0)
    tunel_fb = nodo("top.feedback", "tunel_fb", 7, 3, decaimiento=0.82, zoom=1.02, rotar=0.4)
    tunel = nodo("top.comp", "tunel", 7, 2, [tenue, tunel_fb], modo="aclarar", **hd)
    g.connect(tunel, tunel_fb, 0)
    # --- destellos detrás de la ventana: nada / nada / bloque azul-cian / flash
    bloque = nodo("top.rectangulo", "bloque", 8, 3, suave=0.0, color=[0.0, 0.72, 1.0, 1.0], **hd)
    bloque.exprs["centro"] = "[0.15 + 0.7*abs(noise(floor(t*4), 7)), 0.5 + 0.3*noise(floor(t*4), 10)]"
    bloque.exprs["tamano"] = "[0.06 + 0.3*abs(noise(floor(t*4), 8)), 0.04 + 0.6*abs(noise(floor(t*4), 9))]"
    bloque.exprs["color"] = "[0.0, 0.25 + 0.5*abs(noise(floor(t*4), 13)), 1.0, 1.0]"
    flash = nodo("top.constante", "flash", 8, 4, color=[0.55, 0.62, 0.7, 1.0], **hd)
    nada = nodo("top.constante", "nada", 8, 5, color=[0.0, 0.0, 0.0, 0.0], res_modo="personalizada", res=[8, 8])
    destellos = nodo("top.selector", "destellos", 9, 3, [nada, nada, bloque, flash])
    anim(destellos, "indice", "bpm", beats=0.5, play="aleatorio", min=0, max=2.7)
    fondo = nodo("top.comp", "fondo", 9, 2, [tunel, destellos], modo="suma")
    escena = nodo("top.comp", "escena", 10, 0, [fondo, marco])
    # --- rayas: Blow vertical en un sector angosto que salta por todo el ancho
    blow = nodo("top.soplido", "rayas_blow", 11, 1, [escena], direccion="vertical", alto=0.0)
    anim(blow, "y", "timeline", dur=3.0, play="rebote", min=0.25, max=0.75)
    sector = nodo("top.recortar", "rayas_sector", 12, 1, [blow], salida="ventana", izq=0.7, der=0.9)
    anim(sector, "izq", "bpm", beats=0.5, play="aleatorio", min=0.08, max=0.82)
    sector.exprs["der"] = "min(1.0, me.p('izq') + 0.12 + 0.12*abs(noise(floor(t*4), 14)))"
    con_rayas = nodo("top.comp", "con_rayas", 13, 0, [escena, sector], opacidad=0.9)
    # --- líneas de luz, glow, grano y apagones
    linea = nodo("top.rectangulo", "lineas", 14, 0, [con_rayas], tamano=[1.0, 0.003], suave=1.0,
                 color=[0.8, 0.93, 1.0, 0.7])
    linea.exprs["centro"] = "[0.5, 0.5 + 0.45*noise(floor(t*6), 11)]"
    linea.exprs["tamano"] = "[0.3 + 0.7*abs(noise(floor(t*6), 12)), 0.003]"
    glow = nodo("top.bloom", "glow", 15, 0, [linea], umbral=0.85, intensidad=0.8, tamano=5)
    grano = nodo("top.grano", "grano", 16, 0, [glow], cantidad=0.05, tamano=1.2, velocidad=30.0,
                 res_modo="personalizada", res=[1920, 1080])
    cortes = nodo("top.selector", "cortes", 17, 0, [grano, grano, grano])
    anim(cortes, "indice", "bpm", beats=0.5, play="aleatorio", min=0, max=2.75)
    nodo("top.salida", "salida_jardin", 18, 0, [cortes])
    return g


if __name__ == "__main__":
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    g = crear()
    ruta = os.path.join(raiz, "demos", "estilo_jardin.sulfur")
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(g.to_dict(), f, indent=1, ensure_ascii=False)
    print("guardado", ruta, len(g.nodes), "nodos")
