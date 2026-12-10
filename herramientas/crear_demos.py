"""Builds the example projects in demos/ (safe to run again)."""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
from sulfur.engine.core import Graph
import sulfur.nodes  # noqa

DEMOS = os.path.join(os.path.dirname(AQUI), "demos")
os.makedirs(DEMOS, exist_ok=True)


def nodo(g, tipo_, nombre, pos, **params):
    n = g.add(tipo_, nombre, pos)
    for k, v in params.items():
        if k not in n.vals:
            raise KeyError(f"{tipo_}: no existe el parámetro {k}")
        n.vals[k] = v
    return n


def meditacion():
    g = Graph(None)
    g.res, g.fps = (1080, 1920), 30
    figura = nodo(g, "geo.geometria", "figure", (0, 0), fuente="maniquí meditando", modo="oculto")
    hebras = nodo(g, "geo.particulas", "strands", (260, 0), cantidad=160000, desprender=0.75, desde=0.9,
                  suavidad=0.03, viento=[0, 1.2, 0], turbulencia=1.6, vida=3.0, estela=12, cola=0.08,
                  vibracion=1.5, retorno=60.0, mezcla="tinta", color=[0.16, 0.12, 0.09], color2=[0.24, 0.19, 0.15],
                  opacidad=0.32, escala_ruido=1.4, vel_ruido=0.25)
    g.connect(figura, hebras, 0)
    adn = nodo(g, "geo.geometria", "dna", (0, 200), fuente="hélice ADN", tamano=1.15, trasladar=[0, 0.02, 0.14],
               girar=[0, 35, 0], color=[1, 0.98, 0.92, 1], emisivo=1.4, especular=0.2)
    ojo_i = nodo(g, "geo.geometria", "eye_left", (0, 400), fuente="esfera", tamano=0.045, trasladar=[-0.055, 0.77, 0.2],
                 color=[1, 1, 1, 1], emisivo=4.0)
    ojo_d = nodo(g, "geo.geometria", "eye_right", (0, 560), fuente="esfera", tamano=0.045, trasladar=[0.055, 0.77, 0.2],
                 color=[1, 1, 1, 1], emisivo=4.0)
    lfo = nodo(g, "val.lfo", "sway", (260, 420), frecuencia=0.05, amplitud=18.0)
    cam = nodo(g, "geo.camara", "camera", (260, 560), distancia=5.4, objetivo=[0, 0.35, 0], elevacion=6.0)
    cam.exprs["azimut"] = "op('sway')['lfo']"
    render = nodo(g, "top.render", "render", (560, 100), fondo=[0.87, 0.83, 0.73, 1], ambiente=[0.35, 0.33, 0.3])
    for i, o in enumerate((hebras, adn, ojo_i, ojo_d)):
        g.connect(o, render, i)
    g.connect(cam, render, 4)
    vin = nodo(g, "top.rampa", "vignette", (560, 520), tipo="radial", a=[1.0, 0.97, 0.9, 1], b=[0.55, 0.48, 0.38, 1],
               centro=[0.5, 0.62])
    comp = nodo(g, "top.comp", "tone", (820, 160), modo="multiplicar")
    g.connect(render, comp, 0)
    g.connect(vin, comp, 1)
    bloom = nodo(g, "top.bloom", "glow", (1060, 160), umbral=0.9, intensidad=0.8, tamano=5)
    g.connect(comp, bloom, 0)
    out = nodo(g, "top.salida", "out1", (1300, 160))
    g.connect(bloom, out, 0)
    g.save(os.path.join(DEMOS, "meditation.sulfur"))


def feedback():
    g = Graph(None)
    g.res, g.fps = (1920, 1080), 60
    ruido = nodo(g, "top.ruido", "noise", (0, 0), escala=2.0, velocidad=0.35, color=True, octavas=5)
    corte = nodo(g, "top.umbral", "cutout", (240, 0), umbral=0.6, suavidad=0.03, salida="recorte")
    g.connect(ruido, corte, 0)
    fb = nodo(g, "top.feedback", "echo", (240, 320), decaimiento=0.95, zoom=1.015, rotar=0.4)
    comp = nodo(g, "top.comp", "mix", (500, 120), modo="sobre")
    g.connect(fb, comp, 0)
    g.connect(corte, comp, 1)
    g.connect(comp, fb, 0)
    rgb = nodo(g, "top.rgbdelay", "rgb", (740, 120), retraso=3)
    g.connect(comp, rgb, 0)
    bl = nodo(g, "top.bloom", "bloom", (980, 120), umbral=0.5, intensidad=1.2)
    g.connect(rgb, bl, 0)
    out = nodo(g, "top.salida", "out1", (1220, 120))
    g.connect(bl, out, 0)
    g.save(os.path.join(DEMOS, "noise_feedback.sulfur"))


def camara_particulas():
    g = Graph(None)
    g.res, g.fps = (1920, 1080), 60
    cam = nodo(g, "top.camara", "webcam", (0, 0))
    tecla = nodo(g, "val.teclado", "keys", (0, 300), teclas="space")
    lag = nodo(g, "val.lag", "smooth", (220, 300), subida=0.3, bajada=1.5)
    g.connect(tecla, lag, 0)
    prt = nodo(g, "geo.particulas", "cloud", (260, 0), fuente="imagen", cantidad=250000, profundidad=0.5,
               tam_imagen=2.0, umbral=0.04, dibujo="puntos", tamano=1.6, mezcla="aditiva", opacidad=0.8,
               color_imagen=True, desde=0.0, suavidad=0.0, retorno=25.0, turbulencia=2.5, viento=[0, 0.2, 0.6],
               vibracion=0.0, vida=2.5)
    prt.exprs["desprender"] = "op('smooth')[0]"
    g.connect(cam, prt, 1)
    cam3 = nodo(g, "geo.camara", "view", (260, 320), distancia=3.4, elevacion=5.0)
    cam3.exprs["azimut"] = "sin(t*0.3)*25"
    ren = nodo(g, "top.render", "render", (520, 60), fondo=[0, 0, 0, 1])
    g.connect(prt, ren, 0)
    g.connect(cam3, ren, 4)
    bl = nodo(g, "top.bloom", "bloom", (760, 60), umbral=0.6, intensidad=0.8)
    g.connect(ren, bl, 0)
    out = nodo(g, "top.salida", "out1", (1000, 60))
    g.connect(bl, out, 0)
    g.save(os.path.join(DEMOS, "webcam_to_particles.sulfur"))


def glsl():
    g = Graph(None)
    g.res, g.fps = (1920, 1080), 60
    ruido = nodo(g, "top.ruido", "noise", (0, 0), color=True, escala=4.0)
    lfo = nodo(g, "val.lfo", "lfo", (0, 300), frecuencia=0.2, amplitud=0.5, offset=1.0)
    sh = nodo(g, "top.glsl", "my_shader", (260, 0))
    sh.exprs["v1"] = "[op('lfo')[0], 0, 0, 0]"
    g.connect(ruido, sh, 0)
    tx = nodo(g, "top.texto", "title", (260, 300), texto="SULFUR", tamano=220.0)
    comp = nodo(g, "top.comp", "comp", (520, 80), modo="diferencia")
    g.connect(sh, comp, 0)
    g.connect(tx, comp, 1)
    out = nodo(g, "top.salida", "out1", (760, 80))
    g.connect(comp, out, 0)
    g.save(os.path.join(DEMOS, "td_style_glsl.sulfur"))


def modelo():
    g = Graph(None)
    g.res, g.fps = (1920, 1080), 60
    geo = nodo(g, "geo.geometria", "model", (0, 0), fuente="toro", girar=[25, 40, 0], color=[0.85, 0.3, 0.15, 1],
               especular=0.8, brillo=64.0)
    prt = nodo(g, "geo.particulas", "dust", (0, 260), cantidad=60000, dibujo="puntos", tamano=1.2,
               mezcla="aditiva", opacidad=0.6, color=[1.0, 0.7, 0.35], desprender=0.25, desde=0.0, suavidad=0.0,
               viento=[0, 0.3, 0], turbulencia=0.8, vida=4.0)
    g.connect(geo, prt, 0)
    luz1 = nodo(g, "geo.luz", "sun", (0, 520), azimut=40.0, elevacion=35.0, intensidad=1.1)
    luz2 = nodo(g, "geo.luz", "backlight", (0, 680), tipo="puntual", posicion=[-2.5, 1.0, -2.0],
                color=[0.3, 0.5, 1.0], intensidad=3.0)
    cam = nodo(g, "geo.camara", "camera", (260, 520), distancia=4.5, elevacion=15.0, girar=12.0)
    ren = nodo(g, "top.render", "render", (300, 120), fondo=[0.02, 0.02, 0.03, 1])
    g.connect(geo, ren, 0)
    g.connect(prt, ren, 1)
    g.connect(cam, ren, 4)
    g.connect(luz1, ren, 5)
    g.connect(luz2, ren, 6)
    bl = nodo(g, "top.bloom", "bloom", (560, 120), umbral=0.7)
    g.connect(ren, bl, 0)
    out = nodo(g, "top.salida", "out1", (800, 120))
    g.connect(bl, out, 0)
    g.save(os.path.join(DEMOS, "3d_model_with_lights.sulfur"))


def inicio():
    g = Graph(None)
    g.res, g.fps = (1920, 1080), 60
    vis = nodo(g, "top.visualizador", "visualizer", (0, 0))
    bl = nodo(g, "top.bloom", "glow", (260, 0), umbral=0.85, intensidad=0.4, tamano=6)
    g.connect(vis, bl, 0)
    out = nodo(g, "top.salida", "out1", (520, 0))
    g.connect(bl, out, 0)
    g.save(os.path.join(DEMOS, "start.sulfur"))


if __name__ == "__main__":
    inicio(); meditacion(); feedback(); camara_particulas(); glsl(); modelo()
    print("examples written to", DEMOS)
