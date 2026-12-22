"""Genera demos/lamina_fuego.sulfur: una esfera de partículas que se abre con un anillo y se pliega como humo,
con material tipo PBR y fuego por dentro (el look de "primary fear" de incrprl.dsgn, hecho en TD con PBR y luces).

Red (vertical 1080x1920, como el reel):
  sheet1 (Particle Sheet: 1.5M partículas en 3 láminas, sin simulación) + cam1 (fija)
  -> render1 -> bloom1 (resplandor del fuego) -> grain1 (grano fino) -> level1 -> null1 -> out1
  y moviefileout1 (2160x3840 H.264). El fuego pulsa con el BPM del proyecto (barra de estado).

Uso: python herramientas/crear_lamina.py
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
    g.bpm = 70.0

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

    sheet = nodo("geo.lamina", "sheet1", 0, 1, **dict(dict(pulso=0.0, fuego_color=[1.0, 0.09, 0.07], modo_mov="fluido", esponja=0.45, eje_vaga=1.0,
                                                            esponja_dist=0.1),
                                                       **extra))
    # ---- the music: load your song in audio1 (File). lag2 = the same channels smoothed (slow fall), for the
    # motion; the raw channels (fast) go to the light. Motion never follows the audio directly: the music changes
    # how FAST the smoke flows and turns (integrated speeds), so it speeds up and calms down without a jump.
    audio = nodo("val.audio_archivo", "audio1", -2, -1.2)
    nodo("val.lag", "lag2", -1, -1.2, [audio], subida=0.3, bajada=1.2)
    # ---- live play: keys -> Lag (gestures come and go smoothly) -> expressions on sheet1
    teclas = nodo("val.teclado", "keys1", -2, 0, teclas="t e g c", modo="mantener")
    nodo("val.lag", "lag1", -1, 0, [teclas], subida=0.7, bajada=1.6)
    L, A, S = "op('lag1')", "op('audio1')", "op('lag2')"          # S: 0 level, 1 bass, 2 mid, 3 treble, 4 beat
    exprs = {
        # Fluid motion: currents carry the smoke with inertia. The music makes the currents stronger and makes
        # them change faster (both smooth: velocity has inertia, the change of the field is integrated)
        "flujo": f"0.35 + 1.3*{S}[0]",
        "flujo_vel": f"0.06 + 0.3*{S}[0]",
        # every hit is a gust: it pushes the smoke out and twists it (velocity, so it stays fluid); louder hits
        # push harder. In the soft parts the sphere shrinks and calms, on the drop it swells
        "empuje": f"10.0*{A}['beat']*(0.25 + {A}['level'])",
        "empuje_giro": f"14.0*{A}['beat']*{A}['bass']",
        "radio": f"2.0*(0.78 + 0.24*{S}[0])",
        # and it TURNS: the whole smoke tumbles faster the louder it is (the axis wanders), the inside whirls
        # more than the outside with the bass, and every hit flicks it around; streaks show the speed
        "rotacion": f"0.05 + 0.7*{S}[0]",
        # in every direction: the axis drifts faster on loud parts and strong hits throw it to a new axis
        "eje_vel": f"0.08 + 0.5*{S}[0]",
        "eje_salto": f"{A}['beat']*{A}['level']",
        # and now and then it stretches out (or squashes) along a drifting direction, more with the bass
        "estirar": f"(0.9*{S}[1] + 0.6*{A}['beat']*{A}['level'])*max(0.0, noise(t*0.25, 9) + 0.3)",
        "vortice": f"3.5*{S}[1]",
        "obturador": "0.8",
        "velocidad": f"0.03 + 0.1*{S}[0]",
        "giro": f"0.015 + 0.06*{S}[1] + 0.35*{L}[0]",
        # it twists on itself and swells outward with the (smoothed) bass; T = full tornado, E = explode
        "remolino": f"0.6*noise(t*0.12, 3) + 0.8*{S}[1] + 4.0*{L}[0]",
        "embudo": f"0.75*{L}[0]",
        "expandir": f"0.12 + 0.25*{S}[1] + 0.55*{L}[1]",
        "spray": f"0.18 + 0.15*{S}[4] + 0.7*{L}[1]",
        "turb": f"(0.95 + 0.35*{S}[1])*(1 - 0.6*{L}[3]) + 0.7*{L}[1]",
        # slow chaos: the folds curl more and less on their own
        "plegar": "1.35 + 0.5*noise(t*0.07, 5)",
        # the light: the core breathes with the (smoothed) loudness and glows a bit more on every hit, burning white
        # only on loud hits
        # (G = flare); mids light the smoke, treble adds sparkle. The fire still ignites with the opening (R)
        "fuego": f"0.25 + 4.0*{S}[0]**2 + 1.0*{A}['level'] + 2.0*{A}['beat']*{A}['level'] + 4.0*{L}[2]",
        "blanco": f"0.5*{A}['beat']*{A}['level']",
        "luz_int": f"1.0 + 0.5*{S}[2]",
        "exposicion": f"0.95 + 0.3*{S}[3]",
        "disparo": "key('r')",
    }
    sheet.exprs.update({k: v for k, v in exprs.items() if k not in extra})   # values passed in win (tests)
    nota = nodo("dat.texto", "controls", -2, 1.2)
    nota.vals["texto"] = ("AUDIO: load your song in audio1 (File). Loudness = how fast the smoke flows;\n"
                          "bass = turn, twist and swell (smoothed in lag2); loudness and hits = the core light,\n"
                          "which shines through the smoke (godrays1); mids = key light; treble = sparkle.\n"
                          "Space pauses image and sound together; exports react exactly like the preview.\n"
                          "LIVE CONTROLS (click the canvas first, then hold the key)\n"
                          "T  tornado (twist + funnel + spin)\n"
                          "E  explode into dust\n"
                          "G  fire flare\n"
                          "C  calm the smoke\n"
                          "R  replay the opening (the fire ignites again)\n"
                          "Edit the expressions on sheet1 to change the amounts.")
    cam = nodo("geo.camara", "cam1", 0, 2.2, modo="orbita", distancia=15.0, elevacion=4.0, azimut=0.0,
               girar=0.0, fov=40.0)
    cam.vals["girar"] = 4.0                                             # slow orbit
    cam.exprs["distancia"] = f"15.5 - 1.8*{S}[0]"                       # pushes in with the music
    render1 = nodo("top.render", "render1", 1, 1.5, fondo=[0.0, 0.0, 0.0, 1.0], antialias=True, res_modo="proyecto")
    g.connect(sheet, render1, 0)
    g.connect(cam, render1, 4)
    rayos = nodo("top.rayos", "godrays1", 2, 0.6, [render1], umbral=0.45, suavidad=0.3, saturado=1.0, longitud=0.6,
                  caida=0.97)
    rayos.exprs["intensidad"] = f"0.1 + 1.0*{S}[0]**2 + 0.6*{A}['beat']*{A}['level']"
    bloom1 = nodo("top.bloom", "bloom1", 2, 1.5, [rayos], umbral=0.45, suavidad=0.35, intensidad=0.7, tamano=7)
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
    ruta = os.path.join(raiz, "demos", "lamina_fuego.sulfur")
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(g.to_dict(), f, indent=1, ensure_ascii=False)
    print("guardado", ruta, len(g.nodes), "nodos")
