"""Genera demos/glitch_3d.sulfur: un modelo 3D que se derrite en hilos verticales con glitch de vértices, con
look de película (luz cálida de un lado, fría del otro, resplandor, grano, casi blanco y negro).

Red (vertical 1080x1920):
  model1 (Model: carga aquí tu .glb/.fbx/.obj; mientras tanto va el maniquí de geo1)
  -> vglitch1 (Vertex Glitch) -> render1 (cam1 en órbita lenta, key1 cálida, fill1 fría)
  -> bloom1 -> level1 (saturación baja) -> grain1 -> null1 -> out1

Audio-reactivo: carga tu canción en audio1 (Song Start = segundo de la canción donde empieza). El volumen derrite
el modelo (gotas más largas, más columnas, más calor), los golpes disparan cortes y bloques, los agudos el temblor,
los bajos fuertes lo astillan. Exportar (File > Export) mete la canción en el video.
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
    # ---- the music: load your song in audio1 (File; Song Start = the second of the song it begins at). lag2 =
    # the same channels smoothed (slow fall) for the melting, which must never jump; the raw channels (fast) are
    # for the glitch hits. The Export window puts the song into the video.
    audio = nodo("val.audio_archivo", "audio1", -1, -2.0)
    nodo("val.lag", "lag2", 0, -2.0, [audio], subida=0.35, bajada=1.4)
    # the kick: the beat channel with an instant rise and a short tail, so every kick is a punch you see
    nodo("val.lag", "lag3", 0, -2.8, [audio], subida=0.0, bajada=0.3)
    vg = nodo("geo.glitch_vertices", "vglitch1", 0, 1, [geo], vel_glitch=8.0, densidad=0.5)
    L, A, S = "op('lag1')", "op('audio1')", "op('lag2')"     # S: 0 level, 1 bass, 2 mid, 3 treble, 4 beat
    K = "op('lag3')[4]"                                       # the kick (0..1, falls in ~0.3 s)
    # melting follows the smoothed loudness (louder = longer drips, more columns, faster, hotter); M melts more
    vg.exprs["largo"] = f"0.15 + 0.45*{S}[0] + 0.35*{K} + 0.9*{L}[0]"
    vg.exprs["densidad"] = f"0.3 + 0.3*{S}[1]"
    vg.exprs["vel_goteo"] = f"0.15 + 1.1*{S}[0]"
    vg.exprs["calor"] = f"0.3 + 0.6*{S}[0] + 0.9*{K}"
    # glitch hits on the beat: slices and blocks flash on every kick (G forces them), jitter rides the treble
    vg.exprs["cortes"] = f"0.02 + 0.9*{K} + 0.7*{L}[1]"
    vg.exprs["bloques"] = f"0.01 + 0.55*{K}*(0.4 + 0.6*{A}['bass']) + 0.5*{L}[1]"
    vg.exprs["temblor"] = f"0.02 + 0.2*{S}[3] + 0.35*{K}"
    vg.exprs["astillas"] = f"0.15*{S}[1]**2 + 0.55*{K} + 0.9*{L}[2]"     # big bass sheds faces; S shatters
    nota = nodo("dat.texto", "controls", 0, -1.8)
    nota.vals["texto"] = ("MODEL: load your .glb / .fbx / .obj in model1 (3D File) and wire it into vglitch1\n"
                          "(instead of geo1). Big scans look best (they have many vertices to melt).\n"
                          "MUSIC: load your song in audio1 (File). Song Start = second of the song it begins at.\n"
                          "Loudness melts the model; every KICK punches: glitch, glow, camera, light. File > Export puts the song in the video.\n"
                          "KEYS (hold):\n"
                          "M  melt (longer drips)\n"
                          "G  glitch hit (slices + blocks)\n"
                          "S  shatter\n"
                          "Edit the expressions on vglitch1 to change the amounts.")
    cam = nodo("geo.camara", "cam1", 1, 2.1, modo="orbita", distancia=3.9, elevacion=6.0, azimut=-20.0,
               objetivo=[0.0, 0.05, 0.0], fov=38.0, girar=5.0)
    cam.exprs["distancia"] = f"4.1 - 0.45*{S}[0] - 0.3*{K}"        # pushes in with the music, punches on the kick
    key = nodo("geo.luz", "key1", 1, 3.0, color=[1.0, 0.84, 0.68], intensidad=0.55, azimut=-45.0, elevacion=25.0)
    key.exprs["intensidad"] = f"0.42 + 0.22*{S}[0] + 0.22*{K}"     # breathes with the song, a warm hit on the kick
    fill = nodo("geo.luz", "fill1", 2, 3.0, color=[0.55, 0.66, 0.9], intensidad=0.3, azimut=150.0, elevacion=8.0)
    render = nodo("top.render", "render1", 1, 1, [vg], fondo=[0.0, 0.0, 0.0, 1.0], ambiente=[0.04, 0.04, 0.05],
                  res_modo="proyecto")
    g.connect(cam, render, 4)
    g.connect(key, render, 5)
    g.connect(fill, render, 6)
    bloom = nodo("top.bloom", "bloom1", 2, 1, [render], umbral=0.5, intensidad=0.9, tamano=7, difusion=1.4)
    bloom.exprs["intensidad"] = f"0.8 + 0.55*{K}"                    # the glow blooms on the kick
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
