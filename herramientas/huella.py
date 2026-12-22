"""SULFUR - render fingerprint: proves that a refactor changes nothing.

Cooks every demo and every node type with fixed seeds and a fixed clock, and saves all outputs.
Run it on the old code and on the new code (same machine), then compare:

    python herramientas/huella.py <repo> before.npz
    python herramientas/huella.py <repo> after.npz
    python herramientas/huella.py --compare before.npz after.npz

Headless: on Linux it uses EGL; elsewhere it opens a hidden window to get an OpenGL context.
webcam_to_particles reports a camera error when there is no webcam; that is expected.
"""
import os
import random
import sys
import time

import numpy as np

TOLERANCIA = 2e-3  # float16 textures


def comparar(ruta_a, ruta_b):
    a, b = np.load(ruta_a), np.load(ruta_b)
    ka, kb = set(a.files), set(b.files)
    mal = 0
    for k in sorted(ka ^ kb):
        print("MISSING", k, "in", ruta_b if k in ka else ruta_a)
        mal += 1
    for k in sorted(ka & kb):
        x, y = a[k], b[k]
        if x.shape != y.shape:
            print("SHAPE", k, x.shape, y.shape)
            mal += 1
            continue
        d = float(np.nanmax(np.abs(x - y))) if x.size else 0.0
        if not np.isfinite(d) or d > TOLERANCIA:
            print(f"DIFF {k}: max {d:.4g}")
            mal += 1
    print("identical" if not mal else f"{mal} differences", f"({len(ka & kb)} outputs compared)")
    return mal


def contexto():
    import moderngl
    if sys.platform.startswith("linux"):
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        return moderngl.create_context(standalone=True, backend="egl")
    import glfw
    glfw.init()
    glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.make_context_current(glfw.create_window(64, 64, "huella", None, None))
    return moderngl.create_context()


def huella(repo, salida):
    sys.path.insert(0, os.path.abspath(repo))
    random.seed(0)
    np.random.seed(0)
    ctx = contexto()
    import sulfur.nodes  # noqa: F401  (registers every node)
    from sulfur.engine.core import Graph, REGISTRY, TOP, VAL
    from sulfur.engine.gpu import GPU

    reloj = [1000.0]
    time.time = lambda: reloj[0]  # fixed clock (fake audio, etc.)
    res = {}

    def leer(tex):
        if tex is None:
            return None
        a = np.frombuffer(tex.read(), dtype={"f2": np.float16, "f4": np.float32}.get(tex.dtype, np.uint8))
        return a.reshape(tex.size[1], tex.size[0], tex.components).astype(np.float32)

    def correr(g, n):
        for _ in range(n):
            reloj[0] += 1 / 30
            g.advance(1 / 30)
            g.cook_all()

    def guardar(clave, n):
        if n.OUT == TOP:
            a = leer(n.output_tex())
            if a is not None:
                res[clave] = a
        elif n.OUT == VAL:
            res[clave] = np.array(n.channels(), dtype=np.float64)

    demos = os.path.join(repo, "demos")
    for f in sorted(os.listdir(demos)):
        random.seed(0)
        np.random.seed(0)
        g = Graph(GPU(ctx))
        g.load(os.path.join(demos, f))
        g.set_res(320, 180)
        for n in g.nodes.values():
            if n.TYPE == "top.visualizador":
                n.vals["semilla"] = 7
                n.on_param_change("semilla")
        correr(g, 20)
        for n in g.nodes.values():
            guardar(f"{f}/{n.name}", n)
            if n.error:
                print("error", f, n.name, n.error)
        g.clear()

    for t in sorted(REGISTRY):
        if t in ("top.camara", "top.video", "top.quitar_fondo"):  # need a camera / a file / a model download
            continue
        random.seed(0)
        np.random.seed(0)
        g = Graph(GPU(ctx))
        g.set_res(160, 90)
        src = g.add("top.ruido", "src")
        src.vals["color"] = True
        lfo = g.add("val.lfo", "lfo1")
        n = g.add(t, "n")
        if t == "top.visualizador":
            n.vals["semilla"] = 7
            n.on_param_change("semilla")
        if t in ("fx.vision", "top.particulas_img", "fx.particulas"):
            n.vals["modelo"] = "ninguno"  # the neural depth runs in a thread (timing-dependent) and downloads
        for i, (_, tp) in enumerate(n.INPUTS):
            if tp == TOP or (isinstance(tp, tuple) and TOP in tp):
                g.connect(src, n, i)
            elif tp == VAL:
                g.connect(lfo, n, i)
        correr(g, 8)
        guardar(f"node/{t}", n)
        if n.error:
            print("error", t, n.error)
        g.clear()

    np.savez_compressed(salida, **res)
    print("saved", len(res), "outputs to", salida)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--compare":
        sys.exit(1 if comparar(sys.argv[2], sys.argv[3]) else 0)
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    huella(sys.argv[1], sys.argv[2])
