"""SULFUR - the check to run before every pull request (GitHub runs it too, see .github/workflows/revisar.yml).

    python herramientas/revisar.py             # everything, a few minutes without a GPU
    python herramientas/revisar.py --anotar    # after adding nodes or parameters: write them down in contrato.json

It answers one question: does this change break the other person's work, or a project somebody saved?
  1. every node file loads
  2. the contract (herramientas/contrato.json): no node type, parameter or menu option disappeared or changed kind, because
     saved projects use those names. Adding is always fine; --anotar only adds. To retire one on purpose, migrate it in the
     node's on_load() and take it out of contrato.json by hand, in the same pull request, so the other one sees it
  3. every node draws: alone, with inputs, after saving and opening, and removing it doesn't break the rest
  4. every demo opens and runs without errors
Headless: EGL on Linux, a hidden window elsewhere. Nodes that need a camera or download a model are only checked in 1 and 2.
"""
import glob
import json
import os
import sys
import tempfile

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [RAIZ, os.path.join(RAIZ, "herramientas")]
CONTRATO = os.path.join(RAIZ, "herramientas", "contrato.json")
SIN_DIBUJAR = {"top.camara", "top.quitar_fondo"}
# not a bug: this machine has no camera, the owner's own clips or a song
NORMAL = ("camera", "not found", "needs a song", "no such file", "could not open", "can't open", "no controller", "choose a 3d file")

mal = []


def falla(txt):
    mal.append(txt)
    print("  FAIL", txt, flush=True)


def actual(registro):
    d = {}
    for t, c in sorted(registro.items()):
        d[t] = {"inputs": len(c.INPUTS), "params": {p.name: [p.kind] + ([str(o) for o in p.options] if isinstance(p.options, (list, tuple)) else [])
                                                    for p in c.PARAMS}}
    return d


def contrato(registro, anotar):
    hoy = actual(registro)
    viejo = json.load(open(CONTRATO, encoding="utf-8")) if os.path.exists(CONTRATO) else {}
    nuevos = 0
    for t, v in viejo.items():
        if t not in hoy:
            falla(f"{t}: this node type is gone; projects that use it lose the node")
            continue
        if hoy[t]["inputs"] < v["inputs"]:
            falla(f"{t}: it had {v['inputs']} inputs and now {hoy[t]['inputs']}; saved wires are lost")
        for p, (tipo, *ops) in v["params"].items():
            if p not in hoy[t]["params"]:
                falla(f"{t}.{p}: this parameter is gone; its saved value is lost")
                continue
            tipo2, *ops2 = hoy[t]["params"][p]
            if tipo2 != tipo:
                falla(f"{t}.{p}: it was '{tipo}' and now it is '{tipo2}'")
            for o in ops:
                if o not in ops2:
                    falla(f"{t}.{p}: the menu option '{o}' is gone")
    for t, v in hoy.items():
        a = viejo.setdefault(t, {"inputs": 0, "params": {}})
        a["inputs"] = max(a["inputs"], v["inputs"])
        for p, w in v["params"].items():
            b = a["params"].setdefault(p, [])
            antes = len(b)
            b += [x for x in w if x not in b] if b else w
            nuevos += len(b) != antes
    if anotar:
        with open(CONTRATO, "w", encoding="utf-8") as f:
            f.write("{\n" + ",\n".join(f"{json.dumps(t)}: {json.dumps(viejo[t], ensure_ascii=False)}" for t in sorted(viejo)) + "\n}\n")
        print(f"  written down: {nuevos} new")
    elif nuevos:
        falla(f"{nuevos} new parameters or options are not written down yet: run  python herramientas/revisar.py --anotar  and commit contrato.json")


def grave(e):
    return e and not any(x in e.lower() for x in NORMAL)


def errores(g):
    return [f"{n.name}: {n.error}" for n in list(g.nodes.values()) + list(g.fx) if grave(n.error)]


def cuadros(g, n):
    for _ in range(n):
        g.advance(1 / 30)
        g.cook_all()


def nodos(gpu, Graph, registro, tmp):
    from sulfur.engine.core import TOP, acepta
    tipos = [c.OUT for c in registro.values()]
    simples = {"top.ruido", "val.lfo", "geo.geometria", "geo.malla", "geo.camara", "geo.luz"}      # no DAT: a text is code for some nodes
    fuentes = {str(o): next((t for t in registro if t in simples and str(registro[t].OUT) == str(o)), None) for o in tipos}
    for t, cls in registro.items():
        if t in SIN_DIBUJAR:
            continue
        g = Graph(gpu)
        g.set_res(320, 180)
        fuente, out = g.add("top.ruido"), g.add("top.salida")
        g.connect(fuente, out, 0)
        try:
            fx = getattr(cls, "CAT", "") == "FX"
            n = g.add_fx(t) if fx else g.add(t)
            cuadros(g, 2)
            if not fx:
                for i, (_, tipo) in enumerate(cls.INPUTS):
                    if acepta(tipo, TOP):
                        g.connect(fuente, n, i)
                        continue
                    otro = next((f for o, f in fuentes.items() if f and acepta(tipo, registro[f].OUT)), None)
                    if otro:
                        g.connect(g.add(otro), n, i)
                cuadros(g, 2)
            e = errores(g)
            ruta = os.path.join(tmp, "x.sulfur")
            g.save(ruta)
            h = Graph(gpu)
            h.load(ruta)
            cuadros(h, 2)
            e += errores(h)
            if len(h.nodes) != len(g.nodes) or len(h.fx) != len(g.fx):
                e.append("saving and opening the project loses it")
            h.clear()
            (g.remove_fx if fx else g.remove)(n)
            cuadros(g, 1)
            e += ["after removing it, " + x for x in errores(g)]
            for x in dict.fromkeys(e):
                falla(f"{t}: {x}")
        except Exception as ex:
            falla(f"{t}: {type(ex).__name__}: {ex}")
        g.clear()


def main():
    from sulfur import nodes
    from sulfur.engine.core import REGISTRY, Graph
    print("1. node files", len(REGISTRY), flush=True)
    for m, e in nodes.FALLOS.items():
        falla(f"sulfur/nodes/{m.replace('.', '/')}.py doesn't load: {e}")
    print("2. contract", flush=True)
    contrato(REGISTRY, "--anotar" in sys.argv)
    from huella import contexto
    from sulfur.engine.gpu import GPU
    gpu = GPU(contexto())
    print("3. every node", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        nodos(gpu, Graph, REGISTRY, tmp)
    print("4. demos", flush=True)
    for f in sorted(glob.glob(os.path.join(RAIZ, "demos", "*.sulfur"))):
        g = Graph(gpu)
        try:
            g.load(f)
            g.set_res(max(g.res[0] // 4, 64), max(g.res[1] // 4, 64))
            e = [f"unknown node {x}" for x in g.faltan]
            cuadros(g, 3)
            e += errores(g)
        except Exception as ex:
            e = [f"{type(ex).__name__}: {ex}"]
        for x in e:
            falla(f"{os.path.basename(f)}: {x}")
        g.clear()
    print(f"\n{len(mal)} problems" if mal else "\nALL GOOD: nothing breaks")
    sys.stdout.flush()
    os._exit(1 if mal else 0)     # some drivers hang while closing a hidden context


if __name__ == "__main__":
    main()
