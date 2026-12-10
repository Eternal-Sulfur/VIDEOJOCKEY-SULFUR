"""Quick tests of the coordination server's state (no network). Run: python coordinacion/prueba.py"""
import os
import tempfile
import threading
import time

from servidor import Tablero, normalizar


def main():
    db = os.path.join(tempfile.mkdtemp(), "prueba.db")
    t = Tablero(db)

    hechos, choques = t.reclamar("andres", ["sulfur/ui/editor.py"], "editor", 1)
    assert hechos == ["sulfur/ui/editor.py"] and not choques
    assert t.quien_tiene("SULFUR/UI/editor.py", excepto="fabian")["usuario"] == "andres"  # case-insensitive
    assert t.quien_tiene("sulfur/ui/editor.py", excepto="andres") is None                 # own claim
    assert t.reclamar("fabian", ["sulfur/ui/"], "ui", 1)[0] == []                         # folder over a claimed file

    t.reclamar("fabian", ["sulfur/nodes/values/"], "values", 1)
    assert t.quien_tiene("sulfur/nodes/values/lfo.py", excepto="andres")["ruta"] == "sulfur/nodes/values/"

    t.db.execute("UPDATE reclamos SET expira=? WHERE usuario='andres'", (time.time() - 1,))
    t.db.commit()
    assert t.quien_tiene("sulfur/ui/editor.py", excepto="fabian") is None                 # expired

    ganadores = []
    def pedir(u):
        if t.reclamar(u, ["carrera.py"], "x", 1)[0]:
            ganadores.append(u)
    hilos = [threading.Thread(target=pedir, args=("andres" if i % 2 else "fabian",)) for i in range(20)]
    [h.start() for h in hilos]
    [h.join() for h in hilos]
    assert len({r["usuario"] for r in t.reclamos() if r["ruta"] == "carrera.py"}) == 1

    t.publicar("andres", "cambio", "algo cambió", ["sulfur/engine/core.py"])
    assert [e["texto"] for e in t.novedades("fabian")][-1] == "algo cambió"
    assert t.novedades("fabian") == []                                                    # cursor advanced
    assert all(e["usuario"] != "andres" for e in t.novedades("andres", todas=True))       # never your own

    assert t.liberar("fabian") and not [r for r in t.reclamos() if r["usuario"] == "fabian"]
    for mala in ["../secreto", "", "a/../../b"]:
        try:
            normalizar(mala)
            raise AssertionError(mala)
        except ValueError:
            pass
    t.db.close()
    assert Tablero(db).novedades("fabian", todas=True)                                    # survives restart
    print("all coordination tests passed")


if __name__ == "__main__":
    main()
