"""SULFUR - parameter animation, like Resolume's per-parameter menu (Basic / Timeline / BPM Sync / Clip Position).

Each node keeps `node.anims = {param_name: {...}}` (saved, undoable, copied with the node). When a
parameter has an animation, Node.p() returns the animated value instead of the slider value
(an expression still wins over an animation, as in TD).

One animation is a small dict:
    modo     "timeline" | "bpm" | "clip"
    dur      seconds per cycle (Timeline)
    beats    beats per cycle (BPM Sync), uses graph.bpm / graph.beat
    play     "adelante" | "atras" | "rebote" | "aleatorio" | "una_vez"
    curva    "lineal" | "suave" | "seno"
    min/max  range the value travels
    fase     start offset 0..1 (Start Settings)
    t0, b0   clock when it (re)started (time for Timeline, beats for BPM Sync)
    fuente   Clip Position: name of the Movie File In to follow ("" = the first one upstream)
"""
import math

MODOS = ["basico", "timeline", "bpm", "clip"]
MODOS_ETIQ = {"basico": "Basic", "timeline": "Timeline", "bpm": "BPM Sync", "clip": "Clip Position"}
LETRA = {"timeline": "T", "bpm": "B", "clip": "C"}
PLAY = ["adelante", "atras", "rebote", "aleatorio", "una_vez"]
PLAY_ETIQ = ["Forward", "Backward", "Bounce", "Random", "Play once"]
CURVAS = ["lineal", "suave", "seno"]
CURVAS_ETIQ = ["Linear", "Smooth (ease in/out)", "Sine"]
BEATS = [0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]
BEATS_ETIQ = ["1/8", "1/4", "1/2", "1", "2", "4", "8", "16", "32", "64"]
TIPOS = ("float", "int", "bool")      # kinds of parameter that can be animated


def nueva(spec, modo, graph):
    """Default animation for a parameter: travels its whole slider range."""
    lo, hi = (0.0, 1.0) if spec.kind == "bool" else (float(spec.lo), float(spec.hi))
    return {"modo": modo, "dur": 4.0, "beats": 4, "play": "adelante", "curva": "lineal",
            "min": lo, "max": hi, "fase": 0.0, "t0": graph.t, "b0": math.floor(graph.beat), "fuente": ""}


def reiniciar(a, graph):
    a["t0"] = graph.t
    a["b0"] = math.floor(graph.beat)      # BPM Sync restarts on the beat, like Resolume


def _hash(n):
    return (math.sin(n * 127.1 + 311.7) * 43758.5453) % 1.0


def _clip_progreso(node, a):
    g = node.graph
    if a.get("fuente"):
        n = g.find(a["fuente"])
        if n is not None and n.TYPE == "top.video":
            return n
        return None
    # the first Movie File In upstream (the node itself counts)
    vistos, pila = set(), [node]
    while pila:
        n = pila.pop(0)
        if n is None or n.id in vistos:
            continue
        vistos.add(n.id)
        if n.TYPE == "top.video":
            return n
        pila.extend(n.inputs)
    return None


def fase(node, a):
    """Position 0..1 of the animation right now."""
    g = node.graph
    modo = a.get("modo")
    if modo == "clip":
        v = _clip_progreso(node, a)
        if v is None:
            return float(a.get("fase", 0.0)) % 1.0
        g.cook(v)
        ch = dict(zip(v.channel_names(), v.channels()))
        return min(max(ch.get("progress", 0.0), 0.0), 1.0)
    if modo == "bpm":
        ciclos = (g.beat - a.get("b0", 0.0)) / max(1e-6, float(a.get("beats", 4)))
    else:
        ciclos = (g.t - a.get("t0", 0.0)) / max(1e-6, float(a.get("dur", 4.0)))
    ciclos += float(a.get("fase", 0.0))
    play = a.get("play", "adelante")
    if play == "atras":
        return 1.0 - (ciclos % 1.0)
    if play == "rebote":
        f = ciclos % 2.0
        return f if f <= 1.0 else 2.0 - f
    if play == "aleatorio":
        return _hash(math.floor(ciclos))
    if play == "una_vez":
        return min(max(ciclos, 0.0), 1.0)
    return ciclos % 1.0


def _curva(f, curva):
    if curva == "suave":
        return f * f * (3.0 - 2.0 * f)
    if curva == "seno":
        return 0.5 - 0.5 * math.cos(f * math.pi * 2.0)
    return f


def valor(node, spec, a):
    f = _curva(fase(node, a), a.get("curva", "lineal"))
    v = float(a.get("min", 0.0)) + (float(a.get("max", 1.0)) - float(a.get("min", 0.0))) * f
    if spec.kind == "int":
        return int(round(v))
    if spec.kind == "bool":
        return v >= 0.5
    return v
