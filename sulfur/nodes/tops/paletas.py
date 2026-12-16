"""SULFUR - color palettes (ramps) shared by Ramp, Lookup and Tint. Not a node.

A ramp is a list of keys [pos, r, g, b, a] (pos 0..1, sorted), like the keys table of TD's Ramp TOP.
Every palette is ready to use for people who are starting, and editable afterwards.
"""

MAX_CLAVES = 16

# id interno (no cambiarlo: se guarda en los proyectos), nombre visible, claves
PALETAS = [
    # medida en _0001-1250.mp4 (color medio por nivel de brillo en 200 cuadros); el blanco queda en 0.76
    ("m4gico_cian", "M4GICO cyan (from your video)", [
        [0.0, 0.0, 0.0, 0.0, 1], [0.156, 0.012, 0.172, 0.209, 1], [0.325, 0.021, 0.325, 0.383, 1],
        [0.49, 0.1, 0.463, 0.527, 1], [0.65, 0.231, 0.586, 0.652, 1], [0.81, 0.477, 0.682, 0.718, 1],
        [1.0, 0.761, 0.765, 0.766, 1]]),
    ("m4gico_violeta", "M4GICO violet", [
        [0.0, 0, 0, 0, 1], [0.4518, 0.2243, 0.0, 0.464, 1], [1.0, 0.982, 0.982, 0.982, 1]]),
    ("ultravioleta", "Ultraviolet", [
        [0.0, 0, 0, 0, 1], [0.3832, 0.7143, 0.4735, 0.844, 1], [1.0, 1, 1, 1, 1]]),
    ("cyber", "Cyber (black, blue, cyan)", [
        [0.0, 0.0, 0.0, 0.02, 1], [0.45, 0.02, 0.2, 0.85, 1], [0.78, 0.2, 0.85, 1.0, 1], [1.0, 0.92, 0.98, 1.0, 1]]),
    ("neon", "Neon (magenta, cyan)", [
        [0.0, 0.0, 0.0, 0.0, 1], [0.35, 0.55, 0.0, 0.6, 1], [0.6, 1.0, 0.1, 0.65, 1],
        [0.82, 0.1, 0.9, 1.0, 1], [1.0, 1, 1, 1, 1]]),
    ("vaporwave", "Vaporwave", [
        [0.0, 0.1, 0.02, 0.2, 1], [0.35, 0.55, 0.12, 0.6, 1], [0.65, 1.0, 0.45, 0.7, 1],
        [0.85, 1.0, 0.8, 0.6, 1], [1.0, 0.6, 1.0, 1.0, 1]]),
    ("termico", "Thermal", [
        [0.0, 0.0, 0.0, 0.1, 1], [0.25, 0.35, 0.0, 0.7, 1], [0.5, 1.0, 0.0, 0.3, 1],
        [0.75, 1.0, 0.6, 0.0, 1], [1.0, 1.0, 1.0, 0.85, 1]]),
    ("fuego", "Fire", [
        [0.0, 0, 0, 0, 1], [0.35, 0.55, 0.02, 0.0, 1], [0.65, 1.0, 0.4, 0.0, 1], [1.0, 1.0, 0.95, 0.6, 1]]),
    ("vhs", "Warm VHS", [
        [0.0, 0.03, 0.01, 0.02, 1], [0.3, 0.35, 0.12, 0.1, 1], [0.65, 0.85, 0.5, 0.3, 1], [1.0, 1.0, 0.93, 0.8, 1]]),
    ("acido", "Acid", [
        [0.0, 0, 0, 0, 1], [0.45, 0.1, 0.6, 0.0, 1], [0.8, 0.75, 1.0, 0.0, 1], [1.0, 1.0, 1.0, 0.85, 1]]),
    ("fosforo", "Green phosphor", [
        [0.0, 0.0, 0.02, 0.0, 1], [0.5, 0.05, 0.45, 0.12, 1], [0.85, 0.35, 1.0, 0.45, 1], [1.0, 0.85, 1.0, 0.88, 1]]),
    ("oro", "Black gold", [
        [0.0, 0, 0, 0, 1], [0.4, 0.25, 0.14, 0.03, 1], [0.75, 0.9, 0.68, 0.25, 1], [1.0, 1.0, 0.97, 0.85, 1]]),
    ("sangre", "Blood", [
        [0.0, 0, 0, 0, 1], [0.5, 0.5, 0.0, 0.03, 1], [0.85, 0.95, 0.2, 0.15, 1], [1.0, 1, 0.92, 0.9, 1]]),
    ("hielo", "Ice", [
        [0.0, 0.0, 0.02, 0.06, 1], [0.5, 0.25, 0.45, 0.6, 1], [1.0, 0.95, 0.98, 1.0, 1]]),
    ("blanco_negro", "Black & white", [[0.0, 0, 0, 0, 1], [1.0, 1, 1, 1, 1]]),
]
IDS = [p[0] for p in PALETAS]
NOMBRES = [p[1] for p in PALETAS]
POR_ID = {p[0]: p[2] for p in PALETAS}


def claves(pid):
    """Copia (para poder editarla) de las claves de una paleta."""
    return [list(k) for k in POR_ID.get(pid, POR_ID["blanco_negro"])]


def ordenar(cl):
    cl = [[float(min(max(k[0], 0.0), 1.0))] + [float(x) for x in k[1:5]] for k in cl if len(k) >= 5]
    cl.sort(key=lambda k: k[0])
    return cl[:MAX_CLAVES] or claves("blanco_negro")


def muestra(cl, x):
    """Color de la rampa en x (0..1), interpolación lineal. Para la UI y para el Tint."""
    cl = ordenar(cl)
    if x <= cl[0][0]:
        return cl[0][1:5]
    for a, b in zip(cl, cl[1:]):
        if x <= b[0]:
            t = (x - a[0]) / max(b[0] - a[0], 1e-6)
            return [a[i] + (b[i] - a[i]) * t for i in range(1, 5)]
    return cl[-1][1:5]


# GLSL: rampa con claves en arreglos de uniforms (interp 0 lineal, 1 suave, 2 escalones como "Step" en TD)
GLSL = """uniform float uRPos[16]; uniform vec4 uRCol[16]; uniform int uRN, uRInterp;
vec4 rampa(float x){
 vec4 c = uRCol[0];
 if(x <= uRPos[0]) return c;
 for(int i = 1; i < 16; i++){
   if(i >= uRN) break;
   if(x <= uRPos[i]){
     float t = (x - uRPos[i-1])/max(uRPos[i] - uRPos[i-1], 1e-6);
     if(uRInterp == 1) t = t*t*(3.0 - 2.0*t);
     if(uRInterp == 2) t = 0.0;
     return mix(uRCol[i-1], uRCol[i], t); }
   c = uRCol[i]; }
 return c; }
"""


def uniforms(cl, interp=0):
    cl = ordenar(cl)
    n = len(cl)
    pos = [k[0] for k in cl] + [2.0] * (MAX_CLAVES - n)
    col = [tuple(k[1:5]) for k in cl] + [tuple(cl[-1][1:5])] * (MAX_CLAVES - n)
    return {"uRPos": pos, "uRCol": col, "uRN": n, "uRInterp": int(interp)}
