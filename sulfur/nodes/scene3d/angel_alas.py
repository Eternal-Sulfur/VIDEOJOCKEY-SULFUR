"""SULFUR - the winged angel shape of the Dust Entity: a port of Fabián's Blender add-on
"Generador de Ángeles (alas)", preset "Serafín 6" (3 symmetric pairs of feathered wings and a small core).

Same feathers, rows, fan angles and random numbers as the add-on (Python's random with the same seed and the same
call order), so the wings match the Blender model. Everything is built in Blender coordinates (Z up, the angel
faces -Y); the Dust Entity converts to SULFUR's (Y up, faces +Z) on the GPU.

angel(semilla) returns, for each wing, its triangles in the wing's OWN local frame (X = along the wing,
Y = across, Z = out of the wing's plane), the pair it belongs to and the wing's rest matrix. The Dust Entity
samples grains on those local triangles and moves them with the add-on's flapping loop on the GPU
(rotation around Z and Y plus a bend around Y, the upper pair first and each lower pair a little later).
"""
import math
import random

import numpy as np

BASE = dict(largo_ala=3.0, plumas=18, capas_cobertoras=3, apertura=0.85, arco=0.12, ancho_pluma=1.0,
            curva_pluma=0.08, curvatura_ala=0.12, grosor_capas=1.0, desorden=0.5)
SERAFIN = dict(pares=3, angulo_superior=40.0, angulo_inferior=-65.0, escala_inferior=0.7, inclinacion=8.0)

FILAS = (
    (1.00, 1.00, 0.075, 0.00, 1.00, 0.000, 80, 3),     # flight feathers
    (0.85, 0.55, 0.11, 0.00, 0.96, 0.012, 72, 6),      # greater coverts
    (1.00, 0.33, 0.14, 0.00, 0.88, 0.024, 64, 10),     # median coverts
    (1.30, 0.18, 0.17, 0.00, 0.78, 0.036, 55, 16),     # lesser coverts
)
COLS = (-1.0, -0.5, 0.0, 0.5, 1.0)


def _smooth(e0, e1, x):
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a, b, t):
    return a + (b - a) * t


def _perfil(v):
    base = _smooth(0.0, 0.22, v)
    tip = 1.0
    if v > 0.55:
        k = (v - 0.55) / 0.45
        tip = math.sqrt(max(0.0, 1.0 - k * k))
    return (0.12 + 0.88 * base) * max(tip, 0.03)


def _rot(eje, ang):
    c, s = math.cos(ang), math.sin(ang)
    if eje == "X":
        return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], float)
    if eje == "Y":
        return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], float)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)


def _tras(v):
    m = np.eye(4)
    m[:3, 3] = v
    return m


def _pluma(M, L, W, curl, bend, asym=0.62, cup=0.12, segs=8):
    """One feather (the add-on's add_pluma) as triangles, already placed by M."""
    grid = np.zeros((segs + 1, len(COLS), 3))
    for i in range(segs + 1):
        v = i / segs
        w = W * _perfil(v)
        for j, c in enumerate(COLS):
            side = asym if c > 0 else 1.0
            grid[i, j] = (v * L, c * w * side + bend * L * v * v, curl * L * v * v + abs(c) * w * cup)
    g = grid.reshape(-1, 3)
    g = g @ M[:3, :3].T + M[:3, 3]
    grid = g.reshape(segs + 1, len(COLS), 3)
    tris = []
    for i in range(segs):
        for j in range(len(COLS) - 1):
            a, b, c, d = grid[i, j], grid[i, j + 1], grid[i + 1, j + 1], grid[i + 1, j]
            tris.append((a, b, c))
            tris.append((a, c, d))
    return tris


def _ala(p, rng):
    """The add-on's construir_ala: rows of feathers fanning from the wing's bone (local frame)."""
    WL = p["largo_ala"]
    A = WL * 0.42
    Lf = WL * 0.62
    tris = []
    for ri, (cf, lf, wf, t0, t1, z0, a_root, a_tip) in enumerate(FILAS[:1 + p["capas_cobertoras"]]):
        n = max(3, int(round(p["plumas"] * cf)))
        for i in range(n):
            t = _lerp(t0, t1, i / (n - 1))
            t = min(1.0, max(0.0, t + rng.uniform(-0.3, 0.3) / n * p["desorden"]))
            px = A * t
            py = A * p["arco"] * math.sin(math.pi * t)
            phi = _lerp(a_root, a_tip, t ** 0.8) * p["apertura"] + rng.uniform(-1, 1) * p["desorden"] * 8.0
            if ri == 0:
                L = Lf * (0.5 + 0.5 * _smooth(0.1, 0.8, t)) * (1.0 - 0.18 * _smooth(0.88, 1.0, t))
            else:
                L = Lf * lf * (0.7 + 0.3 * _smooth(0.0, 0.7, t)) * (1.0 - 0.3 * _smooth(0.85, 1.0, t))
            L *= 1.0 + rng.uniform(-1, 1) * p["desorden"] * 0.12
            W = L * wf * p["ancho_pluma"]
            z = z0 * WL * p["grosor_capas"] + i * 0.0004 * WL
            roll = math.radians(rng.uniform(-6, 6) * p["desorden"])
            M = _tras((px, py, z)) @ _rot("Z", math.radians(-phi)) @ _rot("X", roll)
            curl = p["curva_pluma"] * (1.0 + rng.uniform(-0.3, 0.3))
            bend = rng.uniform(-1, 1) * 0.05 * p["desorden"]
            tris += _pluma(M, L, W, curl, bend)
    t = np.array(tris)
    d = np.maximum(t[..., 0], 0.0) / WL
    t[..., 2] += p["curvatura_ala"] * WL * d * d
    return t


def angel(semilla=7):
    """[(local triangles (n,3,3), pair k, rest matrix 4x4 incl. mirror)] for the 6 wings, plus the core radius."""
    p = dict(BASE, **SERAFIN)
    rng = random.Random(semilla)
    alas = []
    n = p["pares"]
    for k in range(n):                                  # the add-on's disposicion('PARES')
        t = k / (n - 1) if n > 1 else 0.0
        a = _lerp(p["angulo_superior"], p["angulo_inferior"], t)
        s = _lerp(1.0, p["escala_inferior"], t)
        tilt = rng.uniform(-1, 1) * p["inclinacion"]
        alas.append((a, s, False, tilt, k))
        alas.append((a, s, True, tilt, k))
    mallas = {}
    salida = []
    for a, s, espejo, tilt, clave in alas:
        if clave not in mallas:
            mallas[clave] = _ala(p, random.Random(semilla * 7919 + clave * 31 + 1))
        R = _rot("Z", 0.0) @ _rot("Y", math.radians(-a)) @ _rot("X", math.radians(90.0 + tilt))
        off = (R @ np.array([p["largo_ala"] * 0.03, 0, 0, 0]))[:3]
        M = _tras(off) @ R @ np.diag([s, s, s, 1.0])
        if espejo:
            M = np.diag([-1.0, 1, 1, 1]) @ M
        salida.append((mallas[clave], clave, M))
    return salida, p["largo_ala"] * 0.03


def muestrear(n, semilla=7, rng_seed=1234):
    """n grains on the angel: (local xyz + wing index as float (6 = core), local normal) as float32 arrays,
    plus per-wing data: rest matrices (6,4,4), pair index (6,) and length along local X (6,)."""
    alas, r_nucleo = angel(semilla)
    rng = np.random.default_rng(rng_seed)
    areas = []
    for tris, _, M in alas:
        cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        sx = np.linalg.norm(M[:3, 0])
        areas.append(np.linalg.norm(cr, axis=1) * sx * sx)
    tot = sum(a.sum() for a in areas)
    n_nucleo = max(1, n // 60)
    resto = n - n_nucleo
    cuentas = [int(resto * a.sum() / tot) for a in areas]
    cuentas[0] += resto - sum(cuentas)
    pos = np.zeros((n, 4), "f4")
    nor = np.zeros((n, 4), "f4")
    i0 = 0
    largos = []
    for w, ((tris, _, M), ar, c) in enumerate(zip(alas, areas, cuentas)):
        largos.append(float(tris[..., 0].max()))
        acum = np.cumsum(ar)
        cara = np.minimum(np.searchsorted(acum, rng.random(c) * acum[-1]), len(tris) - 1)
        r1, r2 = rng.random(c), rng.random(c)
        s = np.sqrt(r1)
        a, b, cc = tris[cara, 0], tris[cara, 1], tris[cara, 2]
        pts = a * (1 - s)[:, None] + b * (s * (1 - r2))[:, None] + cc * (s * r2)[:, None]
        nf = np.cross(b - a, cc - a)
        nf /= np.maximum(np.linalg.norm(nf, axis=1, keepdims=True), 1e-12)
        pos[i0:i0 + c, :3] = pts
        pos[i0:i0 + c, 3] = w
        nor[i0:i0 + c, :3] = nf
        i0 += c
    d = rng.normal(size=(n - i0, 3))                    # the core: a small glowing ball at the center
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    pos[i0:, :3] = d * r_nucleo
    pos[i0:, 3] = len(alas)
    nor[i0:, :3] = d
    perm = rng.permutation(n)                           # mix them, so any count drawn covers every wing
    mats = np.array([M for _, _, M in alas])
    pares = np.array([k for _, k, _ in alas])
    return pos[perm], nor[perm], mats, pares, np.array(largos)
