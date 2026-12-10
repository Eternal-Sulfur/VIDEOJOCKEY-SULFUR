"""SULFUR - 3D nodes: geometry, camera, light, render, particles. Shared bases and helpers for this family."""
import math
import numpy as np


def _capsula(a, b, r, seg=14):
    import trimesh
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return trimesh.creation.icosphere(2, r).apply_translation(a)
    m = trimesh.creation.capsule(height=L, radius=r, count=[seg, seg])
    T = trimesh.geometry.align_vectors([0, 0, 1], d / L)
    m.apply_transform(T)
    m.apply_translation((a + b) / 2)
    return m


def _esfera(c, r, sy=1.0):
    import trimesh
    m = trimesh.creation.icosphere(3, r)
    m.apply_scale([1, sy, 1])
    return m.apply_translation(c)


def maniqui(pose="meditando"):
    """Figura humana hecha de cápsulas (sirve de modelo de prueba para las partículas)."""
    import trimesh
    p = []
    if pose == "meditando":
        J = dict(pel=(0, 0.02, 0), pecho=(0, 0.55, 0), cue0=(0, 0.64, 0), cue1=(0, 0.76, 0), cab=(0, 0.9, 0.02),
                 hL=(-0.21, 0.62, 0), hR=(0.21, 0.62, 0), cL=(-0.33, 0.33, 0.08), cR=(0.33, 0.33, 0.08),
                 mL=(-0.37, 0.07, 0.32), mR=(0.37, 0.07, 0.32), caL=(-0.11, 0.0, 0.03), caR=(0.11, 0.0, 0.03),
                 rL=(-0.5, -0.06, 0.3), rR=(0.5, -0.06, 0.3), tL=(0.14, -0.12, 0.42), tR=(-0.14, -0.08, 0.38))
        pies = [(J["tL"], (0.26, -0.12, 0.4)), (J["tR"], (-0.26, -0.08, 0.36))]
    else:
        J = dict(pel=(0, 0.0, 0), pecho=(0, 0.52, 0), cue0=(0, 0.62, 0), cue1=(0, 0.74, 0), cab=(0, 0.88, 0.0),
                 hL=(-0.21, 0.6, 0), hR=(0.21, 0.6, 0), cL=(-0.27, 0.3, 0.0), cR=(0.27, 0.3, 0.0),
                 mL=(-0.3, 0.03, 0.04), mR=(0.3, 0.03, 0.04), caL=(-0.1, -0.02, 0), caR=(0.1, -0.02, 0),
                 rL=(-0.11, -0.48, 0.02), rR=(0.11, -0.48, 0.02), tL=(-0.12, -0.92, 0), tR=(0.12, -0.92, 0))
        pies = [(J["tL"], (-0.13, -0.95, 0.13)), (J["tR"], (0.13, -0.95, 0.13))]
    p.append(_capsula(J["pel"], J["pecho"], 0.155))
    p.append(_capsula((-0.13, J["pel"][1], 0), (0.13, J["pel"][1], 0), 0.13))
    p.append(_capsula((-0.15, J["pecho"][1] - 0.02, 0), (0.15, J["pecho"][1] - 0.02, 0), 0.125))
    p.append(_capsula(J["cue0"], J["cue1"], 0.05))
    p.append(_esfera(J["cab"], 0.115, 1.18))
    for s in "LR":
        p.append(_capsula(J["h" + s], J["c" + s], 0.048))
        p.append(_capsula(J["c" + s], J["m" + s], 0.04))
        m = np.array(J["m" + s])
        p.append(_esfera(m + (0, -0.02, 0.03), 0.05, 0.6))
        p.append(_capsula(J["ca" + s], J["r" + s], 0.075))
        p.append(_capsula(J["r" + s], J["t" + s], 0.055))
    for a, b in pies:
        p.append(_capsula(a, b, 0.04))
    return trimesh.util.concatenate(p)


def helice(vueltas=4.0, radio=0.13, alto=1.6, grosor=0.022, pasos=160, escalones=22):
    import trimesh
    parts = []
    for fase in (0.0, math.pi):
        pts = []
        for i in range(pasos + 1):
            k = i / pasos
            a = k * vueltas * 2 * math.pi + fase
            pts.append((math.cos(a) * radio, (k - 0.5) * alto, math.sin(a) * radio))
        for i in range(pasos):
            parts.append(trimesh.creation.cylinder(grosor, segment=[pts[i], pts[i + 1]], sections=8))
        for q in pts[::8]:
            parts.append(trimesh.creation.icosphere(1, grosor * 1.05).apply_translation(q))
    for j in range(escalones):
        k = (j + 0.5) / escalones
        a = k * vueltas * 2 * math.pi
        p0 = (math.cos(a) * radio, (k - 0.5) * alto, math.sin(a) * radio)
        p1 = (-p0[0], p0[1], -p0[2])
        parts.append(trimesh.creation.cylinder(grosor * 0.55, segment=[p0, p1], sections=6))
    return trimesh.util.concatenate(parts)


HIST_VS = None
