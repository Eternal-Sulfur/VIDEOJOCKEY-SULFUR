"""SULFUR - geo.glitch_vertices node: glitches a 3D model's vertices (drips, slices, blocks, shatter)."""
import math

import numpy as np

from ...engine.core import GEO, Node, P, register
from . import malla3d


@register
class GlitchVertices(Node):
    TYPE, LABEL, CAT, OUT = "geo.glitch_vertices", "Vertex Glitch", "3D", GEO
    BASE = "vglitch"
    ORDER = 382
    INPUTS = [("Geometry", GEO)]
    HELP = ("A glitch for 3D only: put it between a Model (or Geometry) and the Render. Drip melts thin columns of "
            "the model downwards (the texture smears into hanging streaks), Slices slip bands sideways, Blocks "
            "crush boxes of it onto a voxel grid, Shatter pops faces off, Jitter shakes every vertex; stretched "
            "faces glow warm (Heat). Low-poly models are subdivided so they can bend (Detail).")
    PARAMS = [
        P("cantidad", "float", 1.0, "Amount", 0, 1, help="Master amount of every glitch."),
        P("goteo", "float", 0.8, "Drip", 0, 1, page="Drip",
          help="How much of the model melts down in thin vertical streaks."),
        P("largo", "float", 0.4, "Drip Length", 0, 1.5, page="Drip", help="How far a streak hangs (x model size)."),
        P("densidad", "float", 0.45, "Drip Density", 0, 1, page="Drip", help="Share of the columns that drip."),
        P("celda", "float", 0.008, "Column Width", 0.002, 0.1, page="Drip",
          help="Width of a dripping column (x model size): thin = hair-like icicles."),
        P("estira", "float", 0.55, "Smear", 0, 1, page="Drip",
          help="Where a column stretches most: 0 = evenly down to its foot, 1 = right under the cut (long smear)."),
        P("vel_goteo", "float", 0.35, "Drip Speed", 0, 4, page="Drip",
          help="How fast the streaks grow and pull back."),
        P("cortes", "float", 0.12, "Slices", 0, 1, page="Glitch", help="Bands of the model slip sideways."),
        P("corte_dist", "float", 0.05, "Slice Shift", 0, 0.5, page="Glitch"),
        P("bloques", "float", 0.08, "Blocks", 0, 1, page="Glitch",
          help="Boxes of the model are crushed onto a voxel grid and knocked out of place."),
        P("bloque_tam", "float", 0.12, "Block Size", 0.02, 0.5, page="Glitch"),
        P("astillas", "float", 0.0, "Shatter", 0, 1, page="Glitch",
          help="A slow wave pops faces off along their normal."),
        P("temblor", "float", 0.08, "Jitter", 0, 1, page="Glitch"),
        P("calor", "float", 0.8, "Heat", 0, 4, page="Look", help="Stretched and glitched faces glow."),
        P("color_calor", "rgb", [1.0, 0.66, 0.36], "Heat Color", page="Look"),
        P("vel_glitch", "float", 6.0, "Glitch Rate", 0.5, 30, page="Glitch",
          help="How often slices, blocks and jitter change (per second, or per beat x 0.5 with Sync = BPM)."),
        P("ritmo", "menu", "libre", "Sync", options=["libre", "bpm"], option_labels=["Free (s)", "BPM"], page="Glitch"),
        P("semilla", "int", 1, "Seed", 0, 999, page="Glitch"),
        P("detalle", "menu", "auto", "Detail", options=["auto", "original", "alto"],
          option_labels=["Auto (subdivide low-poly)", "Original", "High (1M faces)"],
          help="Vertices are what moves: a low-poly model is subdivided so it can drip and bend."),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self._dib = malla3d.Dibujante()
        self._clave, self._partes, self._version = None, None, 0

    # what goes downstream (Particles, Dust Entity) is the source's own mesh
    @property
    def mesh(self):
        s = self.inp(0)
        return getattr(s, "mesh", None) if s is not None else None

    @property
    def mesh_version(self):
        s = self.inp(0)
        return getattr(s, "mesh_version", 0) if s is not None else 0

    def matrix(self):
        s = self.inp(0)
        return s.matrix() if s is not None and hasattr(s, "matrix") else np.eye(4, dtype="f4")

    def cook(self):
        s = self.inp(0)
        if s is None:
            self.error = "connect a Model or a Geometry"

    def _fuente(self, s):
        """(parts, material, Draw As) of the source node."""
        if hasattr(s, "partes"):
            return s.partes, s.material(), s.p("modo")
        if getattr(s, "mesh", None) is None:
            return [], None, "oculto"
        c = tuple(s.p("color")) if "color" in s.vals else (0.8, 0.8, 0.85, 1.0)
        mat = {"color": c, "luz": True, "textura": False, "saturacion": 1.0,
               "emisivo": float(s.p("emisivo")) if "emisivo" in s.vals else 0.0,
               "especular": float(s.p("especular")) if "especular" in s.vals else 0.4,
               "brillo": float(s.p("brillo")) if "brillo" in s.vals else 32.0, "borde": 0.0,
               "tam_punto": float(s.p("tam_punto")) / 3 if "tam_punto" in s.vals else 1.0, "escala_obj": 1.0}
        modo = s.p("modo") if "modo" in s.vals else "sólido"
        return None, mat, modo

    def _dibujante(self, ctx, s, partes):
        det = self.p("detalle")
        version = getattr(s, "mesh_version", 0)
        if partes is None:                  # a Geometry node: its trimesh as one part
            if self._clave != ("geo", id(s), version, det):
                self._partes = malla3d.partes_de_malla(s.mesh)
        caras = sum(len(p.f) for p in (partes or self._partes or []) if not p.puntos)
        objetivo = {"auto": 400_000, "alto": 1_000_000}.get(det, 0)
        clave = ("geo" if partes is None else "mod", id(s), version, det)
        if partes is not None and (det == "original" or caras * 4 > objetivo):
            return s.dibujante(ctx)         # dense enough: draw from the source's own buffers
        if clave != self._clave:
            base = partes if partes is not None else self._partes
            tot = max(1, sum(len(p.f) for p in base if not p.puntos))
            self._partes = [malla3d.subdividir(p, int(objetivo * len(p.f) / tot)) if not p.puntos else p
                            for p in base] if objetivo else base
            self._clave = clave
            self._version += 1
        self._dib.subir(ctx, self._partes, self._version)
        return self._dib

    def _paso(self):
        bpm = self.p("ritmo") == "bpm"
        t = float(self.graph.beat if bpm else self.graph.t)
        v = max(0.05, float(self.p("vel_glitch")) * (0.5 if bpm else 1.0))
        return math.floor(t * v) % 4096

    def draw(self, rc):
        s = self.inp(0)
        if s is None:
            return
        partes, mat, modo = self._fuente(s)
        if mat is None:
            return
        M = np.asarray(s.matrix(), "f8")
        if hasattr(s, "escala_mundo"):
            S, esq = s.escala_mundo()
        else:
            lo, hi = s.mesh.bounds
            esq = np.array([[x, y, z, 1] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ M.T
            S = float(np.max(esq.max(0)[:3] - esq.min(0)[:3])) or 1.0
        a = float(self.p("cantidad"))
        g = {"uT": float(self.graph.t), "uS": S, "uPaso": float(self._paso()), "uSemilla": float(self.p("semilla")),
             "uYB": (float(esq[:, 1].min()), float(esq[:, 1].max())),
             "uGoteo": a * float(self.p("goteo")), "uLargo": float(self.p("largo")),
             "uCelda": float(self.p("celda")), "uDens": float(self.p("densidad")),
             "uVelG": float(self.p("vel_goteo")), "uEstira": float(self.p("estira")),
             "uCortes": a * float(self.p("cortes")), "uCorteDist": float(self.p("corte_dist")),
             "uBloques": a * float(self.p("bloques")), "uBloqueTam": float(self.p("bloque_tam")),
             "uTemblor": a * float(self.p("temblor")), "uAstillas": a * float(self.p("astillas")),
             "uCalor": float(self.p("calor")), "uCalorCol": tuple(self.p("color_calor"))[:3]}
        dib = self._dibujante(rc.ctx, s, partes)
        dib.dibujar(rc, M.astype("f4"), mat, g, modo, S)

    def release(self):
        self._dib.liberar()
