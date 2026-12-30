"""SULFUR - geo.modelo node: imports a 3D model (glb, gltf, fbx, obj, dae, 3ds, ply, stl...) with its textures."""
import os
import threading

import numpy as np

from ...engine.core import GEO, Node, P, register
from ...engine.gpu import trs
from . import malla3d


def _rot_eje(eje):
    """Rotation that turns the file's up axis into SULFUR's +Y."""
    if eje == "z":                      # Z up (3ds Max, many scans and STL): (x, y, z) -> (x, z, -y)
        return np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], "f8")
    return np.eye(4)


@register
class Modelo(Node):
    TYPE, LABEL, CAT, OUT = "geo.modelo", "Model", "3D", GEO
    BASE = "model"
    ORDER = 381
    HELP = ("Imports a 3D model with its textures: .glb .gltf .fbx .obj .dae .3ds .ply .stl. Textures that a "
            "downloaded model points to on someone else's disk are found by name next to it (Sketchfab "
            "folders: source/ + textures/). Point clouds and Gaussian-splat .ply files are drawn as soft points. "
            "Connect it to a Render, or through a Vertex Glitch first.")
    PARAMS = [
        P("archivo", "file", "", "3D File", filetypes=malla3d.FORMATOS),
        P("eje", "menu", "auto", "Up Axis", options=["auto", "y", "z"], option_labels=["Auto", "Y up", "Z up"],
          help="Auto: Z up when the model is much taller along Z than along Y (scans, STL, 3ds Max)."),
        P("normalizar", "bool", True, "Center and Fit Size"),
        P("tamano", "float", 2.0, "Size", 0.1, 10),
        P("trasladar", "xyz", [0, 0, 0], "Translate", page="Transform"),
        P("rotar", "xyz", [0, 0, 0], "Rotate (deg)", page="Transform"),
        P("escala", "float", 1.0, "Scale", 0.01, 10, page="Transform"),
        P("girar", "xyz", [0, 0, 0], "Spin (deg/s)", page="Transform"),
        P("modo", "menu", "sólido", "Draw As", options=["sólido", "alambre", "puntos", "oculto"],
          option_labels=["solid", "wireframe", "points", "hidden"], page="Material"),
        P("luz", "bool", True, "Lit", page="Material", help="Off = the texture as it is (scans with baked light)."),
        P("textura", "bool", True, "Use Texture", page="Material"),
        P("color", "rgba", [1.0, 1.0, 1.0, 1.0], "Color", page="Material", help="Multiplies the texture."),
        P("saturacion", "float", 1.0, "Saturation", 0, 2, page="Material"),
        P("emisivo", "float", 0.0, "Emissive (self glow)", 0, 10, page="Material"),
        P("especular", "float", 0.25, "Specular", 0, 2, page="Material"),
        P("brillo", "float", 32.0, "Shininess", 1, 256, page="Material"),
        P("borde", "float", 0.0, "Rim Light", 0, 4, page="Material",
          help="Light on the silhouette's edges (the glowing outline of a backlit figure)."),
        P("tam_punto", "float", 1.0, "Point Size", 0.05, 20, page="Material",
          help="Points, point clouds and splats: size multiplier."),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self.partes, self.mesh, self.mesh_version = [], None, 0
        self._dib = malla3d.Dibujante()
        self._clave, self._hilo, self._resultado = None, None, None
        self._error_carga = ""
        self._lo, self._hi = np.array([-1.0, -1, -1]), np.array([1.0, 1, 1])
        self._z_auto = False

    # loading (in a thread: a 50 MB scan takes a few seconds and SULFUR must not freeze)
    def _cargar(self, ruta, clave):
        try:
            partes = malla3d.cargar_modelo(ruta)
            self._resultado = (clave, partes, "")
        except Exception as e:
            self._resultado = (clave, None, str(e) or type(e).__name__)

    def cook(self):
        clave = self.p("archivo")
        if clave != self._clave:
            self._clave = clave
            self._resultado = None
            self._hilo = threading.Thread(target=self._cargar, args=(clave, clave), daemon=True)
            self._hilo.start()
            self._hilo.join(0.05)
        if self._hilo is not None and (self.graph.offline or not self._hilo.is_alive()):
            self._hilo.join()
            self._hilo = None
        r = self._resultado
        if r is not None and r[0] == self._clave:
            self._resultado = None
            if r[1] is None:
                self._error_carga = r[2]
            else:
                self._usar(r[1])
                self._error_carga = ""
        if self._hilo is not None:
            self.error = f"loading {os.path.basename(self._clave)}..."
        elif self._error_carga:
            self.error = self._error_carga
        elif not self.partes:
            self.error = "choose a 3D file (.glb .gltf .fbx .obj .ply .stl ...)"

    def _usar(self, partes):
        import trimesh
        self.partes = partes
        self._lo, self._hi = malla3d.limites(partes)
        ext = self._hi - self._lo
        self._z_auto = bool(ext[2] > 1.3 * ext[1])
        tris = [p for p in partes if not p.puntos]
        if tris:
            v = np.concatenate([p.v for p in tris])
            off = np.cumsum([0] + [len(p.v) for p in tris[:-1]])
            f = np.concatenate([p.f.astype(np.int64) + o for p, o in zip(tris, off)])
            self.mesh = trimesh.Trimesh(v, f, process=False)
        else:
            self.mesh = None
        self.mesh_version += 1

    def eje(self):
        e = self.p("eje")
        if e == "auto":
            ext = os.path.splitext(self._clave or "")[1].lower()
            return "z" if self._z_auto and ext not in (".glb", ".gltf", ".fbx") else "y"
        return e

    def normalizacion(self):
        """Object -> centered, upright, fitted to Size."""
        R = _rot_eje(self.eje())
        if not self.p("normalizar"):
            return R
        c = (self._lo + self._hi) / 2
        ext = float(np.max(self._hi - self._lo)) or 1.0
        T = np.eye(4)
        T[:3, 3] = -c
        s = float(self.p("tamano")) / ext
        return np.diag([s, s, s, 1.0]) @ R @ T

    def matrix(self):
        sp = np.array(self.p("girar")) * self.graph.t
        r = np.array(self.p("rotar")) + sp
        s = self.p("escala")
        return (np.asarray(trs(self.p("trasladar"), r, (s, s, s)), "f8") @ self.normalizacion()).astype("f4")

    def escala_mundo(self):
        """The model's biggest side, in world units (sizes of points and glitches follow it)."""
        M = np.asarray(self.matrix(), "f8")
        esq = np.array([[x, y, z, 1] for x in (self._lo[0], self._hi[0]) for y in (self._lo[1], self._hi[1])
                        for z in (self._lo[2], self._hi[2])])
        w = esq @ M.T
        return float(np.max(w.max(0)[:3] - w.min(0)[:3])) or 1.0, w

    def material(self):
        M = np.asarray(self.matrix(), "f8")
        return {"color": tuple(self.p("color")), "luz": bool(self.p("luz")), "textura": bool(self.p("textura")),
                "saturacion": float(self.p("saturacion")), "emisivo": float(self.p("emisivo")),
                "especular": float(self.p("especular")), "brillo": float(self.p("brillo")),
                "borde": float(self.p("borde")), "tam_punto": float(self.p("tam_punto")),
                "escala_obj": float(np.linalg.norm(M[:3, 0]))}

    def dibujante(self, ctx):
        self._dib.subir(ctx, self.partes, self.mesh_version)
        return self._dib

    def draw(self, rc):
        if not self.partes:
            return
        S, _ = self.escala_mundo()
        self.dibujante(rc.ctx).dibujar(rc, self.matrix(), self.material(), None, self.p("modo"), S)

    def release(self):
        self._dib.liberar()
