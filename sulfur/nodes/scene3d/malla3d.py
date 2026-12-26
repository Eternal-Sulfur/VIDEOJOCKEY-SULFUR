"""SULFUR - 3D models: loading (any format) and drawing, shared by Model (geo.modelo) and Vertex Glitch
(geo.glitch_vertices).

Loading: glTF/GLB, OBJ (+MTL), STL, OFF and plain PLY through trimesh; FBX, DAE, 3DS and the rest through assimp
(assimp-py, MIT + assimp BSD); Gaussian-splat PLY (3DGS: f_dc_*, opacity, scale_*) is read by hand and drawn as soft
points. Textures referenced with someone else's absolute path (Sketchfab downloads: source/x.fbx + textures/) are
found by file name, then by material name + "BaseColor/Albedo/Diffuse", in the model's folder and around it.

Drawing: every part is one interleaved buffer (pos, normal, uv, color: 12 floats) drawn by one program whose vertex
and geometry shaders also do the vertex glitch (all off for the plain Model): drip/melt columns, slipped slices, voxel
blocks, jitter, shatter, and a warm glow where triangles got stretched. Points (point clouds, splats) go through a
geometry shader that makes a camera-facing disc, stretched into a vertical streak when the point drips.
"""
import os
import re

import moderngl
import numpy as np

from ...engine.gpu import mat_bytes
from ...engine.neuronal import GLSL_COMUN

FORMATOS = ["*.glb", "*.gltf", "*.fbx", "*.obj", "*.dae", "*.3ds", "*.ply", "*.stl", "*.off", "*.x3d", "*.dxf"]
IMAGENES = (".png", ".jpg", ".jpeg", ".tga", ".bmp", ".tif", ".tiff", ".webp")
TEX_MAX = 4096          # bigger textures are scaled down (an 8K scan texture is 256 MB on the GPU)


class Parte:
    """One drawable piece: triangles (f = Mx3) or points (f = None)."""

    def __init__(self, v, n=None, uv=None, col=None, f=None, tex=None, color=(1, 1, 1, 1), tam=None, nombre=""):
        self.v = np.ascontiguousarray(v, "f4")
        k = len(self.v)
        self.n = np.zeros((k, 3), "f4") if n is None else np.ascontiguousarray(n, "f4")
        self.uv = np.zeros((k, 2), "f4") if uv is None else np.ascontiguousarray(uv, "f4")[:, :2]
        self.col = np.ones((k, 4), "f4") if col is None else np.ascontiguousarray(col, "f4")
        self.f = None if f is None else np.ascontiguousarray(f, "u4")
        self.tex = tex if uv is not None else None
        self.color = tuple(float(c) for c in color)
        self.con_normales = n is not None
        if tam is not None:                 # points with their own size (splats): stored in uv.x, uv.y = 1
            self.uv = np.stack([np.asarray(tam, "f4"), np.ones(k, "f4")], 1)
        self.tam_propio = tam is not None
        self.nombre = nombre

    @property
    def puntos(self):
        return self.f is None


# ---------------------------------------------------------------------------------------------------------------
# loading

class _Texturas:
    """Finds and loads a part's base-color texture. Paths inside FBX/OBJ files often point to the author's disk."""

    def __init__(self, carpeta):
        self.carpeta = carpeta
        self._indice = None
        self._cache = {}

    def _indexar(self):
        idx, vistos = [], 0
        raices = [self.carpeta, os.path.dirname(self.carpeta)]
        for raiz in raices:
            for d, subs, archivos in os.walk(raiz):
                if d.count(os.sep) - raiz.count(os.sep) >= 3:
                    subs[:] = []
                for a in archivos:
                    if a.lower().endswith(IMAGENES):
                        idx.append(os.path.join(d, a))
                        vistos += 1
                if vistos > 3000:
                    break
        self._indice = list(dict.fromkeys(idx))

    def buscar(self, ruta, material=""):
        if ruta and not ruta.startswith("*"):
            for c in (ruta, os.path.join(self.carpeta, ruta)):
                if os.path.isfile(c):
                    return c
        if self._indice is None:
            self._indexar()
        if ruta and not ruta.startswith("*"):
            base = re.split(r"[\\/]", ruta)[-1].lower()
            tallo = os.path.splitext(base)[0]
            for c in self._indice:
                if os.path.basename(c).lower() == base:
                    return c
            for c in self._indice:
                if os.path.splitext(os.path.basename(c))[0].lower() == tallo:
                    return c
        mat = re.sub(r"[^a-z0-9]", "", (material or "").lower())
        if len(mat) >= 3:
            mejores = []
            for c in self._indice:
                n = re.sub(r"[^a-z0-9]", "", os.path.basename(c).lower())
                if mat in n:
                    p = next((i for i, k in enumerate(("basecolor", "albedo", "diffuse", "color", "col")) if k in n), 9)
                    if p < 9 or "normal" not in n and "rough" not in n and "spec" not in n and "ao" not in n[-6:]:
                        mejores.append((p, len(n), c))
            if mejores:
                return min(mejores)[2]
        return None

    def cargar(self, ruta, material=""):
        c = self.buscar(ruta, material)
        if c is None:
            return None
        if c not in self._cache:
            self._cache[c] = imagen_rgba(c)
        return self._cache[c]


def imagen_rgba(origen):
    from PIL import Image
    img = origen if hasattr(origen, "convert") else Image.open(origen)
    img.load()
    img = img.convert("RGBA")
    if max(img.size) > TEX_MAX:
        img.thumbnail((TEX_MAX, TEX_MAX), Image.LANCZOS)
    return img


def normales(v, f):
    """Smooth vertex normals (area-weighted face normals summed per vertex), numpy only."""
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _ply_splat(ruta):
    """3D Gaussian Splatting .ply (binary): positions, color from the DC spherical harmonic, opacity, size.
    Returns None if the file is not a splat."""
    with open(ruta, "rb") as fh:
        cab = b""
        while not cab.endswith(b"end_header\n"):
            linea = fh.readline()
            if not linea:
                return None
            cab += linea
            if len(cab) > 65536:
                return None
        texto = cab.decode("latin-1").splitlines()
        if "format binary_little_endian 1.0" not in texto:
            return None
        tipos = {"float": "f4", "float32": "f4", "double": "f8", "uchar": "u1", "uint8": "u1", "char": "i1",
                 "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4", "int32": "i4", "uint32": "u4"}
        n, props, en_vertice = 0, [], False
        for l in texto:
            p = l.split()
            if p[:2] == ["element", "vertex"]:
                n, en_vertice = int(p[2]), True
            elif p and p[0] == "element":
                en_vertice = False
            elif p and p[0] == "property" and en_vertice:
                if p[1] == "list":
                    return None
                props.append((p[2], tipos[p[1]]))
        nombres = [a for a, _ in props]
        if "f_dc_0" not in nombres or n == 0:
            return None
        d = np.frombuffer(fh.read(n * np.dtype(props).itemsize), dtype=np.dtype(props), count=n)
    pos = np.stack([d["x"], d["y"], d["z"]], 1).astype("f4")
    c0 = 0.28209479177387814
    rgb = np.clip(0.5 + c0 * np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], 1), 0, 1)
    op = 1 / (1 + np.exp(-d["opacity"].astype("f4"))) if "opacity" in nombres else np.ones(n, "f4")
    if "scale_0" in nombres:
        esc = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], 1).astype("f4"))
        esc.sort(axis=1)
        tam = 2.2 * np.sqrt(esc[:, 1] * esc[:, 2])          # the two largest axes: the disc a splat shows
    else:
        tam = np.full(n, 0.01, "f4")
    keep = op > 0.08
    col = np.concatenate([rgb, op[:, None]], 1)[keep]
    return [Parte(pos[keep], col=col, tam=tam[keep], nombre="splat")]


def _trimesh_partes(ruta, tex):
    import trimesh
    s = trimesh.load(ruta, process=False)
    geoms = []
    if isinstance(s, trimesh.Scene):
        for nodo in s.graph.nodes_geometry:
            T, gname = s.graph[nodo]
            geoms.append((gname, s.geometry[gname], np.asarray(T, "f8")))
    else:
        geoms = [(os.path.basename(ruta), s, np.eye(4))]
    partes = []
    for nombre, g, T in geoms:
        # the scene transform is applied here by hand: trimesh's apply_transform (and asking it for vertex normals)
        # recomputes the normals with a loop that takes ~30 s on a 100k-vertex scan when scipy is missing
        v = np.asarray(g.vertices, "f8") @ T[:3, :3].T + T[:3, 3]
        if isinstance(g, trimesh.PointCloud):
            col = None
            if g.colors is not None and len(g.colors) == len(g.vertices):
                col = np.asarray(g.colors, "f4") / 255.0
            partes.append(Parte(v, col=col, nombre=nombre))
            continue
        if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0:
            continue
        uv, img, col, color = None, None, None, (1, 1, 1, 1)
        vis = g.visual
        if vis.kind == "texture" and getattr(vis, "uv", None) is not None and len(vis.uv) == len(g.vertices):
            uv = np.asarray(vis.uv, "f4")
            mat = vis.material
            fuente = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
            if fuente is not None:
                img = imagen_rgba(fuente)
            fac = getattr(mat, "baseColorFactor", None)
            if fac is None:
                fac = getattr(mat, "diffuse", None)
            if fac is not None:
                fac = np.asarray(fac, "f4")
                color = tuple((fac / 255.0 if fac.max() > 1.0 else fac).tolist()[:4] + [1.0] * (4 - len(fac)))
            if img is not None and max(img.size) <= 8:
                img = None                  # trimesh's stand-in for "no texture" (a 2x2 gray image)
                if np.allclose(color[:3], 0.4, atol=0.01):
                    color = (0.8, 0.8, 0.8, color[3])
            if img is None:
                img = tex.cargar("", getattr(mat, "name", "") or nombre)
        elif vis.kind in ("vertex", "face"):
            col = np.asarray(vis.vertex_colors, "f4") / 255.0
        f = np.asarray(g.faces, np.int64)
        try:
            dado = g._cache["vertex_normals"] if "vertex_normals" in g._cache else None
        except Exception:
            dado = None
        if dado is not None and len(dado) == len(v):
            nrm = np.asarray(dado, "f8") @ np.linalg.inv(T[:3, :3])     # normals: inverse transpose
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        else:
            nrm = normales(v, f)
        partes.append(Parte(v, nrm, uv, col, f, img, color, nombre=nombre))
    return partes


_intento_assimp = [False]


def _asegurar_assimp():
    """FBX/DAE/3DS need assimp-py: pip-installs it once into SULFUR's own Python if INSTALL.bat wasn't run again
    after updating (like neuronal.asegurar_onnxruntime). Runs in the Model node's loading thread."""
    import importlib
    import importlib.util
    import subprocess
    import sys
    if importlib.util.find_spec("assimp_py") is not None:
        return
    if getattr(sys, "frozen", False) or _intento_assimp[0]:
        raise ValueError("this format needs assimp-py: run INSTALL.bat again (or export the model to .glb)")
    _intento_assimp[0] = True
    from ...engine.neuronal import _SIN_VENTANA, _python
    r = subprocess.run([_python(), "-m", "pip", "install", "--disable-pip-version-check", "assimp-py"],
                       capture_output=True, text=True, creationflags=_SIN_VENTANA)
    importlib.invalidate_caches()
    if r.returncode != 0:
        raise ValueError("couldn't install assimp-py (needed for this format): run INSTALL.bat, or export to .glb")


def _assimp_partes(ruta, tex):
    _asegurar_assimp()
    try:
        import assimp_py as A
    except ImportError:
        raise ValueError("this format needs assimp-py: run INSTALL.bat again (or export the model to .glb)")
    flags = (A.Process_Triangulate | A.Process_GenSmoothNormals | A.Process_PreTransformVertices |
             A.Process_JoinIdenticalVertices | A.Process_SortByPType)
    try:
        sc = A.import_file(ruta, flags)
    except Exception as e:
        raise ValueError(f"couldn't read the model: {e}")
    partes = []
    for m in sc.meshes:
        v = np.asarray(m.vertices, "f4").reshape(-1, 3)
        if len(v) == 0:
            continue
        idx = np.asarray(m.indices, "u4")
        if m.num_faces == 0 or len(idx) != 3 * m.num_faces:
            partes.append(Parte(v, nombre=m.name))
            continue
        n = np.asarray(m.normals, "f4").reshape(-1, 3) if len(m.normals) else None
        uv = None
        if len(m.texcoords) and len(m.texcoords[0]):
            comps = int(m.num_uv_components[0]) or 2
            uv = np.asarray(m.texcoords[0], "f4").reshape(-1, comps)[:, :2]
        col = np.asarray(m.colors[0], "f4").reshape(-1, 4) if len(m.colors) and len(m.colors[0]) else None
        mat = sc.materials[m.material_index] if m.material_index < len(sc.materials) else {}
        texs = mat.get("TEXTURES", {}) if isinstance(mat, dict) else {}
        camino = (texs.get(1) or texs.get(12) or [""])[0]          # diffuse, or PBR base color
        img = tex.cargar(camino, mat.get("NAME", "")) if uv is not None else None
        dif = mat.get("COLOR_DIFFUSE", [1, 1, 1]) if isinstance(mat, dict) else [1, 1, 1]
        color = (1.0, 1.0, 1.0, float(mat.get("OPACITY", 1.0))) if img is not None else tuple(list(dif[:3]) + [1.0])
        partes.append(Parte(v, n, uv, col, idx.reshape(-1, 3), img, color, nombre=m.name))
    return partes


def cargar_modelo(ruta):
    """Every drawable part of a 3D file, in the file's own coordinates."""
    if not ruta:
        raise ValueError("choose a 3D file (.glb .gltf .fbx .obj .ply .stl ...)")
    if not os.path.isfile(ruta):
        raise ValueError(f"file not found: {os.path.basename(ruta)}")
    ext = os.path.splitext(ruta)[1].lower()
    tex = _Texturas(os.path.dirname(os.path.abspath(ruta)))
    partes = None
    if ext == ".ply":
        partes = _ply_splat(ruta)
    if partes is None:
        if ext in (".glb", ".gltf", ".obj", ".stl", ".ply", ".off"):
            try:
                partes = _trimesh_partes(ruta, tex)
            except Exception:
                partes = None
        if not partes:
            partes = _assimp_partes(ruta, tex)
    if not partes:
        raise ValueError("the file has no mesh or points")
    return partes


def partes_de_malla(mesh, color=(1, 1, 1, 1)):
    """A trimesh (the Geometry node's) as one part."""
    v, f = np.asarray(mesh.vertices, "f8"), np.asarray(mesh.faces, np.int64)
    return [Parte(v, normales(v, f), None, None, f, None, color)]


def limites(partes):
    lo = np.min([p.v.min(0) for p in partes], 0)
    hi = np.max([p.v.max(0) for p in partes], 0)
    return lo, hi


def subdividir(parte, caras_max):
    """Midpoint subdivision 1 -> 4 (positions, normals, uv and colors interpolated) until the part has about
    caras_max faces. The vertex glitch moves vertices, so a low-poly model needs them to bend and drip."""
    if parte.puntos:
        return parte
    v, n, uv, col, f = parte.v, parte.n, parte.uv, parte.col, parte.f.astype(np.int64)
    while len(f) * 4 <= caras_max:
        aristas = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        unicas, inv = np.unique(aristas, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        base = len(v)
        a, b = unicas[:, 0], unicas[:, 1]
        v = np.concatenate([v, (v[a] + v[b]) * 0.5])
        nm = n[a] + n[b]
        nm /= np.maximum(np.linalg.norm(nm, axis=1, keepdims=True), 1e-8)
        n = np.concatenate([n, nm])
        uv = np.concatenate([uv, (uv[a] + uv[b]) * 0.5])
        col = np.concatenate([col, (col[a] + col[b]) * 0.5])
        k = len(f)
        m01, m12, m20 = inv[:k] + base, inv[k:2 * k] + base, inv[2 * k:] + base
        f = np.concatenate([np.stack([f[:, 0], m01, m20], 1), np.stack([m01, f[:, 1], m12], 1),
                            np.stack([m20, m12, f[:, 2]], 1), np.stack([m01, m12, m20], 1)])
    q = Parte(v, n if parte.con_normales else None, uv if parte.tex is not None else None, col, f, parte.tex,
              parte.color, nombre=parte.nombre)
    q.con_normales = True
    return q


# ---------------------------------------------------------------------------------------------------------------
# drawing

GLITCH_UNI = """
uniform mat4 uM, uVP;
uniform int uActivo;
uniform float uT, uS, uPaso, uSemilla;
uniform vec2 uYB;                   // world height of the model (min, max)
uniform float uGoteo, uLargo, uCelda, uDens, uVelG, uEstira;
uniform float uCortes, uCorteDist, uBloques, uBloqueTam, uTemblor, uAstillas;
float h31(vec3 p){ return h21(vec2(h21(p.xy), p.z)); }
float ruido1(float x){ float i = floor(x), f = fract(x); f = f*f*(3.0 - 2.0*f);
                       return mix(h21(vec2(i, 0.37)), h21(vec2(i + 1.0, 0.37)), f); }
float ruido3(vec3 p){ vec3 i = floor(p), f = fract(p); f = f*f*(3.0 - 2.0*f);
  return mix(mix(mix(h31(i), h31(i + vec3(1,0,0)), f.x), mix(h31(i + vec3(0,1,0)), h31(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(h31(i + vec3(0,0,1)), h31(i + vec3(1,0,1)), f.x), mix(h31(i + vec3(0,1,1)), h31(i + 1.0), f.x), f.y), f.z); }
"""

MODELO_VS = "#version 330\n" + GLSL_COMUN + GLITCH_UNI + """
in vec3 in_pos; in vec3 in_nrm; in vec2 in_uv; in vec4 in_col;
out vec3 gW; out vec3 gD; out vec3 gN; out vec2 gUV; out vec4 gCol; out float gG; out float gCaida;
void main(){
 vec3 w = (uM*vec4(in_pos, 1.0)).xyz;
 vec3 d = w; float g = 0.0, caida = 0.0;
 gN = mat3(uM)*in_nrm;
 if(uActivo == 1){
   float S = uS;
   // 1. Drip / melt: thin vertical columns (world XZ cells with ragged, noise-warped edges). In a dripping
   //    column everything under its cut is stretched downwards, most right under the cut (the texture smears
   //    into a streak) and the bottom hangs below the model; next to a column that doesn't drip this leaves a
   //    wall that is thin at the cut and long at the bottom: a tapering icicle.
   if(uGoteo > 0.0){
     float cs = max(uCelda*S, 1e-4);
     vec2 q = w.xz/cs;
     q += (vec2(ruido1(q.y*0.37 + 11.0), ruido1(q.x*0.37 + 23.0)) - 0.5)*1.6;
     vec2 c = floor(q);
     vec2 r = h22(c + uSemilla*17.0);
     float r3 = h21(c + vec2(3.7, uSemilla));
     float on = step(r.x, uDens);
     float vida = smoothstep(0.3, 0.85, ruido1(uT*uVelG*(0.4 + r.y) + r3*57.0));   // grows and recedes
     float yc = mix(uYB.x, uYB.y, 0.15 + 0.85*h21(c + vec2(9.1, 2.0)));
     float D = uLargo*S*(0.15 + 0.85*r.y*r.y)*vida*on*uGoteo;
     vec2 fr = abs(fract(q) - 0.5)*2.0;                    // 0 at the column's middle, 1 at its edges
     D *= mix(0.25, 1.0, pow(1.0 - max(fr.x, fr.y), 0.7)); // the middle hangs lowest: pointed tips
     float u = clamp((yc - w.y)/max(yc - uYB.x, 1e-4), 0.0, 1.0);
     caida = D*pow(u, mix(1.6, 0.3, uEstira));
     d.y -= caida;
   }
   // 2. Slices: world-height bands slip sideways for a glitch step
   if(uCortes > 0.0){
     float alto = S*mix(0.008, 0.07, h21(vec2(uPaso, 1.3 + uSemilla)));
     float b = floor((w.y - uYB.x)/alto);
     float r = h21(vec2(b, uPaso + uSemilla));
     if(r < uCortes*0.3){ vec2 o = h22(vec2(b, uPaso*1.7 + 2.0)) - 0.5; d.xz += o*uCorteDist*S; g = max(g, 0.5); }
   }
   // 3. Blocks: random boxes of a coarse grid get crushed onto a voxel grid and knocked out of place
   if(uBloques > 0.0){
     float bs = max(uBloqueTam*S, 1e-4);
     vec3 cel = floor(w/bs);
     float r = h21(vec2(h31(cel), uPaso*0.37 + uSemilla));
     if(r < uBloques*0.25){
       float q = bs*0.2;
       d = (floor(d/q) + 0.5)*q;
       vec3 o = vec3(h22(cel.xz + uPaso), h21(cel.yz + uPaso)) - 0.5;
       d += o*bs*0.5;
       g = max(g, 0.8);
     }
   }
   // 4. Jitter: every vertex trembles a little, new each glitch step
   if(uTemblor > 0.0){
     float id = float(gl_VertexID);
     vec3 j = vec3(h22(vec2(id, uPaso)), h21(vec2(uPaso + 0.5, id))) - 0.5;
     d += j*uTemblor*S*0.02;
   }
 }
 gW = w; gD = d; gUV = in_uv; gCol = in_col; gG = g; gCaida = caida;
 gl_Position = uVP*vec4(d, 1.0);
}"""

TRI_GS = "#version 330\n" + GLSL_COMUN + GLITCH_UNI + """
layout(triangles) in; layout(triangle_strip, max_vertices = 3) out;
in vec3 gW[]; in vec3 gD[]; in vec3 gN[]; in vec2 gUV[]; in vec4 gCol[]; in float gG[]; in float gCaida[];
out vec3 fP; out vec3 fN; out vec2 fUV; out vec4 fCol; out float fCalor; out vec3 fQ;
void main(){
 vec3 d[3] = vec3[3](gD[0], gD[1], gD[2]);
 float calor = max(gG[0], max(gG[1], gG[2]))*0.5;
 if(uActivo == 1){
   // how much this triangle got stretched: stretched faces (drips, torn slivers) glow
   float lo = max(max(length(gW[1] - gW[0]), length(gW[2] - gW[1])), length(gW[0] - gW[2]));
   float ld = max(max(length(d[1] - d[0]), length(d[2] - d[1])), length(d[0] - d[2]));
   calor = max(calor, smoothstep(2.0, 12.0, ld/max(lo, 1e-7))*0.8);
   float caida = max(gCaida[0], max(gCaida[1], gCaida[2]));
   calor = max(calor, smoothstep(0.0, 0.08*uS, caida)*0.35);
   // Shatter: a slow wave of 3D noise picks faces that pop off along their normal and shrink
   if(uAstillas > 0.0){
     vec3 c = (gW[0] + gW[1] + gW[2])/3.0;
     float onda = ruido3(c/(0.18*uS) + vec3(0.0, uT*0.35, uSemilla));
     float umbral = 1.0 - uAstillas*0.55;
     if(onda > umbral){
       float k = (onda - umbral)/(1.0 - umbral);
       float r = h21(vec2(float(gl_PrimitiveIDIn), uSemilla + 0.3));
       vec3 dc = (d[0] + d[1] + d[2])/3.0;
       vec3 nf = cross(d[1] - d[0], d[2] - d[0]);
       nf = nf/max(length(nf), 1e-12);
       for(int i = 0; i < 3; i++) d[i] = mix(d[i], dc, 0.45*k) + nf*k*uS*0.06*(0.3 + r);
       calor = max(calor, k*0.6);
     }
   }
 }
 for(int i = 0; i < 3; i++){
   fP = d[i]; fN = gN[i]; fUV = gUV[i]; fCol = gCol[i]; fCalor = calor; fQ = vec3(0.0);
   gl_Position = uVP*vec4(d[i], 1.0);
   EmitVertex();
 }
 EndPrimitive();
}"""

PTS_GS = "#version 330\n" + GLSL_COMUN + GLITCH_UNI + """
layout(points) in; layout(triangle_strip, max_vertices = 4) out;
uniform vec3 uDer, uArr; uniform float uPt;
in vec3 gW[]; in vec3 gD[]; in vec3 gN[]; in vec2 gUV[]; in vec4 gCol[]; in float gG[]; in float gCaida[];
out vec3 fP; out vec3 fN; out vec2 fUV; out vec4 fCol; out float fCalor; out vec3 fQ;
void main(){
 // a camera-facing disc; a dripping point becomes a streak from where it was down to where it hangs
 float r = 0.5*uPt*(gUV[0].y > 0.5 ? gUV[0].x : 1.0);
 vec3 R = uDer*r, U = uArr*r;
 vec3 abajo = gD[0], arriba = gD[0] + vec3(0.0, gCaida[0], 0.0);
 float L = 2.0 + gCaida[0]/max(r, 1e-6);
 float calor = max(gG[0]*0.5, smoothstep(0.0, 0.08*uS, gCaida[0])*0.6);
 vec3 p[4] = vec3[4](abajo - U - R, abajo - U + R, arriba + U - R, arriba + U + R);
 vec2 q[4] = vec2[4](vec2(-1.0, 0.0), vec2(1.0, 0.0), vec2(-1.0, L), vec2(1.0, L));
 for(int i = 0; i < 4; i++){
   fP = p[i]; fN = gN[0]; fUV = gUV[0]; fCol = gCol[0]; fCalor = calor; fQ = vec3(q[i], L);
   gl_Position = uVP*vec4(p[i], 1.0);
   EmitVertex();
 }
 EndPrimitive();
}"""

MODELO_FS = """#version 330
uniform sampler2D uTex;
uniform int uConTex, uLuz, uNL, uPuntos;
uniform vec4 uColor; uniform float uEmis, uSpec, uShin, uSat, uBorde, uCalor; uniform vec3 uAmb, uCam, uCalorCol;
uniform vec4 uLP[4]; uniform vec3 uLC[4];
in vec3 fP; in vec3 fN; in vec2 fUV; in vec4 fCol; in float fCalor; in vec3 fQ;
out vec4 f;
void main(){
 if(uPuntos == 1){
   float cy = clamp(fQ.y, 1.0, max(fQ.z - 1.0, 1.0));
   if(length(vec2(fQ.x, fQ.y - cy)) > 1.0) discard;
 }
 vec4 base = uColor*fCol;
 if(uConTex == 1) base *= texture(uTex, fUV);
 if(base.a < 0.4) discard;                        // cut-out alpha (hair cards, leaves)
 vec3 alb = base.rgb;
 float l = dot(alb, vec3(0.299, 0.587, 0.114));
 alb = max(mix(vec3(l), alb, uSat), 0.0);
 vec3 c;
 if(uLuz == 0) c = alb;
 else {
   vec3 V = normalize(uCam - fP);
   vec3 N = normalize(fN);
   if(dot(N, V) < 0.0) N = -N;      // two-sided, and right even when a file has its faces wound backwards
   c = alb*uAmb;
   vec3 todo = vec3(0.0);
   for(int i = 0; i < 4; i++){ if(i >= uNL) break; vec3 L; float att = 1.0;
     if(uLP[i].w < 0.5) L = normalize(uLP[i].xyz); else { vec3 dd = uLP[i].xyz - fP; float r = length(dd); L = dd/max(r, 1e-4); att = 1.0/(1.0 + 0.15*r*r); }
     float df = max((dot(N, L) + 0.2)/1.2, 0.0);              // a touch of wrap: scans read softer
     vec3 H = normalize(L + V); float sp = pow(max(dot(N, H), 0.0), uShin)*uSpec;
     c += (alb*df + vec3(sp))*uLC[i]*att;
     todo += uLC[i]*att;
   }
   c += uBorde*pow(1.0 - max(dot(N, V), 0.0), 3.0)*(uNL > 0 ? todo/float(uNL) : vec3(1.0));
 }
 c += alb*uEmis;
 // stretched / glitched faces glow warm: the smeared texture itself burns brighter (it keeps its detail),
 // plus a little light of its own so dark streaks still read
 float k = fCalor*uCalor;
 c = c*(1.0 + k*0.75*uCalorCol) + uCalorCol*k*(0.04 + 0.2*l);
 f = vec4(c, 1.0);
}"""


class Dibujante:
    """GPU buffers of a list of parts + the two programs (triangles, points). One per node that owns geometry."""

    def __init__(self):
        self.lotes, self.version = [], -1
        self.prog_t = self.prog_p = None

    def subir(self, ctx, partes, version):
        if version == self.version:
            return
        self.liberar_lotes()
        if self.prog_t is None:
            self.prog_t = ctx.program(vertex_shader=MODELO_VS, geometry_shader=TRI_GS, fragment_shader=MODELO_FS)
            self.prog_p = ctx.program(vertex_shader=MODELO_VS, geometry_shader=PTS_GS, fragment_shader=MODELO_FS)
        for p in partes:
            datos = np.hstack([p.v, p.n, p.uv, p.col]).astype("f4")
            vbo = ctx.buffer(datos.tobytes())
            prog = self.prog_p if p.puntos else self.prog_t
            ibo = None if p.puntos else ctx.buffer(p.f.astype("u4").tobytes())
            fmt = [(vbo, "3f 3f 2f 4f", "in_pos", "in_nrm", "in_uv", "in_col")]
            vao = ctx.vertex_array(prog, fmt, ibo)
            vao_p = vao if p.puntos else ctx.vertex_array(self.prog_p, fmt)      # Draw as points
            tex = None
            if p.tex is not None:
                from PIL import Image
                img = p.tex.transpose(Image.FLIP_TOP_BOTTOM)
                tex = ctx.texture(img.size, 4, img.tobytes())
                tex.build_mipmaps()
                tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
                try:
                    tex.anisotropy = 8.0
                except Exception:
                    pass
            self.lotes.append((p, vao, vao_p, vbo, ibo, tex))
        self.version = version

    def dibujar(self, rc, M, mat, glitch=None, modo="sólido", escala=1.0):
        """M: object -> world. mat: material dict (see Modelo.material). glitch: uniforms dict or None."""
        if not self.lotes or modo == "oculto":
            return
        ctx = rc.ctx
        g = glitch or {}
        der = np.array([rc.view[0][0], rc.view[0][1], rc.view[0][2]], "f4")
        arr = np.array([rc.view[1][0], rc.view[1][1], rc.view[1][2]], "f4")
        luces_p = [l[0] for l in rc.lights][:4] + [(0, 0, 0, 0)] * max(0, 4 - len(rc.lights))
        luces_c = [l[1] for l in rc.lights][:4] + [(0, 0, 0)] * max(0, 4 - len(rc.lights))
        for p, vao, vao_p, vbo, ibo, tex in self.lotes:
            como_puntos = p.puntos or modo == "puntos"
            pr = self.prog_p if como_puntos else self.prog_t
            uni = {"uT": float(g.get("uT", 0.0)), "uActivo": 1 if glitch else 0,
                   "uColor": tuple(float(a) * float(b) for a, b in zip(mat["color"], p.color)), "uEmis": mat["emisivo"],
                   "uSpec": mat["especular"], "uShin": max(1.0, mat["brillo"]), "uSat": mat["saturacion"],
                   "uBorde": mat["borde"], "uCalor": float(g.get("uCalor", 0.0)),
                   "uCalorCol": tuple(g.get("uCalorCol", (1.0, 0.7, 0.4))), "uAmb": tuple(rc.ambient),
                   "uCam": tuple(float(x) for x in rc.eye), "uNL": min(4, len(rc.lights)),
                   "uLuz": 1 if mat["luz"] and p.con_normales and not p.puntos else 0,
                   "uConTex": 1 if tex is not None and mat["textura"] else 0, "uPuntos": 1 if como_puntos else 0,
                   "uDer": tuple(der), "uArr": tuple(arr), "uS": float(g.get("uS", escala)),
                   "uPt": float(mat["tam_punto"]) * (1.0 if p.tam_propio else 0.004) *
                   (float(escala) if not p.tam_propio else float(mat.get("escala_obj", 1.0)))}
            for k, v in g.items():
                if k not in uni:
                    uni[k] = v
            for k, v in uni.items():
                if k in pr:
                    try:
                        pr[k].value = v
                    except Exception:
                        pass
            pr["uM"].write(mat_bytes(M))
            pr["uVP"].write(mat_bytes(rc.vp))
            if "uLP" in pr:
                pr["uLP"].write(np.array(luces_p, "f4").tobytes())
                pr["uLC"].write(np.array(luces_c, "f4").tobytes())
            if tex is not None and "uTex" in pr:
                tex.use(0)
                pr["uTex"].value = 0
            if como_puntos:
                vao_p.render(moderngl.POINTS)
            elif modo == "alambre":
                ctx.wireframe = True
                vao.render(moderngl.TRIANGLES)
                ctx.wireframe = False
            else:
                vao.render(moderngl.TRIANGLES)

    def liberar_lotes(self):
        for _, vao, vao_p, vbo, ibo, tex in self.lotes:
            for o in (vao_p if vao_p is not vao else None, vao, vbo, ibo, tex):
                if o is not None:
                    try:
                        o.release()
                    except Exception:
                        pass
        self.lotes, self.version = [], -1

    def liberar(self):
        self.liberar_lotes()
        for k in ("prog_t", "prog_p"):
            o = getattr(self, k)
            if o is not None:
                try:
                    o.release()
                except Exception:
                    pass
            setattr(self, k, None)
