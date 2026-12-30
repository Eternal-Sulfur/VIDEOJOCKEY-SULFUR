"""SULFUR - fx.blobs (Blob Track): finds things in the picture, follows them and draws a graphic layer over them.

The tracking is engine/blobs.py (on a small copy of the picture read back from the GPU, so it is the same at any output
size). This file is the graphic side, drawn on the GPU in output pixels from a unit of 1/1080 of the short side: a 4K
export has the same layout with four times the detail. The usual vocabulary of the genre, which it covers with separate
layers that every look combines: windows (what happens inside the boxes), mesh and links, trails, outlines, boxes,
labels and a HUD.
"""
import math
import os

import cv2
import moderngl
import numpy as np

from ...engine.blobs import MODOS, Ajustes, Seguidor
from ...engine.core import P, TOP, VAL, register
from ...engine.neuronal import GLSL_COMUN, leer_rgb
from ..tops import paletas
from ._base import FXBase
from .video_synth import VideoSynth

CAJAS = ["ninguna", "completa", "esquinas", "corchetes", "circulo", "mira", "rombo", "marcas", "base", "punto", "cruz"]
CAJAS_ETQ = ["None", "Full", "Corners", "Brackets", "Circle", "Crosshair", "Diamond", "Ticks", "Baseline", "Dot", "Plus"]
DENTRO = ["nada", "negativo", "mono", "pixeles", "lupa", "paleta", "bordes", "rgb", "eco", "color", "desenfoque", "video",
          "puntos", "mezcla"]
DENTRO_ETQ = ["Nothing", "Negative", "Mono", "Pixels", "Zoom", "Palette", "Edges", "RGB Shift", "Echo (another blob)",
              "Solid Colour", "Blur", "Second Video", "Halftone", "Mixed (each its own)"]
MEZCLA = [1, 2, 3, 4, 5, 6, 7, 8]           # windows that Mixed deals out
UNIR = ["no", "cercanos", "cadena", "centro", "malla", "celdas"]
UNIR_ETQ = ["None", "Nearest", "Chain", "Hub", "Mesh (Delaunay)", "Cells (Voronoi)"]
ETIQ = ["no", "id", "coords", "tamano", "datos", "hex", "confianza", "tiempo", "codigo", "palabra"]
ETIQ_ETQ = ["None", "ID", "Coordinates", "Size", "Full Data", "Hex Colour", "Confidence", "Time", "Code", "Words"]

# --------------------------------------------------------------------------------------------------- shaders
COPIA_SRC = GLSL_COMUN + """out vec4 fragColor;
void main(){ fragColor = vec4(clamp(texture(sTD2DInputs[0], vUV.st).rgb, 0.0, 4.0), 1.0); }"""

ESCENA_SRC = GLSL_COMUN + """uniform int uModo; uniform float uK, uTope; out vec4 fragColor;
void main(){
 vec2 uv = vUV.st; vec3 c = texture(sTD2DInputs[0], uv).rgb, d = c; float L = luma(c);
 if(uModo == 1) d = vec3(L);
 else if(uModo == 2) d = c*0.22;
 else if(uModo == 3) d = vec3(0.0);
 else if(uModo == 4) d = textureLod(sTD2DInputs[0], uv, 4.5).rgb*0.5 + textureLod(sTD2DInputs[0], uv, 5.5).rgb*0.3;
 else if(uModo == 5) d = vec3(1.0 - clamp(L, 0.0, 1.0));
 else if(uModo == 6){ float x = clamp(L, 0.0, 1.0); d = vec3(smoothstep(0.25, 0.8, x)*0.75); }
 else if(uModo == 7){ vec2 p = 1.5/vec2(textureSize(sTD2DInputs[0], 0));
   #define S(x, y) luma(textureLod(sTD2DInputs[0], uv + vec2(x, y)*p, 1.0).rgb)
   vec2 g = vec2(S(1,1) + 2.0*S(1,0) + S(1,-1) - S(-1,1) - 2.0*S(-1,0) - S(-1,-1), S(-1,1) + 2.0*S(0,1) + S(1,1) - S(-1,-1) - 2.0*S(0,-1) - S(1,-1));
   d = vec3(smoothstep(0.12, 0.9, length(g))*0.6); }
 c = mix(c, d, uK);
 fragColor = vec4(uTope > 0.5 ? clamp(c, 0.0, 1.0) : c, 1.0); }"""

# every layer below is instanced: one row of numbers per thing, a quad from gl_VertexID
VS_COMUN = """#version 330
uniform vec2 uRes;
const vec2 Q[4] = vec2[4](vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0), vec2(1.0, 1.0));
vec4 aPantalla(vec2 px){ return vec4(px/uRes*2.0 - 1.0, 0.0, 1.0); }
"""
# the ink of every stroke. Real inversion disappears over middle greys, so Invert looks at what is around the stroke
# (a blurred copy of the picture with its windows) and goes white over dark and black over light.
TINTA = '''uniform sampler2D uFondo; uniform vec2 uRes; uniform float uInversa, uNivel;
vec3 tinta(vec3 c){ if(uInversa < 0.5) return c;
 float L = dot(textureLod(uFondo, gl_FragCoord.xy/uRes, max(uNivel + 3.0, 0.0)).rgb, vec3(0.299, 0.587, 0.114));
 return mix(c, c*0.02, smoothstep(0.42, 0.54, L)); }
'''
# windows: rect (centre, half size), source rect (uv centre, half size), what, alpha, random, round | colour
VENTANA_VS = VS_COMUN + """in vec4 iCaja, iOrigen, iQue, iColor;
out vec2 vP; out vec2 vLoc; flat out vec4 fOrigen, fQue, fColor, fCaja;
void main(){ vec2 q = Q[gl_VertexID]; vP = iCaja.xy + q*iCaja.zw; vLoc = q; fOrigen = iOrigen; fQue = iQue; fColor = iColor; fCaja = iCaja;
 gl_Position = aPantalla(vP); }"""
VENTANA_FS = "#version 330\n" + GLSL_COMUN + paletas.GLSL + """uniform vec2 uRes; uniform sampler2D uTex, uOtro; uniform float uU, uFuerza, uPaso;
in vec2 vP; in vec2 vLoc; flat in vec4 fOrigen, fQue, fColor, fCaja; out vec4 o;
vec3 en(vec2 uv, float l){ return clamp(textureLod(uTex, uv, l).rgb, 0.0, 1.0); }
void main(){
 int que = int(fQue.x + 0.5); float a = fQue.y, az = fQue.z;
 if(fQue.w > 0.5){ vec2 d = vLoc*fCaja.zw; float r = max(fCaja.z, fCaja.w); a *= smoothstep(0.75, -0.75, length(d) - r); }
 vec2 uv = vP/uRes; vec3 c = en(uv, 0.0); float L = luma(c), F = uFuerza;
 if(que == 1) c = 1.0 - c;
 else if(que == 2) c = vec3(smoothstep(0.5 - 0.42/F, 0.5 + 0.42/F, L));
 else if(que == 3){ float n = mix(26.0, 5.0, clamp(F*0.5, 0.0, 1.0)); vec2 t = vec2(max(fCaja.z, fCaja.w)*2.0/n);
   vec2 p = (floor((vP - fCaja.xy)/t) + 0.5)*t + fCaja.xy; c = en(p/uRes, max(log2(t.x) - 0.5, 0.0)); }
 else if(que == 4 || que == 8){ vec2 z = fOrigen.xy + vLoc*fOrigen.zw; c = en(z, 0.0); }
 else if(que == 5) c = rampa(clamp((L - 0.5)*mix(1.0, 1.5, F*0.5) + 0.5, 0.0, 1.0)).rgb;
 else if(que == 6){ vec2 p = max(uU, 1.0)*1.2/uRes;
   #define S(x, y) luma(en(uv + vec2(x, y)*p, 0.7))
   vec2 g = vec2(S(1,1) + 2.0*S(1,0) + S(1,-1) - S(-1,1) - 2.0*S(-1,0) - S(-1,-1), S(-1,1) + 2.0*S(0,1) + S(1,1) - S(-1,-1) - 2.0*S(0,-1) - S(1,-1));
   c = fColor.rgb*smoothstep(0.10, 0.75/F, length(g)); }
 else if(que == 7){ vec2 d = vec2(cos(az*6.28), sin(az*6.28)*0.4)*14.0*F*uU/uRes; c = vec3(en(uv + d, 0.0).r, c.g, en(uv - d, 0.0).b); }
 else if(que == 9) c = fColor.rgb;
 else if(que == 10) c = en(uv, 3.5 + F);
 else if(que == 11) c = clamp(texture(uOtro, uv).rgb, 0.0, 1.0);
 else if(que == 12){ float t = 9.0*uU/max(F, 0.3); vec2 g = mat2(0.866, -0.5, 0.5, 0.866)*vP/t; vec2 f = fract(g) - 0.5;
   vec2 cc = mat2(0.866, 0.5, -0.5, 0.866)*(floor(g) + 0.5)*t; float l = luma(en(cc/uRes, 3.0));
   c = mix(vec3(0.02), fColor.rgb, smoothstep(0.08, -0.08, length(f) - 0.72*sqrt(l))); }
 else if(que == 20) c = fColor.rgb;
 o = vec4(c, 1.0)*a; }"""

# boxes as distance fields: one quad each, so inverted ink never crosses itself at the corners
MARCO_VS = VS_COMUN + """in vec4 iCaja, iQue, iColor; uniform float uU; out vec2 vP; flat out vec4 fQue, fColor; flat out vec2 fM;
void main(){ vec2 m = iCaja.zw + iQue.y*2.0 + 14.0*uU; vP = Q[gl_VertexID]*m; fM = iCaja.zw; fQue = iQue; fColor = iColor;
 gl_Position = aPantalla(iCaja.xy + vP); }"""
MARCO_FS = "#version 330\n" + TINTA + """
uniform float uU; in vec2 vP; flat in vec4 fQue, fColor; flat in vec2 fM; out vec4 o;
float barra(vec2 p, vec2 m){ vec2 d = abs(p) - m; return max(d.x, d.y); }
void main(){
 int e = int(fQue.x + 0.5); float t = fQue.y*0.5, L = fQue.z; vec2 p = vP, m = fM, q = abs(p);
 float caja = abs(barra(p, m)) - t, d = 1e5;
 if(e == 1) d = caja;
 else if(e == 2) d = max(caja, max(m.x - q.x, m.y - q.y) - L);
 else if(e == 3) d = max(caja, m.x - q.x - min(L, m.x*0.6));
 else if(e == 4) d = abs(length(p) - max(m.x, m.y)) - t;
 else if(e == 5){ float r = max(m.x, m.y); d = min(min(max(q.y - t, abs(q.x - r*0.75) - r*0.35), max(q.x - t, abs(q.y - r*0.75) - r*0.35)),
                   min(abs(length(p) - r*0.7) - t, length(p) - t*1.8)); }
 else if(e == 6){ float r = max(m.x, m.y)*1.15; d = abs(q.x + q.y - r)*0.7071 - t; }
 else if(e == 7){ d = min(caja, min(max(q.y - t, abs(q.x - m.x) - 9.0*uU), max(q.x - t, abs(q.y - m.y) - 9.0*uU))); }
 else if(e == 8) d = min(max(abs(p.y + m.y) - t, q.x - m.x), max(max(abs(q.x - m.x + t) - t, -(p.y + m.y)), p.y + m.y - 7.0*uU));
 else if(e == 9) d = length(p) - max(t*2.6, 2.6*uU);
 else if(e == 10){ float r = max(7.0*uU, t*3.0); d = max(min(q.x, q.y) - t, max(q.x, q.y) - r); }
 float a = clamp(0.5 - d, 0.0, 1.0)*fColor.a*min(fQue.y, 1.0);
 if(a <= 0.0) discard;
 o = vec4(tinta(fColor.rgb), 1.0)*a; }"""

# lines: ends, width, dash length, dash phase, taper | colour at each end
LINEA_VS = VS_COMUN + """in vec4 iPuntos, iForma, iColor, iColor2; out vec2 vP; flat out vec4 fForma; flat out float fLargo; out vec4 vColor;
void main(){ vec2 a = iPuntos.xy, b = iPuntos.zw, d = b - a; float l = max(length(d), 1e-3); vec2 u = d/l, n = vec2(-u.y, u.x);
 vec2 q = Q[gl_VertexID]; float g = iForma.x*0.5 + 1.0, x = q.x > 0.0 ? l + 0.5 : -0.5;
 vP = vec2(x, q.y*g); fForma = iForma; fLargo = l; vColor = mix(iColor, iColor2, clamp(x/l, 0.0, 1.0));
 gl_Position = aPantalla(a + u*x + n*q.y*g); }"""
LINEA_FS = "#version 330\n" + TINTA + """
in vec2 vP; flat in vec4 fForma; flat in float fLargo; in vec4 vColor; out vec4 o;
void main(){
 float a = clamp(fForma.x*0.5 + 0.5 - abs(vP.y), 0.0, 1.0)*min(fForma.x, 1.0)*clamp(min(vP.x, fLargo - vP.x) + 0.5, 0.0, 1.0);
 if(fForma.y > 0.0){ float f = abs(fract((vP.x + fForma.z)/fForma.y) - 0.5)*fForma.y; a *= clamp(fForma.y*fForma.w*0.5 - f + 0.5, 0.0, 1.0); }
 o = vec4(tinta(vColor.rgb), 1.0)*vColor.a*a; }"""

LETRA_VS = VS_COMUN + """uniform sampler2D uFondo; uniform float uInversa, uNivel; in vec4 iSitio, iColor; uniform vec2 uCelda; out vec2 vUv; flat out vec4 fColor;
void main(){ vec2 q = Q[gl_VertexID]*0.5 + 0.5; float n = iSitio.w - 32.0;
 vUv = (vec2(mod(n, 16.0), floor(n/16.0)) + vec2(q.x, 1.0 - q.y))/vec2(16.0, 6.0);
 fColor = iColor;
 if(uInversa > 0.5){ float L = 0.0; for(int i = -1; i <= 1; i++) L += dot(textureLod(uFondo, (iSitio.xy + vec2(0.3 + float(i)*1.5, 0.5)*iSitio.z)/uRes, max(uNivel + 3.6, 0.0)).rgb, vec3(0.299, 0.587, 0.114))/3.0;
   if(fColor.a < 0.0) fColor.rgb = vec3(L > 0.47 ? 1.0 : 0.0);      // its shadow takes the other ink
   else if(L > 0.47) fColor.rgb *= 0.02; }
 gl_Position = aPantalla(iSitio.xy + q*vec2(iSitio.z*uCelda.x, iSitio.z)); }"""
LETRA_FS = """#version 330
uniform sampler2D uLetras; in vec2 vUv; flat in vec4 fColor; out vec4 o;
void main(){ float a = texture(uLetras, vUv).r; o = vec4(fColor.rgb, 1.0)*abs(fColor.a)*a; }"""

# mesh cells: flat triangles that take the picture's colour at their cell's centre
MALLA_VS = VS_COMUN + """in vec4 iV, iC; out vec4 vC; flat out vec2 fCentro; void main(){ vC = iC; fCentro = iV.zw; gl_Position = aPantalla(iV.xy); }"""
MALLA_FS = "#version 330\n" + GLSL_COMUN + paletas.GLSL + """uniform sampler2D uTex; uniform float uPal; in vec4 vC; flat in vec2 fCentro; out vec4 o;
void main(){ vec3 c = clamp(textureLod(uTex, fCentro, 4.0).rgb, 0.0, 1.0); c = mix(c, rampa(luma(c)).rgb, uPal);
 c = clamp(c*(0.92 + 0.16*vC.r), 0.0, 1.0); o = vec4(c, 1.0)*vC.a; }"""

# --------------------------------------------------------------------------------------------------- looks
PATRON = dict(caja="completa", grosor=2.2, margen=0.12, esquina=0.28, relleno=0.0, forma="libre",
              dentro="nada", cuantos=1.0, fuerza=1.0, zoom=2.0, baraja=0.0, destello=0.0, paleta="termico",
              unir="cercanos", vecinos=2, alcance=0.6, unir_estilo="recta", unir_grosor=1.6, unir_alfa=0.8, paquetes=0.0,
              malla=0.0, etiqueta="coords", letra=20.0, letra_sitio="arriba", placa=False, fuente="limpia", teclear=0.6,
              rastro=0.0, rastro_estilo="linea", contorno=0.0, ecos=1, escena="original", escena_k=1.0, hud=0.0,
              tinta="normal", color_modo="uno", color=[1.0, 1.0, 1.0], color2=[1.0, 0.16, 0.1],
              modo="movimiento", cantidad=24, minimo=0.04, maximo=0.8, niveles=2)
LOOKS = [
    ("viral", "Data Boxes", dict(modo="detalle", niveles=3, cantidad=34, minimo=0.035, maximo=0.45, dentro="negativo", cuantos=0.3,
                                 tinta="inversa", vecinos=2, alcance=0.5)),
    ("camara", "Surveillance", dict(caja="esquinas", grosor=3.0, unir="no", etiqueta="datos", letra=17.0, letra_sitio="derecha",
                                    escena="mono", hud=1.0, color=[0.5, 1.0, 0.55], color2=[1.0, 0.2, 0.15], niveles=1, relleno=0.07)),
    ("enjambre", "Swarm", dict(modo="puntos", cantidad=170, minimo=0.015, maximo=0.17, grosor=1.5, unir="no", etiqueta="id",
                               letra=12.0, dentro="negativo", cuantos=0.12, teclear=0.0, margen=0.0, tinta="inversa")),
    ("plexo", "Plexus", dict(modo="puntos", cantidad=150, minimo=0.01, maximo=0.03, caja="punto", grosor=2.8, unir="malla",
                             alcance=0.34, unir_grosor=1.5, unir_alfa=1.0, etiqueta="no", escena="oscura", escena_k=0.8,
                             color=[0.6, 0.88, 1.0], tinta="luz", margen=0.0, paquetes=0.25, color2=[1.0, 1.0, 1.0])),
    ("vitral", "Low Poly", dict(modo="puntos", cantidad=240, minimo=0.01, maximo=0.03, caja="ninguna", unir="malla", alcance=3.0,
                                malla=1.0, unir_grosor=1.0, unir_alfa=0.3, etiqueta="no", margen=0.0)),
    ("celdas", "Voronoi Glass", dict(modo="puntos", cantidad=100, minimo=0.01, maximo=0.03, caja="punto", grosor=1.8, unir="celdas",
                                     malla=0.9, unir_grosor=2.6, unir_alfa=1.0, etiqueta="no", color=[0.02, 0.02, 0.03], margen=0.0)),
    ("lupas", "Magnifier", dict(grosor=3.0, dentro="lupa", zoom=2.4, unir="centro", unir_estilo="codo", unir_alfa=0.6, alcance=2.0,
                                etiqueta="tamano", letra_sitio="llamada", escena="oscura", escena_k=0.6, modo="detalle", niveles=2,
                                cantidad=9, minimo=0.07, maximo=0.4)),
    ("mosaico", "Censored", dict(caja="ninguna", dentro="pixeles", fuerza=1.2, unir="no", etiqueta="no", niveles=1, margen=0.25)),
    ("calor", "Heat Windows", dict(caja="marcas", grosor=2.0, dentro="paleta", unir="no", etiqueta="confianza", placa=True, letra=17.0,
                                   escena="mono", color=[1.0, 0.85, 0.35], modo="detalle", cantidad=22, minimo=0.05, maximo=0.5)),
    ("eco", "Spatial Echo", dict(dentro="eco", grosor=1.6, unir="cadena", unir_estilo="curva", unir_alfa=0.7, alcance=1.2, etiqueta="hex",
                                 letra=16.0, modo="detalle", niveles=3, cantidad=30, minimo=0.05, maximo=0.5, baraja=1.5)),
    ("rutas", "Motion Paths", dict(modo="puntos", cantidad=90, minimo=0.01, maximo=0.03, caja="punto", grosor=2.4, unir="no", rastro=1.0,
                                   etiqueta="id", letra=12.0, escena="oscura", escena_k=0.75, color_modo="id", paleta="neon", tinta="luz",
                                   margen=0.0)),
    ("contorno", "Contour", dict(caja="ninguna", grosor=2.4, contorno=1.0, ecos=5, unir="no", etiqueta="no", escena="oscura", escena_k=0.8,
                                 color=[1.0, 0.35, 0.12], tinta="luz", niveles=2, minimo=0.06, modo="detalle", cantidad=16)),
    ("glitch", "Glitch Windows", dict(caja="corchetes", dentro="mezcla", cuantos=0.85, baraja=5.0, destello=0.12, unir="cercanos",
                                      unir_estilo="puntos", etiqueta="codigo", fuente="pixel", letra=18.0, modo="detalle", cantidad=34,
                                      maximo=0.5, tinta="inversa", niveles=3)),
    ("reticula", "Target Lock", dict(caja="mira", grosor=2.4, forma="cuadrada", unir="centro", unir_estilo="guiones", unir_alfa=0.7, alcance=2.0,
                                     paquetes=0.6, etiqueta="palabra", letra_sitio="llamada", letra=24.0, color=[1.0, 0.3, 0.2], hud=0.8,
                                     niveles=1, cantidad=7, minimo=0.06, maximo=0.9, modo="detalle", escena="mono", escena_k=0.75)),
]
VALORES_LOOK = {k: dict(PATRON, **v) for k, _, v in LOOKS}


def _p(k, tipo, label, *a, page, help="", **kw):
    d = VALORES_LOOK["viral"][k]
    return P(k, tipo, list(d) if isinstance(d, list) else d, label, *a, page=page, help=help, **kw)


@register
class BlobTrack(FXBase):
    TYPE, LABEL = "fx.blobs", "Blob Track"
    BASE = "blobtrack"
    ORDER = 630
    PAGINAS_RACK = True
    HELP = ("Finds what moves, shines or stands out in the picture, follows each thing with its own number and draws over it: "
            "boxes, windows with another image inside, links, meshes, labels, trails and outlines. Start with Look, then "
            "choose what to follow in Detect.")
    PARAMS = [
        P("look", "menu", "viral", "Look", page="Look", options=[k for k, _, _ in LOOKS], option_labels=[n for _, n, _ in LOOKS],
          help="A ready design: choosing one sets the knobs of the other pages. Then change anything."),
        _p("color_modo", "menu", "Colour By", page="Look", options=["uno", "id", "imagen", "velocidad"],
           option_labels=["One Colour", "Each its own", "Picture", "Speed"]),
        _p("tinta", "menu", "Ink", page="Look", options=["normal", "luz", "inversa"], option_labels=["Normal", "Light (add)", "Invert"],
           help="Invert always reads: white over dark, black over light."),
        _p("color", "rgb", "Colour", page="Look"),
        _p("color2", "rgb", "Accent", page="Look", help="Flashes, packets and the HUD's alert."),
        P("opacidad", "float", 1.0, "Opacity", 0, 1, page="Look"),
        P("escala", "float", 1.0, "Graphics", 0.3, 4, page="Look", help="Size of lines and text together."),
        # Detect
        _p("modo", "menu", "Follow", page="Detect", options=MODOS,
           option_labels=["Motion", "Bright", "Dark", "Details", "Colour", "Edges", "Points"],
           help="Motion = what moves. Details = what stands out (eyes, hands, lamps). Points = many small marks stuck to the picture."),
        P("umbral", "float", 0.35, "Threshold", 0, 1, page="Detect", help="Low = finds more. High = only the clearest."),
        _p("cantidad", "int", "Max Blobs", 1, 300, page="Detect"),
        _p("minimo", "float", "Min Size", 0.005, 0.5, page="Detect", help="Fraction of the picture's height."),
        _p("maximo", "float", "Max Size", 0.02, 1.5, page="Detect"),
        _p("niveles", "int", "Levels", 1, 4, page="Detect", help="Boxes inside boxes: more thresholds, more nested regions."),
        P("unir_huecos", "float", 0.015, "Merge", 0, 0.08, page="Detect", help="Joins pieces that are close together."),
        P("desenfoque", "float", 0.008, "Blur", 0, 0.05, page="Detect", help="Ignores grain and tiny details."),
        P("memoria", "float", 0.35, "Memory", 0.05, 3, page="Detect", help="Motion: seconds the picture is remembered. Long = slow things count too."),
        P("detalle", "int", 216, "Precision", 96, 480, page="Detect", help="Lines of the copy where it looks. More = finer and slower."),
        P("color_clave", "rgb", [1.0, 0.1, 0.1], "Key Colour", page="Detect", help="Follow = Colour: what to look for."),
        P("tolerancia", "float", 0.12, "Tolerance", 0.01, 0.5, page="Detect"),
        P("solo_mueve", "bool", False, "Only Moving", page="Detect", help="Points: only on what moves."),
        P("ver_mascara", "bool", False, "Show Mask", page="Detect", help="Shows what the detector sees, to set the Threshold."),
        # Track
        P("suave", "float", 0.12, "Smooth", 0, 1, page="Track", help="Seconds a box takes to settle (it predicts, so it doesn't lag)."),
        P("confirma", "float", 0.1, "Confirm", 0, 1, page="Track", help="A blob must be seen this long before it shows: no flicker."),
        P("persiste", "float", 0.35, "Persist", 0, 2, page="Track", help="It stays this long after it gets lost."),
        P("salto", "float", 0.25, "Max Jump", 0.02, 1, page="Track"),
        P("rotacion", "float", 0.35, "Turnover", 0, 4, page="Track", help="Points: how often marks are replaced by new ones."),
        # Boxes
        _p("caja", "menu", "Box", page="Boxes", options=CAJAS, option_labels=CAJAS_ETQ),
        _p("forma", "menu", "Shape", page="Boxes", options=["libre", "cuadrada"], option_labels=["Free", "Square"]),
        _p("grosor", "float", "Thickness", 0.3, 12, page="Boxes"),
        _p("margen", "float", "Padding", -0.4, 1.5, page="Boxes"),
        _p("esquina", "float", "Corner", 0.05, 0.5, page="Boxes"),
        _p("relleno", "float", "Fill", 0, 1, page="Boxes"),
        P("sacude", "float", 0.0, "Jitter", 0, 1, page="Boxes", help="The boxes jump in size and place, in steps."),
        # Inside
        _p("dentro", "menu", "Inside", page="Inside", options=DENTRO, option_labels=DENTRO_ETQ),
        _p("paleta", "menu", "Palette", page="Inside", options=paletas.IDS, option_labels=paletas.NOMBRES),
        _p("cuantos", "float", "Share", 0, 1, page="Inside", help="How many of the boxes get a window."),
        _p("fuerza", "float", "Strength", 0.2, 2, page="Inside"),
        _p("zoom", "float", "Zoom", 0.3, 6, page="Inside"),
        _p("baraja", "float", "Shuffle", 0, 15, page="Inside", help="Times per second that the windows are dealt again."),
        _p("destello", "float", "Flashes", 0, 1, page="Inside", help="Boxes that flash in the accent colour."),
        P("key_op", "str", "", "Video Node", page="Inside",
          help="Second Video: name of its node. Empty = the first Movie File In, Video Bank or Webcam that isn't in the rack's picture."),
        # Links
        _p("unir", "menu", "Links", page="Links", options=UNIR, option_labels=UNIR_ETQ),
        _p("unir_estilo", "menu", "Line", page="Links", options=["recta", "curva", "codo", "guiones", "puntos"],
           option_labels=["Straight", "Curved", "Elbow", "Dashed", "Dotted"]),
        _p("vecinos", "int", "Links/Box", 1, 8, page="Links"),
        _p("alcance", "float", "Reach", 0.02, 3, page="Links", help="Longest link, in picture heights."),
        _p("unir_grosor", "float", "Width", 0.2, 8, page="Links"),
        _p("unir_alfa", "float", "Links Op.", 0, 1, page="Links"),
        _p("paquetes", "float", "Packets", 0, 1, page="Links", help="Little lights that travel along the links."),
        _p("malla", "float", "Mesh Fill", 0, 1, page="Links", help="Mesh and Cells: every piece takes the picture's colour."),
        P("malla_pal", "float", 0.0, "Mesh Pal.", 0, 1, page="Links", help="Colours the pieces with the Inside page's palette."),
        # Labels
        _p("etiqueta", "menu", "Label", page="Labels", options=ETIQ, option_labels=ETIQ_ETQ),
        _p("letra_sitio", "menu", "Place", page="Labels", options=["arriba", "dentro", "derecha", "llamada"],
           option_labels=["Above", "Inside", "Right", "Callout"]),
        _p("fuente", "menu", "Font", page="Labels", options=["limpia", "pixel"], option_labels=["Clean", "Pixel"]),
        _p("placa", "bool", "Tag", page="Labels", help="A solid plate behind the text."),
        _p("letra", "float", "Text Size", 5, 60, page="Labels"),
        _p("teclear", "float", "Typing", 0, 2, page="Labels", help="The text types itself when a blob appears."),
        P("palabras", "str", "TARGET, SIGNAL, UNKNOWN, HUMAN, ENTITY, GHOST", "Words", page="Labels",
          help="Label = Words: a list separated by commas; each blob takes one."),
        # Trails and outlines
        _p("rastro", "float", "Trails", 0, 1, page="Trails"),
        _p("rastro_estilo", "menu", "Trail", page="Trails", options=["linea", "puntos", "cajas"], option_labels=["Line", "Dots", "Boxes"]),
        P("rastro_t", "float", 1.2, "Trail (s)", 0.1, 6, page="Trails"),
        P("rastro_grosor", "float", 2.2, "Trail W.", 0.3, 16, page="Trails"),
        _p("contorno", "float", "Outline", 0, 1, page="Trails", help="The real silhouette of every blob (not in Points)."),
        _p("ecos", "int", "Rings", 1, 10, page="Trails", help="Copies of the outline that grow outwards, like a map."),
        P("ecos_paso", "float", 0.14, "Ring Gap", 0.02, 0.6, page="Trails"),
        P("ecos_vel", "float", 0.4, "Ring Flow", -3, 3, page="Trails"),
        # Scene
        _p("escena", "menu", "Picture", page="Scene", options=["original", "mono", "oscura", "negro", "desenfoque", "negativo", "contraste", "bordes"],
           option_labels=["Original", "Mono", "Dim", "Black", "Blur", "Negative Mono", "High Contrast", "Edges"]),
        _p("escena_k", "float", "Amount", 0, 1, page="Scene"),
        _p("hud", "float", "HUD", 0, 1, page="Scene"),
        # Audio
        P("audio_op", "str", "", "Audio Node", page="Audio",
          help="Name of an Audio File In (empty = the project's first one). Without one these knobs do nothing."),
        P("kick_caja", "float", 0.0, "Kick Size", 0, 1, page="Audio", help="The boxes punch on the kick."),
        P("kick_dentro", "float", 0.0, "Kick Win.", 0, 1, page="Audio", help="The kick opens a window in every box and deals them again."),
        P("kick_destello", "float", 0.0, "KickFlash", 0, 1, page="Audio"),
        P("hat_sacude", "float", 0.0, "Hat Shake", 0, 1, page="Audio"),
        P("nivel_alcance", "float", 0.0, "Lvl Reach", 0, 1, page="Audio", help="The song's level stretches the links."),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self.vals["look_puesto"] = "viral"
        self._seg = Seguidor()
        self._bt_t = None
        self._lazos, self._sitios = {}, {}
        self._kicks, self._arriba = 0, False
        self._progs, self._bufs, self._atlas = {}, {}, {}

    # ------------------------------------------------------------------ parameters
    def aplica_look(self):
        """See VideoSynth.aplica_look: loaded when cooking, so undo and project loading keep the edited knobs."""
        v, look = self.vals, self.p("look")               # an expression can deal looks: floor(beat/8), op('count1')[0]
        if look != v.get("look_puesto") and look in VALORES_LOOK:
            v["look_puesto"] = look
            for k, x in VALORES_LOOK[look].items():
                v[k] = list(x) if isinstance(x, list) else x

    def controles(self):
        fuera = set()
        if self.p("modo") != "color":
            fuera.add("color_clave")
        if self.p("modo") != "puntos":
            fuera.add("solo_mueve")
        if self.p("dentro") not in ("paleta", "mezcla") and self.p("color_modo") not in ("id", "velocidad") \
                and float(self.p("malla_pal")) == 0:
            fuera.add("paleta")
        return [p for p in self.PARAMS if p.kind in ("menu", "bool", "rgb") and p.name != "activo" and p.page != "Common"
                and p.name not in fuera]

    def perillas(self):
        m, fuera = self.p("modo"), set()
        fuera |= {"tolerancia"} if m != "color" else set()
        fuera |= {"memoria"} if m != "movimiento" and not (m == "puntos" and self.p("solo_mueve")) else set()
        fuera |= {"rotacion"} if m != "puntos" else {"niveles", "unir_huecos", "desenfoque", "salto"}
        if self.p("dentro") not in ("lupa", "mezcla"):
            fuera.add("zoom")
        if self.p("unir") not in ("malla", "celdas"):
            fuera |= {"malla", "malla_pal"}
        if self.p("unir") != "cercanos":
            fuera.add("vecinos")
        return [p for p in super().perillas() if p.name not in fuera]

    def _audio(self):
        g = self.graph
        nombre = str(self.p("audio_op") or "").strip()
        n = g.find(nombre) if nombre else next((x for x in g.nodes.values() if x.TYPE == "val.audio_archivo"), None)
        if n is None or n.OUT != VAL:
            return 0.0, 0.0, 0.0
        g.cook(n)
        d = dict(zip(n.channel_names(), n.channels()))
        return float(d.get("kick", d.get("beat", 0.0))), float(d.get("hat", d.get("treble", 0.0))), float(d.get("level", 0.0))

    # ------------------------------------------------------------------ drawing machinery
    def _dibuja(self, clave, vs, fs, datos, formato, nombres, uniformes, texturas=(), modo=None):
        """One instanced layer: `datos` rows of floats, a quad per row (modo = TRIANGLES: plain vertices instead)."""
        a = np.asarray(datos, np.float32)
        if a.size == 0:
            return
        ctx = self.ctx
        prog = self._progs.get(clave)
        if prog is None:
            prog = self._progs[clave] = ctx.program(vertex_shader=vs, fragment_shader=fs)
        b = self._bufs.get(clave)
        if b is None or b[0].size < a.nbytes:
            if b is not None:
                b[1].release()
                b[0].release()
            buf = ctx.buffer(reserve=max(a.nbytes * 2, 4096), dynamic=True)
            f = formato + ("/i" if modo is None else "")
            b = self._bufs[clave] = (buf, ctx.vertex_array(prog, [(buf, f, *nombres)]))
        b[0].write(a.tobytes())
        for k, v in uniformes.items():
            if k in prog:
                prog[k].value = v
        for i, (k, t) in enumerate(texturas):
            if k in prog:
                t.use(i)
                prog[k].value = i
        if modo is None:
            b[1].render(moderngl.TRIANGLE_STRIP, vertices=4, instances=len(a))
        else:
            b[1].render(modo, vertices=len(a))

    def _letras(self, fuente):
        """Glyph atlas (16 x 6 cells, ASCII 32-127): (texture, cell width / height)."""
        x = self._atlas.get(fuente)
        if x is not None:
            return x
        from PIL import Image, ImageDraw, ImageFont
        f = None
        if fuente == "pixel":
            try:
                f = ImageFont.load_default_imagefont()
                cw, ch, k = 6, 11, 6
                im = Image.new("L", (cw * 16, ch * 6))
                d = ImageDraw.Draw(im)
                for n in range(95):
                    d.text((n % 16 * cw, n // 16 * ch), chr(32 + n), fill=255, font=f)
                im = im.resize((im.width * k, im.height * k), Image.NEAREST)
                cw, ch = cw * k, ch * k
            except Exception:
                f = None
        if f is None:
            for c in ("C:/Windows/Fonts/CascadiaMono.ttf", "C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/lucon.ttf",
                      "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/System/Library/Fonts/Menlo.ttc", None):
                try:
                    if c is None or os.path.exists(c):
                        f = ImageFont.truetype(c, 52) if c else ImageFont.load_default(52)
                        break
                except Exception:
                    continue
            cw, ch = int(math.ceil(f.getlength("0"))) + 1, 66
            im = Image.new("L", (cw * 16, ch * 6))
            d = ImageDraw.Draw(im)
            for n in range(95):
                d.text((n % 16 * cw + cw / 2, n // 16 * ch + 50), chr(32 + n), fill=255, font=f, anchor="ms")
        t = self.ctx.texture(im.size, 1, im.tobytes(), alignment=1)
        t.build_mipmaps()
        t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        x = self._atlas[fuente] = (t, cw / ch)
        return x

    def _texto(self, filas, txt, x, y, tam, color, alfa):
        """Adds a line of text (x, y = its bottom left corner, px)."""
        cw = self._letras(self.p("fuente"))[1]
        for i, c in enumerate(txt):
            n = ord(c)
            if 32 < n < 127:
                filas.append((x + i * tam * cw, y, tam, n, *color, alfa))
        return len(txt) * tam * cw

    # ------------------------------------------------------------------ data
    def _mide(self, ent, W, H, dt):
        """Tracks one step on a small 8-bit copy of the picture."""
        corto = int(self.p("detalle"))
        k = corto / min(W, H)
        tam = (max(int(round(W * k)), 16), max(int(round(H * k)), 16))
        fbo = self.target(size=tam, attr="_bt_mini", dtype="f1")
        fbo.use()
        self.gpu.run(self.gpu.program(COPIA_SRC), fbo, [ent], {})
        c = Ajustes()
        for a, b in (("modo", "modo"), ("umbral", "umbral"), ("niveles", "niveles"), ("tolerancia", "tolerancia"), ("memoria", "memoria"),
                     ("desenfoque", "desenfoque"), ("unir", "unir_huecos"), ("minimo", "minimo"), ("maximo", "maximo"),
                     ("cantidad", "cantidad"), ("suave", "suave"), ("confirma", "confirma"), ("persiste", "persiste"),
                     ("salto", "salto"), ("rotacion", "rotacion"), ("rastro", "rastro_t"), ("solo_mueve", "solo_mueve")):
            setattr(c, a, self.p(b))
        c.color = tuple(self.p("color_clave")[:3])
        c.maximo = max(c.maximo, c.minimo * 1.01)
        c.niveles, c.cantidad = max(int(c.niveles), 1), max(int(c.cantidad), 1)
        c.contornos = float(self.p("contorno")) > 0
        toma = self.graph.toma
        if toma is not None and toma.repite:                    # a take: what was on screen, not a new search
            d = toma.dato_entre(self)
            if d is not None:
                self._seg.poner(d[0], d[1], d[2], dt, c.rastro, self._bt_mini.height)
                return
        self._seg.paso(leer_rgb(self._bt_mini), dt, c)
        if toma is not None and not toma.repite:
            toma.dato(self, self._seg.guardar())

    @staticmethod
    def _h(*x):
        """A number 0..1 out of whole numbers (the same in every run)."""
        v = 2166136261
        for a in x:
            v = ((v ^ (int(a) & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
        v ^= v >> 15
        v = (v * 2246822519) & 0xFFFFFFFF
        return ((v ^ (v >> 13)) & 0xFFFFFF) / 16777216.0

    def _uniones(self, bs, pos, alcance, dt):
        """Pairs to join, each with a strength that eases in and out so links don't pop. Also the mesh's pieces."""
        modo = self.p("unir")
        quiere, piezas, bordes = set(), [], []
        n = len(bs)
        if n > 1 and modo in ("cercanos", "cadena", "centro"):
            P_ = np.array(pos, np.float32)
            if modo == "cercanos":
                D = np.hypot(P_[:, None, 0] - P_[None, :, 0], P_[:, None, 1] - P_[None, :, 1])
                np.fill_diagonal(D, 1e9)
                for i in range(n):
                    for j in np.argsort(D[i], kind="stable")[:max(int(self.p("vecinos")), 1)]:
                        if D[i, j] <= alcance:
                            quiere.add((min(bs[i].id, bs[j].id), max(bs[i].id, bs[j].id)))
            elif modo == "cadena":
                o = sorted(range(n), key=lambda i: bs[i].id)
                quiere |= {(bs[a].id, bs[b].id) for a, b in zip(o, o[1:]) if math.dist(pos[a], pos[b]) <= alcance}
            else:
                m = max(range(n), key=lambda i: (bs[i].alfa > 0.9, bs[i].visto > 0.5, bs[i].area))
                quiere |= {(min(bs[m].id, b.id), max(bs[m].id, b.id)) for i, b in enumerate(bs)
                           if i != m and math.dist(pos[i], pos[m]) <= alcance}
        elif n > 2 and modo in ("malla", "celdas"):
            asp = self._aspecto
            sub = cv2.Subdiv2D((-4000, -4000, 12000, 12000))
            indice = {}
            for i, (x, y) in enumerate(pos):
                q = (round(float(x) * 1000, 2), round(float(y) * 1000, 2))
                if q not in indice and -900 < q[0] < 5000 and -900 < q[1] < 2500:
                    indice[q] = i
                    sub.insert(q)
            if not indice:
                return []
            nodos, sitios = list(indice.values()), [pos[i] for i in indice.values()]
            llaves = np.array(list(indice), np.float32)
            if modo == "malla":
                if float(self.p("malla")) > 0:
                    # the frame's edge closes the mesh when it is filled (a low-poly picture has no holes)
                    for x, y in ((0, 0), (asp, 0), (0, 1), (asp, 1), (asp / 2, 0), (asp / 2, 1), (0, .5), (asp, .5)):
                        q = (round(x * 1000, 2), round(y * 1000, 2))
                        if q not in indice:
                            sub.insert(q)
                            nodos.append(-1)
                            sitios.append((x, y))
                            llaves = np.vstack([llaves, np.array([q], np.float32)])
                T = np.asarray(sub.getTriangleList(), np.float32).reshape(-1, 2)
                d = np.abs(T[:, None, 0] - llaves[None, :, 0]) + np.abs(T[:, None, 1] - llaves[None, :, 1])
                cual, bien = d.argmin(1).reshape(-1, 3), (d.min(1) < 0.2).reshape(-1, 3).all(1)
                for tr in cual[bien]:
                    v, ids = [sitios[i] for i in tr], [nodos[i] for i in tr]
                    piezas.append((v, ids))
                    for a, b in ((0, 1), (1, 2), (2, 0)):
                        if ids[a] >= 0 and ids[b] >= 0 and math.dist(v[a], v[b]) <= alcance:
                            quiere.add((min(bs[ids[a]].id, bs[ids[b]].id), max(bs[ids[a]].id, bs[ids[b]].id)))
            else:
                caras, centros = sub.getVoronoiFacetList([])
                ce = np.asarray(centros, np.float32).reshape(-1, 2)
                cual = (np.abs(ce[:, None, 0] - llaves[None, :, 0]) + np.abs(ce[:, None, 1] - llaves[None, :, 1])).argmin(1)
                for cara, i in zip(caras, cual):
                    piezas.append(((np.asarray(cara, np.float64).reshape(-1, 2) / 1000.0).tolist(), [nodos[i]]))
        for k in quiere:
            self._lazos.setdefault(k, 0.0)
        for k in list(self._lazos):
            s = self._lazos[k] + (dt / 0.15 if k in quiere else -dt / 0.15)
            if s <= 0.0 and k not in quiere:
                del self._lazos[k]
            else:
                self._lazos[k] = min(max(s, 0.0), 1.0)
        return piezas

    # ------------------------------------------------------------------ the frame
    def procesar(self):
        self.aplica_look()
        gpu, g, ctx = self.gpu, self.graph, self.ctx
        ent = self.input_tex(0) or gpu.black
        W, H = self.out_size()
        self._aspecto = W / H
        salida = self.target()
        t = float(g.t)
        dt = 0.0 if self._bt_t is None else t - self._bt_t
        if self._bt_t is None or dt < -1e-6 or dt > 1.0:
            self._seg.reiniciar()
            self._lazos, self._sitios, self._kicks, self._arriba, dt = {}, {}, 0, False, 1.0 / 60.0
        self._bt_t = t
        kick, hat, nivel = self._audio()
        if kick > 0.5 and not self._arriba:
            self._kicks += 1
        self._arriba = kick > (0.25 if self._arriba else 0.5)

        foto = self.target(size=(W, H), attr="_bt_foto", dtype="f2")
        gpu.run(gpu.program(COPIA_SRC), foto, [ent], {})
        foto_t = self._bt_foto
        foto_t.build_mipmaps()
        foto_t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        if dt > 0:
            self._mide(foto_t, W, H, dt)

        U = min(W, H) / 1080.0 * float(self.p("escala"))
        op = float(self.p("opacidad"))
        tinta = self.p("tinta")
        escenas = ["original", "mono", "oscura", "negro", "desenfoque", "negativo", "contraste", "bordes"]
        esc = self.p("escena")
        gpu.run(gpu.program(ESCENA_SRC), salida, [foto_t], {"uModo": escenas.index(esc) if esc in escenas else 0, "uK": float(self.p("escena_k")),
                                                             "uTope": 0.0})
        if self.p("ver_mascara") and self._seg.mascara is not None:
            self._pinta_mascara(salida)

        # what to draw: visible blobs with their boxes (x, y in heights; the drawing flips y at the end)
        bs = [b for b in self._seg.blobs if b.alfa > 0.0]
        paso = math.floor(t * 12.0 + 1e-4)
        sac = float(self.p("sacude")) + float(self.p("hat_sacude")) * hat
        cuadrada, margen = self.p("forma") == "cuadrada", float(self.p("margen"))
        golpe = 1.0 + 0.45 * float(self.p("kick_caja")) * kick
        cajas, pos = [], []
        for b in bs:
            w, h = b.w * (1 + margen) * golpe, b.h * (1 + margen) * golpe
            if cuadrada:
                w = h = max(w, h)
            x, y = b.x, b.y
            if sac > 0 and self._h(b.id, paso, 1) < 0.35 * sac + 0.1:
                w *= 1 + (self._h(b.id, paso, 2) - 0.4) * 1.2 * sac
                h *= 1 + (self._h(b.id, paso, 3) - 0.4) * 1.2 * sac
                x += (self._h(b.id, paso, 4) - 0.5) * 0.08 * sac
            k = 0.75 + 0.25 * min(b.alfa, 1.0) if b.perdido == 0 else 1.0          # boxes close in when they lock
            cajas.append((x, y, w * (2 - k), h * (2 - k)))
            pos.append((x, y))
        px = lambda x, y: (x * H, (1.0 - y) * H)
        col1, col2 = [float(v) for v in self.p("color")[:3]], [float(v) for v in self.p("color2")[:3]]
        cl = paletas.claves(self.p("paleta"))
        modo_c = self.p("color_modo")

        def color(b):
            if modo_c == "id":
                return paletas.muestra(cl, 0.3 + 0.7 * b.azar[1])[:3]
            if modo_c == "velocidad":
                return paletas.muestra(cl, 0.25 + 0.75 * min(b.velocidad * 1.6, 1.0))[:3]
            if modo_c == "imagen":
                m = max(max(b.color), 0.05)
                return [min((c / m) ** 1.6 * 1.05, 1.0) for c in b.color]
            return col1
        colores = [color(b) for b in bs]
        ramp = paletas.uniforms(cl)

        salida.use()
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        ctx.enable(moderngl.BLEND)
        normal = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA, moderngl.ZERO, moderngl.ONE)
        trazo = (moderngl.ONE, moderngl.ONE, moderngl.ZERO, moderngl.ONE) if tinta == "luz" else normal
        base = {"uRes": (float(W), float(H)), "uU": U, "uInversa": 1.0 if tinta == "inversa" else 0.0,
                "uNivel": float(np.log2(max(U, 1e-3)))}
        try:
            ctx.blend_func = normal
            piezas = self._uniones(bs, pos, float(self.p("alcance")) * (1.0 + float(self.p("nivel_alcance")) * (nivel * 2.0 - 0.5)), dt)
            self._capa_malla(piezas, bs, px, W, H, op, base, ramp, foto_t)
            self._capa_ventanas(bs, cajas, colores, px, W, H, op, base, ramp, foto_t, kick, t, col2)
            fondo = gpu.black
            if tinta == "inversa":
                chico = self.target(size=(max(W // 2, 1), max(H // 2, 1)), attr="_bt_fondo", dtype="f1")
                ctx.disable(moderngl.BLEND)
                gpu.run(gpu.program(COPIA_SRC), chico, [self.tex], {})
                fondo = self._bt_fondo
                fondo.build_mipmaps()
                fondo.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
                salida.use()
                ctx.enable(moderngl.BLEND)
            ctx.blend_func = trazo
            lineas, self._bloques = [], []
            self._lineas_malla(lineas, piezas, px, U, op, col1)
            self._lineas_rastro(lineas, bs, colores, px, U, op)
            self._lineas_contorno(lineas, bs, colores, px, U, op, t, H)
            marcos, letras, placas = [], [], []
            self._lineas_uniones(lineas, marcos, bs, cajas, colores, px, H, U, op, t, col2)
            self._capa_cajas(marcos, bs, cajas, colores, px, H, U, op)
            self._etiquetas(letras, placas, lineas, bs, cajas, colores, px, W, H, U, op, t, dt)
            hud = float(self.p("hud")) * op
            if hud > 0:
                self._hud(letras, lineas, marcos, bs, W, H, U, hud, t, col1, col2)
            if self._bloques:
                lineas = np.concatenate(self._bloques + ([np.asarray(lineas, np.float32)] if lineas else []))
            self._dibuja("lineas", LINEA_VS, LINEA_FS, lineas, "4f 4f 4f 4f", ("iPuntos", "iForma", "iColor", "iColor2"), base, (("uFondo", fondo),))
            self._dibuja("marcos", MARCO_VS, MARCO_FS, marcos, "4f 4f 4f", ("iCaja", "iQue", "iColor"), base, (("uFondo", fondo),))
            if placas:
                ctx.blend_func = normal
                self._dibuja("placas", VENTANA_VS, VENTANA_FS, placas, "4f 4f 4f 4f", ("iCaja", "iOrigen", "iQue", "iColor"),
                             dict(base, uFuerza=1.0), (("uTex", foto_t), ("uOtro", gpu.black)))
            tex, cw = self._letras(self.p("fuente"))
            if tinta != "luz" and letras:                       # a soft shadow: reads over anything
                d = max(1.2 * U, 0.8)
                sombra = [(f[0] + dx * d, f[1] + dy * d, f[2], f[3], 0, 0, 0, -0.55 * f[7]) for f in letras if f[4] + f[5] + f[6] > 0.6
                          for dx, dy in ((1, -1), (-1, -1), (0, 1))]
                letras = sombra + letras
            self._dibuja("letras", LETRA_VS, LETRA_FS, letras, "4f 4f", ("iSitio", "iColor"), dict(base, uCelda=(cw, 1.0)), (("uLetras", tex), ("uFondo", fondo)))
        finally:
            ctx.disable(moderngl.BLEND)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    # ------------------------------------------------------------------ layers
    def _capa_malla(self, piezas, bs, px, W, H, op, base, ramp, foto):
        k = float(self.p("malla")) * op
        if k <= 0 or not piezas:
            return
        v = []
        for puntos, ids in piezas:
            q = [px(*p) for p in puntos]
            if len(ids) == 1:                                      # a cell: a fan around its blob
                b = bs[ids[0]]
                c, a, z = px(b.x, b.y), k * b.alfa, b.azar[0]
                tri = [(c, q[i], q[(i + 1) % len(q)]) for i in range(len(q))]
            else:
                c = (sum(p[0] for p in q) / 3, sum(p[1] for p in q) / 3)
                a = k
                z = (sum(bs[i].azar[0] if i >= 0 else 0.5 for i in ids)) / 3
                tri = [q]
            uv = (min(max(c[0] / W, 0.0), 1.0), min(max(c[1] / H, 0.0), 1.0))
            for tr in tri:
                for p in tr:
                    v.append((*p, *uv, z, 0, 0, a))
        u = dict(base, uPal=float(self.p("malla_pal")), **ramp)
        self._dibuja("malla", MALLA_VS, MALLA_FS, v, "4f 4f", ("iV", "iC"), self._recorta("malla", u), (("uTex", foto),), modo=moderngl.TRIANGLES)

    def _recorta(self, clave, u):
        """Ramp arrays cut to what the compiler kept (known once the program exists)."""
        p = self._progs.get(clave)
        if p is None:
            fuentes = {"malla": (MALLA_VS, MALLA_FS), "ventanas": (VENTANA_VS, VENTANA_FS)}[clave]
            p = self._progs[clave] = self.ctx.program(vertex_shader=fuentes[0], fragment_shader=fuentes[1])
        for k in ("uRPos", "uRCol"):
            if k in p and k in u:
                u[k] = u[k][:p[k].array_length]
        return u

    def _capa_ventanas(self, bs, cajas, colores, px, W, H, op, base, ramp, foto, kick, t, col2):
        que = self.p("dentro")
        n = DENTRO.index(que) if que in DENTRO else 0
        cuantos = min(float(self.p("cuantos")) + float(self.p("kick_dentro")) * kick, 1.0)
        bar = float(self.p("baraja"))
        ronda = math.floor(t * bar + 1e-4) if bar > 0 else 0
        if float(self.p("kick_dentro")) > 0:
            ronda += self._kicks * 7919
        relleno = float(self.p("relleno"))
        destello = min(float(self.p("destello")) + float(self.p("kick_destello")) * kick, 1.0)
        zoom = max(float(self.p("zoom")), 0.05)
        redonda = 1.0 if self.p("caja") in ("circulo", "mira") else 0.0
        otro, filas = None, []
        for i in sorted(range(len(bs)), key=lambda i: -cajas[i][2] * cajas[i][3]):         # small windows over big ones
            b, (x, y, w, h) = bs[i], cajas[i]
            c = px(x, y)
            m = (w * H * 0.5, h * H * 0.5)
            if redonda:
                m = (max(m),) * 2
            z = self._h(b.id, ronda, 11) if (bar > 0 or ronda) else b.azar[2]
            a = b.alfa * op
            tipo = n
            if n and z < cuantos:
                if que == "mezcla":
                    tipo = MEZCLA[int(self._h(b.id, ronda, 23) * len(MEZCLA)) % len(MEZCLA)]
                uvc, uvm = (c[0] / W, c[1] / H), (m[0] / W, m[1] / H)
                org = (*uvc, uvm[0] / zoom, uvm[1] / zoom)
                if tipo == 8 and len(bs) > 1:                                          # the picture of another blob, fitted
                    j = int(self._h(b.id, ronda, 31) * (len(bs) - 1))
                    j += j >= i
                    ox, oy, ow, oh = cajas[j]
                    k = min(ow / max(w, 1e-4), oh / max(h, 1e-4))
                    oc = px(ox, oy)
                    org = (oc[0] / W, oc[1] / H, uvm[0] * k, uvm[1] * k)
                if tipo == 11 and otro is None:
                    otro = VideoSynth._segundo(self) or gpu_negro(self)
                filas.append((*c, *m, *org, tipo, a, b.azar[3], redonda, *colores[i], 1.0))
            if relleno > 0:
                filas.append((*c, *m, 0, 0, 0, 0, 20, a * relleno, 0, redonda, *colores[i], 1.0))
            if destello > 0 and self._h(b.id, math.floor(t * 14.0 + 1e-4), 41) < destello * 0.6:
                filas.append((*c, *m, 0, 0, 0, 0, 20, a * 0.85, 0, redonda, *(col2 if self._h(b.id, ronda, 5) < 0.7 else (1, 1, 1)), 1.0))
        if not filas:
            return
        if otro is not None:                                    # cooking another node may have changed the target
            getattr(self, "tex_fbo").use()
            self.ctx.enable(moderngl.BLEND)
        u = self._recorta("ventanas", dict(base, uFuerza=max(float(self.p("fuerza")), 0.05), **ramp))
        self._dibuja("ventanas", VENTANA_VS, VENTANA_FS, filas, "4f 4f 4f 4f", ("iCaja", "iOrigen", "iQue", "iColor"), u,
                     (("uTex", foto), ("uOtro", otro or self.gpu.black)))

    def _capa_cajas(self, marcos, bs, cajas, colores, px, H, U, op):
        e = CAJAS.index(self.p("caja")) if self.p("caja") in CAJAS else 0
        if not e:
            return
        g, esq = float(self.p("grosor")) * U, float(self.p("esquina"))
        for b, (x, y, w, h), c in zip(bs, cajas, colores):
            m = (w * H * 0.5, h * H * 0.5)
            marcos.append((*px(x, y), *m, e, g, min(m) * 2 * esq, 0, *c, b.alfa * op))

    def _segmento(self, lineas, a, b, g, c, a1, a2=None, raya=0.0, fase=0.0, llena=0.5):
        lineas.append((*a, *b, g, raya, fase, llena, *c, a1, *c, a1 if a2 is None else a2))

    def _lineas_malla(self, lineas, piezas, px, U, op, col):
        if self.p("unir") != "celdas" or not piezas:
            return
        g, a = float(self.p("unir_grosor")) * U, float(self.p("unir_alfa")) * op
        vistos = set()
        for puntos, _ in piezas:
            for i in range(len(puntos)):
                p, q = puntos[i], puntos[(i + 1) % len(puntos)]
                k = tuple(sorted(((round(p[0], 3), round(p[1], 3)), (round(q[0], 3), round(q[1], 3)))))
                if k in vistos or k[0] == k[1]:
                    continue
                vistos.add(k)
                self._segmento(lineas, px(*p), px(*q), g, col, a)

    def _lineas_rastro(self, lineas, bs, colores, px, U, op):
        k = float(self.p("rastro")) * op
        if k <= 0:
            return
        g, est, T = float(self.p("rastro_grosor")) * U, self.p("rastro_estilo"), max(float(self.p("rastro_t")), 0.05)
        ahora = self._seg.t
        for b, c in zip(bs, colores):
            r = b.rastro
            if len(r) < 3:
                continue
            q = np.array([(x, y) for _, x, y in r], np.float32)                 # the path, softened
            if len(q) >= 5:
                q[1:-1] = (q[:-2] + q[1:-1] * 2 + q[2:]) / 4
            edad = [max(1.0 - (ahora - e[0]) / T, 0.0) for e in r]
            a = b.alfa * k
            if est == "linea":
                for i in range(len(q) - 1):
                    p0, p1 = px(*q[i]), px(*q[i + 1])
                    if math.dist(p0, p1) > 0.05:
                        self._segmento(lineas, p0, p1, g * (0.25 + 0.75 * edad[i + 1]), c, a * edad[i] ** 1.4, a * edad[i + 1] ** 1.4)
            else:
                ult = None
                for i in range(len(q) - 1, -1, -1):                              # marks at even distances
                    p0 = px(*q[i])
                    if ult is not None and math.dist(p0, ult) < (14 if est == "puntos" else 34) * U:
                        continue
                    ult = p0
                    if est == "puntos":
                        r0 = g * (0.5 + edad[i])
                        self._segmento(lineas, (p0[0] - r0 / 2, p0[1]), (p0[0] + r0 / 2, p0[1]), r0, c, a * edad[i])
                    elif i < len(q) - 1:
                        s = 0.35 + 0.65 * edad[i]
                        mx, my = b.w * s * 0.5 * px(1, 0)[0], b.h * s * 0.5 * px(1, 0)[0]
                        e = [(p0[0] - mx, p0[1] - my), (p0[0] + mx, p0[1] - my), (p0[0] + mx, p0[1] + my), (p0[0] - mx, p0[1] + my)]
                        for j in range(4):
                            self._segmento(lineas, e[j], e[(j + 1) % 4], g * 0.45, c, a * edad[i] ** 1.5 * 0.7)

    def _lineas_contorno(self, lineas, bs, colores, px, U, op, t, H):
        k = float(self.p("contorno")) * op
        if k <= 0:
            return
        n, paso, vel = int(self.p("ecos")), float(self.p("ecos_paso")), float(self.p("ecos_vel"))
        g = max(float(self.p("grosor")), 0.5) * U
        alto = self._bt_mini.height
        fase = (t * vel) % 1.0 if n > 1 else 0.0
        for b, c in zip(bs, colores):
            if b.contorno is None or len(b.contorno) < 5:
                continue
            q = b.contorno.reshape(-1, 2).astype(np.float32)
            d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.vstack([q, q[:1]]), axis=0).T))])
            m = int(min(max(d[-1] / 3.5, 12), 220))
            s = np.linspace(0, d[-1], m, endpoint=False)
            cer = np.vstack([q, q[:1]])
            q = np.stack([np.interp(s, d, cer[:, i]) for i in (0, 1)], 1)
            for _ in range(3):                                                 # round: a contour of pixels looks cheap
                q = (np.roll(q, 1, 0) + 2 * q + np.roll(q, -1, 0)) / 4
            q = (q + 0.5) / alto + np.array([b.x - b.mx, b.y - b.my], np.float32)
            ce = q.mean(axis=0)
            rel = q - ce
            lar = np.maximum(np.hypot(rel[:, 0], rel[:, 1]), 1e-4)[:, None]
            tam = float(np.sqrt(b.w * b.h))
            for e in range(n):
                f = e + (fase if e or vel < 0 else 0.0)
                a = b.alfa * k * (1.0 if e == 0 else max(1.0 - f / n, 0.0) ** 1.3 * 0.8)
                z = q + rel / lar * (f * paso * (0.35 * tam + 0.05))
                z = np.stack([z[:, 0] * H, (1.0 - z[:, 1]) * H], 1)
                fila = np.empty((len(z), 16), np.float32)
                fila[:, :2], fila[:, 2:4] = z, np.roll(z, -1, 0)
                fila[:, 4:] = (g * (1.0 if e == 0 else 0.7), 0, 0, 0.5, *c, a, *c, a)
                self._bloques.append(fila)

    @staticmethod
    def _borde(c, m, hacia):
        """Where a line from the box's centre to `hacia` leaves the box."""
        dx, dy = hacia[0] - c[0], hacia[1] - c[1]
        k = min(m[0] / max(abs(dx), 1e-6), m[1] / max(abs(dy), 1e-6))
        return None if k >= 1.0 else (c[0] + dx * k, c[1] + dy * k)

    def _lineas_uniones(self, lineas, marcos, bs, cajas, colores, px, H, U, op, t, col2):
        if not self._lazos or self.p("unir") == "celdas":
            return
        idx = {b.id: i for i, b in enumerate(bs)}
        g, alfa, est = float(self.p("unir_grosor")) * U, float(self.p("unir_alfa")) * op, self.p("unir_estilo")
        alcance = max(float(self.p("alcance")), 0.01)
        abierta = self.p("caja") in ("ninguna", "punto", "cruz")
        paq = float(self.p("paquetes"))
        for (i1, i2), fuerza in self._lazos.items():
            i, j = idx.get(i1), idx.get(i2)
            if i is None or j is None:
                continue
            a, b = px(*cajas[i][:2]), px(*cajas[j][:2])
            d = math.dist(a, b) / H
            al = alfa * fuerza * min(bs[i].alfa, bs[j].alfa) * (max(1.0 - d / (alcance * 1.15), 0.0) ** 0.6 if self.p("unir") != "centro" else 1.0)
            if al <= 0.004:
                continue
            if not abierta:                                        # from box to box, not through them
                ma = (cajas[i][2] * H / 2, cajas[i][3] * H / 2)
                mb = (cajas[j][2] * H / 2, cajas[j][3] * H / 2)
                pa, pb = self._borde(a, ma, b), self._borde(b, mb, a)
                if pa is None or pb is None or (pb[0] - pa[0]) * (b[0] - a[0]) + (pb[1] - pa[1]) * (b[1] - a[1]) <= 0:
                    continue                                       # one inside the other
                a, b = pa, pb
            if est == "curva":
                dx, dy = b[0] - a[0], b[1] - a[1]
                k = 0.22 if (i1 + i2) % 2 else -0.22
                c = ((a[0] + b[0]) / 2 - dy * k, (a[1] + b[1]) / 2 + dx * k)
                n = 18
                camino = [((1 - s) ** 2 * a[0] + 2 * s * (1 - s) * c[0] + s * s * b[0],
                           (1 - s) ** 2 * a[1] + 2 * s * (1 - s) * c[1] + s * s * b[1]) for s in (x / n for x in range(n + 1))]
            elif est == "codo":
                camino = [a, ((a[0] + b[0]) / 2, a[1]), ((a[0] + b[0]) / 2, b[1]), b]
            else:
                camino = [a, b]
            c1, c2 = colores[i], colores[j]
            raya, llena = {"guiones": (14 * U, 0.55), "puntos": (7 * U, 0.3)}.get(est, (0.0, 0.5))
            largos = [math.dist(p, q) for p, q in zip(camino, camino[1:])]
            tot, ac = max(sum(largos), 1e-3), 0.0
            for p, q, l in zip(camino, camino[1:], largos):
                k0, k1 = ac / tot, (ac + l) / tot
                m0 = [x + (y - x) * k0 for x, y in zip(c1, c2)]
                m1 = [x + (y - x) * k1 for x, y in zip(c1, c2)]
                lineas.append((*p, *q, g * (1.6 if est == "puntos" else 1.0), raya, ac - t * 40 * U, llena, *m0, al, *m1, al))
                ac += l
            if paq > 0 and self._h(i1, i2, 77) < paq:
                s = (t * (0.35 + 0.5 * self._h(i1, i2, 78)) + self._h(i1, i2, 79)) % 1.0 * tot
                for p, q, l in zip(camino, camino[1:], largos):
                    if s <= l:
                        k = s / max(l, 1e-3)
                        marcos.append((p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k, 1, 1, CAJAS.index("punto"),
                                       max(g * 1.4, 1.5 * U), 0, 0, *col2, min(al * 1.8, 1.0)))
                        break
                    s -= l

    def _que_dice(self, b, W, H, t):
        """The lines of a blob's label."""
        e = self.p("etiqueta")
        x, y = b.x * H, b.y * H
        k = 1080.0 / min(W, H)                                 # the same numbers in the preview and in a 4K export
        coords = f"{x * k:.0f}, {y * k:.0f}"
        if e == "id":
            return [f"{b.id:03d}"]
        if e == "coords":
            return [coords]
        if e == "tamano":
            return [f"{b.w * H * k:.0f} x {b.h * H * k:.0f}"]
        if e == "datos":
            return [f"ID {b.id:03d}", f"X {x * k:4.0f}  Y {y * k:4.0f}", f"W {b.w * H * k:4.0f}  H {b.h * H * k:4.0f}",
                    f"V {b.velocidad * 100:4.0f}  {b.conf * 100:3.0f}%"]
        if e == "hex":
            return ["#" + "".join(f"{int(min(max(c, 0), 1) * 255):02X}" for c in b.color)]
        if e == "confianza":
            return [f"{b.conf * 100:.1f}%"]
        if e == "tiempo":
            return [f"{b.edad:05.2f}s"]
        if e == "codigo":
            s = math.floor(t * 9.0 + 1e-4) if b.edad < 0.5 or self._h(b.id, math.floor(t * 2.0), 3) < 0.25 else 0
            return ["".join("0123456789ABCDEF"[int(self._h(b.id, s, i) * 16)] for i in range(6 + b.id % 3))]
        if e == "palabra":
            pal = [w.strip() for w in str(self.p("palabras") or "").split(",") if w.strip()] or ["TARGET"]
            return [pal[b.id % len(pal)], f"{b.id:03d} / {b.conf * 100:.0f}%"]
        return []

    def _etiquetas(self, letras, placas, lineas, bs, cajas, colores, px, W, H, U, op, t, dt):
        if self.p("etiqueta") == "no":
            return
        tam, sitio = float(self.p("letra")) * U, self.p("letra_sitio")
        cw, placa, tecl = self._letras(self.p("fuente"))[1], bool(self.p("placa")), float(self.p("teclear"))
        alto = tam * 1.16
        ocupado, vivos = [], {b.id for b in bs}
        for i in [i for i in self._sitios if i not in vivos]:
            del self._sitios[i]
        dt = max(dt, 1e-3)
        for b, (x, y, w, h), c in sorted(zip(bs, cajas, colores), key=lambda z: z[0].id):
            txt = self._que_dice(b, W, H, t)
            entero = txt
            if tecl > 0:
                n, corte = int(b.edad * 45.0 / max(tecl, 0.05) * 0.6) - 2, []
                for s in txt:
                    corte.append(s[:max(n, 0)])
                    n -= len(s)
                txt = corte
            ancho = max((len(s) for s in txt), default=0) * tam * cw
            if ancho <= 0:
                continue
            cx, cy = px(x, y)
            mx, my = w * H / 2, h * H / 2
            total = alto * len(txt)
            if self.p("caja") in ("circulo", "mira"):
                mx = my = max(mx, my)
            lleno = max((len(q) for q in entero), default=0) * tam * cw          # room for the whole text, typed or not
            e = 5 * U
            arriba, abajo = (cx - mx, cy + my + total + 4 * U), (cx - mx, cy - my - 4 * U)
            derecha, izquierda = (cx + mx + 7 * U, cy + my), (cx - mx - 7 * U - lleno, cy + my)
            dentro = (cx - mx + e, cy + my - e)
            op_s = {"dentro": [dentro, arriba, abajo], "derecha": [derecha, izquierda, arriba, abajo]}.get(sitio, [arriba, abajo, dentro, derecha])
            if sitio == "llamada":
                op_s = []
                for lado in ((1, -1) if cx < W * 0.62 else (-1, 1)):
                    for alt in (1, 2.4, -1):
                        q = (cx + lado * (mx + 34 * U * abs(alt)), cy + (my + 34 * U * abs(alt)) * (1 if alt > 0 else -1))
                        op_s.append((q[0] + 4 * U if lado > 0 else q[0] - lleno - 4 * U, q[1] + total + 3 * U, q, lado))
            # labels keep the place they had; the rest look for a free one, and one with no room fades out
            mem = self._sitios.setdefault(b.id, [0, 0.0])
            orden = [mem[0]] + [i for i in range(len(op_s)) if i != mem[0]]
            libre = None
            for i in orden:
                if i >= len(op_s):
                    continue
                x0, y1 = op_s[i][:2]
                if x0 < 2 * U or x0 + lleno > W - 2 * U or y1 > H - 2 * U or y1 - total < 2 * U:
                    continue
                r = (x0 - 3 * U, y1 - total - 2 * U, x0 + lleno + 3 * U, y1 + 2 * U)
                if all(r[2] <= o[0] or r[0] >= o[2] or r[3] <= o[1] or r[1] >= o[3] for o in ocupado):
                    libre = i
                    break
            if libre is not None:
                if libre != mem[0]:
                    mem[0], mem[1] = libre, 0.0
                mem[1] = min(mem[1] + dt / 0.12, 1.0)
                ocupado.append(r)
            else:
                mem[1] = 0.0
            if mem[1] <= 0.0:
                continue
            x0, y1 = op_s[mem[0]][:2]
            if sitio == "llamada":                                 # a leader line out of the corner, and a shelf under the text
                q, lado = op_s[mem[0]][2:]
                k = b.alfa * op * mem[1]
                self._segmento(lineas, (cx + lado * mx, cy + (my if q[1] > cy else -my)), q, 1.6 * U, c, k)
                self._segmento(lineas, q, (q[0] + lado * (ancho + 8 * U), q[1]), 1.6 * U, c, k)
            a, col = b.alfa * op * mem[1], c
            if placa:
                if self.p("tinta") == "inversa":
                    c = (1.0, 1.0, 1.0)
                placas.append((x0 + ancho / 2, y1 - total / 2, ancho / 2 + 4 * U, total / 2 + 1.5 * U, 0, 0, 0, 0, 20, a, 0, 0, *c, 1.0))
                col = (0.0, 0.0, 0.0) if 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2] > 0.4 else (1.0, 1.0, 1.0)
            for i, s in enumerate(txt):
                self._texto(letras, s, x0, y1 - alto * (i + 1) + (alto - tam) / 2, tam, col, a * (1.0 if i == 0 or not len(txt) > 2 else 0.8))

    def _hud(self, letras, lineas, marcos, bs, W, H, U, a, t, c, c2):
        """The frame of a recording: corners, clock, counters and a small graph of what is being followed."""
        m, s = 28 * U, 13 * U
        marcos.append((W / 2, H / 2, W / 2 - m, H / 2 - m, 2, 1.6 * U, 46 * U, 0, *c, a * 0.8))
        marcos.append((W / 2, H / 2, 1, 1, 10, 1.4 * U, 0, 0, *c, a * 0.5))
        x, y = m + 14 * U, H - m - 14 * U - s
        modo = dict(zip(MODOS, ["MOTION", "BRIGHT", "DARK", "DETAIL", "COLOUR", "EDGES", "POINTS"])).get(self.p("modo"), "")
        self._texto(letras, f"TRACK {len(bs):03d}/{int(self.p('cantidad')):03d}", x, y, s, c, a)
        self._texto(letras, modo, x, y - s * 1.3, s, c, a * 0.7)
        q = max(t, 0.0)
        reloj = f"{int(q // 3600):02d}:{int(q // 60) % 60:02d}:{int(q) % 60:02d}:{int(q % 1 * 30):02d}"
        cw = self._letras(self.p("fuente"))[1]
        xr = W - m - 14 * U - len(reloj) * s * cw
        self._texto(letras, reloj, xr, y, s, c, a)
        if q % 1.0 < 0.6:
            marcos.append((xr - 14 * U, y + s * 0.5, 1, 1, 9, 3.4 * U, 0, 0, *c2, a))
        if bs:
            r = max(bs, key=lambda b: b.velocidad)
            self._texto(letras, f"LOCK {r.id:03d}  V {r.velocidad * 100:03.0f}", x, m + 14 * U, s, c, a)
            for i, b in enumerate(sorted(bs, key=lambda b: b.id)[-28:]):
                x0 = W - m - 14 * U - i * 6 * U
                alto = (3 + 60 * min(math.sqrt(b.area), 0.6) / 0.6) * U
                self._segmento(lineas, (x0, m + 14 * U), (x0, m + 14 * U + alto), 3 * U, c2 if b is r else c, a * b.alfa * 0.9)

    def _pinta_mascara(self, fbo):
        m = (self._seg.mascara[::-1] * 255).astype(np.uint8)
        t = getattr(self, "_masc_t", None)
        if t is None or t.size != (m.shape[1], m.shape[0]):
            if t is not None:
                self.gpu.idle()
                t.release()
            t = self._masc_t = self.ctx.texture((m.shape[1], m.shape[0]), 1, dtype="f1", alignment=1)
            t.swizzle = "RRR1"
        t.write(np.ascontiguousarray(m).tobytes())
        self.gpu.run(self.gpu.program(COPIA_SRC), fbo, [t], {})

    def release(self):
        for buf, vao in self._bufs.values():
            vao.release()
            buf.release()
        for t, _ in self._atlas.values():
            t.release()
        for p in self._progs.values():
            p.release()
        self._bufs, self._atlas, self._progs = {}, {}, {}
        super().release()


def gpu_negro(nodo):
    return nodo.gpu.black
