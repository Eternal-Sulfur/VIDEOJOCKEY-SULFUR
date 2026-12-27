"""SULFUR - fx.modular: scan-processor lines (Rutt/Etra + video FM), the look of an analog modular video synth.

The owner's references (Decaying Sun's TouchDesigner "Frequency Modulation" work and similar pieces): a picture
redrawn as hundreds of thin glowing beams. Each beam is a scan line of the picture bent by its brightness
(the Rutt/Etra scan processor's displacement: bright parts bulge the line sideways), with a fast oscillator
riding on it whose phase is also pushed by the brightness (frequency modulation: zig-zags that tighten and bend
over bright areas). Where beams bunch together on the edges they pile up into white-hot electric contours; dark
parts fade to black, so the subject floats in the dark. Color is a single phosphor tint with a white core, plus
bloom, a little RGB aberration and grain, like a CRT filmed with a camera.

How it is drawn (the way the GPU emulations of the Rutt/Etra do it, e.g. vade's v002 and "livecoding scanlines on
the GPU"): real geometry, not a pixel shader. Every beam is a strip of quads generated from gl_VertexID (no vertex
buffers), each quad between two samples of the line, widened along the line's normal by the beam width, with a
gaussian profile across it, added together in a float buffer (so piling beams burn instead of clipping). Then:
Trails (max feedback), bloom (half -> quarter -> eighth size) and a final pass with a hue-preserving tone map that
rolls the brightest beams into white, aberration along the bending axis, raster and grain.
"""
import math
import struct

import moderngl

from ...engine.core import P, register
from ...engine.gpu import look_at, mat_bytes, perspective
from ...engine.neuronal import GLSL_COMUN
from ._base import FXBase

MOD_SRC = """uniform float uSuave, uRelleno; uniform int uMasc, uProf, uCampo; out vec4 fragColor;
float lum(vec2 uv){ vec4 c = texture(sTD2DInputs[0], uv); return sf_luma(clamp(c.a > 1e-5 ? c.rgb/c.a : c.rgb, 0.0, 2.0)); }
float masc(vec2 uv){ return uMasc == 1 ? texture(sTD2DInputs[1], uv).r : 1.0; }
float prof(vec2 uv){ return texture(sTD2DInputs[2], uv).r; }
void main(){
 vec2 px = 1.0/uTDOutputInfo.res.zw;
 vec2 uv = vUV.st;
 // brightness (how bright each beam is): nearly sharp, so eyes, brows and lips read
 float m = 0.0;
 for(int i = 0; i < 6; i++){
   float a = float(i)*1.0472;
   m += lum(uv + vec2(cos(a), sin(a))*1.2*px);
 }
 m = (m/6.0 + lum(uv))*0.5;
 float k = masc(uv);
 // shape (what bends the beams): soft, blurred by Smooth, so the beams bend smoothly and hug the silhouette
 float sh = 0.0, kb = 0.0, nb = 0.0;
 for(int i = 0; i < 16; i++){
   float a = float(i)*2.39996;
   vec2 o = vec2(cos(a), sin(a))*sqrt((float(i) + 0.5)/16.0);
   vec2 q = uv + o*uSuave*px;
   float kq = masc(q);
   sh += (uProf == 1 ? prof(q) : lum(q))*kq;
   kb += kq;
   if(uProf == 1) nb += prof(uv + o*28.0*px);
 }
 sh /= 16.0; kb /= 16.0; nb /= 16.0;
 float forma = sh;
 float sujeto = k;
 if(uProf == 1){
   float n = prof(uv);
   forma = sh + (n - nb)*1.2*k;                      // plus the face's own relief (nose, cheeks, chin)
   if(uMasc == 0) sujeto = smoothstep(0.15, 0.45, n);
 }
 m *= k;
 if(uCampo == 1){                                    // Field: raw brightness, and the subject for Fill and the mean
   float suj = (uMasc == 1 || uProf == 1) ? sujeto : 1.0;
   fragColor = vec4(m, suj, m*suj, forma);
   return;
 }
 // Fill: dark parts of the subject (black hair, shadows) still get dim beams, so the whole shape is drawn
 if(uMasc == 1 || uProf == 1) m = max(m, uRelleno*sujeto);
 float hay = step(0.03, m);
 fragColor = vec4(m, hay, m*hay, forma);             // g, b: the subject's mean brightness (mipmaps); a: shape
}"""

HAZ_VS = "#version 330\n" + GLSL_COMUN + """
uniform sampler2D uMod, uImg;
uniform vec2 uRes;
uniform mat4 uMVP;
uniform int uVertical, uSeg, uFilas, uColor, uProf;
uniform float uDesp, uFM, uFMRate, uFMProf, uFase, uCorr, uT, uMedio, uCorte, uInt, uSuelo, uAuto, uFlujo, uDoblar,
  uAtrae, uFondoL;
uniform vec3 uTinte;
out float vLado;
out float vMedio;
out vec3 vCol;
out float vLargo;
flat out float vId;
float gId;

float media_sujeto(){                                // mean brightness of what is lit (top mipmap)
 vec4 c = textureLod(uMod, vec2(0.5), 20.0);
 return c.g > 1e-4 ? c.b/c.g : 0.5;
}

// beam `fila` at `t` (0..1 along it): its point on the relief (world units: the picture spans x in
// [-aspect, aspect], y in [-1, 1]; brightness or depth lifts it towards the camera, like the Rutt/Etra's
// z-extrude), its brightness m and its uv
vec3 punto(float fila, float t, out float m, out vec2 uv){
 float asp = uRes.x/uRes.y;
 // Flow: the beams travel across the picture (one more beam than Lines, so one enters as another leaves);
 // `id` is the beam's own number, so its noise and ripple go with it instead of jumping when it wraps
 float fl = fract(uFlujo);
 float b = (fila - 0.5 + fl)/float(uFilas);
 float id = fila - floor(uFlujo);
 uv = uVertical == 1 ? vec2(b, t) : vec2(t, b);
 float paso = 2.0/float(uFilas)*(uVertical == 1 ? asp : 1.0);    // world units between beams
 float largo = (uVertical == 1 ? 2.0 : 2.0*asp);
 float a = t*largo/paso;                             // position along the beam, in beam spacings
 vec2 eje = uVertical == 1 ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
 float forma0 = textureLod(uMod, uv, 1.0).a;
 // Pull: beams are drawn towards the subject from both sides (along the slope of its soft shape, taken at two
 // wide scales of the modulator's mipmaps), so the lines curve in from far away and gather into it
 vec2 e1 = eje*8.0/vec2(textureSize(uMod, 0)), e2 = eje*24.0/vec2(textureSize(uMod, 0));
 float p1 = (textureLod(uMod, uv + e1, 3.0).a - textureLod(uMod, uv - e1, 3.0).a)/(2.0*dot(e1, eje));
 float p2 = (textureLod(uMod, uv + e2, 5.0).a - textureLod(uMod, uv - e2, 5.0).a)/(2.0*dot(e2, eje));
 float pend = (0.6*p1 + 0.4*p2)/float(uFilas);
 float lado = (pend*uAtrae*6.0 + forma0*uDoblar)*paso;          // Pull + Bend, in world units
 // a beam lights up where it IS, not where it started: lines pulled into the subject take its light, so the
 // subject is drawn by the lines that came in
 vec2 uvd = uv + eje*lado/(uVertical == 1 ? 2.0*asp : 2.0);
 vec4 c = textureLod(uMod, uvd, 0.0);
 m = mix(c.r, clamp(c.r*0.6/max(media_sujeto(), 0.05), 0.0, 1.6), uAuto);   // Auto Level
 float forma = uProf == 1 ? c.a : m;
 float sobre = smoothstep(0.04, 0.5, m);             // on the subject (the zig-zag and jitter live there only)
 float lam = 1.25/max(uFMRate, 0.05);                // the oscillator's wavelength, in beam spacings
 float fm = sin(6.2831853*(a/lam) + forma*uFMProf*6.2831853 - uFase)*sobre;
 fm += sin(6.2831853*(a/(lam*0.23)) - uFase*1.7 + id*2.1)*0.12*smoothstep(0.1, 0.8, m);   // fine ripple
 float n = (h21(vec2(floor(a*3.0), id + floor(uT*24.0)*131.0)) - 0.5)*0.6 + sin(a*0.3 + id*1.7 + uT*9.0)*0.4;
 lado += (fm*uFM + n*uCorr*0.35*(0.15 + 0.85*sobre))*paso;
 gId = id;
 uv = uvd;
 vec2 xy = (uv - 0.5)*vec2(2.0*asp, 2.0);
 return vec3(xy, forma*uDesp*0.25);
}

vec4 proyectar(vec3 p){ return uMVP*vec4(p, 1.0); }

void main(){
 int id = gl_VertexID;
 int quad = id/6, esq = id - quad*6;
 int fila = quad/uSeg, seg = quad - fila*uSeg;
 // two triangles per segment: (0,-1) (1,-1) (0,+1) / (0,+1) (1,-1) (1,+1)
 int k = (esq == 1 || esq == 4 || esq == 5) ? 1 : 0;
 float lado = (esq == 2 || esq == 3 || esq == 5) ? 1.0 : -1.0;
 float t = float(seg + k)/float(uSeg);
 float dt = 1.0/float(uSeg);
 float m, m2; vec2 uv, uv2;
 vec4 cp = proyectar(punto(float(fila), t, m, uv));
 vec4 cq = proyectar(punto(float(fila), t + (k == 1 ? -dt : dt), m2, uv2));
 vec2 sp = (cp.xy/max(cp.w, 1e-4)*0.5 + 0.5)*uRes;   // on screen, in pixels
 vec2 sq = (cq.xy/max(cq.w, 1e-4)*0.5 + 0.5)*uRes;
 vec2 tg = (k == 1 ? sp - sq : sq - sp);
 vec2 nrm = normalize(vec2(-tg.y, tg.x) + 1e-6);
 float ext = uMedio + 1.5;                           // half width plus a margin for the soft edge
 vec2 s2 = sp + nrm*lado*ext;
 vLado = lado*ext;
 vMedio = uMedio;
 float vis = smoothstep(uCorte, uCorte + 0.12, m);   // Black Cut: dark parts fade to black
 float e = (uSuelo + (1.0 - uSuelo)*pow(clamp(m, 0.0, 1.5), 1.4))*vis*uInt;
 // a CRT beam that sweeps a longer path in the same time leaves less light (steep jumps stay softer)
 float paso_px = (uVertical == 1 ? uRes.y : uRes.x)*dt;
 e *= clamp(1.6*paso_px/max(length(tg), 1e-3), 0.35, 1.0);
 vec3 c = uTinte;
 if(uColor == 1){
   vec3 img = textureLod(uImg, uv, 0.0).rgb;
   c = img/max(max(img.r, max(img.g, img.b)), 0.1);
 }
 // Backdrop: the beams keep running dimly through the dark, so they visibly come in and take the shape
 e = max(e, uFondoL*1.2);
 vCol = c*e*step(0.0, cp.w);
 vLargo = t*(uVertical == 1 ? uRes.y : uRes.x);
 vId = gId;
 gl_Position = vec4((s2/uRes*2.0 - 1.0)*cp.w, cp.z, cp.w);
}"""

HAZ_FS = """#version 330
in float vLado;
in float vMedio;
in vec3 vCol;
in float vLargo;
flat in float vId;
uniform float uPuntos, uT;
out vec4 fragColor;
uint _pcg(uint v){ uint s = v*747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s)*277803737u;
                   return (w >> 22u) ^ w; }
float hh(vec2 p){ uvec2 q = floatBitsToUint(p); return float(_pcg(q.x ^ _pcg(q.y + 0x9E3779B9u)))/4294967295.0; }
void main(){
 float s = max(vMedio, 0.55);                        // thinner than a pixel: keep the width, lower the energy
 float k = vLado/s;
 float a = exp(-k*k*1.8)*min(1.0, vMedio/0.55);
 vec3 c = vCol;
 if(uPuntos > 0.0){
   // Dither: the beam breaks into dots (a sample every 3 px), each one a little off in color, like a
   // digitized analog signal; they shimmer frame to frame
   float celda = floor(vLargo/3.0);
   float d = abs(fract(vLargo/3.0) - 0.5);
   a *= mix(1.0, smoothstep(0.5, 0.15, d)*1.6, uPuntos);
   float r = hh(vec2(celda, vId + floor(uT*20.0)*7.0));
   vec3 tono = r < 0.33 ? vec3(1.3, 0.5, 0.6) : (r < 0.66 ? vec3(0.5, 1.3, 0.7) : vec3(0.6, 0.6, 1.4));
   c *= mix(vec3(1.0), tono, uPuntos*0.7);
 }
 fragColor = vec4(c*a, a);
}"""

# ---- Draw = Field (default): the lines are the level lines of one phase field, drawn by a pixel shader -------------
# Line halftone + density warp: phi(x, y) = Lines x C(x)/C(1), where C is the running sum along the row of a weight
# 1 + Gather x (soft brightness of the subject). Lines sit at the whole numbers of phi, so where the subject is bright
# phi climbs faster and the lines bunch into it (they come in from the dark sides, curving smoothly, and give it its
# shape). Each line's width follows the brightness at the line's center (line engraving / SquiggleDraw: tone is width,
# so 40-80 lines already draw a face). Cost: two tiny passes (256 x 256) + one pass per pixel, whatever the line count.
DENS_SRC = """uniform int uVertical; uniform float uLod, uAuto; out vec4 fragColor;
void main(){
 vec2 s = vUV.st;                                    // x = across the lines, y = along them
 vec2 uv = uVertical == 1 ? s : s.yx;
 vec2 tx = exp2(uLod)/vec2(textureSize(sTD2DInputs[0], 0));
 float d = 0.0, k = 0.0;
 for(int i = -2; i <= 2; i++) for(int j = -2; j <= 2; j++){
   float w = exp(-float(i*i + j*j)*0.35);
   vec2 o = vec2(i, float(j)*3.0)*tx;                // 3x longer along the lines: they curve, never wiggle
   d += textureLod(sTD2DInputs[0], uv + (uVertical == 1 ? o : o.yx), uLod + 1.0).r*w; k += w;
 }
 d /= k;
 vec4 top = textureLod(sTD2DInputs[0], vec2(0.5), 20.0);  // Auto Level, like the lines' brightness
 float media = top.g > 1e-4 ? top.b/top.g : 0.5;
 d = mix(d, d*0.45/max(media, 0.05), uAuto);
 fragColor = vec4(d, 0.0, 0.0, 1.0);
}"""

SUMA_SRC = """uniform float uJuntar; out vec4 fragColor;
void main(){
 int n = textureSize(sTD2DInputs[0], 0).x;
 int x = int(gl_FragCoord.x);
 float y = vUV.t;
 float total = 0.0, parte = 0.0;
 for(int i = 0; i < n; i++){
   float d = texture(sTD2DInputs[0], vec2((float(i) + 0.5)/float(n), y)).r;
   float w = 1.0 + uJuntar*6.0*pow(clamp(d, 0.0, 1.5), 1.3);
   total += w;
   if(i < x) parte += w; else if(i == x) parte += 0.5*w;
 }
 fragColor = vec4(parte/total, 0.0, 0.0, 1.0);       // where this column sits among the lines (0..1)
}"""

CAMPO_SRC = GLSL_COMUN + """
#define uMod sTD2DInputs[0]
#define uSuma sTD2DInputs[1]
#define uImg sTD2DInputs[2]
uniform int uVertical, uFilas, uColor, uProf;
uniform float uFlujo, uFM, uFMRate, uFMProf, uFase, uCorr, uT, uMedio, uAncho, uCorte, uInt, uAuto, uFondoL, uPuntos,
  uRelleno, uZig;
uniform vec4 uBloque[2];                             // glitch blocks: x0, y0, x1, y1 (uv)
uniform vec2 uBTipo, uBDx;                           // kind (0 = lines turn 90 degrees, 1 = the slice slips), shift
uniform vec3 uTinte;
out vec4 fragColor;
float media_sujeto(){ vec4 c = textureLod(uMod, vec2(0.5), 20.0); return c.g > 1e-4 ? c.b/c.g : 0.5; }
float nivel(float r){ return mix(r, clamp(r*0.45/max(media_sujeto(), 0.05), 0.0, 1.2), uAuto); }
float ruido(float x){ float i = floor(x), f = fract(x); f = f*f*(3.0 - 2.0*f);
                      return mix(h21(vec2(i, 3.1)), h21(vec2(i + 1.0, 3.1)), f) - 0.5; }
void main(){
 vec2 uv = vUV.st;
 vec2 res = uTDOutputInfo.res.zw;
 vec2 s = uVertical == 1 ? uv : uv.yx;               // x across, y along
 float largo_px = uVertical == 1 ? res.y : res.x;
 float N = float(uFilas);
 float phi = texture(uSuma, s).r*N + uFlujo;
 // glitch block under this pixel: a hard-edged rectangle where the lines turn 90 degrees into zig-zag rows,
 // or where the picture slips sideways (the cuts in the reference)
 int bq = -1;
 for(int i = 0; i < 2; i++){
   vec4 r = uBloque[i];
   if(uv.x >= r.x && uv.x < r.z && uv.y >= r.y && uv.y < r.w) bq = i;
 }
 vec2 uvm = uv;                                      // where the picture is read
 if(bq >= 0 && uBTipo[bq] > 0.5) uvm.x = clamp(uv.x + uBDx[bq], 0.0, 1.0);
 // the subject under this pixel (soft), for the zig-zag and the jitter: they live on the subject only
 vec4 c0 = textureLod(uMod, uv, 2.0);
 float m0 = nivel(c0.r);
 float sobre = smoothstep(0.05, 0.5, m0)*c0.g;
 float paso_px = largo_px/N*(uVertical == 1 ? res.x/res.y : res.y/res.x);   // even spacing, in pixels
 float a = s.y*largo_px/max(paso_px, 1.0);           // along the line, in line spacings
 float lam = 1.25/max(uFMRate, 0.05);
 float forma = uProf == 1 ? c0.a : m0;
 float fm = sin(6.2831853*(a/lam) + forma*uFMProf*6.2831853 - uFase)*sobre;
 float id0 = floor(phi + 0.5) - floor(uFlujo);
 float n = ruido(a*1.3 + id0*7.0 + uT*3.0)*0.7 + sin(a*0.31 + id0*1.7 + uT*9.0)*0.3;
 phi += fm*uFM*0.35 + n*uCorr*0.12*(0.1 + 0.9*sobre);
 float lp = s.y*largo_px/3.0;                        // along the line, in 3 px dither cells
 // turned block: even rows across the old lines, each a sharp zig-zag (triangle wave) whose phase slides.
 // Both fields are computed everywhere and differentiated separately, so the block's cut is clean (taking the
 // gradient across the jump drew a line along the block's border)
 vec2 q = (uVertical == 1 ? vec2(uv.y*res.y, uv.x*res.x) : vec2(uv.x*res.x, uv.y*res.y))/max(paso_px, 1.0);
 float bdx = uBDx[0];                               // one phase for every block: no seam between them
 float zz = abs(fract(q.y/1.6 + bdx*7.0 - uFase*0.05) - 0.5)*4.0 - 1.0;   // rows in step: parallel chevrons
 float phiB = q.x + zz*(0.2 + 0.25*sobre)*uZig + fm*uFM*0.2;
 vec2 grA = vec2(dFdx(phi), dFdy(phi));
 vec2 grB = vec2(dFdx(phiB), dFdy(phiB));
 vec2 gr = grA;
 if(bq >= 0 && uBTipo[bq] < 0.5){
   phi = phiB; gr = grB;
   id0 = floor(phi + 0.5) + 977.0;
   lp = q.y*paso_px/3.0;
 }
 // distance to the nearest line, in pixels (phi's screen gradient = lines per pixel)
 float g = clamp(length(gr), 1e-4, 2.0);
 float fr = phi - floor(phi + 0.5);
 float d = abs(fr)/g;
 float esp = 1.0/g;                                  // local spacing, in pixels
 // read the picture at the line's center, so each line is even on both sides (clean engraving)
 vec2 dir = gr/max(length(gr), 1e-6);
 vec2 uvc = uvm - dir*(fr/g)/res;
 vec4 c = textureLod(uMod, uvc, 0.7);                // a touch soft: lone highlights don't swell into blobs
 float m = nivel(c.r);
 float vis = smoothstep(uCorte, uCorte + 0.12, m);
 float t = clamp((m - uCorte)/(1.0 - uCorte), 0.0, 1.0)*vis;
 // tone is width: dark = a thin thread, bright = a fat line, always with a dark gap to its neighbours (so the
 // lines stay lines and the tones stay readable)
 float hw = uMedio + uAncho*0.42*esp*pow(t, 0.8);
 float cob = clamp(hw - d + 0.5, 0.0, 1.0);
 float nucleo = exp(-d*d/max(hw*hw, 0.36)*2.0);
 float alfa = cob*(0.6 + 0.4*nucleo) + nucleo*0.12;
 float e = (0.3 + 0.7*t*t)*vis*uInt*0.24;           // the brightest lines burn white in the tone map
 e = max(e, uRelleno*c.g*uInt*0.08);                 // Fill: dark parts of the subject still get thin dim lines
 e = max(e, uFondoL*0.55);                           // Backdrop: thin lines keep running through the dark
 vec3 col = uTinte;
 if(uColor == 1){ vec3 img = textureLod(uImg, uvc, 0.0).rgb; col = img/max(max(img.r, max(img.g, img.b)), 0.1); }
 if(uPuntos > 0.0){
   float dd = abs(fract(lp) - 0.5);
   alfa *= mix(1.0, smoothstep(0.5, 0.15, dd)*1.5, uPuntos*(0.3 + 0.7*sobre));
   float r = h21(vec2(floor(lp), id0 + floor(uT*20.0)*7.0));
   vec3 tono = r < 0.33 ? vec3(1.3, 0.5, 0.6) : (r < 0.66 ? vec3(0.5, 1.3, 0.7) : vec3(0.6, 0.6, 1.4));
   col *= mix(vec3(1.0), tono, uPuntos*0.7);
 }
 fragColor = vec4(col*e*alfa, alfa);
}"""

ESTELA_SRC = """uniform float uEstela; out vec4 fragColor;
void main(){ fragColor = max(texture(sTD2DInputs[0], vUV.st), texture(sTD2DInputs[1], vUV.st)*uEstela); }"""

BRILLO_SRC = """out vec4 fragColor;
void main(){
 vec2 tx = 1.0/vec2(textureSize(sTD2DInputs[0], 0));
 vec3 c = vec3(0.0);
 for(int i = 0; i < 2; i++) for(int j = 0; j < 2; j++)
   c += texture(sTD2DInputs[0], vUV.st + (vec2(i, j) - 0.5)*tx).rgb;
 fragColor = vec4(c*0.25, 1.0);
}"""

DESENFOQUE_SRC = """uniform vec2 uDir; out vec4 fragColor;
void main(){
 vec2 tx = uDir/vec2(textureSize(sTD2DInputs[0], 0));
 const float w[5] = float[5](0.227, 0.195, 0.122, 0.054, 0.016);
 vec4 c = texture(sTD2DInputs[0], vUV.st)*w[0];
 for(int i = 1; i < 5; i++){
   c += texture(sTD2DInputs[0], vUV.st + tx*float(i))*w[i];
   c += texture(sTD2DInputs[0], vUV.st - tx*float(i))*w[i];
 }
 fragColor = c;
}"""

SALIDA_SRC = GLSL_COMUN + """
uniform float uGlow, uAber, uRaster, uGrano, uImagen, uT, uDesg, uChisp, uCroma, uPaso;
uniform int uVertical;
uniform sampler2D uOrig;
uniform vec3 uTinte;
out vec4 fragColor;
void main(){
 vec2 uv = vUV.st;
 vec2 res = vec2(textureSize(sTD2DInputs[0], 0));
 float fila = floor(uv.y*res.y);
 // Tear: horizontal bands of rows slip sideways for a moment (a bad sync), with their own RGB split
 float rasgo = 0.0;
 if(uDesg > 0.0){
   float alto = h21(vec2(uPaso, 1.7)) < 0.5 ? 6.0 : 34.0;
   float banda = floor(fila/alto);
   float r = h21(vec2(banda, uPaso));
   if(r < uDesg*0.22){
     rasgo = (h21(vec2(banda, uPaso + 0.5)) - 0.5)*2.0;
     uv.x += rasgo*uDesg*0.08 + (h21(vec2(fila, uPaso)) - 0.5)*1.5/res.x;
   }
 }
 // aberration: red and blue beams slip apart along the bending axis
 vec2 o = (uVertical == 1 ? vec2(1.0, 0.0) : vec2(0.0, 1.0))*(uAber*2.5 + abs(rasgo)*6.0)/res;
 vec3 c;
 c.r = texture(sTD2DInputs[0], uv + o).r;
 c.g = texture(sTD2DInputs[0], uv).g;
 c.b = texture(sTD2DInputs[0], uv - o).b;
 c += (texture(sTD2DInputs[1], uv).rgb*0.6 + texture(sTD2DInputs[2], uv).rgb*0.8)*uGlow;
 // hue-preserving tone map: the beam keeps its tint, and only past full brightness it burns into white
 float L = max(c.r, max(c.g, c.b));
 vec3 tono = L > 1e-5 ? c/L*(1.0 - exp(-L*1.2)) : c;
 float blanco = smoothstep(0.7, 2.4, L);
 c = mix(tono, vec3(1.0 - exp(-L*1.2)), blanco*0.85);
 // Chroma: bright beams break into fine scan rows that alternate cyan and pink (a VHS chroma smear)
 if(uCroma > 0.0){
   float k = uCroma*smoothstep(0.25, 0.9, max(c.r, max(c.g, c.b)));
   bool par = mod(fila + floor(h21(vec2(floor(fila/3.0), uPaso))*2.0), 2.0) < 1.0;
   c *= mix(vec3(1.0), par ? vec3(1.35, 0.62, 1.18) : vec3(0.55, 1.15, 1.25), k);
   c *= 1.0 - k*0.25*step(0.5, fract(fila*0.5));
 }
 // Sparkle: sparse RGB dashes (3 px long, 1 px tall) shimmering in the dark, more near the light
 if(uChisp > 0.0){
   vec2 celda = vec2(floor(gl_FragCoord.x/3.0), fila);
   float r = h21(celda + floor(uT*24.0)*vec2(13.0, 7.0));
   float cerca = clamp(dot(texture(sTD2DInputs[2], uv).rgb, vec3(0.33))*6.0, 0.0, 1.0);
   if(r < uChisp*(0.012 + 0.05*cerca)){
     float q = h21(celda + 3.3 + floor(uT*24.0));
     vec3 cc = q < 0.3 ? vec3(0.2, 1.0, 0.35) : (q < 0.55 ? vec3(1.0, 0.25, 0.35) : (q < 0.85 ? vec3(0.3, 0.45, 1.0) : vec3(1.0)));
     c += cc*(0.5 + 0.5*h21(celda + 9.1));
   }
 }
 vec4 ci = texture(uOrig, uv);
 vec3 img = ci.a > 1e-5 ? ci.rgb/ci.a : ci.rgb;
 c += img*uImagen*0.5;
 c += uTinte*uRaster*0.05*step(0.5, fract(fila*0.25));        // faint CRT raster in the dark
 c += (h21(gl_FragCoord.xy + floor(uT*30.0)*17.0) - 0.5)*uGrano*0.08;
 fragColor = TDOutputSwizzle(vec4(max(c, 0.0), 1.0));
}"""


@register
class Modular(FXBase):
    TYPE, LABEL = "fx.modular", "Modular FM"
    BASE = "modular"
    ORDER = 600
    HELP = ("Scan-processor lines, like an analog modular video synth (Rutt/Etra + video FM). Draw = Field "
            "(default): a few dozen glowing lines engrave the picture; each line gets fatter where it is bright and "
            "the lines bunch into the subject (Gather), so a face reads with 40-60 lines. Glitch page: blocks where the lines turn into zig-zag rows or slip sideways, "
            "torn rows, RGB sparkle and cyan/pink chroma rows (Glitch = master amount, Glitch Rate = how often they "
            "change). Draw = Beams: the "
            "picture is redrawn as hundreds of thin glowing beams. Brightness bends each beam sideways (Displace) and pushes "
            "a fast oscillator riding on it (FM: zig-zags that tighten over bright parts). Bunched beams on the "
            "edges burn into white-hot electric contours; dark parts fade to black (Black Cut). Lines = how many "
            "beams, Direction = vertical or horizontal beams, Speed = how fast the zig-zags flow (Sync = BPM), "
            "Current = electric jitter, Beam = width in pixels, Smooth = soft or detailed bends, Glow = bloom, "
            "Aberration = RGB split, Trails = feedback, Background = Hide keeps only the person (neural mask).")
    KNOBS = ["lineas", "flujo", "juntar", "ancho", "atraer", "fondo_lineas", "puntos", "doblar", "desplazar", "girar", "inclinar", "orbita", "balanceo", "zoom", "relleno", "fm", "fm_rate", "fm_prof", "velocidad", "corriente", "grosor", "corte",
             "intensidad", "suave", "brillo", "aberracion", "estela", "grano", "raster", "imagen", "pulso", "glitch", "bloques", "zigzag", "desgarro", "chispas",
             "croma", "vel_glitch", "mezcla"]
    PARAMS = [
        P("lineas", "int", 60, "Lines", 10, 600, help="How many lines across the picture."),
        P("dibujo", "menu", "campo", "Draw", options=["campo", "haces"], option_labels=["Field", "Beams"],
          help="Field (default): line engraving, each line's width follows the picture and the lines bunch into "
               "the subject, so a few dozen lines already draw a face; light on any GPU. Beams: the older "
               "geometry beams (Pull, Bend, Extrude and the 3D camera work there)."),
        P("juntar", "float", 0.35, "Gather", 0, 4,
          help="Field: how strongly the lines bunch into the bright subject (they curve in from the dark sides)."),
        P("ancho", "float", 0.85, "Width", 0, 1,
          help="Field: how fat the lines get on bright parts (1 = they almost touch their neighbours)."),
        P("orientacion", "menu", "vertical", "Direction", options=["vertical", "horizontal"],
          option_labels=["Vertical", "Horizontal"],
          help="Vertical beams bend left and right; horizontal beams bend up and down (the classic Rutt/Etra)."),
        P("forma", "menu", "brillo", "Shape From", options=["brillo", "profundidad"],
          option_labels=["Brightness", "Depth"],
          help="What bends the beams: the picture's brightness (classic Rutt/Etra), or a neural depth map (the "
               "face's real volume: nose, cheeks and chin push the beams like a 3D scan). Brightness still sets "
               "how bright each beam is. Depth is off by default (it runs a neural model): turn it on when "
               "the project needs it."),
        P("relleno", "float", 0.3, "Fill", 0, 1,
          help="With Depth or Background = Hide: dark parts of the subject (black hair, shadows) still get beams."),
        P("flujo", "float", 0.4, "Flow", -20, 20,
          help="The beams travel across the picture (beam spacings per second, or per beat with Sync = BPM): "
               "they come in and wrap around the subject as they pass."),
        P("atraer", "float", 10.0, "Pull", -20, 20,
          help="Beams are drawn towards the subject from both sides: the lines curve in around it and bunch "
               "along its silhouette (negative pushes them away)."),
        P("fondo_lineas", "float", 0.3, "Backdrop", 0, 1,
          help="Brightness of the beams where there is no subject, so the lines run through the dark and visibly "
               "come in to take the shape (0 = only the subject)."),
        P("puntos", "float", 0.25, "Dither", 0, 1,
          help="Beams break into dots, each a little off in color (a digitized analog signal)."),
        P("doblar", "float", 0.0, "Bend", -20, 20,
          help="How far the subject's shape pushes the beams sideways (beam spacings): the beams hug its form "
               "and bunch along its silhouette."),
        P("desplazar", "float", 0.0, "Extrude", -6, 6,
          help="How far brightness (or depth) lifts the beams towards the camera, like the Rutt/Etra's z-extrude. "
               "Off by default (flat, like the references); with Turn or Tilt it becomes a 3D relief."),
        P("girar", "float", 0.0, "Turn", -90, 90, help="Turns the relief left/right (degrees)."),
        P("inclinar", "float", 0.0, "Tilt", -80, 80, help="Tilts the relief up/down (degrees)."),
        P("orbita", "float", 0.0, "Orbit", -90, 90, help="Keeps turning, in degrees per second."),
        P("balanceo", "float", 0.0, "Sway", 0, 2, help="Slow camera sway that shows the relief."),
        P("zoom", "float", 1.0, "Zoom", 0.3, 4),
        P("fm", "float", 0.2, "FM", 0, 3, help="Size of the zig-zag oscillator riding on each beam."),
        P("fm_rate", "float", 0.4, "FM Rate", 0.1, 6, help="How tight the zig-zags are."),
        P("fm_prof", "float", 2.0, "FM Depth", 0, 12,
          help="How much brightness pushes the oscillator's phase (bends and squeezes the zig-zags)."),
        P("velocidad", "float", 1.5, "Speed", -12, 12, help="How fast the zig-zags flow along the beams."),
        P("ritmo", "menu", "libre", "Sync", options=["libre", "bpm"], option_labels=["Free (s)", "BPM (beats)"]),
        P("corriente", "float", 0.35, "Current", 0, 3, help="Electric jitter crawling on the beams."),
        P("grosor", "float", 0.9, "Beam", 0.2, 6, help="Half width of each beam, in pixels."),
        P("corte", "float", 0.12, "Black Cut", 0, 0.9,
          help="Below this brightness the beams fade to black (0 = dim beams everywhere)."),
        P("intensidad", "float", 4.0, "Intensity", 0, 8, help="Brightness of the beams (bright ones burn white)."),
        P("auto", "bool", True, "Auto Level",
          help="Scales the picture's brightness so the subject's mean is mid-gray: dark cameras still bend fully."),
        P("suave", "float", 24.0, "Smooth", 0, 40, help="Blur of the picture that bends the beams: high = smooth."),
        P("color", "menu", "tinte", "Color", options=["tinte", "imagen"], option_labels=["Tint", "Image"],
          help="Tint = one phosphor color with a white core. Image = each beam takes the picture's color."),
        P("tinte", "rgb", [0.2, 0.48, 1.0], "Tint Color", enable_if=("color", ["tinte"])),
        P("fondo", "menu", "mantener", "Background", options=["mantener", "ocultar"],
          option_labels=["Keep", "Hide (person)"],
          help="Keep (default): the whole picture makes beams. Hide (person): only the person does (neural "
               "person mask, like the Webcam's Remove Background); turn it on when the project needs it."),
        P("brillo", "float", 0.7, "Glow", 0, 2, help="Bloom around the beams."),
        P("aberracion", "float", 0.15, "Aberration", 0, 3, help="Red and blue split along the bending axis."),
        P("estela", "float", 0.0, "Trails", 0, 0.97, help="Feedback: how much of the last frame survives."),
        P("grano", "float", 0.15, "Grain", 0, 1, help="Camera grain."),
        P("raster", "float", 0.0, "Raster", 0, 1, help="Faint CRT raster lines in the dark."),
        P("imagen", "float", 0.0, "Image", 0, 1, help="The original picture under the beams."),
        P("glitch", "float", 0.7, "Glitch", 0, 1, page="Glitch",
          help="Cyber glitch amount (scales Blocks, Tear, Sparkle and Chroma; 0 = clean)."),
        P("bloques", "float", 0.6, "Blocks", 0, 1, page="Glitch",
          help="Field: hard-edged rectangles where the lines turn into zig-zag rows or the picture slips sideways."),
        P("zigzag", "float", 1.0, "Zig-Zag", 0, 2, page="Glitch", help="How sharp the zig-zag rows inside a block are."),
        P("desgarro", "float", 0.4, "Tear", 0, 1, page="Glitch",
          help="Bands of rows slip sideways for a moment, with an RGB split (bad sync)."),
        P("chispas", "float", 0.5, "Sparkle", 0, 1, page="Glitch",
          help="Sparse RGB dashes shimmering in the dark, more near the light (digital noise)."),
        P("croma", "float", 0.6, "Chroma", 0, 1, page="Glitch",
          help="Bright lines break into fine scan rows alternating cyan and pink (VHS chroma)."),
        P("vel_glitch", "float", 8.0, "Glitch Rate", 0.5, 30, page="Glitch",
          help="How often the glitches change (per second; with Sync = BPM, per beat x 0.5)."),
        P("pulso", "float", 0.0, "Beat Pulse", 0, 3, help="Extrude jumps on every beat and settles."),
    ]

    SOLO_HACES = ("atraer", "doblar", "desplazar", "girar", "inclinar", "orbita", "balanceo", "zoom", "pulso")
    SOLO_CAMPO = ("juntar", "ancho", "bloques", "zigzag")

    def perillas(self):
        fuera = self.SOLO_HACES if self.p("dibujo") == "campo" else self.SOLO_CAMPO
        return [q for q in super().perillas() if q.name not in fuera]

    def __init__(self, *a):
        super().__init__(*a)
        self._fase = 0.0
        self._t_previo = None
        self._haz_prog = None
        self._haz_vao = None
        self._recorte = None
        self._prof = None
        self._t_orb = None
        self._t_flu = None
        self._pos_flu = 0.0
        self._ang_orb = 0.0

    def _avanzar(self):
        """Oscillator phase = integral of Speed: turning Speed live never makes the beams jump; a timeline jump
        resets it to t x Speed, so exports repeat the preview."""
        g = self.graph
        bpm = self.p("ritmo") == "bpm"
        t = float(g.beat if bpm else g.t)
        v = float(self.p("velocidad"))
        d = None if self._t_previo is None else t - self._t_previo
        if d is None or not (0.0 <= d <= (2.0 if bpm else 0.5)):
            self._fase = t * v
        else:
            self._fase += d * v
        self._t_previo = t
        return self._fase * 6.2831853

    def _flujo(self):
        """How far the beams have traveled, in beam spacings = integral of Flow (per second, or per beat)."""
        g = self.graph
        bpm = self.p("ritmo") == "bpm"
        t = float(g.beat if bpm else g.t)
        v = float(self.p("flujo"))
        d = None if self._t_flu is None else t - self._t_flu
        if d is None or not (0.0 <= d <= (2.0 if bpm else 0.5)):
            self._pos_flu = t * v
        else:
            self._pos_flu += d * v
        self._t_flu = t
        return self._pos_flu

    def _orbita(self):
        """Orbit angle = integral of Orbit (degrees per second), like the phase."""
        t = float(self.graph.t)
        v = float(self.p("orbita"))
        d = None if self._t_orb is None else t - self._t_orb
        if d is None or not (0.0 <= d <= 0.5):
            self._ang_orb = t * v
        else:
            self._ang_orb += d * v
        self._t_orb = t
        return self._ang_orb

    def _paso_glitch(self):
        """Glitch step number: the glitches change on a clock of Glitch Rate (per second, or per beat), so exports
        repeat the preview exactly."""
        bpm = self.p("ritmo") == "bpm"
        t = float(self.graph.beat if bpm else self.graph.t)
        v = max(0.05, float(self.p("vel_glitch")) * (0.5 if bpm else 1.0))
        return int(math.floor(t * v))

    def _bloques(self, paso):
        """Up to two glitch blocks, each held for a few steps: a tall band (like the reference's big slipped
        rectangle) and a thin strip. Seeded by the step, so they repeat in exports."""
        import random
        k = float(self.p("glitch")) * float(self.p("bloques"))
        rects, tipos, dxs = [(0.0, 0.0, 0.0, 0.0)] * 2, [0.0, 0.0], [0.0, 0.0]
        for i in range(2):
            largo = 16 if i == 0 else 3
            seg = (paso + i * 2) // largo
            rng = random.Random(seg * 7919 + i * 104729 + 17)
            if rng.random() >= min(1.0, k * (1.6 if i == 0 else 0.8)):
                continue
            if i == 0:
                w = rng.uniform(0.3, 0.6)
                x0 = rng.choice([0.0, 1.0 - w, rng.uniform(0.0, 1.0 - w)])
                y0 = rng.uniform(0.0, 0.12)
                h = rng.uniform(0.7, 0.96 - y0)
            else:
                w = rng.uniform(0.4, 1.0)
                x0 = rng.uniform(0.0, 1.0 - w)
                h = rng.uniform(0.03, 0.18)
                y0 = rng.uniform(0.0, 1.0 - h)
            rects[i] = (x0, y0, x0 + w, y0 + h)
            tipos[i] = 0.0 if rng.random() < 0.65 else 1.0
            dxs[i] = rng.uniform(-0.12, 0.12)
        return rects, tipos, dxs

    def _buf(self, attr, size, clear=False):
        tex = getattr(self, attr, None)
        nuevo = tex is None or tex.size != tuple(size)
        fbo = self.target(size=size, attr=attr, dtype="f2")
        if nuevo and clear:
            fbo.clear(0, 0, 0, 0)
        return getattr(self, attr), fbo

    def procesar(self):
        g, gpu, ctx = self.graph, self.gpu, self.ctx
        src = self.input_tex(0)
        if src is None:
            return
        w, h = self.out_size()
        # 1. modulator: the picture's brightness, blurred (half size), optionally only the person
        mw, mh = max(8, w // 2), max(8, h // 2)
        masc = None
        if self.p("fondo") == "ocultar":
            from ..tops.quitar_fondo import Recortador
            if self._recorte is None:
                self._recorte = Recortador(self)
            _, mfbo = self._buf("_masc", (mw, mh))
            self._recorte.procesar(src, mfbo, fondo="mascara")
            masc = self._masc
        prof = None
        if self.p("forma") == "profundidad":
            from ...engine.profundidad import Profundidad
            if self._prof is None:
                self._prof = Profundidad(self, pre="_md")
            caja = self._recorte.caja if masc is not None and self._recorte is not None else None
            prof = self._prof.mapa(src, (mw, mh), "auto", 0.3, caja=caja)
        mod, mod_fbo = self._buf("_mod", (mw, mh))
        gpu.run(gpu.program(MOD_SRC), mod_fbo, [src, masc if masc is not None else src,
                                                prof if prof is not None else src],
                {"uSuave": float(self.p("suave")), "uMasc": 1 if masc is not None else 0,
                 "uProf": 1 if prof is not None else 0, "uRelleno": float(self.p("relleno")),
                 "uCampo": 1 if self.p("dibujo") == "campo" else 0})
        mod.build_mipmaps()
        mod.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        mod.repeat_x = mod.repeat_y = False
        vertical = self.p("orientacion") == "vertical"
        filas = max(2, int(self.p("lineas")))
        if self.p("dibujo") == "campo":
            haz = self._campo(src, mod, prof, w, h, mw, mh, vertical, filas)
        else:
            haz = self._haces(src, mod, prof, w, h, vertical, filas)
        self._terminar(src, haz, w, h, vertical)

    def _campo(self, src, mod, prof, w, h, mw, mh, vertical, filas):
        """Field: the lines are the level lines of the phase field (see CAMPO_SRC)."""
        gpu = self.gpu
        # soft density of the subject, blurred to about the line spacing (x across the lines, y along them)
        across = mw if vertical else mh
        lod = max(0.0, math.log2(max(1.0, across / float(filas) * 0.75)))
        dens, dfbo = self._buf("_dens", (256, 256))
        gpu.run(gpu.program(DENS_SRC), dfbo, [mod], {"uVertical": 1 if vertical else 0, "uLod": lod,
                                                   "uAuto": 1.0 if self.p("auto") else 0.0})
        suma, sfbo = self._buf("_suma", (256, 256))
        dens.repeat_x = dens.repeat_y = False
        gpu.run(gpu.program(SUMA_SRC), sfbo, [dens], {"uJuntar": float(self.p("juntar"))})
        suma.repeat_x = suma.repeat_y = False
        suma.filter = (moderngl.LINEAR, moderngl.LINEAR)
        haz, hfbo = self._buf("_haz", (w, h))
        rects, tipos, dxs = self._bloques(self._paso_glitch())
        prog = gpu.program(CAMPO_SRC)
        if "uBloque" in prog:
            prog["uBloque"].write(b"".join(struct.pack("4f", *r) for r in rects)[:16 * prog["uBloque"].array_length])
        gpu.run(prog, hfbo, [mod, suma, src], {
            "uVertical": 1 if vertical else 0, "uFilas": filas, "uColor": 1 if self.p("color") == "imagen" else 0,
            "uProf": 1 if prof is not None else 0, "uFlujo": self._flujo(), "uFM": float(self.p("fm")),
            "uFMRate": float(self.p("fm_rate")), "uFMProf": float(self.p("fm_prof")), "uFase": self._avanzar(),
            "uCorr": float(self.p("corriente")), "uT": float(self.graph.t), "uMedio": float(self.p("grosor")),
            "uAncho": float(self.p("ancho")), "uCorte": float(self.p("corte")), "uInt": float(self.p("intensidad")),
            "uAuto": 1.0 if self.p("auto") else 0.0, "uFondoL": float(self.p("fondo_lineas")),
            "uPuntos": float(self.p("puntos")), "uRelleno": float(self.p("relleno")),
            "uZig": float(self.p("zigzag")), "uBTipo": tuple(tipos), "uBDx": tuple(dxs),
            "uTinte": tuple(self.p("tinte"))[:3]})
        return haz

    def _haces(self, src, mod, prof, w, h, vertical, filas):
        """Beams: the older geometry path (quads from gl_VertexID, added in a float buffer)."""
        g, ctx = self.graph, self.ctx
        if self._haz_prog is None:
            self._haz_prog = ctx.program(vertex_shader=HAZ_VS, fragment_shader=HAZ_FS)
            self._haz_vao = ctx.vertex_array(self._haz_prog, [])
        pr = self._haz_prog
        largo = h if vertical else w
        seg = max(16, min(2000, int(largo / 2)))           # a sample every 2 pixels along each beam
        desp = float(self.p("desplazar"))
        pulso = float(self.p("pulso"))
        if pulso > 0:
            desp *= 1.0 + pulso * math.exp(-(float(g.beat) % 1.0) * 6.0)
        haz, haz_fbo = self._buf("_haz", (w, h))
        haz_fbo.use()
        haz_fbo.clear(0, 0, 0, 0)
        mod.use(location=0)
        src.use(location=1)
        u = {"uMod": 0, "uImg": 1, "uRes": (float(w), float(h)), "uVertical": 1 if vertical else 0,
             "uSeg": seg, "uFilas": filas, "uFlujo": self._flujo(), "uDoblar": float(self.p("doblar")),
             "uAtrae": float(self.p("atraer")), "uFondoL": float(self.p("fondo_lineas")), "uPuntos": float(self.p("puntos")), "uColor": 1 if self.p("color") == "imagen" else 0,
             "uDesp": desp, "uFM": float(self.p("fm")), "uFMRate": float(self.p("fm_rate")),
             "uFMProf": float(self.p("fm_prof")), "uFase": self._avanzar(), "uCorr": float(self.p("corriente")),
             "uT": float(g.t), "uMedio": float(self.p("grosor")), "uCorte": float(self.p("corte")),
             "uInt": float(self.p("intensidad")), "uSuelo": 0.12, "uAuto": 1.0 if self.p("auto") else 0.0, "uProf": 1 if prof is not None else 0, "uTinte": tuple(self.p("tinte"))[:3]}
        # camera: the relief seen in perspective, turned by Turn / Tilt (+ Orbit and Sway); zoom 1 fills the frame
        zoom = max(0.05, float(self.p("zoom")))
        dist = 2.4142 / zoom
        tt = float(g.t)
        bal = float(self.p("balanceo"))
        yaw = math.radians(float(self.p("girar")) + self._orbita() + bal * 14.0 * math.sin(tt * 0.37))
        pitch = math.radians(float(self.p("inclinar")) + bal * 6.0 * math.sin(tt * 0.23 + 1.3))
        ojo = (dist * math.sin(yaw) * math.cos(pitch), dist * math.sin(pitch), dist * math.cos(yaw) * math.cos(pitch))
        mvp = perspective(45.0, w / float(h), 0.05, 50.0) @ look_at(ojo, (0, 0, 0))
        for k, v in u.items():
            if k in pr:
                pr[k].value = v
        pr["uMVP"].write(mat_bytes(mvp))
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        self._haz_vao.render(moderngl.TRIANGLES, vertices=6 * seg * (filas + 1))
        ctx.disable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        return haz

    def _terminar(self, src, haz, w, h, vertical):
        """Trails, bloom and the final pass (both draw modes)."""
        g, gpu = self.graph, self.gpu
        # Trails
        estela = float(self.p("estela"))
        if estela > 0:
            prev, _ = self._buf("_es_a", (w, h), clear=True)
            _, nfbo = self._buf("_es_b", (w, h), clear=True)
            gpu.run(gpu.program(ESTELA_SRC), nfbo, [haz, prev], {"uEstela": estela})
            self._es_a, self._es_b = self._es_b, self._es_a
            self._es_a_fbo, self._es_b_fbo = self._es_b_fbo, self._es_a_fbo
            haz = self._es_a
        # 3. bloom: half -> quarter -> eighth
        glow = float(self.p("brillo"))
        b1 = b2 = gpu.black
        if glow > 0:
            hw, hh = max(4, w // 2), max(4, h // 2)
            qw, qh = max(4, w // 4), max(4, h // 4)
            ew, eh = max(4, w // 8), max(4, h // 8)
            a, afbo = self._buf("_bl_h", (hw, hh))
            gpu.run(gpu.program(BRILLO_SRC), afbo, [haz])
            q1, q1fbo = self._buf("_bl_q1", (qw, qh))
            q2, q2fbo = self._buf("_bl_q2", (qw, qh))
            gpu.run(gpu.program(BRILLO_SRC), q1fbo, [a])
            gpu.run(gpu.program(DESENFOQUE_SRC), q2fbo, [q1], {"uDir": (1.0, 0.0)})
            gpu.run(gpu.program(DESENFOQUE_SRC), q1fbo, [q2], {"uDir": (0.0, 1.0)})
            e1, e1fbo = self._buf("_bl_e1", (ew, eh))
            e2, e2fbo = self._buf("_bl_e2", (ew, eh))
            gpu.run(gpu.program(BRILLO_SRC), e1fbo, [q1])
            gpu.run(gpu.program(DESENFOQUE_SRC), e2fbo, [e1], {"uDir": (1.5, 0.0)})
            gpu.run(gpu.program(DESENFOQUE_SRC), e1fbo, [e2], {"uDir": (0.0, 1.5)})
            b1, b2 = q1, e1
        gk = float(self.p("glitch"))
        src.use(location=5)
        gpu.run(gpu.program(SALIDA_SRC), self.target(), [haz, b1, b2], {"uOrig": 5,
            "uGlow": glow, "uAber": float(self.p("aberracion")), "uRaster": float(self.p("raster")),
            "uGrano": float(self.p("grano")), "uImagen": float(self.p("imagen")), "uT": float(g.t),
            "uVertical": 1 if vertical else 0, "uTinte": tuple(self.p("tinte"))[:3],
            "uDesg": gk * float(self.p("desgarro")), "uChisp": gk * float(self.p("chispas")),
            "uCroma": gk * float(self.p("croma")), "uPaso": float(self._paso_glitch() % 4096)})
