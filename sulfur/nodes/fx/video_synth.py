"""SULFUR - fx.video_synth (Video Synth): the picture through an analog video synthesizer.

After toadsignal's "NEXUS" (busts and skulls through video hardware on a CRT, read frame by frame). What the hardware
does there: the signal is a line that is drawn in time. While the light is over a threshold the picture holds; when it
falls under it the circuit starts to ring, and every time an edge passes it starts again from zero. So the stripes
repeat the outline they come from, like echoes, line by line. Bright parts can also leak along the line (drips), each
colour channel rings at its own moment (red / green / blue weave), and somebody turns the knobs while the picture is
being drawn, so whole slabs of the frame show another patch.

Everything runs along the scan line in "scan space": x = time along the line, y = the line. A line is a 1D recursive
signal, which a pixel shader can't run sample by sample; but its three parts are associative, so each one is an exact
prefix scan in log(samples) passes: the oscillator's phase (a sum of its frequency), the last edge (a maximum of the
phase at the edges) and the leak (a maximum of light minus decay x distance).
"""
import math

import moderngl

from ...engine.core import P, TOP, VAL, register
from ...engine.neuronal import GLSL_COMUN
from ..tops import paletas
from ._base import FXBase

# this effect's own colour sets (few flat levels, like a colorizer); the shared palettes come after them
PALETAS_SINTE = [
    ("nexo", "Nexus", [[0.0, 0.0, 0.0, 0.01, 1], [0.28, 0.0, 0.0, 0.03, 1], [0.42, 0.03, 0.03, 0.2, 1],
                       [0.56, 0.95, 0.03, 0.03, 1], [0.72, 0.42, 0.46, 0.8, 1], [1.0, 0.9, 0.89, 1.0, 1]]),
    ("acido_verde", "Acid Mask", [[0.0, 0.03, 0.01, 0.06, 1], [0.25, 0.0, 0.12, 0.07, 1], [0.5, 0.02, 0.36, 0.04, 1],
                                  [0.72, 0.3, 0.9, 0.12, 1], [0.86, 0.98, 0.82, 0.98, 1], [1.0, 1.0, 0.93, 1.0, 1]]),
    ("solar", "Solar", [[0.0, 0.02, 0.0, 0.12, 1], [0.24, 0.04, 0.02, 0.85, 1], [0.44, 0.98, 0.03, 0.03, 1],
                        [0.6, 0.08, 0.72, 0.78, 1], [0.78, 0.72, 0.72, 1.0, 1], [1.0, 0.98, 0.95, 1.0, 1]]),
    ("lavanda", "Lavender", [[0.0, 0.0, 0.0, 0.02, 1], [0.35, 0.07, 0.06, 0.16, 1], [0.7, 0.5, 0.47, 0.78, 1],
                             [1.0, 0.97, 0.94, 1.0, 1]]),
]
_PROPIAS = {p[0]: p[2] for p in PALETAS_SINTE}


def claves(pid):
    return [list(k) for k in _PROPIAS[pid]] if pid in _PROPIAS else paletas.claves(pid)


OPC_PALETA = ["personalizada"] + [p[0] for p in PALETAS_SINTE] + paletas.IDS
ETQ_PALETA = ["Custom"] + [p[1] for p in PALETAS_SINTE] + paletas.NOMBRES
DIRECCIONES = ["abajo", "arriba", "derecha", "izquierda"]

# --------------------------------------------------------------------------------------------------- shaders
# frame uv -> scan space and back
MAPA = """uniform int uDir;
vec2 aLinea(vec2 uv){ return uDir == 0 ? vec2(1.0 - uv.y, uv.x) : uDir == 1 ? vec2(uv.y, uv.x)
                           : uDir == 2 ? uv : vec2(1.0 - uv.x, uv.y); }
vec2 aCuadro(vec2 s){ return uDir == 0 ? vec2(s.y, 1.0 - s.x) : uDir == 1 ? vec2(s.y, s.x)
                           : uDir == 2 ? s : vec2(1.0 - s.x, s.y); }
"""

# the picture (and the second one) at the line's resolution, rgb + light. Four taps: a 4K clip doesn't alias.
ENTRA_SRC = GLSL_COMUN + MAPA + """uniform vec2 uPaso; out vec4 fragColor;
void main(){
 vec3 c = vec3(0.0);
 for(int j = 0; j < 2; j++) for(int i = 0; i < 2; i++){
   vec4 t = texture(sTD2DInputs[0], aCuadro(vUV.st + (vec2(i, j) - 0.5)*0.5*uPaso));
   c += max(t.rgb, 0.0)*0.25;                    // premultiplied: a cut-out sits on black
 }
 c = min(c, vec3(4.0));
 fragColor = vec4(c, luma(c)); }"""

# automatic level: mean and spread of the light over an 8x8 grid of a small mip (1x1 target, eased in time)
MEDIDA_SRC = """uniform float uMezcla; out vec4 fragColor;
void main(){
 float m = 0.0, m2 = 0.0;
 for(int j = 0; j < 8; j++) for(int i = 0; i < 8; i++){
   float l = min(textureLod(sTD2DInputs[0], (vec2(i, j) + 0.5)/8.0, 3.0).a, 1.5); m += l; m2 += l*l; }
 m /= 64.0; m2 /= 64.0;
 vec2 a = vec2(m, sqrt(max(m2 - m*m, 0.0)));
 vec2 antes = texelFetch(sTD2DInputs[1], ivec2(0), 0).rg;               // a cut to another shot is taken at once
 float corte = smoothstep(0.06, 0.16, max(abs(a.x - antes.x), abs(a.y - antes.y)));
 fragColor = vec4(mix(antes, a, max(uMezcla, corte)), 0.0, 1.0); }"""

# processing amplifier + keyer: A levelled, B keyed into it (or sent to the oscillator: alpha of the result is A's
# light; the FM light goes in its own pass)
AMPLI_SRC = GLSL_COMUN + """uniform float uAuto, uGan, uBri, uInv, uKey, uKeyT, uKeyS; uniform int uKeyModo;
out vec4 fragColor;
void main(){
 vec4 a = texture(sTD2DInputs[0], vUV.st), b = texture(sTD2DInputs[1], vUV.st);
 vec2 m = texelFetch(sTD2DInputs[2], ivec2(0), 0).rg;
 float L = mix(a.a, (a.a - m.x)/(m.y + 0.06)*0.27 + 0.45, uAuto);
 L = (L - 0.5)*uGan + 0.5 + uBri;
 vec3 c = a.rgb*clamp(L/max(a.a, 0.02), 0.0, 3.0);
 if(uInv > 0.5){ L = 1.0 - L; c = max(vec3(L) - (c - vec3(luma(c))), 0.0); }
 if(uKeyModo == 1 || uKeyModo == 2){
   float k = smoothstep(uKeyT - uKeyS - 1e-3, uKeyT + uKeyS + 1e-3, L);
   k = (uKeyModo == 1 ? 1.0 - k : k)*uKey;
   c = mix(c, b.rgb, k); L = mix(L, b.a, k);
 } else if(uKeyModo == 3){ c = mix(c, abs(c - b.rgb), uKey); L = mix(L, abs(L - b.a), uKey); }
 fragColor = vec4(c, clamp(L, 0.0, 1.5)); }"""

# r = the light that rings the oscillator (soft, so a video's noise doesn't trigger it), g = the light that bends it
SUAVE_SRC = """uniform vec2 uPaso; uniform float uRadio, uPrimera, uFMB; out vec4 fragColor;
void main(){
 float s = max(uRadio, 0.01), w = 0.0; vec2 v = vec2(0.0);
 for(int i = -8; i <= 8; i++){
   float d = float(i)*max(s/3.2, 0.35);
   float g = exp(-0.5*d*d/(s*s));
   vec4 t = texture(sTD2DInputs[0], vUV.st + uPaso*d);
   vec2 x = t.rg;
   if(uPrimera > 0.5) x = vec2(t.a, mix(t.a, texture(sTD2DInputs[1], vUV.st + uPaso*d).a, uFMB));
   v += x*g; w += g; }
 fragColor = vec4(v/w, 0.0, 1.0); }"""

# one texel per line: what this line's patch is. r = frequency factor, g = ring amount, b = leak per sample, a = how
# far off its oscillator is. Ring -1 = only the held light is left. Slabs: groups of lines that take another patch, each on its own clock.
LINEA_SRC = GLSL_COMUN + """uniform float uLosas, uLosasN, uPasoL, uBarrido, uOsc, uFuga, uFugaVar, uMuestras, uRudo, uPasoR;
uniform float uSemilla; out vec4 fragColor;
void main(){
 float y = vUV.t, linea = floor(gl_FragCoord.y);
 float f = 1.0, osc = uOsc, fuga = uFuga;
 float s = y*uLosasN + uBarrido; s += 0.3*sin(s*2.1 + uSemilla) + 0.2*sin(s*0.9 + 1.7);
 float celda = floor(s);
 float dura = 1.0 + floor(h21(vec2(celda, 3.1 + uSemilla))*3.0);          // steps this slab holds its patch
 float k = floor((uPasoL + h21(vec2(celda, 8.7))*dura)/dura);
 vec2 r = h22(vec2(celda + 0.5, k + 17.0 + uSemilla));
 if(r.x < uLosas){
   if(r.y < 0.2){ osc = 0.0; fuga *= 0.3; }                               // the clean picture
   else if(r.y < 0.42){ f = 3.0; osc = max(osc, 0.9); }                   // fine lines
   else if(r.y < 0.62){ f = 0.55; osc = max(osc, 0.9); }                  // wide echoes
   else if(r.y < 0.84){ osc *= 0.25; fuga = max(fuga*1.3, 0.3); }        // leaking light
   else { osc = -1.0; fuga = max(fuga, 0.12); }                 // only the highlights
 }
 // neighbouring lines leak alike, with some that run much further (the spikes)
 float n = 0.5 + 0.5*TDSimplexNoise(vec2(linea*0.045, uPasoR*0.13 + uSemilla));
 float h = h21(vec2(linea, floor(uPasoR*0.5) + 5.0));
 float largo = fuga*mix(1.0, 0.25 + 0.9*n + 0.9*h*h*h, uFugaVar);
 float d = largo > 1e-3 ? 1.0/(largo*uMuestras) : 4.0;
 // every line's oscillator is a little off: the echoes get ragged further from their edge. Mostly in small groups of
 // lines (steps, like the reference), a little line by line, and now and then one line far off (the dashes).
 float gr = floor(linea/4.0 + h21(vec2(floor(linea/16.0), 2.0)));
 float h1 = h21(vec2(linea, uPasoR + 71.0)) - 0.5, h2 = h21(vec2(gr, floor(uPasoR/3.0) + 31.0)) - 0.5;
 float rg = TDSimplexNoise(vec2(linea*0.05, uPasoR*0.08 + 40.0))*0.28 + h2*0.4 + h1*0.22;
 rg = (rg + step(0.94, h21(vec2(linea, floor(uPasoR/4.0) + 11.0)))*h1*3.0)*uRudo;
 fragColor = vec4(f, osc, d, rg); }"""

# colorizer: flat levels of light -> colours. rgb = colour, a = the light the comparator sees (with line noise)
COLOR_SRC = GLSL_COMUN + paletas.GLSL + """uniform float uBandas, uDuro, uPalDesp, uCroma, uGiro, uSepara, uBlanco, uUmbral, uRudo, uPasoR;
uniform int uModo; uniform vec3 uLuz; out vec4 fragColor;
float bandas(float x){
 if(uBandas < 1.5) return x;
 float b = clamp(x, 0.0, 1.0)*uBandas, q = floor(b), f = b - q;
 float w = 0.5*(1.0 - uDuro) + 0.03;
 return mix(x, (q + smoothstep(1.0 - 2.0*w, 1.0, f))/uBandas + 0.5/uBandas*step(0.5, uBandas)*uDuro*step(0.02, x), max(uDuro, 0.15)); }
void main(){
 vec4 a = texture(sTD2DInputs[0], vUV.st);
 float Ls = texture(sTD2DInputs[1], vUV.st).r;
 vec4 ln = texelFetch(sTD2DInputs[2], ivec2(0, int(gl_FragCoord.y)), 0);
 // flat areas read a wide average, edges the picture itself: a compressed clip's blocks don't show in the cuts
 vec2 px = 1.0/vec2(textureSize(sTD2DInputs[1], 0)); float Lw = Ls*2.0, w0 = 2.0;
 for(int i = 0; i < 8; i++){ float an = float(i)*0.7854; vec2 o = vec2(cos(an)*1.5, sin(an))*(i % 2 == 0 ? 9.0 : 4.5);
   float l = texture(sTD2DInputs[1], vUV.st + o*px).r, w = exp(-abs(l - Ls)*24.0); Lw += l*w; w0 += w; }
 Lw /= w0;
 float L = mix(Lw, a.a, smoothstep(0.035, 0.11, abs(a.a - Lw)));
 L = clamp(L + (h21(gl_FragCoord.xy + vec2(uPasoR*1.7, 3.0)) - 0.5)*0.02, 0.0, 1.0);        // a comparator is never clean
 vec3 cro = a.rgb - vec3(luma(a.rgb));
 vec3 c;
 if(uModo == 0){                                         // palette: levels of light through the ramp
   float x = bandas(L) + uPalDesp;
   x = 1.0 - abs(fract(x*0.5)*2.0 - 1.0);
   c = rampa(clamp(x, 0.0, 1.0)).rgb;
 } else if(uModo == 1){                                  // channels: each colour gun is its own comparator
   vec3 fase = L*max(uBandas, 1.0)*0.5 + uPalDesp + vec3(0.0, 0.333, 0.667)*uSepara;
   vec3 v = 0.5 - 0.5*cos(6.2831853*fase);
   float w = 0.5*(1.0 - uDuro) + 0.03;
   c = smoothstep(vec3(0.5 - w), vec3(0.5 + w), v)*mix(1.0, smoothstep(0.02, 0.16, L), 0.85);
 } else {                                                // the video's own colours, in levels
   float q = bandas(L);
   c = a.rgb*(q/max(luma(a.rgb), 0.03));
   c = min(c, vec3(1.4));
 }
 // the picture's own chroma, turned like a synth's hue knob
 float an = uGiro*6.2831853, ca = cos(an), sa = sin(an);
 mat3 M = mat3(0.299 + 0.701*ca + 0.168*sa, 0.299 - 0.299*ca - 0.328*sa, 0.299 - 0.300*ca + 1.25*sa,
               0.587 - 0.587*ca + 0.330*sa, 0.587 + 0.413*ca + 0.035*sa, 0.587 - 0.588*ca - 1.05*sa,
               0.114 - 0.114*ca - 0.497*sa, 0.114 - 0.114*ca + 0.292*sa, 0.114 + 0.886*ca - 0.203*sa);
 if(uModo != 2) c = max(c + cro*uCroma*1.6, 0.0);
 c = max(M*c, 0.0);
 c = mix(c, uLuz*(0.86 + 0.14*L), smoothstep(uBlanco - 0.05, uBlanco + 0.05, L)*step(uBlanco, 0.995));   // clipped highlights
 float ruido = (h21(vec2(gl_FragCoord.y, uPasoR + 7.0)) - 0.5)*uRudo*0.05;
 float T = Ls + ruido;
 c *= mix(1.0, smoothstep(uUmbral - 0.02, uUmbral + 0.04, T), step(ln.g, -0.5));                       // a slab with only the highlights
 fragColor = vec4(c, T); }"""

# what the scans start from: the oscillator's frequency at each sample (cycles per sample), one channel
FREC_SRC = """uniform float uCiclos, uFM; out vec4 fragColor;
void main(){
 ivec2 p = ivec2(gl_FragCoord.xy);
 float fm = texelFetch(sTD2DInputs[0], p, 0).g;
 fragColor = vec4(uCiclos/float(textureSize(sTD2DInputs[0], 0).x)*texelFetch(sTD2DInputs[1], ivec2(0, p.y), 0).r
                  *exp2(uFM*(clamp(fm, 0.0, 1.2) - 0.35)*2.0)); }"""
# and the light that leaks
LUZ_SRC = """uniform float uFugaT; out vec4 fragColor;
void main(){ vec4 c = texelFetch(sTD2DInputs[0], ivec2(gl_FragCoord.xy), 0);
 fragColor = vec4(c.rgb*smoothstep(uFugaT - 0.04, uFugaT + 0.04, c.a), 1.0); }"""

# Prefix scans, four samples a pass (1024 samples take 5 passes): after the pass with step uD a sample holds the
# result of the 4 x uD samples up to it.
SUMA_SRC = """uniform int uD; out vec4 fragColor;
void main(){
 ivec2 p = ivec2(gl_FragCoord.xy); float v = 0.0;
 for(int i = 0; i < 4; i++){ int x = p.x - i*uD; if(x >= 0) v += texelFetch(sTD2DInputs[0], ivec2(x, p.y), 0).r; }
 fragColor = vec4(v); }"""
# running maximum that loses the line's decay per sample (uSentido: 1 along the scan, 2 against it, 3 both)
FUGA_SRC = """uniform int uD, uSentido; out vec4 fragColor;
void main(){
 ivec2 p = ivec2(gl_FragCoord.xy); int n = textureSize(sTD2DInputs[0], 0).x;
 vec3 v = texelFetch(sTD2DInputs[0], p, 0).rgb;
 float d = texelFetch(sTD2DInputs[1], ivec2(0, p.y), 0).b*float(uD);
 for(int i = 1; i < 4; i++){
   int x = p.x - i*uD;
   if((uSentido & 1) != 0 && x >= 0) v = max(v, texelFetch(sTD2DInputs[0], ivec2(x, p.y), 0).rgb - d*float(i));
   x = p.x + i*uD;
   if((uSentido & 2) != 0 && x < n) v = max(v, texelFetch(sTD2DInputs[0], ivec2(x, p.y), 0).rgb - d*float(i)); }
 fragColor = vec4(v, 1.0); }"""

# the edges that restart the oscillator: the sample where the light falls under the threshold (each colour channel
# has its own), 0 elsewhere (the start of the line). Whole numbers up to 2048 are exact in half floats.
BORDE_SRC = """uniform vec3 uUmbrales; out vec4 fragColor;
void main(){
 ivec2 p = ivec2(gl_FragCoord.xy);
 float l = texelFetch(sTD2DInputs[0], p, 0).a, a = texelFetch(sTD2DInputs[0], ivec2(max(p.x - 1, 0), p.y), 0).a;
 fragColor = vec4(float(p.x)*vec3(lessThanEqual(vec3(l), uUmbrales))*vec3(greaterThan(vec3(a), uUmbrales)), 1.0); }"""
ULTIMO_SRC = """uniform int uD; out vec4 fragColor;
void main(){
 ivec2 p = ivec2(gl_FragCoord.xy); vec4 v = vec4(0.0);
 for(int i = 0; i < 4; i++){ int x = p.x - i*uD; if(x >= 0) v = max(v, texelFetch(sTD2DInputs[0], ivec2(x, p.y), 0)); }
 fragColor = v; }"""
COPIA_SRC = "out vec4 fragColor; void main(){ fragColor = texelFetch(sTD2DInputs[0], ivec2(gl_FragCoord.xy), 0); }"

# the patch: held colour, ringing, leak. Units 3-5 by hand: the lines, the previous frame, the leak.
PARCHE_SRC = GLSL_COMUN + """uniform sampler2D uLn, uAntes, uFugas;
uniform vec3 uUmbrales, uTinteOsc; uniform float uAncho, uSierra, uDesfase, uRueda, uAmarre, uMuere, uColorOsc, uFondo, uPiso;
uniform float uSuave, uFugaK, uEstela, uAnchoL; out vec4 fragColor;
void main(){
 ivec2 p = ivec2(gl_FragCoord.xy);
 vec4 b = texelFetch(sTD2DInputs[0], p, 0), a = texelFetch(sTD2DInputs[1], p, 0);
 ivec3 e = ivec3(texelFetch(sTD2DInputs[2], p, 0).rgb + 0.5);           // where each channel's last edge is
 vec3 tr = vec3(e.r > 0 ? texelFetch(sTD2DInputs[1], ivec2(e.r, p.y), 0).r : 0.0,
                e.g > 0 ? texelFetch(sTD2DInputs[1], ivec2(e.g, p.y), 0).r : 0.0,
                e.b > 0 ? texelFetch(sTD2DInputs[1], ivec2(e.b, p.y), 0).r : 0.0);
 vec4 ln = texelFetch(uLn, ivec2(0, p.y), 0);
 vec4 ap = texelFetch(sTD2DInputs[1], ivec2(max(p.x - 1, 0), p.y), 0);
 float f = p.x > 0 ? a.r - ap.r : a.r;                                  // cycles per sample here
 vec3 ph = vec3(a.r) - uAmarre*tr;                                      // cycles since the edge
 vec3 des = ln.a*(1.0 - exp(-max(ph, 0.0)*0.22));                       // ragged further from it, never lost
 vec3 x = ph + des + uRueda - vec3(0.0, 1.0, 2.0)/3.0*uDesfase;
 vec3 fr = fract(x);
 float w = clamp(uAncho + uAnchoL*(clamp(b.a, 0.0, 1.0) - 0.25), 0.04, 0.96), aa = clamp(f*1.1, 0.004, 0.45);
 vec3 pul = smoothstep(vec3(0.0), vec3(aa), fr)*(1.0 - smoothstep(vec3(w), vec3(w + aa), fr))
          + smoothstep(vec3(1.0 - aa*0.5), vec3(1.0), fr)*0.5;
 pul *= mix(vec3(1.0), 1.0 - 0.85*clamp(fr/w, 0.0, 1.0), uSierra);      // sharp front, fading tail
 pul = mix(pul, vec3(w*mix(1.0, 0.6, uSierra)), smoothstep(0.35, 0.6, f));   // too fine to draw: its mean
 vec3 amp = 1.0 - smoothstep(uUmbrales - vec3(uSuave + 1e-3), uUmbrales, vec3(b.a));
 amp *= uPiso > 0.0 ? smoothstep(uPiso - 0.03, uPiso + 0.03, b.a) : 1.0;
 amp *= max(ln.g, 0.0)*exp(-max(ph, 0.0)*uMuere);
 float mx = max(max(b.r, b.g), b.b);
 vec3 tono = mix(vec3(1.0), b.rgb/max(mx, 1e-3), smoothstep(0.06, 0.4, mx)*uColorOsc);
 vec3 c = mix(b.rgb, b.rgb*uFondo + pul*uTinteOsc*tono, clamp(amp, 0.0, 1.0));
 if(uFugaK > 0.0) c = max(c, max(texelFetch(uFugas, p, 0).rgb, 0.0)*uFugaK);
 c = max(c, texelFetch(uAntes, p, 0).rgb*uEstela - 0.004*step(0.001, uEstela));
 fragColor = vec4(c, 1.0); }"""

# back to the frame: lines, colour bandwidth, misregistered guns, peaking, glow
SALE_SRC = GLSL_COMUN + MAPA + """uniform float uScan, uBorde, uFranja, uBlando, uHalo, uExpo, uSat, uGrano, uCuadro;
uniform vec3 uTinte; out vec4 fragColor;
vec2 T;
vec3 lee(vec2 s){                                       // sharp-bilinear across the lines, linear along them
 float l = s.y*T.y - 0.5, f = fract(l);
 float px = max(fwidth(s.y*T.y), 1e-3);
 f = clamp((f - 0.5)/clamp(px, 0.25, 1.0) + 0.5, 0.0, 1.0);
 return texture(sTD2DInputs[0], vec2(s.x, (floor(l) + 0.5 + f)/T.y)).rgb; }
void main(){
 T = vec2(textureSize(sTD2DInputs[0], 0));
 vec2 s = aLinea(vUV.st), dx = vec2(1.0/T.x, 0.0);
 vec3 c = lee(s);
 if(uFranja != 0.0){ c.r = lee(s - dx*uFranja).r; c.b = lee(s + dx*uFranja).b; }
 float Y = luma(c);
 if(uBlando > 0.0){                                     // analog colour is softer than its light
   vec3 m = vec3(0.0); float w = 0.0;
   for(int i = -4; i <= 4; i++){ float g = exp(-float(i*i)*0.12); m += lee(s + dx*float(i)*uBlando)*g; w += g; }
   m /= w; vec3 cro = m - vec3(luma(m));
   c = max(vec3(Y) + cro, 0.0);
 }
 if(uBorde > 0.0){ float m = 0.5*(luma(lee(s - dx*2.0)) + luma(lee(s + dx*2.0)));
   c = max(c + (Y - m)*uBorde, 0.0); }
 float l = fract(s.y*T.y) - 0.5;
 float raya = mix(1.0, (0.45 + 0.75*exp(-l*l*12.0)), uScan*smoothstep(0.7, 0.4, fwidth(s.y*T.y)));
 c *= mix(raya, 1.0, 0.35*clamp(Y, 0.0, 1.0));          // bright lines grow and close the gap
 if(uHalo > 0.0){
   vec3 h = textureLod(sTD2DInputs[0], s, 3.0).rgb*0.5 + textureLod(sTD2DInputs[0], s, 4.5).rgb*0.3 + textureLod(sTD2DInputs[0], s, 6.0).rgb*0.2;
   c += h*h*uHalo; }
 c *= uExpo; float L = luma(c);
 c = max(mix(vec3(L), c, uSat), 0.0)*uTinte;
 c += (h21(gl_FragCoord.xy + vec2(uCuadro*3.7, uCuadro*1.3)) - 0.5)*uGrano*0.25;
 fragColor = TDOutputSwizzle(vec4(max(c, 0.0), 1.0)); }"""

# the old tape over everything: what a worn video recorder does to a picture, measured in SD pixels (u = 1/480 of the
# short side), so it looks the same at any size. Every amount already comes multiplied by Vintage.
CINTA_SRC = GLSL_COMUN + """uniform float uSuavC, uCorre, uTiembla, uRuidoC, uGotas, uLavado, uEco, uBanda, uParpadeo, uTV, uTc, uPasoC;
uniform int uVertical; out vec4 fragColor;
vec3 en(vec2 q){ return min(texture(sTD2DInputs[0], uVertical == 1 ? vec2(q.y, 1.0 - q.x) : q).rgb, vec3(1.6)); }
vec3 yiq(vec3 c){ return vec3(luma(c), dot(c, vec3(0.596, -0.274, -0.322)), dot(c, vec3(0.211, -0.523, 0.312))); }
float ruidoX(float x, float fila, float paso){                       // noise that runs along the line
 float i = floor(x), f = x - i; f = f*f*(3.0 - 2.0*f);
 return mix(h21(vec2(i, fila + paso*1.37)), h21(vec2(i + 1.0, fila + paso*1.37)), f) - 0.5; }
void main(){
 vec2 res = uTDOutputInfo.res.zw;
 vec2 q = uVertical == 1 ? vec2(1.0 - vUV.t, vUV.s) : vUV.st;         // x along the tape's lines
 vec2 tam = uVertical == 1 ? res.yx : res;
 float u = min(res.x, res.y)/480.0; vec2 px = u/tam;                  // one SD pixel
 float fila = floor(q.y/px.y), x = q.x/px.x;
 // time base: the lines don't start at the same place (slow waves, a fast tremble, a bend at the head switch)
 float d = TDSimplexNoise(vec2(fila*0.012, uTc*0.7))*1.1 + TDSimplexNoise(vec2(fila*0.16, uTc*7.0))*0.45
         + (h21(vec2(fila, uPasoC + 3.0)) - 0.5)*0.5;
 float cabeza = smoothstep(9.0, 0.0, fila);
 d += cabeza*cabeza*(9.0 + 5.0*h21(vec2(uPasoC, 5.0)));
 // a tracking band that climbs slowly
 float yb = fract(uTc*0.071 + 0.35)*1.5 - 0.25, b = exp(-pow((q.y - yb)*13.0, 2.0))*uBanda;
 d += b*(4.0*ruidoX(uTc*3.0, floor(fila/3.0), uPasoC) + 2.0);
 q.x += d*uTiembla*px.x;
 // light: about 250 lines of detail, with the recorder's overshoot; colour: ten times less, late, shared by two lines
 float Y = 0.0, w = 0.0, Yb = 0.0, wb = 0.0; vec2 C = vec2(0.0); float wc = 0.0;
 for(int i = -3; i <= 3; i++){ float g = exp(-float(i*i)*0.35);
   float l = luma(en(q + vec2(float(i)*1.15*uSuavC*px.x, 0.0))); Y += l*g; w += g; }
 Y /= w;
 for(int i = -4; i <= 4; i++){ float o = float(i)*2.5 - 3.0, g = exp(-float(i*i)*0.13);
   vec3 v = yiq(en(q + vec2(o*uCorre*px.x, (i % 2 == 0 ? 0.6 : -0.6)*px.y*min(uCorre, 1.5)))); C += v.yz*g; Yb += v.x*g; wc += g; }
 C /= wc; Yb /= wc;
 Y += (Y - Yb)*0.28*min(uSuavC, 1.5);
 Y += (luma(en(q - vec2(13.0*px.x, 0.0))) - 0.25)*0.09*uEco;           // the antenna's ghost
 // tape noise: short streaks in the light, wide blotches in the colour, stronger in the darks and mid tones
 float fino = ruidoX(x/2.2, fila, uPasoC) + 0.6*ruidoX(x/7.0, fila + 900.0, uPasoC);
 float dondeR = mix(1.0, 0.45, smoothstep(0.35, 0.95, Y));
 Y += fino*0.15*uRuidoC*dondeR*(1.0 + 3.0*b);
 vec2 mancha = vec2(ruidoX(x/16.0, floor(fila/2.0) + 200.0, uPasoC), ruidoX(x/16.0, floor(fila/2.0) + 500.0, uPasoC));
 C += mancha*0.11*uRuidoC*(1.0 + 2.0*b);
 C *= 1.0 - 0.35*min(b, 1.0);
 // dropouts: a few lines lose the signal for a moment (a bright head and a tail)
 float s1 = h21(vec2(fila, uPasoC + 41.0)), ini = h21(vec2(fila + 0.5, uPasoC + 17.0))*tam.x/u;
 float largo = 12.0 + 70.0*h21(vec2(fila, uPasoC + 77.0)), k = (x - ini)/largo;
 float gota = step(1.0 - 0.006*uGotas - 0.05*b*uGotas, s1)*step(0.0, k)*exp(-max(k, 0.0)*3.0)*step(k, 1.4);
 Y = mix(Y, 0.95, gota*0.75*step(0.25, h21(vec2(floor(x/1.5), fila + uPasoC)))); C *= 1.0 - gota;
 Y += cabeza*fino*0.8*min(uTiembla, 1.0);
 vec3 c = vec3(Y + 0.956*C.x + 0.619*C.y, Y - 0.272*C.x - 0.647*C.y, Y - 1.106*C.x + 1.703*C.y);
 // age: washed blacks, whites that don't reach the top, a warm magenta drift, tired colour, an uneven lamp
 float L = luma(c), f = uLavado;
 c = mix(c, vec3(L), 0.2*min(f, 2.0));
 c = max(c, 0.0); c = mix(c, c/(1.0 + 0.16*c), min(f, 1.0));
 c = c*(1.0 - 0.07*f*vec3(0.55, 0.9, 1.25)) + vec3(0.042, 0.030, 0.040)*f*(1.0 - clamp(L, 0.0, 1.0));
 float lt = q.y/px.y*0.5, ft = fract(lt) - 0.5;                        // 240 visible lines, thinner where it is dark
 c *= 1.0 - uTV*0.42*smoothstep(0.42, 0.22, fwidth(lt))*(1.0 - 0.6*clamp(L, 0.0, 1.0))*(1.0 - exp(-ft*ft*13.0));
 vec2 v = vUV.st - 0.5; c *= 1.0 - 0.55*min(f, 1.5)*dot(v, v);
 c *= 1.0 + uParpadeo*(0.05*TDSimplexNoise(vec2(uTc*5.0, 2.0)) + 0.03*(h21(vec2(uPasoC, 9.0)) - 0.5) + 0.05*sin(6.2831853*(q.y*0.8 + uTc*0.31)));
 fragColor = TDOutputSwizzle(vec4(max(c, 0.0), 1.0)); }"""

# --------------------------------------------------------------------------------------------------- looks
# patches read from the reference. A look sets every key of PATRON (the ones it doesn't name go back to these).
PATRON = dict(modo_color="paleta", paleta="nexo", bandas=6.0, dureza=0.75, separa=1.0, croma=0.35, giro=0.0, blanco=0.86,
            osc=1.0, ciclos=11.0, umbral=0.74, suave_osc=0.05, piso=0.0, ancho=0.42, ancho_luz=0.3, sierra=0.75, fm=0.7,
            amarre=1.0, amortigua=0.0, desfase=0.0, color_osc=0.8, fondo=0.3, rugoso=0.4,
            fuga=0.0, fuga_nivel=1.0, fuga_umbral=0.7, fuga_var=0.8, fuga_dir="con", losas=0.0)
LOOKS = [
    ("eco", "Contour Echo", {}),
    ("mascara", "Acid Mask", dict(paleta="acido_verde", bandas=5.0, croma=0.1, ciclos=26.0, umbral=0.72, ancho=0.34,
                                  sierra=0.2, fm=1.4, color_osc=0.25, fondo=0.55, rugoso=0.35, blanco=0.84, losas=0.35)),
    ("trama", "RGB Weave", dict(paleta="lavanda", bandas=0.0, dureza=0.3, croma=0.2, ciclos=24.0, umbral=0.78, ancho=0.36,
                                sierra=0.0, desfase=1.0, color_osc=0.0, fondo=0.25, fm=0.5, rugoso=0.3, blanco=0.86)),
    ("goteo", "Light Drip", dict(paleta="lavanda", bandas=0.0, dureza=0.2, croma=0.9, osc=0.0, fuga=0.4, fuga_nivel=0.95,
                                 fuga_umbral=0.62, fuga_var=0.7, blanco=0.9)),
    ("destello", "Highlights", dict(paleta="lavanda", bandas=3.0, dureza=0.5, croma=0.3, osc=0.55, ciclos=95.0, umbral=0.62,
                                    piso=0.3, ancho=0.4, sierra=0.2, fondo=0.1, fuga=0.16, fuga_umbral=0.72, fuga_var=1.0,
                                    fuga_dir="ambos", blanco=0.75, losas=0.55)),
    ("solar", "Solar Head", dict(paleta="solar", bandas=6.0, dureza=0.9, croma=0.15, osc=0.7, ciclos=90.0, umbral=0.2,
                                 ancho=0.4, sierra=0.0, fondo=0.7, fm=0.2, rugoso=0.05, blanco=0.8)),
    ("canales", "Colour Guns", dict(modo_color="canales", bandas=3.0, dureza=0.85, separa=1.0, croma=0.0, osc=0.8,
                                    ciclos=40.0, umbral=0.35, desfase=0.6, ancho=0.4, sierra=0.1, color_osc=0.5, blanco=0.88)),
    ("sucio", "Broken Patch", dict(paleta="nexo", ciclos=16.0, umbral=0.66, rugoso=1.0, fuga=0.18, fuga_umbral=0.66, fuga_var=1.0,
                                   losas=0.75, fm=1.1)),
    ("video", "Video Colours", dict(modo_color="video", bandas=5.0, dureza=0.55, ciclos=18.0, umbral=0.6, fondo=0.5,
                                    color_osc=1.0, sierra=0.6, rugoso=0.4, blanco=1.0, losas=0.2)),
]
VALORES_LOOK = {k: dict(PATRON, **v) for k, _, v in LOOKS}
CICLO = [k for k, _, _ in LOOKS]


def _f(name, label, lo, hi, page, help="", **kw):
    return P(name, "float", PATRON[name], label, lo, hi, page=page, help=help, **kw)


@register
class VideoSynth(FXBase):
    TYPE, LABEL = "fx.video_synth", "Video Synth"
    BASE = "videosynth"
    ORDER = 625
    PAGINAS_RACK = True
    HELP = ("The image through an analog video synthesizer: a colorizer turns its light into flat colours, and an "
            "oscillator that restarts at every edge draws echoes of its outline, line by line. Bright parts leak along "
            "the lines, slabs of the frame jump to other patches, and a second video can be keyed in or bend the lines. "
            "Start with Look; Auto Looks jumps between them in time or on the beat.")
    PARAMS = [
        # Look
        P("look", "menu", "eco", "Look", page="Look", options=CICLO, option_labels=[n for _, n, _ in LOOKS],
          help="A ready patch: choosing one sets the Colour, Lines, Leak and Slabs knobs. Then move anything."),
        P("auto", "menu", "no", "Auto Looks", page="Look", options=["no", "tiempo", "beat", "kick"],
          option_labels=["Off", "Per second", "Per beat", "On kicks"],
          help="Jumps between the looks by itself. While it runs, the look's knobs follow the look, not your values "
               "(knobs with an expression or animation keep it)."),
        P("auto_vel", "float", 1.0, "Look Rate", 0.05, 16, page="Look",
          help="Jumps per second, or per beat (0.25 = every 4 beats). On kicks: 1 = every kick, 0.5 = every two."),
        P("auto_vuelve", "float", 0.35, "Return", 0, 1, page="Look",
          help="How often an automatic jump goes back to the chosen Look instead of a new one."),
        P("romper", "float", 0.0, "Break", 0, 1, page="Look",
          help="Live: breaks the frame into slabs, on top of any look."),
        P("derretir", "float", 0.0, "Melt", 0, 1, page="Look", help="Live: the light runs down the lines, on top of any look."),
        P("apretar", "float", 0.0, "Squeeze", -3, 3, page="Look",
          help="Live: more, finer stripes (+) or fewer and wider ones (-), in octaves."),
        P("direccion", "menu", "abajo", "Scan", page="Look", options=DIRECCIONES,
          option_labels=["Down", "Up", "Right", "Left"],
          help="Where the lines run. Down = like a TV set lying on its side (the echoes fall from the edges)."),
        P("lineas", "int", 480, "Lines", 120, 1080, page="Look", help="Lines across the short side of the picture."),
        # Picture
        P("auto_nivel", "float", 0.6, "Auto Level", 0, 1, page="Picture",
          help="Evens out dark or flat videos so the thresholds work on any clip."),
        P("contraste", "float", 1.1, "Contrast", 0.2, 4, page="Picture"),
        P("brillo", "float", 0.0, "Brightness", -0.6, 0.6, page="Picture"),
        P("suaviza", "float", 1.6, "Smooth", 0, 12, page="Picture",
          help="Softens the light the oscillator reads (not the picture): fewer, cleaner echoes on noisy video."),
        P("invertir", "bool", False, "Invert", page="Picture"),
        # Colour
        P("modo_color", "menu", "paleta", "Colour", page="Colour", options=["paleta", "canales", "video"],
          option_labels=["Palette", "RGB Guns", "Video"],
          help="Palette = levels of light through a palette. RGB Guns = each gun switches at its own light. "
               "Video = the clip's colours."),
        P("paleta", "menu", "nexo", "Palette", page="Colour", options=OPC_PALETA, option_labels=ETQ_PALETA,
          help="Edit the keys in the right panel to make your own (Custom)."),
        P("claves", "rampa", claves("nexo"), "Keys", page="Colour"),
        _f("bandas", "Levels", 0, 16, "Colour", "How many flat levels the light is cut into (0 = smooth)."),
        _f("dureza", "Hardness", 0, 1, "Colour", "Hard cuts between levels, or soft ones."),
        _f("separa", "Gun Split", 0, 2, "Colour", "RGB Guns: how far apart the three guns switch."),
        _f("croma", "Clip Col.", 0, 2, "Colour", "Adds the clip's own colour on top of the palette."),
        _f("giro", "Hue", -1, 1, "Colour"),
        P("pal_desp", "float", 0.0, "Shift", -2, 2, page="Colour", help="Slides the light along the colours."),
        _f("blanco", "White Cut", 0.2, 1, "Colour", "Light over this burns to the Highlight colour (1 = never)."),
        P("luz", "rgb", [0.93, 0.9, 1.0], "Highlight", page="Colour"),
        # Lines
        _f("osc", "Ring", 0, 1, "Lines", "How much the dark parts ring."),
        _f("ciclos", "Echoes", 1, 160, "Lines", "Stripes along a whole line: few = wide echoes, many = fine lines."),
        _f("umbral", "Threshold", 0, 1.1, "Lines", "Over this light the picture holds; under it, it rings."),
        _f("suave_osc", "Softness", 0, 0.5, "Lines"),
        _f("piso", "Floor", 0, 0.8, "Lines", "Keeps what is darker than this quiet (0 = everything rings)."),
        _f("ancho", "Width", 0.04, 0.96, "Lines"),
        _f("ancho_luz", "Fatten", -1, 2, "Lines", "Brighter parts draw thicker stripes."),
        _f("sierra", "Tail", 0, 1, "Lines", "0 = flat stripes, 1 = a sharp front with a fading tail."),
        _f("fm", "Bend", -3, 3, "Lines", "The light changes the frequency, so the stripes bend over the shapes."),
        _f("amarre", "Edge Lock", 0, 1, "Lines", "1 = every edge restarts the stripes (echoes of the outline)."),
        _f("amortigua", "Damping", 0, 2, "Lines", "The echoes die out away from their edge."),
        _f("desfase", "RGB Phase", 0, 2, "Lines", "Each colour rings at its own moment (1 = red, green, blue weave)."),
        _f("color_osc", "Line Col.", 0, 1, "Lines", "The stripes take the picture's colour."),
        _f("fondo", "Backdrop", 0, 1, "Lines", "How much picture is left between the stripes."),
        _f("rugoso", "Ragged", 0, 2, "Lines", "Every line is a bit off: jagged, broken echoes."),
        P("rueda", "float", 0.0, "Roll", -4, 4, page="Lines", help="The stripes travel along the lines (cycles per second)."),
        P("tinte_osc", "rgb", [0.82, 0.84, 1.0], "Line Tint", page="Lines"),
        # Leak
        _f("fuga", "Leak", 0, 1.5, "Leak", "Bright parts run along the lines, this far (1 = the whole frame)."),
        _f("fuga_nivel", "Leak Level", 0, 1.5, "Leak"),
        _f("fuga_umbral", "Leak From", 0, 1.1, "Leak", "Only light over this leaks."),
        _f("fuga_var", "Uneven", 0, 1, "Leak", "Every line leaks a different length: drips and spikes."),
        P("fuga_dir", "menu", PATRON["fuga_dir"], "Leak Way", page="Leak", options=["con", "contra", "ambos"],
          option_labels=["With the scan", "Against", "Both"]),
        # Slabs
        _f("losas", "Slabs", 0, 1, "Slabs", "How much of the frame jumps to another patch (clean, fine, wide, leak, highlights)."),
        P("losas_n", "float", 7.0, "Count", 1, 40, page="Slabs"),
        P("losas_vel", "float", 6.0, "Rate", 0, 30, page="Slabs", help="Patch changes per second, or per beat with Sync."),
        P("losas_barrido", "float", 0.15, "Sweep", -3, 3, page="Slabs", help="The slabs slide across the picture."),
        P("losas_sync", "menu", "tiempo", "Sync", page="Slabs", options=["tiempo", "beat"],
          option_labels=["Seconds", "Beats"]),
        P("semilla", "float", 0.0, "Seed", 0, 100, page="Slabs"),
        # Key
        P("key_modo", "menu", "no", "Second Video", page="Mix",
          options=["no", "oscuro", "claro", "diferencia", "dobla"],
          option_labels=["Off", "In the darks", "In the lights", "Difference", "Bends the lines"],
          help="What the second video does: fills the dark or the bright parts, or its light bends the stripes."),
        P("key", "float", 1.0, "Amount", 0, 1, page="Mix"),
        P("key_umbral", "float", 0.45, "Key Level", 0, 1, page="Mix"),
        P("key_suave", "float", 0.06, "Key Soft", 0, 0.5, page="Mix"),
        P("key_op", "str", "", "Video Node", page="Mix",
          help="Name of the node with the second video. Empty = the first Movie File In, Video Bank or Webcam that "
               "isn't already in the rack's picture."),
        # Output
        P("scan", "float", 0.35, "Scanlines", 0, 1, page="Output"),
        P("realce", "float", 0.4, "Peaking", 0, 2, page="Output", help="Bright and dark outlines on every edge."),
        P("franja", "float", 1.2, "Fringe", -8, 8, page="Output", help="Red and blue misregistered along the lines."),
        P("blando", "float", 0.8, "Col. Blur", 0, 4, page="Output", help="Analog colour: softer than the light."),
        P("estela", "float", 0.0, "Trails", 0, 0.98, page="Output"),
        P("halo", "float", 0.0, "Glow", 0, 1.5, page="Output"),
        P("exposicion", "float", 1.0, "Exposure", 0, 3, page="Output"),
        P("saturacion", "float", 1.1, "Saturate", 0, 2, page="Output"),
        P("grano", "float", 0.12, "Noise", 0, 1, page="Output"),
        P("tinte", "rgb", [1.0, 1.0, 1.0], "Tint", page="Output"),
        # Tape
        P("cinta", "float", 0.5, "Vintage", 0, 2, page="Tape",
          help="The whole old-tape layer: 0 = off, 0.5 = a well kept tape, 1 = worn, 2 = ruined."),
        P("cinta_suave", "float", 1.0, "Softness", 0, 3, page="Tape", help="The soft light of a home recorder."),
        P("cinta_corre", "float", 1.0, "Bleed", 0, 4, page="Tape", help="The colour smears and arrives late."),
        P("cinta_tiembla", "float", 1.0, "Wobble", 0, 5, page="Tape", help="The lines tremble sideways."),
        P("cinta_ruido", "float", 1.0, "Tape Noise", 0, 4, page="Tape"),
        P("cinta_gotas", "float", 1.0, "Dropouts", 0, 8, page="Tape", help="Small white scratches where the tape lost its coating."),
        P("cinta_banda", "float", 0.6, "Tracking", 0, 3, page="Tape", help="A disturbed band that climbs the picture slowly."),
        P("cinta_lavado", "float", 1.0, "Fade", 0, 3, page="Tape", help="Washed blacks and tired, warmer colours."),
        P("cinta_eco", "float", 1.0, "Ghost", 0, 5, page="Tape", help="The antenna's faint double image."),
        P("cinta_parpadeo", "float", 1.0, "Flicker", 0, 4, page="Tape"),
        P("cinta_tv", "float", 1.0, "TV Lines", 0, 3, page="Tape", help="The tube's lines, faint."),
        P("cinta_lineas", "menu", "horizontal", "Tape Lines", page="Tape", options=["horizontal", "barrido"],
          option_labels=["Horizontal", "Like the scan"],
          help="Which way the tape's lines run: like any TV, or along the synth's lines (a TV on its side)."),
        # Audio
        P("audio_op", "str", "", "Audio Node", page="Audio",
          help="Name of an Audio File In (empty = the project's first one). Without one these knobs do nothing."),
        P("kick_eco", "float", 0.0, "Kick Echoes", -2, 2, page="Audio", help="The kick squeezes or opens the stripes (octaves)."),
        P("kick_fuga", "float", 0.0, "Kick Leak", 0, 1, page="Audio", help="The kick makes the light run."),
        P("kick_losas", "float", 0.0, "Kick Slabs", 0, 1, page="Audio", help="The kick breaks the frame into slabs."),
        P("agudos_rugoso", "float", 0.0, "Hat Ragged", 0, 2, page="Audio", help="The hats jag the lines."),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self.vals["look_puesto"] = "eco"       # the look whose values were already loaded (saved with the project)
        self._vs_t = None
        self._vs_rueda = 0.0
        self._vs_barrido = 0.0
        self._vs_kicks = 0
        self._vs_arriba = False
        self._vs_est = 0
        self._vs_nuevo = True
        self._look = None

    # ------------------------------------------------------------------ parameters
    def aplica_look(self):
        """Loads the chosen look's values if they aren't in yet. Done when cooking, not in on_param_change: undo and
        project loading set the parameters one by one in any order, and a look in the middle would overwrite them."""
        v = self.vals
        if v.get("look") != v.get("look_puesto") and v.get("look") in VALORES_LOOK:
            v["look_puesto"] = v["look"]
            v.update(VALORES_LOOK[v["look"]])
            v["claves"] = claves(v["paleta"])

    def on_param_change(self, name):
        super().on_param_change(name)
        v = self.vals
        if name == "paleta" and v.get("paleta") != "personalizada":
            v["claves"] = claves(v["paleta"])
        elif name == "claves" and v.get("paleta") != "personalizada":
            if paletas.ordenar(v["claves"]) != paletas.ordenar(claves(v["paleta"])):
                v["paleta"] = "personalizada"

    def controles(self):
        fuera = set()
        if self.p("modo_color") != "paleta":
            fuera.add("paleta")
        return [p for p in self.PARAMS if p.kind in ("menu", "bool", "rgb") and p.name != "activo"
                and p.page != "Common" and p.name not in fuera]

    def perillas(self):
        fuera = set()
        if self.p("auto") == "no":
            fuera |= {"auto_vel", "auto_vuelve"}
        if self.p("modo_color") != "canales":
            fuera.add("separa")
        if self.p("key_modo") not in ("oscuro", "claro"):
            fuera |= {"key_umbral", "key_suave"}
        return [p for p in super().perillas() if p.name not in fuera]

    def q(self, k):
        """The value in use: the automatic look's while it runs, else the parameter's."""
        if self._look is not None and k in PATRON and not self.exprs.get(k) and not self.anims.get(k):
            return VALORES_LOOK[self._look][k]
        return self.p(k)

    # ------------------------------------------------------------------ sources
    def _audio(self):
        g = self.graph
        nombre = str(self.p("audio_op") or "").strip()
        n = g.find(nombre) if nombre else next((x for x in g.nodes.values() if x.TYPE == "val.audio_archivo"), None)
        if n is None or n.OUT != VAL:
            return 0.0, 0.0
        g.cook(n)
        d = dict(zip(n.channel_names(), n.channels()))
        return float(d.get("kick", d.get("beat", 0.0))), float(d.get("hat", d.get("treble", 0.0)))

    def _segundo(self):
        """The second video's image (or None)."""
        g = self.graph
        nombre = str(self.p("key_op") or "").strip()
        if nombre:
            n = g.find(nombre)
        else:
            arriba, pila = set(), [g.fuente_fx()]
            while pila:
                x = pila.pop()
                if x is None or x.id in arriba:
                    continue
                arriba.add(x.id)
                pila.extend(x.inputs)
            n = next((x for x in g.nodes.values()
                      if x.TYPE in ("top.video", "top.banco_video", "top.camara") and x.id not in arriba), None)
        if n is None or n.OUT != TOP:
            return None
        g.cook(n)
        return n.output_tex()

    def _elige_look(self, t, beat):
        modo = self.p("auto")
        if modo == "no":
            return None
        vel = max(float(self.p("auto_vel")), 0.0)
        reloj = {"tiempo": t, "beat": beat, "kick": float(self._vs_kicks)}[modo]
        k = int(math.floor(reloj * vel + 1e-6))
        # deterministic, never the same twice in a row
        h = lambda i: (math.sin(i * 12.9898 + float(self.p("semilla")) * 3.1) * 43758.5453) % 1.0
        elegido = self.p("look")
        i = CICLO.index(elegido) if elegido in CICLO else 0
        if k % 2 == 0 and h(k + 0.5) < float(self.p("auto_vuelve")) * 2.0:
            return CICLO[i]
        otros = [c for c in CICLO if c != elegido]
        n = len(otros)
        return otros[(k * 3 + int(h(k // n) * n)) % n]

    # ------------------------------------------------------------------ drawing
    def _r32(self, attr, size):
        """A one-channel 32-bit float target (the oscillator's phase needs the precision, not the channels)."""
        attr = "_vs_" + attr
        tex = getattr(self, attr, None)
        if tex is None or tex.size != tuple(size):
            self.gpu.idle()
            if tex is not None:
                getattr(self, attr + "_fbo").release()
                tex.release()
            tex = self.gpu.texture(size, "f4", comps=1, filt=False)
            setattr(self, attr, tex)
            setattr(self, attr + "_fbo", self.ctx.framebuffer([tex]))
        return tex, getattr(self, attr + "_fbo")

    def _buf(self, attr, size, dtype="f4"):
        fbo = self.target(size=size, attr="_vs_" + attr, dtype=dtype)
        tex = getattr(self, "_vs_" + attr)
        if dtype == "f4":
            tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        return tex, fbo

    def procesar(self):
        self.aplica_look()
        gpu, g = self.gpu, self.graph
        q = self.q
        ent = self.input_tex(0) or gpu.black
        W, H = self.out_size()
        salida = self.target()
        t = float(g.t)
        dt = 0.0 if self._vs_t is None else t - self._vs_t
        if self._vs_t is None or dt < -1e-6 or dt > 1.0:        # first frame, or the timeline jumped
            self._vs_rueda = self._vs_barrido = 0.0
            self._vs_kicks, self._vs_arriba, self._vs_nuevo, dt = 0, False, True, 0.0
        self._vs_t = t
        kick, hat = self._audio()
        if kick > 0.5 and not self._vs_arriba:
            self._vs_kicks += 1
        self._vs_arriba = kick > (0.25 if self._vs_arriba else 0.5)
        beat = float(getattr(g, "beat", t * g.bpm / 60.0))
        self._look = self._elige_look(t, beat)
        self._vs_rueda = (self._vs_rueda + float(self.p("rueda")) * dt) % 1.0
        self._vs_barrido += float(self.p("losas_barrido")) * dt

        dire = self.p("direccion")
        d = DIRECCIONES.index(dire) if dire in DIRECCIONES else 0
        largo, cruz = (H, W) if d < 2 else (W, H)               # pixels along a line, across the lines
        corto = max(min(W, H), 1)
        k = max(int(self.p("lineas")), 16) / corto
        lineas = max(int(round(cruz * k)), 8)
        n = min(max(int(round(largo * k * 1.5)), 16), 2048)     # samples along a line
        tam = (n, lineas)
        paso = (1.0 / n, 1.0 / lineas)
        run = lambda src, fbo, ins, u=None: gpu.run(gpu.program(src), fbo, ins, u or {})

        # the two pictures, levelled and keyed
        ta, fa = self._buf("a", tam, "f2")
        run(ENTRA_SRC, fa, [ent], {"uDir": d, "uPaso": paso})
        ta.build_mipmaps()
        ta.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        modo_key = self.p("key_modo")
        b = self._segundo() if modo_key != "no" else None
        if b is None:
            modo_key, tb = "no", gpu.black
        else:
            tb, fb = self._buf("b", tam, "f2")
            run(ENTRA_SRC, fb, [b], {"uDir": d, "uPaso": paso})
        m0, f0 = self._buf("m0", (1, 1))
        m1, f1 = self._buf("m1", (1, 1))
        run(MEDIDA_SRC, f1, [ta, m0], {"uMezcla": 1.0 if self._vs_nuevo else 1.0 - math.exp(-dt * 5.0)})
        run(COPIA_SRC, f0, [m1])
        tc, fc = self._buf("c", tam, "f2")
        run(AMPLI_SRC, fc, [ta, tb, m1], {
            "uAuto": float(self.p("auto_nivel")), "uGan": float(self.p("contraste")), "uBri": float(self.p("brillo")),
            "uInv": 1.0 if self.p("invertir") else 0.0, "uKey": float(self.p("key")),
            "uKeyT": float(self.p("key_umbral")), "uKeyS": float(self.p("key_suave")),
            "uKeyModo": {"oscuro": 1, "claro": 2, "diferencia": 3}.get(modo_key, 0)})
        s1, fs1 = self._buf("s1", tam, "f2")
        s2, fs2 = self._buf("s2", tam, "f2")
        rad = float(self.p("suaviza")) * max(k, 0.05) * corto / 480.0
        run(SUAVE_SRC, fs1, [tc, tb], {"uPaso": (paso[0] * 1.5, 0.0), "uRadio": rad, "uPrimera": 1.0,
                                       "uFMB": float(self.p("key")) if modo_key == "dobla" else 0.0})
        run(SUAVE_SRC, fs2, [s1], {"uPaso": (0.0, paso[1]), "uRadio": rad, "uPrimera": 0.0, "uFMB": 0.0})

        # every line's patch
        reloj = beat if self.p("losas_sync") == "beat" else t
        sem = float(self.p("semilla"))
        paso_r = float(math.floor(t * 24.0 + 1e-4) % 4096)
        rug = float(q("rugoso")) + float(self.p("agudos_rugoso")) * hat
        fuga = float(q("fuga")) + 0.6 * float(self.p("derretir")) + float(self.p("kick_fuga")) * kick
        losas = min(float(q("losas")) + float(self.p("romper")) + float(self.p("kick_losas")) * kick, 1.0)
        ln, fl = self._buf("ln", (1, lineas))
        run(LINEA_SRC, fl, [], {
            "uLosas": losas, "uLosasN": float(self.p("losas_n")), "uBarrido": self._vs_barrido + sem * 7.0,
            "uPasoL": float(math.floor(reloj * float(self.p("losas_vel")) + 1e-4)) + self._vs_kicks * (
                1.0 if float(self.p("kick_losas")) > 0 else 0.0),
            "uOsc": float(q("osc")), "uFuga": fuga, "uFugaVar": float(q("fuga_var")), "uMuestras": float(n),
            "uRudo": rug, "uPasoR": paso_r, "uSemilla": sem})

        # colours
        umbral = float(q("umbral"))
        prog = gpu.program(COLOR_SRC)
        ramp = paletas.uniforms(self.p("claves") if self._look is None else claves(q("paleta")))
        for c in ("uRPos", "uRCol"):
            if c in prog:
                ramp[c] = ramp[c][:prog[c].array_length]
        tk, fk = self._buf("k", tam)
        gpu.run(prog, fk, [tc, s2, ln], dict(
            ramp, uBandas=float(q("bandas")), uDuro=float(q("dureza")), uPalDesp=float(self.p("pal_desp")),
            uCroma=float(q("croma")), uGiro=float(q("giro")), uSepara=float(q("separa")), uBlanco=float(q("blanco")),
            uUmbral=umbral, uRudo=rug, uPasoR=paso_r,
            uModo={"paleta": 0, "canales": 1, "video": 2}.get(q("modo_color"), 0),
            uLuz=tuple(float(x) for x in self.p("luz")[:3])))

        # the scans: the oscillator's phase, the last edge, the leak
        def barre(src, pares, entradas=(), **u):
            i, sal = 0, 1
            while sal < n:
                run(src, pares[1 - i][1], [pares[i][0], *entradas], dict(u, uD=sal))
                i, sal = 1 - i, sal * 4
            return pares[i][0]

        pares = [self._r32("p0", tam), self._r32("p1", tam)]
        run(FREC_SRC, pares[0][1], [s2, ln], {
            "uCiclos": max(float(q("ciclos")), 0.01) * 2.0 ** (float(self.p("apretar")) + float(self.p("kick_eco")) * kick), "uFM": float(q("fm"))})
        fase = barre(SUMA_SRC, pares)
        esp = float(q("desfase")) * 0.015
        umbrales = (umbral + esp, umbral, umbral - esp)
        pares = [self._buf("e0", tam, "f2"), self._buf("e1", tam, "f2")]
        run(BORDE_SRC, pares[0][1], [tk], {"uUmbrales": umbrales})
        borde = barre(ULTIMO_SRC, pares)
        nivel_fuga = float(q("fuga_nivel"))
        fugas = gpu.black
        if nivel_fuga > 0 and (fuga > 0.002 or losas > 0):       # a slab can leak by itself
            pares = [self._buf("g0", tam, "f2"), self._buf("g1", tam, "f2")]
            run(LUZ_SRC, pares[0][1], [tk], {"uFugaT": float(q("fuga_umbral"))})
            fugas = barre(FUGA_SRC, pares, [ln], uSentido={"con": 1, "contra": 2, "ambos": 3}.get(q("fuga_dir"), 1))
        else:
            nivel_fuga = 0.0

        # the patch, with the last frame for the trails
        hist = [self._buf("h0", tam, "f2"), self._buf("h1", tam, "f2")]
        antes, (tex, fbo) = hist[self._vs_est][0], hist[1 - self._vs_est]
        ln.use(3)
        antes.use(4)
        fugas.use(5)
        est = 0.0 if self._vs_nuevo else min(max(float(self.p("estela")), 0.0), 0.995)
        run(PARCHE_SRC, fbo, [tk, fase, borde], {
            "uLn": 3, "uAntes": 4, "uFugas": 5, "uUmbrales": umbrales, "uTinteOsc": tuple(float(x) for x in self.p("tinte_osc")[:3]),
            "uAncho": float(q("ancho")), "uAnchoL": float(q("ancho_luz")), "uSierra": float(q("sierra")),
            "uDesfase": float(q("desfase")), "uRueda": 1.0 - self._vs_rueda, "uAmarre": float(q("amarre")),
            "uMuere": float(q("amortigua")), "uColorOsc": float(q("color_osc")), "uFondo": float(q("fondo")),
            "uPiso": float(q("piso")), "uSuave": float(q("suave_osc")), "uFugaK": nivel_fuga,
            "uEstela": est ** (dt * 60.0) if est > 0 else 0.0})
        self._vs_est = 1 - self._vs_est
        self._vs_nuevo = False

        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        viejo = max(float(self.p("cinta")), 0.0)
        limpio = self._buf("limpio", (W, H), "f2") if viejo > 0.001 else (None, salida)
        run(SALE_SRC, limpio[1], [tex], {
            "uDir": d, "uScan": float(self.p("scan")), "uBorde": float(self.p("realce")), "uFranja": float(self.p("franja")),
            "uBlando": float(self.p("blando")), "uHalo": float(self.p("halo")), "uExpo": float(self.p("exposicion")),
            "uSat": float(self.p("saturacion")), "uGrano": float(self.p("grano")),
            "uCuadro": float(int(t * 60.0 + 1e-3) % 4999), "uTinte": tuple(float(x) for x in self.p("tinte")[:3])})
        if viejo > 0.001:
            c = lambda k: float(self.p("cinta_" + k)) * viejo
            run(CINTA_SRC, salida, [limpio[0]], {
                "uSuavC": c("suave"), "uCorre": c("corre"), "uTiembla": c("tiembla"), "uRuidoC": c("ruido"),
                "uGotas": c("gotas"), "uBanda": c("banda"), "uLavado": c("lavado"), "uEco": c("eco"),
                "uParpadeo": c("parpadeo"), "uTV": min(c("tv"), 2.0), "uTc": t, "uPasoC": float(math.floor(t * 30.0 + 1e-3) % 4096),
                "uVertical": 1 if self.p("cinta_lineas") == "barrido" and d < 2 else 0})
