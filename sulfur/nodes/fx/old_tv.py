"""SULFUR - fx.tv (Old TV): the picture as an old television shows it.

Nothing is pasted on top: the picture goes through the whole chain, and each stage spoils it the way the real one did.
  camera / film   grain, weave, dust, scratches, the tails of tube cameras               (ENTRA, COLA)
  the line clock  one texel per line: where it starts, which line it is, how noisy it is  (LINEA)
  the signal      light + colour riding on a carrier, 4 samples per cycle, like NTSC       (CODIFICA)
  the air / tape  ghosts, snow, another station's herringbone, sparks, dropouts            (AIRE)
  the decoder     filters that never separate light and colour completely                  (DECODIFICA)
  the tube        afterglow, glow, beam, phosphors, convergence      (QUEDA, HALO, TUBO)
The signal runs at 480 lines on the short side whatever the output is, and everything on the screen is measured
in 1080p pixels, so a 4K render is the same picture, only finer. All randomness comes from the timeline: exports repeat.
"""
import math

import moderngl
import numpy as np

from ...engine.core import P, VAL, register
from ...engine.neuronal import GLSL_COMUN
from ._base import FXBase

LINEAS = 480

RUIDO = GLSL_COMUN + """uniform float uCampo, uSem;
float vn(float x, float s){ float i = floor(x), f = x - i; f = f*f*(3.0 - 2.0*f);      // smooth 1D noise, 0..1
 return mix(h21(vec2(i, s + uSem)), h21(vec2(i + 1.0, s + uSem)), f); }
float vn2(vec2 p, float s){ vec2 i = floor(p), f = p - i; f = f*f*(3.0 - 2.0*f); vec2 o = vec2(s*17.0 + uSem*3.0, s*31.0);
 return mix(mix(h21(i + o), h21(i + o + vec2(1, 0)), f.x), mix(h21(i + o + vec2(0, 1)), h21(i + o + vec2(1, 1)), f.x), f.y); }
"""

# ---- camera / film: the picture at the signal's size, graded
ENTRA_SRC = RUIDO + """uniform vec2 uPaso; uniform float uExpo, uContr, uNegro, uSat, uCalido, uTama, uFilas;
uniform float uGrano, uGranoT, uBaile, uPolvo, uRayas, uPulso, uFilm; out vec4 fragColor;
void main(){
 vec2 uv = vUV.st;
 if(uBaile > 0.0) uv += uBaile*vec2(vn(uFilm*0.37, 1.0) - 0.5 + 0.5*(h21(vec2(uFilm, 2.0)) - 0.5),
                                    vn(uFilm*0.29, 3.0) - 0.5 + 0.8*(h21(vec2(uFilm, 4.0)) - 0.5))*vec2(0.006, 0.010);
 vec3 c = vec3(0.0);
 for(int j = -1; j <= 1; j++) for(int i = -1; i <= 1; i++)
   c += clamp(despremult(texture(sTD2DInputs[0], uv + vec2(i, j)*uPaso*0.333)), 0.0, 1.0);
 c /= 9.0;
 float pulso = 1.0 + uPulso*0.22*(h21(vec2(uFilm, 5.0)) - 0.5 + 0.6*(vn(uFilm*0.2, 6.0) - 0.5));
 c *= uExpo*pulso;
 c = max((c - 0.42)*uContr + 0.42, 0.0);
 float L = luma(c);
 c = max(mix(vec3(L), c, uSat), 0.0)*(1.0 + uCalido*vec3(0.12, 0.02, -0.16));
 vec2 px = vec2(vUV.s*uTama, 1.0 - vUV.t)*uFilas;                      // in lines, both ways
 if(uGrano > 0.0){                                                     // film grain: clumps, strongest in the mid tones
   vec2 q = mat2(0.891, 0.454, -0.454, 0.891)*px/max(uGranoT, 0.3); float k = uFilm*7.0;        // turned, so no rows or columns show
   vec3 g = vec3(vn2(q, k), vn2(q, k + 1.0), vn2(q, k + 2.0)) - 0.5; float m = vn2(q*1.9 + 7.0, k + 3.0) + 0.6*vn2(q*0.45, k + 4.0) - 0.8;
   g = mix(vec3(g.x), g, 0.35)*0.95 + m*0.62;
   c += g*uGrano*0.44*(0.22 + 1.9*sqrt(max(L, 0.0))*max(1.02 - L, 0.10)); }
 if(uRayas > 0.0) for(int i = 0; i < 4; i++){                          // vertical scratches that live a few seconds
   float f = float(i), s = floor(uFilm/ (30.0 + 23.0*f));
   if(h21(vec2(s, 20.0 + f)) < 0.75*uRayas){
     float x = h21(vec2(s, 30.0 + f)) + 0.006*(vn(uFilm*0.3, 31.0 + f) - 0.5) + 0.0015*(vn(px.y*0.02, 32.0 + f) - 0.5);
     float d = abs(vUV.s - x)*uTama*uFilas, a = exp(-d*d*1.4)*(0.25 + 0.75*vn(uFilm*0.8 + px.y*0.01, 33.0 + f));
     c = mix(c, h21(vec2(s, 40.0 + f)) < 0.65 ? vec3(0.9, 0.93, 0.85) : vec3(0.04), a*min(uRayas, 1.0)*0.55); } }
 if(uPolvo > 0.0) for(int i = 0; i < 9; i++){                          // dust and hairs: a new set every film frame
   float f = float(i);
   if(h21(vec2(uFilm, 50.0 + f)) < 0.42*uPolvo){
     vec2 o = h22(vec2(uFilm, 60.0 + f))*vec2(uTama, 1.0)*uFilas, d = px - o; float a = 6.28*h21(vec2(uFilm, 70.0 + f));
     d = mat2(cos(a), -sin(a), sin(a), cos(a))*d; float r = mix(1.2, 5.0, pow(h21(vec2(uFilm, 80.0 + f)), 3.0));
     bool pelo = h21(vec2(uFilm, 90.0 + f)) < 0.22; float m;
     if(pelo){ float R = 26.0 + 30.0*h21(vec2(uFilm, 95.0 + f)); m = exp(-pow(length(d - vec2(0, R)) - R, 2.0)*0.9)*step(d.y, R*0.55)*step(abs(d.x), R*0.9); }
     else m = 1.0 - smoothstep(r*0.7, r*1.25, length(d*vec2(1.0, 1.0 + h21(vec2(uFilm, 85.0 + f)))) + 1.6*(vn2(d*0.6, 99.0 + f) - 0.5));
     c = mix(c, h21(vec2(uFilm, 97.0 + f)) < 0.55 ? vec3(0.02) : vec3(0.95), 0.85*m); } }
 fragColor = vec4(clamp(c*(1.0 - uNegro) + uNegro, 0.0, 1.25), 1.0);
}"""

# ---- tube cameras: a bright light burns the target and leaves a comet behind (the red gun forgets last)
COLA_SRC = """uniform vec3 uOlvida; out vec4 fragColor;
void main(){ vec3 c = texture(sTD2DInputs[0], vUV.st).rgb; float L = max(c.r, max(c.g, c.b));
 fragColor = vec4(max(c*smoothstep(0.62, 0.95, L), texture(sTD2DInputs[1], vUV.st).rgb*uOlvida), 1.0); }"""

# ---- one texel per line: x shift, source row (-1 = the black bar between pictures), extra noise, lost colour
LINEA_SRC = RUIDO + """uniform float uT, uFilas, uTiembla, uOndula, uDesgarra, uTuerce, uCod, uRueda, uCabezal, uPista, uPistaPos, uZumba;
out vec4 fragColor;
void main(){
 float y = 1.0 - vUV.t, n = floor(y*uFilas), dx, ruido = 0.0, gris = 0.0;
 float hn = h21(vec2(n, uCampo + 0.5)) - 0.5;
 dx = uTiembla*(hn*0.0032 + (vn(n*0.13 + uCampo*7.3, 1.0) - 0.5)*0.0045);
 dx += uOndula*0.030*(vn(y*2.6 + uT*1.3, 2.0) - 0.5 + 0.35*(vn(y*10.0 - uT*2.7, 3.0) - 0.5));
 dx += uTuerce*0.075*exp(-y*15.0)*(vn(uT*2.2, 4.0)*1.3 - 0.15);                 // the top hooks: tape tension
 dx += uZumba*0.007*sin(6.2832*(y + uT*0.23));
 for(int i = 0; i < 3; i++){                                                    // sync lost: lines slide until it locks again
   float f = float(i), s = floor((uCampo + f*5.0)/(4.0 + 3.0*f)), fuerza = clamp(uDesgarra*1.15 - 0.33*f, 0.0, 1.0);
   if(h21(vec2(s, 10.0 + f)) < fuerza){
     float y0 = h21(vec2(s, 20.0 + f))*1.1 - 0.1, h = mix(0.03, 0.32, h21(vec2(s, 30.0 + f))), d = (y - y0)/h;
     if(d > 0.0 && d < 1.0){ float a = mix(-1.0, 1.0, h21(vec2(s, 40.0 + f)));
       dx += uDesgarra*(0.05 + 0.20*abs(a))*sign(a)*(1.0 - d)*(1.0 - d) + hn*0.012*uDesgarra; ruido += 0.10*uDesgarra; gris += 0.5*uDesgarra; } } }
 if(uDesgarra > 1.0) dx += (uDesgarra - 1.0)*(y*1.6 + uT*0.7);
 if(uCod > 0.0){ dx += uCod*(0.42 + 0.10*sin(y*7.0 + uT*1.3) + 0.05*sin(y*29.0 - uT*4.1) + 0.10*(vn(uT*0.8, 5.0) - 0.5)) + uCod*hn*0.010; gris += 0.35*uCod; }
 for(int i = 0; i < 2; i++){                                                    // tracking: the head reads between two tracks
   float f = float(i), u = clamp(uPista - 0.9*f, 0.0, 1.6); if(u <= 0.0) break;
   float c = fract(uPistaPos*(1.0 + 0.37*f) + 0.45*f)*1.3 - 0.15, w = (0.035 + 0.05*u)*(0.8 + 0.5*vn(uT*3.0, 6.0 + f));
   float m = smoothstep(1.0, 0.55, abs(y - c + 0.012*(vn(n*0.4 + uCampo, 7.0) - 0.5))/w)*min(u, 1.0);
   dx += m*(hn*0.07 + 0.045*(vn(n*0.22 + uCampo*3.1, 8.0) - 0.5) + 0.02); ruido += m*(0.55 + 0.45*vn(n*0.7 + uCampo*5.0, 9.0)); gris += m; }
 float k = (1.0 - y)*480.0*uFilas/max(uFilas, 480.0), z = 11.0*min(uCabezal, 2.0);   // head switching: the last lines
 if(uCabezal > 0.0 && k < z){ float d = 1.0 - k/z;
   dx += min(uCabezal, 1.0)*(0.02 + 0.07*d*d + 0.03*vn(uT*5.0, 11.0)) + hn*0.03*uCabezal; ruido += 0.45*uCabezal*(0.4 + 0.6*d); gris += 0.7; }
 float yy = mod(y + uRueda*1.075, 1.075);
 fragColor = vec4(dx, yy > 1.0 ? -1.0 : 1.0 - yy, ruido, min(gris, 1.0));
}"""

# ---- the signal. r = light, g = colour on its carrier (4 samples a cycle, half a cycle later on each line and field)
PORTADORA = """uniform int uImpar;
vec2 port(ivec2 p){ int m = (p.x + 2*((p.y + uImpar) & 1)) & 3; return vec2(m == 0 ? 1.0 : m == 2 ? -1.0 : 0.0, m == 1 ? 1.0 : m == 3 ? -1.0 : 0.0); }
"""
CODIFICA_SRC = GLSL_COMUN + PORTADORA + """uniform sampler2D uCola; uniform float uColaF, uInv, uTexto; uniform vec3 uTextoC; out vec4 fragColor;
const mat3 YIQ = mat3(0.299, 0.596, 0.211, 0.587, -0.274, -0.523, 0.114, -0.322, 0.312);
vec4 L; float W;
vec3 pinta(float x){
 // a small slip mirrors the edge (no black border); only lines that lost their sync show the black between them
 float xx = abs(L.x) < 0.13 ? 1.0 - abs(1.0 - abs(x)) : mod(x, 1.10); if(L.y < 0.0 || xx > 1.0) return vec3(0.0);
 vec3 c = texture(sTD2DInputs[0], vec2(xx, L.y)).rgb;
 if(uColaF > 0.0) c = max(c, texture(uCola, vec2(xx, L.y)).rgb*uColaF);
 return c; }
void main(){
 ivec2 p = ivec2(gl_FragCoord.xy); L = texelFetch(sTD2DInputs[1], ivec2(0, p.y), 0); W = uTDOutputInfo.res.z;
 float x = vUV.s + L.x; vec3 c = YIQ*pinta(x); vec2 q = c.yz*0.34;
 for(int i = 1; i <= 2; i++){ float o = float(i)*2.0/W, w = i == 1 ? 0.22 : 0.11;
   q += w*((YIQ*pinta(x - o)).yz + (YIQ*pinta(x + o)).yz); }
 c.x = mix(c.x, 0.92 - c.x*0.85, uInv);
 if(uTexto > 0.0){ vec4 t = texture(sTD2DInputs[2], vec2(vUV.s + L.x*0.3, vUV.t)); vec3 tc = YIQ*uTextoC;
   c.x = mix(c.x*(1.0 - 0.75*t.g), tc.x, t.r); q = mix(q*(1.0 - 0.75*t.g), tc.yz, t.r); }
 fragColor = vec4(c.x, dot(q, port(p)), 0.0, 1.0);
}"""

# ---- the air and the tape
AIRE_SRC = RUIDO + """uniform float uT, uNieve, uDebil, uEco, uEcoD, uEspiga, uEspigaF, uChispas, uZumba, uGotas, uCinta; out vec4 fragColor;
ivec2 T, p;
vec2 S(int x){ return x < 0 ? vec2(0.0) : texelFetch(sTD2DInputs[0], ivec2(min(x, T.x - 1), p.y), 0).rg; }
vec2 Sf(float x){ float i = floor(x); return mix(S(int(i)), S(int(i) + 1), x - i); }
void main(){
 T = textureSize(sTD2DInputs[0], 0); p = ivec2(gl_FragCoord.xy); vec4 L = texelFetch(sTD2DInputs[1], ivec2(0, p.y), 0);
 float x = float(p.x), n = float(T.y - 1 - p.y), y = n/float(T.y), k = uCampo*3.0;
 vec2 s = S(p.x);
 if(uEco > 0.0){                                                     // the same signal, bounced off a building: late, and with another hue
   float d = uEcoD*(1.0 + 0.10*(vn(uT*0.6, 1.0) - 0.5));
   s += uEco*Sf(x - d) - 0.42*uEco*Sf(x - d*2.35) + 0.25*uEco*Sf(x - d*3.7); s.r /= 1.0 + 0.55*uEco; }
 float f = clamp(1.0 - uDebil*(0.55 + 0.72*vn(uT*0.9, 2.0) + 0.45*(vn(y*3.0 + uT*0.5, 3.0) - 0.5)), 0.0, 1.0);   // how much station is left
 s.r = mix(0.36, s.r, f); s.g *= smoothstep(0.18, 0.7, f)*(1.0 - L.a);
 // snow: gaussian grains one sample wide plus short dashes, as a weak receiver draws it
 vec2 a = h22(vec2(x + 0.5, n + k*1013.0)), b = h22(vec2(floor(x/3.0 + h21(vec2(n, k + 7.0))*3.0) + 9000.0, n + k*1013.0));
 float fino = a.x + a.y + h21(vec2(x + 0.25, n + k*719.0)) - 1.5, raya = b.x + b.y - 1.0;
 float am = (uNieve + (1.0 - f)*1.05)*(0.82 + 0.36*vn(y*2.2 - uT*1.9, 6.0)); float nz = fino*0.62 + raya*0.55; nz *= 0.75 + 1.3*abs(nz);
 s.r += nz*am*0.95; s.g += (h21(vec2(x + 0.75, n + k*331.0)) - 0.5)*min(am, 0.7)*0.55;
 if(uCinta > 0.0) s.r += uCinta*(0.16*(vn2(vec2(x/7.0, n + k*401.0), 4.0) - 0.5) + 0.10*fino);          // tape: long soft streaks
 if(uEspiga > 0.0){                                                  // another station on the same channel: herringbone, wobbled by its sound
   float fase = x/float(T.x)*uEspigaF + n*0.173 + 1.1*sin(n*0.021 + uT*2.3)*(0.4 + vn(uT*3.0, 5.0)) + uT*4.7;
   s.r += uEspiga*(0.17*sin(6.2832*fase) + 0.06*sin(6.2832*(fase*0.5 + n*0.09))); }
 if(uZumba > 0.0) s.r *= 1.0 - uZumba*0.55*smoothstep(0.25, 1.0, 0.5 + 0.5*sin(6.2832*(y*0.9 + uT*0.23)));
 if(uChispas > 0.0) for(int i = 0; i < 2; i++){                      // motors and switches: sparks in clusters, ringing as they die
   float fi = float(i), g = h21(vec2(floor(n/9.0) + 50.0*fi, k + 11.0)), h = h21(vec2(n + 0.5, k + 12.0 + fi));
   if(g < 0.20*uChispas && h < 0.55){ float d = x - h21(vec2(n, k + 13.0 + fi))*float(T.x), l = mix(3.0, 34.0, pow(h21(vec2(n, k + 14.0 + fi)), 3.0));
     if(d > 0.0) s.r += (h21(vec2(n, k + 15.0 + fi)) < 0.7 ? 1.2 : -0.9)*exp(-d/l)*(0.7 + 0.3*cos(d*1.9)); } }
 if(uGotas > 0.0) for(int i = 0; i < 2; i++){                        // dropouts: the tape lost its coating there
   float fi = float(i), nn = floor((n + 2.0*fi)/2.0);
   if(h21(vec2(nn + 0.5, k + 21.0 + fi)) < 0.010*uGotas){ float d = x - h21(vec2(nn, k + 22.0 + fi))*float(T.x)*1.1, l = mix(10.0, 130.0, pow(h21(vec2(nn, k + 23.0 + fi)), 2.0));
     float m = step(0.0, d)*exp(-max(d, 0.0)/l*1.6)*step(d, l*2.0); s.r = mix(s.r, 0.55 + 0.75*h21(vec2(floor(x/2.0), n + k)), m*0.9); s.g *= 1.0 - m; } }
 if(L.b > 0.0){                                                      // between tracks: broken white dashes
   float c = h21(vec2(floor(x/6.0 + h21(vec2(n, k + 31.0))*6.0) + 400.0, n + k*77.0)), z = pow(c, 5.0)*1.5 + fino*0.35;
   s.r = mix(s.r, s.r*0.35 + z, clamp(L.b, 0.0, 1.0)); }
 fragColor = vec4(clamp(s.r, -0.15, 1.5), clamp(s.g, -1.0, 1.0), smoothstep(0.20, 0.62, f), 1.0);     // b = is there still a colour burst?
}"""

# ---- the TV's decoder: narrow filters over the same signal, so light leaks into colour and colour into light
DECODIFICA_SRC = RUIDO + PORTADORA + """uniform float uSigmaY, uSigmaC, uCorre, uPuntos, uArco, uRealce, uAnillo, uTono, uFase, uRuidoC, uDosFilas, uSatura; out vec4 fragColor;
void main(){
 ivec2 T = textureSize(sTD2DInputs[0], 0), p = ivec2(gl_FragCoord.xy); float n = float(T.y - 1 - p.y);
 float s2 = uSigmaY*2.3 + 0.9, a = 0.0, b = 0.0, wa = 0.0, wb = 0.0, an = 0.0; vec2 s0 = texelFetch(sTD2DInputs[0], p, 0).rg; float y0 = s0.r + uPuntos*s0.g;
 for(int i = -9; i <= 9; i++){ vec2 s = texelFetch(sTD2DInputs[0], ivec2(clamp(p.x - i, 0, T.x - 1), p.y), 0).rg; float v = s.r + uPuntos*s.g, d = float(i);
   float w = exp(-d*d/(2.0*uSigmaY*uSigmaY)), z = exp(-d*d/(2.0*s2*s2)); a += w*v; wa += w; b += z*v; wb += z;
   if(i > 0) an += exp(-d/3.2)*cos(d*1.35)*(v - y0); }
 a /= wa; b /= wb; float Y = a + uRealce*(a - b) + uAnillo*0.55*an;
 vec2 q = vec2(0.0); float wc = 0.0; int R = min(int(ceil(uSigmaC*2.2)), 34), cx = p.x - int(uCorre);
 for(int j = 0; j < (uDosFilas > 0.0 ? 2 : 1); j++){ int f = min(p.y + j, T.y - 1); float wj = j == 0 ? 1.0 : uDosFilas;
   for(int i = -R; i <= R; i++){ ivec2 t = ivec2(cx + i, f); if(t.x < 0 || t.x >= T.x) continue;
     vec2 s = texelFetch(sTD2DInputs[0], t, 0).rg; float d = float(i), w = wj*exp(-d*d/(2.0*uSigmaC*uSigmaC));
     q += w*(s.g + uArco*(s.r - b))*port(t); wc += w; } }
 q *= 2.0/max(wc, 1e-3);
 if(uRuidoC > 0.0){ float k = uCampo*5.0; vec2 e = vec2(float(p.x)/46.0, n/4.2);          // long soft stains a few lines tall, a little finer on each line
   vec2 m = vec2(vn2(e, k + 1.0), vn2(e, k + 2.0)) - 0.5; e *= vec2(2.3, 2.6); m += 0.55*(vec2(vn2(e, k + 3.0), vn2(e, k + 4.0)) - 0.5);
   q *= 1.0 + 0.5*uRuidoC*(vn2(e*0.6, k + 5.0) - 0.5); q += uRuidoC*0.115*m*(0.35 + 0.65*Y); }
 float g = uTono + uFase*1.5*(vn(n*0.21 + uCampo*9.0, 5.0) - 0.5) + uFase*0.5*(vn(n*0.012 + uCampo*0.05, 6.0) - 0.5);
 q = mat2(cos(g), sin(g), -sin(g), cos(g))*q*uSatura*mix(0.10, 1.0, texelFetch(sTD2DInputs[0], p, 0).b);   // the colour killer: static is grey
 fragColor = vec4(clamp(Y + q.x*vec3(0.956, -0.272, -1.106) + q.y*vec3(0.621, -0.647, 1.703), 0.0, 1.35), 1.0);
}"""

QUEDA_SRC = """uniform vec3 uOlvida; out vec4 fragColor;                     // phosphor afterglow
void main(){ fragColor = vec4(max(texture(sTD2DInputs[0], vUV.st).rgb, texture(sTD2DInputs[1], vUV.st).rgb*uOlvida), 1.0); }"""
HALO_SRC = """uniform vec2 uPaso; uniform float uLineal; out vec4 fragColor;
void main(){ vec3 c = vec3(0.0); float w = 0.0; for(int i = -6; i <= 6; i++){ float d = float(i), g = exp(-d*d/14.0);
   vec3 t = texture(sTD2DInputs[0], vUV.st + d*uPaso).rgb; c += g*(uLineal > 0.5 ? pow(max(t, 0.0), vec3(2.2)) : t); w += g; }
 fragColor = vec4(c/w, 1.0); }"""

# ---- the screen: beam, phosphors and glow, always over the whole frame (the owner: no frames, no fisheye, only the effect)
TUBO_SRC = RUIDO + """uniform vec2 uMedia; uniform float uU, uAjuste, uEnc, uHaz, uBarrido, uSalto, uConv, uHalo, uMascF, uMascT, uVin, uBarra, uParp, uT, uBrillo;
uniform int uMasc, uMono; uniform vec3 uFosf; out vec4 fragColor;
vec3 lin(vec3 c){ return pow(max(c, 0.0), vec3(2.2)); }
vec3 toma(float x, float y, vec2 c){                                         // the three guns don't land on the same spot
 return vec3(texture(sTD2DInputs[0], vec2(x, y) + c).r, texture(sTD2DInputs[0], vec2(x, y)).g, texture(sTD2DInputs[0], vec2(x, y) - c).b); }
void main(){
 vec2 q = vUV.st*2.0 - 1.0, P = q*uMedia, e = vec2(1.0); float px = 2.0/min(uTDOutputInfo.res.z, uTDOutputInfo.res.w), fuerza = 1.0;
 if(uEnc < 0.999){                                                            // power: the picture falls to a line and then to a dot
   float a = smoothstep(0.42, 1.0, uEnc); e = vec2(uEnc < 0.42 ? pow(uEnc/0.42, 1.6) + 1e-4 : 1.0, mix(0.0035, 1.0, a*a*a));
   fuerza = min(pow(1.0/e.y, 0.55), 9.0)*smoothstep(0.0, 0.05, uEnc); }
 vec2 z = q/e, uv = z*uAjuste*0.5 + 0.5; float dentro = step(max(abs(z.x), abs(z.y)), 1.0);
 vec2 conv = uConv*0.0032*(0.25 + dot(q, q)*0.6)*vec2(1.0, 0.45);
 vec3 plano = lin(toma(uv.x, uv.y, conv)), c = plano;
 float ppl = uTDOutputInfo.res.w*e.y/uHaz, hondo = uBarrido*smoothstep(1.9, 3.1, ppl);                              // pixels per beam line
 if(hondo > 0.0){
   float Y = (1.0 - uv.y)*uHaz - uSalto, k0 = floor(Y - 0.5); vec3 s = vec3(0.0);
   for(int i = 0; i < 3; i++){ float k = k0 + float(i), d = Y - (k + 0.5); vec3 t = lin(toma(uv.x, 1.0 - (k + 0.5 + uSalto)/uHaz, conv));
     vec3 g = mix(vec3(0.20), vec3(0.47), pow(clamp(t, 0.0, 1.0), vec3(0.30))); s += t*exp(-d*d/(2.0*g*g))/(g*2.5066); }   // bright = a fatter beam
   c = mix(plano, s, hondo); }
 if(uMono == 1){ float L = dot(c, vec3(0.30, 0.59, 0.11)); c = mix(uFosf*L, vec3(L), 0.30*smoothstep(0.45, 1.2, L)); } else c *= uFosf;
 vec2 M = P/(px*uU*uMascT); float mf = uMascF*smoothstep(2.3, 3.2, uMascT*uU);          // the mask, band-limited: no moire
 if(uMasc > 0 && mf > 0.0){ vec3 a, f = vec3(0.0, 1.0, 2.0)/3.0;
   if(uMasc == 3){ vec2 r = M*vec2(1.0, 1.1547); a = vec3(0.0); for(int i = 0; i < 3; i++){ float u = 6.2832*(r.x + f[i]), v = 6.2832*r.y*0.75;
       a[i] = (cos(u)*cos(v) + 0.5*cos(2.0*v))*0.9; } c *= max(1.0 + 1.15*mf*a, 0.0); }
   else { a = cos(6.2832*(M.x - f)); c *= max(1.0 + mf*(1.15*a + 0.25*(2.0*a*a - 1.0)), 0.0);
     if(uMasc == 2) c *= 1.0 + 0.5*mf*cos(6.2832*(M.y/2.6 + 0.5*mod(floor(M.x + 0.17), 2.0))); } }
 vec3 h = texture(sTD2DInputs[1], uv).rgb; if(uMono == 1) h = uFosf*dot(h, vec3(0.30, 0.59, 0.11));
 c = (c*(1.0 - 0.25*min(uHalo, 1.0)) + h*uHalo*0.55)*dentro*fuerza;
 if(uEnc < 0.999) c += dentro*(1.0 - smoothstep(0.5, 1.0, uEnc))*dot(c, vec3(0.33))*vec3(0.7, 0.85, 1.0);
 c *= uBrillo*(1.0 - uVin*0.62*smoothstep(0.35, 1.75, dot(q, q)));
 c *= 1.0 + uParp*0.20*(h21(vec2(uCampo, 71.0)) - 0.5);
 if(uBarra > 0.0){ float b = fract(vUV.t + uT*0.31); c *= 1.0 - uBarra*0.42*smoothstep(0.0, 0.10, b)*smoothstep(0.46, 0.34, b); }   // filmed off a TV
 float L = max(c.r, max(c.g, c.b)); if(L > 0.75){ float k = 0.75 + 0.27*(1.0 - exp(-(L - 0.75)/0.27)); c = mix(c*k/L, min(c, vec3(k)), 0.35); }
 fragColor = vec4(max(pow(max(c, 0.0), vec3(1.0/2.2)) + (h21(gl_FragCoord.xy + uCampo*0.37) - 0.5)/255.0, 0.0), 1.0);
}"""

# ------------------------------------------------------------------------------------------------ on-screen text
_F = {" ": "", "0": "3e5149453e", "1": "00427f4000", "2": "4261514946", "3": "2141454b31", "4": "1814127f10", "5": "2745454539",
      "6": "3c4a494930", "7": "0171090503", "8": "3649494936", "9": "064949291e", ":": "0036360000", ".": "0060600000",
      "-": "0808080808", "/": "2010080402", "'": "0005030000", ",": "0050300000", "!": "00005f0000", "?": "0201510906",
      "&": "3649552250", "+": "08083e0808", "#": "147f147f14", "A": "7e1111117e", "B": "7f49494936", "C": "3e41414122",
      "D": "7f4141221c", "E": "7f49494941", "F": "7f09090901", "G": "3e4149497a", "H": "7f0808087f", "I": "00417f4100",
      "J": "2040413f01", "K": "7f08142241", "L": "7f40404040", "M": "7f020c027f", "N": "7f0408107f", "O": "3e4141413e",
      "P": "7f09090906", "Q": "3e4151215e", "R": "7f09192946", "S": "4649494931", "T": "01017f0101", "U": "3f4040403f",
      "V": "1f2040201f", "W": "3f4038403f", "X": "6314081463", "Y": "0708700807", "Z": "6151494543",
      ">": "7f7f3e1c08", "*": "1c3e3e3e1c", "[": "7f7f7f7f7f"}


def _letra(c):
    b = bytes.fromhex(_F.get(c, _F["?"]) or "00" * 5)
    return np.array([[(b[x] >> y) & 1 for x in range(5)] for y in range(7)], bool)


def _escribe(m, txt, x, y, k=1):
    """Draws txt (5x7 dots, k times bigger) into the mask m, clipped at its edges."""
    for c in txt.upper():
        g = np.kron(_letra(c), np.ones((k, k), bool))
        h, w = min(g.shape[0], m.shape[0] - y), min(g.shape[1], m.shape[1] - x)
        if h > 0 and w > 0 and x >= 0 and y >= 0:
            m[y:y + h, x:x + w] |= g[:h, :w]
        x += 6 * k


# ------------------------------------------------------------------------------------------------ looks
MASCARAS = ["no", "rejilla", "ranura", "puntos"]
FOSFOROS = ["color", "blanco", "calido", "verde", "ambar", "azul"]
FOSFORO_RGB = {"color": (1, 1, 1), "blanco": (0.90, 0.98, 1.10), "calido": (1.12, 1.0, 0.80), "verde": (0.10, 1.15, 0.26),
               "ambar": (1.40, 0.62, 0.05), "azul": (0.62, 0.90, 1.55)}

PATRON = dict(
    exposicion=1.0, contraste=1.05, negro=0.03, saturacion=1.05, calidez=0.0, cola=0.0, cadencia="origen", definicion="video",
    p_grano=0.0, p_tam=1.3, p_baile=0.0, p_polvo=0.0, p_rayas=0.0, p_pulso=0.0,
    nieve=0.02, debil=0.0, eco=0.0, eco_d=16.0, espiga=0.0, espiga_f=95.0, chispas=0.0, zumbido=0.0,
    tiembla=0.25, ondula=0.0, tuerce=0.0, desgarra=0.0, rueda=0.0, codifica=0.0,
    cabezal=0.0, pista=0.0, gotas=0.0, r_cinta=0.0,
    nitidez=0.72, croma=0.6, corre=1.0, puntos=0.2, arco=0.2, realce=0.45, anillo=0.12, tono=0.0, fase=0.08, r_croma=0.08,
    lineas=240, barrido=0.25, mascara="no", masc_f=0.5, masc_t=4.5, converge=0.2, halo=0.45, queda=0.12, salto=0.0,
    fosforo="color", brillo=1.03, vineta=0.08, barra=0.0, parpadeo=0.10, rafagas=0.0, rafaga_vel=0.35, texto="no",
)
_CINTA = dict(nitidez=0.44, croma=0.28, corre=3.5, realce=0.95, anillo=0.2, cabezal=0.7, r_cinta=0.45, r_croma=0.26, tiembla=0.5, puntos=0.05, arco=0.03,
              negro=0.05, saturacion=1.12, nieve=0.03, barrido=0.18)
_CINE = dict(definicion="cine", nieve=0.0, tiembla=0.0, nitidez=0.8, croma=0.85, corre=0.0, puntos=0.0, arco=0.0, realce=0.15, anillo=0.0, fase=0.0, r_croma=0.0, barrido=0.0,
             converge=0.12, halo=0.6, queda=0.0, parpadeo=0.0, cadencia="24")
_MONO = dict(fosforo="calido", saturacion=0.0, puntos=0.0, arco=0.0, r_croma=0.0, converge=0.0)
LOOKS = [
    # tape
    ("casera", "Home Tape", dict(_CINTA)),
    ("original", "Clean Tape", dict(_CINTA, nitidez=0.56, croma=0.4, corre=2.0, realce=0.7, cabezal=0.35, r_cinta=0.22, r_croma=0.12, tiembla=0.3, nieve=0.015, barrido=0.12)),
    ("alquiler", "Rental Tape", dict(_CINTA, gotas=0.9, r_cinta=0.75, r_croma=0.42, tiembla=0.8, tuerce=0.25, ondula=0.08, negro=0.06, pista=0.12)),
    ("larga", "Long Play", dict(_CINTA, nitidez=0.24, croma=0.15, corre=6.0, realce=1.5, r_cinta=0.8, r_croma=0.5, saturacion=1.0, tiembla=0.8, gotas=0.5, negro=0.07)),
    ("gastada", "Worn Tape", dict(_CINTA, nitidez=0.28, croma=0.16, corre=7.0, cabezal=1.2, pista=0.75, gotas=2.2, r_cinta=1.1, r_croma=0.75, tiembla=1.3, ondula=0.22, tuerce=0.7,
                                  negro=0.09, saturacion=0.92, contraste=0.95, fase=0.3, nieve=0.06, realce=1.5, rafagas=0.3)),
    ("copia", "Tenth Copy", dict(_CINTA, nitidez=0.16, croma=0.08, corre=11.0, cabezal=1.6, pista=0.3, gotas=1.0, r_cinta=1.3, r_croma=1.0, tiembla=1.5, ondula=0.35, tuerce=1.0, contraste=1.2,
                                 negro=0.07, saturacion=1.3, fase=0.5, realce=2.2, anillo=0.8, eco=0.12, eco_d=9.0)),
    ("avance", "Fast Forward", dict(_CINTA, pista=1.75, tiembla=2.4, ondula=0.6, tuerce=1.2, r_croma=0.8, r_cinta=1.0, gotas=2.0, cabezal=1.6, saturacion=0.7, desgarra=0.35)),
    ("camara88", "Camcorder 88", dict(_CINTA, cola=0.35, calidez=0.3, contraste=1.0, negro=0.07, realce=1.3, texto="rec", nieve=0.06, r_croma=0.36)),
    ("noche", "Night Camcorder", dict(_CINTA, exposicion=0.95, contraste=0.88, negro=0.06, saturacion=0.5, calidez=0.25, nieve=0.22, r_croma=0.65, r_cinta=0.8, halo=0.6, queda=0.35, cadencia="15")),
    # grain
    ("pelicula", "16mm Film", dict(_CINE, p_grano=0.62, p_tam=0.75, p_baile=0.25, p_polvo=0.22, p_rayas=0.12, p_pulso=0.2, calidez=0.35, saturacion=0.9, contraste=1.12, negro=0.04)),
    ("super8", "Home Movie", dict(_CINE, cadencia="18", nitidez=0.35, p_grano=1.05, p_tam=1.25, p_baile=1.0, p_polvo=0.9, p_rayas=0.7, p_pulso=0.8, calidez=0.8, contraste=1.22, negro=0.05, vineta=0.35, halo=0.8)),
    ("setentas", "Faded Seventies", dict(_CINE, nitidez=0.62, p_grano=0.65, p_tam=0.9, p_baile=0.2, p_polvo=0.15, p_pulso=0.2, calidez=0.95, saturacion=0.62, contraste=0.86, negro=0.13, halo=0.9)),
    ("empujada", "Pushed Film", dict(_CINE, nitidez=0.72, p_grano=1.45, p_tam=0.95, p_baile=0.15, p_pulso=0.15, saturacion=0.8, contraste=1.35, negro=0.03, calidez=0.1)),
    ("mono", "Grainy Mono", dict(_CINE, **dict(_MONO, fosforo="blanco"), p_grano=1.15, p_tam=0.85, p_baile=0.12, contraste=1.3, negro=0.03)),
    ("noticiero", "Newsreel", dict(_CINE, **_MONO, cadencia="18", nitidez=0.35, p_grano=1.0, p_tam=1.15, p_baile=1.2, p_polvo=1.3, p_rayas=1.2, p_pulso=1.2, contraste=1.4, negro=0.06, vineta=0.4, halo=0.8)),
    ("grano_tv", "Grainy Video", dict(nieve=0.17, r_croma=0.28, nitidez=0.6, saturacion=0.92, contraste=1.08, negro=0.05, barrido=0.2, halo=0.55)),
    # old television, subtle
    ("sala", "Old Broadcast", dict(barrido=0.35)),
    ("suave", "Soft Broadcast", dict(nieve=0.012, nitidez=0.55, croma=0.45, contraste=0.96, negro=0.06, saturacion=0.9, calidez=0.25, barrido=0.0, halo=0.65, tiembla=0.1, parpadeo=0.05)),
    ("tubo82", "Tube Camera", dict(cola=0.85, saturacion=1.3, contraste=1.12, calidez=0.2, nitidez=0.6, croma=0.4, corre=2.0, realce=1.1, anillo=0.3, halo=0.75, puntos=0.3, arco=0.3, negro=0.04)),
    ("cincuentas", "Fifties", dict(dict(_MONO, fosforo="blanco"), p_grano=0.45, p_tam=1.3, p_pulso=0.35, p_baile=0.25, p_polvo=0.3, nitidez=0.45, realce=1.5, anillo=0.4, contraste=1.25, negro=0.05,
                                   nieve=0.07, eco=0.10, eco_d=12.0, lineas=220, barrido=0.45, halo=0.9, zumbido=0.12, queda=0.3, parpadeo=0.35, vineta=0.3)),
    # interference
    ("antena", "Bad Antenna", dict(eco=0.42, eco_d=22.0, nieve=0.20, debil=0.10, fase=0.5, r_croma=0.35, tiembla=0.8, ondula=0.12, rafagas=0.45, rafaga_vel=0.4, chispas=0.12)),
    ("vecino", "Cross Channel", dict(espiga=0.75, espiga_f=88.0, nieve=0.10, eco=0.14, eco_d=40.0, ondula=0.18, tiembla=0.6, r_croma=0.3, arco=0.8, puntos=0.5, rafagas=0.25)),
    ("motor", "Power Hum", dict(zumbido=0.95, chispas=0.85, nieve=0.09, tiembla=0.7, ondula=0.28, fase=0.3, rafagas=0.3, rafaga_vel=0.7)),
    ("sincronia", "Losing Sync", dict(desgarra=0.80, rafagas=1.0, rafaga_vel=0.9, tiembla=1.2, ondula=0.4, tuerce=0.6, nieve=0.10, eco=0.15, fase=0.4)),
    ("codificado", "Scrambled", dict(codifica=1.0, nieve=0.10, tiembla=1.0, r_croma=0.7, fase=1.2, puntos=0.8, arco=0.9, realce=1.0, ondula=0.35, rafagas=0.35)),
    # static
    ("lejana", "Weak Signal", dict(debil=0.42, nieve=0.14, eco=0.15, tiembla=1.0, r_croma=0.5, saturacion=0.8, ondula=0.15, rafagas=0.35, rafaga_vel=0.3)),
    ("tormenta", "Static Storm", dict(debil=0.55, nieve=0.34, chispas=0.6, tiembla=1.6, desgarra=0.35, rafagas=0.9, rafaga_vel=0.9, r_croma=0.7, halo=0.55, ondula=0.2)),
    ("muerto", "Dead Channel", dict(debil=0.90, nieve=0.62, tiembla=1.4, saturacion=0.5, rafagas=0.55, rafaga_vel=0.45, desgarra=0.3, halo=0.55, zumbido=0.25, contraste=1.35, r_croma=0.4)),
    # other machines
    ("vigilancia", "Security Cam", dict(dict(_MONO, fosforo="blanco"), cadencia="8", nitidez=0.35, realce=1.3, nieve=0.10, r_cinta=0.6, contraste=1.25, negro=0.06, barrido=0.35, texto="cctv",
                                        tiembla=0.5, queda=0.4, cabezal=0.4)),
    ("luna", "From the Moon", dict(dict(_MONO, fosforo="blanco"), cadencia="10", cola=1.0, nitidez=0.08, contraste=1.4, exposicion=0.82, negro=0.08, nieve=0.20, eco=0.22, eco_d=30.0, queda=0.8,
                                   lineas=200, barrido=0.45, halo=1.0, zumbido=0.35, r_cinta=0.8, ondula=0.12, vineta=0.3)),
    ("terminal", "Green Phosphor", dict(dict(_MONO, fosforo="verde"), nitidez=0.7, contraste=1.35, negro=0.015, queda=0.75, halo=0.95, lineas=260, barrido=0.8, tiembla=0.2)),
    ("pantalla", "Close to the Tube", dict(mascara="ranura", masc_f=0.7, masc_t=6.0, lineas=200, barrido=0.8, halo=0.8, converge=0.9, nieve=0.05, barra=0.5, parpadeo=0.4)),
]
VALORES_LOOK = {k: dict(PATRON, **v) for k, _, v in LOOKS}
# what "Damage" turns up or down
DANOS = ("p_grano p_baile p_polvo p_rayas p_pulso nieve debil eco espiga chispas zumbido tiembla ondula tuerce desgarra "
         "cabezal pista gotas r_cinta puntos arco anillo fase r_croma parpadeo rafagas").split()
TEXTOS = ["no", "play", "rec", "canal", "cctv", "sin"]


_DEF = dict(PATRON, **dict(LOOKS[0][2]))


def _f(name, label, lo, hi, page, help="", **kw):
    return P(name, "float", _DEF[name], label, lo, hi, page=page, help=help, **kw)


@register
class OldTV(FXBase):
    TYPE, LABEL = "fx.tv", "Old TV / VHS"
    BASE = "oldtv"
    ORDER = 635
    PAGINAS_RACK = True
    HELP = ("The picture as old video and film left it, over the whole frame: film or tube camera, antenna or tape, the decoder and the beam. "
            "32 looks, in this order: tape, grain, subtle TV, interference, static and other machines. Damage makes any of them "
            "cleaner or worse, Zap hits it live, Power switches the TV off. For a finished video: Export, any resolution.")
    PARAMS = [
        # Look
        P("look", "menu", "casera", "Look", page="Look", options=[k for k, _, _ in LOOKS], option_labels=[n for _, n, _ in LOOKS],
          help="A ready picture: choosing one sets the knobs of every page. Tape: Home Tape to Night Camcorder. Grain: 16mm Film to Grainy Video. "
               "Subtle TV: Old Broadcast to Fifties. Interference: Bad Antenna to Scrambled. Static: Weak Signal to Dead Channel. Then other machines."),
        P("dano", "float", 1.0, "Damage", 0, 2, page="Look", help="Everything that spoils the picture, together. 0 = the same TV in perfect condition."),
        P("zap", "float", 0.0, "Zap", 0, 1, page="Look", help="A hit of interference: snow, torn lines, lost colour. Map it to a key: key('z')"),
        _f("rafagas", "Bursts", 0, 1, "Look", "Hits of interference that come and go by themselves."),
        _f("rafaga_vel", "Bursts/s", 0, 3, "Look", "About how many per second."),
        P("encendido", "float", 1.0, "Power", 0, 1, page="Look", help="1 = on. Turn it down and the picture falls to a line, then to a dot."),
        P("reloj", "float", 30.0, "Noise/s", 1, 60, page="Look", help="How many times a second snow, jitter and grain change."),
        P("semilla", "int", 1, "Seed", 1, 99, page="Look", help="Another draw of the same accidents."),
        # Camera
        _f("exposicion", "Exposure", 0, 3, "Camera"),
        _f("contraste", "Contrast", 0.3, 2.5, "Camera"),
        _f("negro", "Blacks", 0, 0.3, "Camera", "Washed blacks."),
        _f("saturacion", "Colour", 0, 2, "Camera"),
        _f("calidez", "Warmth", -1, 1, "Camera"),
        _f("cola", "Comets", 0, 1, "Camera", "Bright lights leave a trail, like the tube cameras of music shows."),
        P("definicion", "menu", _DEF["definicion"], "Detail", page="Camera", options=["video", "cine"], option_labels=["Video (480)", "Film (1080)"],
          help="What the picture is made of. Film keeps the detail of a big scan and a fine grain; everything about tape and antenna belongs to video."),
        P("cadencia", "menu", "origen", "Motion", page="Camera", options=["origen", "24", "18", "15", "12", "10", "8"],
          option_labels=["As it is", "24 fps film", "18 fps film", "15 fps", "12 fps", "10 fps", "8 fps"],
          help="Holds each picture, so the movement is choppy like film or a cheap camera."),
        # Film
        _f("p_grano", "Grain", 0, 2, "Film"),
        _f("p_tam", "Gr. Size", 0.5, 6, "Film", "In TV lines."),
        _f("p_baile", "Weave", 0, 3, "Film", "The film dances in the gate."),
        _f("p_polvo", "Dust", 0, 2, "Film", "Specks and hairs."),
        _f("p_rayas", "Scratches", 0, 1.5, "Film"),
        _f("p_pulso", "Pulse", 0, 2, "Film", "The light of the projector breathes."),
        # Antenna
        _f("nieve", "Snow", 0, 1.5, "Antenna"),
        _f("debil", "Weak", 0, 1, "Antenna", "The station sinks into static and loses its colour."),
        _f("eco", "Ghost", 0, 1, "Antenna", "The signal bounced off a building: a second picture to the right."),
        _f("eco_d", "Gh. Dist", 2, 120, "Antenna"),
        _f("espiga", "Herring", 0, 2, "Antenna", "Another station on the same channel."),
        _f("espiga_f", "Herr.Size", 10, 240, "Antenna", "How many waves fit across the screen."),
        _f("chispas", "Sparks", 0, 2, "Antenna", "A motor or a switch nearby."),
        _f("zumbido", "Hum Bar", 0, 1.5, "Antenna", "The mains: a dark bar that climbs and bends the lines."),
        # Sync
        _f("tiembla", "Jitter", 0, 5, "Sync", "Every line starts a little early or late."),
        _f("ondula", "Wave", 0, 3, "Sync"),
        _f("tuerce", "Top Hook", 0, 3, "Sync", "The top of the picture bends."),
        _f("desgarra", "Tear", 0, 2, "Sync", "Bands of lines slide away. Over 1 the horizontal hold is lost."),
        _f("rueda", "Roll", -3, 3, "Sync", "The picture rolls (turns per second). Back at 0 it locks again."),
        _f("codifica", "Scramble", 0, 1, "Sync", "Pay TV without the decoder."),
        # Tape
        _f("cabezal", "Head Swap", 0, 3, "Tape", "The broken lines at the bottom of every home tape."),
        _f("pista", "Tracking", 0, 2, "Tape", "A band of noise that travels along the picture."),
        _f("gotas", "Dropouts", 0, 8, "Tape"),
        _f("r_cinta", "Hiss", 0, 3, "Tape"),
        _f("r_croma", "Col.Noise", 0, 3, "Tape", "Blotches of wrong colour."),
        # Signal
        _f("nitidez", "Sharpness", 0, 1, "Signal", "Detail of the light: 1 = studio, 0.4 = home tape."),
        _f("croma", "Col.Sharp", 0, 1, "Signal", "Low = the colour spills over the edges."),
        _f("corre", "Col.Delay", 0, 20, "Signal", "The colour arrives late, to the right."),
        _f("puntos", "Dot Crawl", 0, 1.5, "Signal", "Colour that leaks into the light: crawling dots on coloured edges."),
        _f("arco", "Rainbows", 0, 1.5, "Signal", "Light that leaks into the colour: false colours on fine stripes."),
        _f("realce", "Edges", 0, 4, "Signal", "The TV's sharpness knob: dark and bright outlines."),
        _f("anillo", "Ringing", 0, 2, "Signal", "Echoes to the right of every edge."),
        _f("tono", "Hue", -3.14, 3.14, "Signal"),
        _f("fase", "Hue Drift", 0, 2, "Signal", "The hue changes from line to line."),
        # Tube
        _f("brillo", "Bright", 0, 2.5, "Tube"),
        P("lineas", "int", _DEF["lineas"], "Lines", 60, 480, page="Tube", help="Lines of the beam on the short side. 240 is a classic set."),
        _f("barrido", "Scanlines", 0, 1, "Tube"),
        _f("salto", "Interlace", 0, 1, "Tube", "Odd and even lines take turns (it flickers, like the real thing)."),
        P("mascara", "menu", _DEF["mascara"], "Mask", page="Tube", options=MASCARAS, option_labels=["None", "Stripes", "Slots", "Dots"],
          help="The red, green and blue phosphors. It needs pixels: it fades away in small windows and shows at 1080p and 4K."),
        _f("masc_f", "Mask", 0, 1, "Tube"),
        _f("masc_t", "Mask Size", 2.5, 16, "Tube", "In pixels of a 1080p picture."),
        _f("converge", "Converge", 0, 4, "Tube", "Red and blue separate towards the corners."),
        _f("halo", "Glow", 0, 2, "Tube"),
        _f("queda", "Afterglow", 0, 1, "Tube"),
        P("fosforo", "menu", _DEF["fosforo"], "Phosphor", page="Tube", options=FOSFOROS,
          option_labels=["Colour TV", "B&W cool", "B&W warm", "Green", "Amber", "Blue"]),
        _f("vineta", "Vignette", 0, 1.5, "Tube"),
        _f("barra", "Cam. Bar", 0, 1, "Tube", "The dark bar you see when you film a screen."),
        _f("parpadeo", "Flicker", 0, 3, "Tube"),
        # Text
        P("texto", "menu", _DEF["texto"], "On Screen", page="Text", options=TEXTOS,
          option_labels=["None", "Tape: PLAY", "Camera: REC", "Channel", "Security cam", "No signal"]),
        P("rotulo", "str", "", "Your Text", page="Text", help="A line of your own at the bottom, in the machine's letters."),
        P("fecha", "str", "JUN 14 1987", "Date", page="Text"),
        P("canal", "int", 3, "Channel", 0, 99, page="Text"),
        P("hora", "float", 21.75, "Hour", 0, 24, page="Text", help="The clock at second 0 (21.75 = 9:45 PM). It runs with the timeline."),
        P("texto_c", "rgb", [1.0, 1.0, 1.0], "Text Colour", page="Text"),
        # Audio
        P("audio_op", "str", "", "Audio Node", page="Audio",
          help="Name of an Audio File In (empty = the project's first one). Without one these knobs do nothing."),
        P("kick_zap", "float", 0.0, "Kick Zap", 0, 1, page="Audio", help="Every kick hits the signal."),
        P("kick_salta", "float", 0.0, "Kick Jump", 0, 1, page="Audio", help="Every kick makes the picture jump up."),
        P("nivel_brillo", "float", 0.0, "Lvl Light", 0, 1, page="Audio", help="The tube breathes with the music."),
        P("agudos_nieve", "float", 0.0, "Hat Snow", 0, 1, page="Audio"),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self.vals["look_puesto"] = "casera"      # the look whose values were already loaded (saved with the project)
        self._tv_t = None
        self._tv_rueda = self._tv_pista = 0.0
        self._tv_paso = None
        self._tv_osd = None

    # ------------------------------------------------------------------ parameters
    def aplica_look(self):
        """Loads the chosen look's values if they aren't in yet: at cook time, not in on_param_change (see Video Synth)."""
        v, look = self.vals, self.p("look")               # an expression can deal looks too
        if look != v.get("look_puesto") and look in VALORES_LOOK:
            v["look_puesto"] = look
            v.update(VALORES_LOOK[look])

    def perillas(self):
        fuera = set()
        if self.p("mascara") == "no":
            fuera |= {"masc_f", "masc_t"}
        if self.p("texto") != "canal":
            fuera.add("canal")
        if self.p("texto") not in ("rec", "cctv"):
            fuera.add("hora")
        return [p for p in super().perillas() if p.name not in fuera]

    def controles(self):
        return [p for p in self.PARAMS if p.kind in ("menu", "bool", "rgb") and p.name != "activo" and p.page != "Common"]

    def q(self, k):
        v = float(self.p(k))
        return v * self._dano if k in DANOS else v

    def _audio(self):
        g = self.graph
        nombre = str(self.p("audio_op") or "").strip()
        n = g.find(nombre) if nombre else next((x for x in g.nodes.values() if x.TYPE == "val.audio_archivo"), None)
        if n is None or n.OUT != VAL:
            return 0.0, 0.0, 0.0
        g.cook(n)
        d = dict(zip(n.channel_names(), n.channels()))
        return (float(d.get("kick", d.get("beat", 0.0))), float(d.get("hat", d.get("treble", 0.0))), float(d.get("level", 0.0)))

    def _azar(self, i, k):
        return (math.sin(i * 12.9898 + k * 78.233 + float(self.p("semilla")) * 3.7) * 43758.5453) % 1.0

    def _rafaga(self, t):
        """(strength 0..1, kind 0..1) of the burst playing at second t: at most one per slot, its place in it by the slot's number."""
        vel, am = max(float(self.p("rafaga_vel")), 0.0), min(self.q("rafagas"), 1.0)
        if am <= 0 or vel <= 0:
            return 0.0, 0.0
        r = (0.0, 0.0)
        i = math.floor(t * vel)
        for j in (i - 1, i):
            if self._azar(j, 1) > 0.35 + 0.65 * am:
                continue
            ini, dur = (j + 0.8 * self._azar(j, 2)) / vel, 0.10 + 0.55 * self._azar(j, 3) ** 2
            x = (t - ini) / dur
            if 0.0 <= x < 1.0:
                e = min(x * 8.0, 1.0) * (1.0 - x) ** 0.6 * (0.45 + 0.55 * self._azar(j, 4)) * am
                if e > r[0]:
                    r = (e, self._azar(j, 5))
        return r

    # ------------------------------------------------------------------ on-screen text
    def _textos(self, t):
        """[(text, x, y, size, align)] in cells of the text grid; x/y from the corner that align names."""
        modo, s = self.p("texto"), max(int(t), 0)
        reloj = f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"
        d = int(float(self.p("hora")) * 3600) + s
        fecha, r = str(self.p("fecha") or ""), []
        if modo == "play":
            r = [("PLAY >", 0, 0, 1, "ai"), ("SP " + reloj, 0, 0, 1, "ad"), (fecha, 0, 0, 1, "bi")]
        elif modo == "rec":
            h = d // 3600 % 24
            r = [("*REC" if s % 2 == 0 else " REC", 0, 0, 1, "ai"), (reloj, 0, 0, 1, "ad"),
                 (f"{'PM' if h >= 12 else 'AM'} {(h + 11) % 12 + 1}:{d // 60 % 60:02d}", 0, 10, 1, "bi"), (fecha, 0, 0, 1, "bi"), ("SP", 0, 0, 1, "bd")]
        elif modo == "canal":
            r = [(f"{int(self.p('canal')):02d}", 0, 0, 3, "ad")]
        elif modo == "cctv":
            r = [("CAM 01", 0, 0, 1, "ai"), ("*REC" if s % 2 == 0 else " REC", 0, 0, 1, "ad"),
                 (f"{fecha}  {d // 3600 % 24:02d}:{d // 60 % 60:02d}:{d % 60:02d}", 0, 0, 1, "bi")]
        elif modo == "sin":
            r = [("NO SIGNAL", 0, 0, 2, "c")]
        propio = str(self.p("rotulo") or "").strip()
        if propio:
            r.append((propio, 0, 22, 1, "bc"))
        return r

    def release(self):
        if self._tv_osd is not None:
            self._tv_osd[1].release()
            self._tv_osd = None
        super().release()

    def _pinta_textos(self, t, asp, alto):
        """The text as a small mask (r = letters, g = their shadow), redrawn only when it changes."""
        lista = self._textos(t)
        if not lista:
            return None
        gh = int(round(160 * alto))
        gw = int(round(gh * asp))
        clave = (tuple(lista), gw, gh)
        if self._tv_osd is None or self._tv_osd[0] != clave:
            m = np.zeros((gh, gw), bool)
            mx, my = max(int(gw * 0.075), 6), max(int(gh * 0.075), 9)
            for txt, x, y, k, a in lista:
                w = (len(txt) * 6 - 1) * k
                px = gw - mx - w if a[-1] == "d" else (gw - w) // 2 if a[-1] == "c" else mx
                py = my if a[0] == "a" else (gh - 7 * k) // 2 if a == "c" else gh - my - 7 * k
                _escribe(m, txt, max(px + x, 0), max(py - y if a[0] == "b" else py + y, 0), k)
            sombra = np.zeros_like(m)
            for dy, dx in ((0, 1), (1, 0), (1, 1), (0, -1), (-1, 0)):
                sombra |= np.roll(m, (dy, dx), (0, 1))
            im = np.zeros((gh, gw, 4), "u1")
            im[..., 0], im[..., 1], im[..., 3] = m * 255, (sombra & ~m) * 255, 255
            if self._tv_osd is not None:
                self.gpu.idle()
                self._tv_osd[1].release()
            tex = self.ctx.texture((gw, gh), 4, im[::-1].tobytes())
            tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self._tv_osd = (clave, tex)
        return self._tv_osd[1]

    # ------------------------------------------------------------------ drawing
    def _buf(self, attr, size, dtype="f2", cerca=False):
        fbo = self.target(size=size, attr="_tv_" + attr, dtype=dtype)
        tex = getattr(self, "_tv_" + attr)
        if cerca:
            tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        return tex, fbo

    def _estado(self, attr, size, nuevo):
        """A buffer that remembers its last frame: (read, write, write's fbo)."""
        i = getattr(self, "_tv_par_" + attr, 0)
        setattr(self, "_tv_par_" + attr, 1 - i)
        a, fa = self._buf(attr + str(i), size)
        b, fb = self._buf(attr + str(1 - i), size)
        if nuevo:
            fa.clear()
        return a, b, fb

    def procesar(self):
        self.aplica_look()
        gpu, g, q = self.gpu, self.graph, self.q
        self._dano = max(float(self.p("dano")), 0.0)
        ent = self.input_tex(0) or gpu.black
        W, H = self.out_size()
        t, dt = float(g.t), float(g.dt)
        nuevo = self._tv_t is None or t < self._tv_t - 1e-6 or t > self._tv_t + 1.0
        self._tv_t = t
        corre = lambda src, fbo, ins, u: gpu.run(gpu.program(src), fbo, ins, u)

        # --- live hits
        kick, hat, nivel = self._audio() if any(self.p(k) for k in ("kick_zap", "kick_salta", "nivel_brillo", "agudos_nieve")) else (0, 0, 0)
        raf, clase = self._rafaga(t)
        manual = max(min(float(self.p("zap")), 1.0), min(kick, 1.0) * float(self.p("kick_zap")))
        nieve = q("nieve") + 0.55 * manual + raf * (0.45 if clase < 0.7 else 0.12) + 0.6 * hat * float(self.p("agudos_nieve"))
        debil = min(q("debil") + 0.35 * manual + (0.45 * raf if clase < 0.35 else 0.0), 1.0)
        desgarra = q("desgarra") + 0.95 * manual + (0.9 * raf if clase >= 0.3 else 0.0)
        tiembla = q("tiembla") + 2.0 * manual + 1.5 * raf
        rueda = float(self.p("rueda")) + (2.6 * raf if clase >= 0.6 else 0.0)

        # --- slow clocks: the roll (it locks again by itself) and the tracking band
        if nuevo:
            self._tv_rueda = 0.0
            self._tv_pista = t * 0.11
        if abs(rueda) > 0.02:
            self._tv_rueda = (self._tv_rueda + rueda * dt) % 1.0
        elif self._tv_rueda:
            r = self._tv_rueda
            r = r + 2.2 * dt if r > 0.5 else r - 2.2 * dt
            self._tv_rueda = 0.0 if r <= 0.0 or r >= 1.0 else r
        self._tv_pista += 0.11 * dt
        salta = 0.10 * min(kick, 1.0) * float(self.p("kick_salta"))

        # --- the signal's size: 480 lines on the short side; film keeps up to 1080
        asp, corto = W / H, float(min(W, H))
        mx, my = max(asp, 1.0), max(1.0 / asp, 1.0)
        base = LINEAS if self.p("definicion") == "video" else min(max(int(corto), LINEAS), 1080)
        filas = int(round(base * my))
        ancho = min(int(round(base * mx * 1.178 / 4)) * 4, 2048)  # 4 samples per colour cycle, as NTSC is digitized
        sd = (max(ancho, 16), max(filas, 16))

        # --- camera and film
        sem = float(self.p("semilla")) * 0.5
        campo = float(math.floor(t * max(float(self.p("reloj")), 0.1) + 1e-4) % 65536)
        cad = self.p("cadencia")
        cine = float(cad) if cad != "origen" else 24.0
        film = float(math.floor(t * cine + 1e-4) % 65536)
        tE, fE = self._buf("ent", sd)
        paso = (film, sd, cad) if cad != "origen" else None
        if paso is None or paso != self._tv_paso or nuevo or dt == 0.0:
            corre(ENTRA_SRC, fE, [ent], {
                "uPaso": (1.0 / sd[0], 1.0 / sd[1]), "uExpo": float(self.p("exposicion")), "uContr": float(self.p("contraste")),
                "uNegro": float(self.p("negro")), "uSat": float(self.p("saturacion")), "uCalido": float(self.p("calidez")), "uTama": asp,
                "uFilas": LINEAS * my, "uGrano": q("p_grano"), "uGranoT": float(self.p("p_tam")), "uBaile": q("p_baile"), "uPolvo": q("p_polvo"),
                "uRayas": q("p_rayas"), "uPulso": q("p_pulso"), "uFilm": film, "uCampo": campo, "uSem": sem})
        self._tv_paso = paso
        cola = float(self.p("cola"))
        tC = gpu.black
        if cola > 0:
            a, tC, f = self._estado("cola", sd, nuevo)
            corre(COLA_SRC, f, [tE, a], {"uOlvida": tuple(math.exp(-dt / (k * (0.05 + 0.30 * cola))) for k in (1.35, 0.85, 1.0))})

        # --- the signal
        tL, fL = self._buf("lin", (1, sd[1]), "f4", True)
        zum = q("zumbido")
        corre(LINEA_SRC, fL, [], {
            "uCampo": campo, "uSem": sem, "uT": t % 4096.0, "uFilas": float(sd[1]), "uTiembla": tiembla, "uOndula": q("ondula"),
            "uTuerce": q("tuerce"), "uDesgarra": desgarra, "uCod": float(self.p("codifica")), "uRueda": (self._tv_rueda + salta) % 1.0,
            "uCabezal": q("cabezal"), "uPista": q("pista"), "uPistaPos": self._tv_pista % 1000.0, "uZumba": zum})
        tS, fS = self._buf("sen", sd, "f2", True)
        osd = self._pinta_textos(t, asp, my)
        prog = gpu.program(CODIFICA_SRC)
        tC.use(location=5)
        impar = int(campo) & 1
        gpu.run(prog, fS, [tE, tL, osd], {
            "uCola": 5, "uColaF": 0.0 if cola <= 0 else min(cola * 1.3, 1.0), "uInv": 0.85 * float(self.p("codifica")), "uImpar": impar,
            "uTexto": 1.0 if osd is not None else 0.0,
            "uTextoC": tuple(self.p("texto_c")[:3]) if self.p("texto") != "canal" or list(self.p("texto_c")[:3]) != [1, 1, 1] else (0.25, 1.0, 0.3)})
        tA, fA = self._buf("aire", sd, "f2", True)
        corre(AIRE_SRC, fA, [tS, tL], {
            "uCampo": campo, "uSem": sem, "uT": t % 4096.0, "uNieve": nieve, "uDebil": debil, "uEco": q("eco"), "uEcoD": float(self.p("eco_d")),
            "uEspiga": q("espiga"), "uEspigaF": float(self.p("espiga_f")) * asp / 1.333, "uChispas": q("chispas") + 0.8 * manual, "uZumba": zum,
            "uGotas": q("gotas"), "uCinta": q("r_cinta")})
        tD, fD = self._buf("dec", sd)
        nit, cro = min(max(float(self.p("nitidez")), 0.0), 1.0), min(max(float(self.p("croma")), 0.0), 1.0)
        corre(DECODIFICA_SRC, fD, [tA], {
            "uCampo": campo, "uSem": sem, "uImpar": impar, "uSigmaY": 0.50 + 2.9 * (1 - nit) ** 1.3, "uSigmaC": 2.2 + 13.0 * (1 - cro) ** 1.4,
            "uCorre": float(self.p("corre")), "uPuntos": min(q("puntos"), 2.0), "uArco": min(q("arco"), 2.0), "uRealce": float(self.p("realce")),
            "uAnillo": q("anillo"), "uTono": float(self.p("tono")), "uFase": q("fase"), "uRuidoC": q("r_croma") if self.p("fosforo") == "color" else 0.0,
            "uDosFilas": 1.0 if cro < 0.5 else 0.0, "uSatura": 1.0 if self.p("fosforo") == "color" else 0.0})

        # --- the tube
        queda = float(self.p("queda"))
        if queda > 0:
            a, b, f = self._estado("queda", sd, nuevo)
            corre(QUEDA_SRC, f, [tD, a], {"uOlvida": tuple(math.exp(-dt / (k * (0.012 + 0.22 * queda ** 2))) for k in (1.1, 1.0, 0.8)) if dt > 0 else (0.0, 0.0, 0.0)})
            tD = b
        hs = (max(int(LINEAS * mx * 1.178) // 4, 8), max(int(LINEAS * my) // 4, 8))
        h1, f1 = self._buf("h1", hs)
        h2, f2 = self._buf("h2", hs)
        corre(HALO_SRC, f1, [tD], {"uPaso": (1.0 / hs[0], 0.0), "uLineal": 1.0})
        corre(HALO_SRC, f2, [h1], {"uPaso": (0.0, 1.0 / hs[1]), "uLineal": 0.0})
        fos = self.p("fosforo")
        gpu.run(gpu.program(TUBO_SRC), self.target(), [tD, h2], {
            "uCampo": campo, "uSem": sem, "uT": t % 4096.0, "uMedia": (mx, my), "uU": corto / 1080.0, "uAjuste": 0.968,
            "uEnc": min(max(float(self.p("encendido")), 0.0), 1.0),
            "uHaz": max(float(self.p("lineas")), 8.0) * my, "uBarrido": min(float(self.p("barrido")), 1.0), "uSalto": 0.5 * float(self.p("salto")) * impar,
            "uConv": float(self.p("converge")), "uHalo": float(self.p("halo")), "uMasc": MASCARAS.index(self.p("mascara")), "uMascF": float(self.p("masc_f")),
            "uMascT": max(float(self.p("masc_t")), 1.0), "uVin": float(self.p("vineta")),
            "uBarra": float(self.p("barra")), "uParp": q("parpadeo") + 1.2 * raf, "uMono": int(fos != "color"), "uFosf": FOSFORO_RGB[fos],
            "uBrillo": float(self.p("brillo")) * (1.0 + float(self.p("nivel_brillo")) * (0.9 * nivel - 0.45))})
