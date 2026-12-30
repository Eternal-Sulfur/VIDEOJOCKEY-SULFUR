"""SULFUR - fx.glitch (Glitch): digital accidents, on a pulse.

Look picks the glitch. The director (`_golpe`, `_elenco`, CPU) says when there is a hit and how strong it is; the
kinds (one shader each, chained) break the picture the way the real accident does, always with the video's own pixels:
  mosh      a codec that lost its key frame: block motion + residual, applied to the wrong picture
  codec     macroblocks: wrong place, intra prediction without data, DCT patterns, wrong chroma
  jpeg      a damaged file: everything after the damage slides by blocks and drifts in colour
  orden     pixel sort, a real one (bitonic sort of every line, inside its own bright stretches)
  estira    a column of pixels held and dragged
  corte     bands of lines torn sideways, at four sizes at once
  tiempo    pieces of the frame that show another moment
  rastro    a window dragged by a hung computer: copies of itself, each a little older
  cuadros   the picture falls to a quadtree: big cells where it is flat, small ones where it has detail
  memoria   the picture read with the wrong width and the wrong channel order
  planos    the colour planes come apart along the hit, as a prism does
  bits      bits flipped, shifted or missing
Sizes are in pixels of a 1080p picture, so a 4K render is the same glitch, finer. Everything is hashed from the hit's
number and the timeline: exports repeat.
"""
import math

import moderngl

from ...engine.core import P, VAL, register
from ...engine.neuronal import GLSL_COMUN
from ._base import FXBase

ANT = 6                                      # older frames kept, one every ANT_S seconds
ANT_S = 0.13

G = GLSL_COMUN + """uniform float uE, uK, uS, uU, uTam, uSig, uCol, uX; uniform sampler2D uMapa;
float h(float a, float b){ return h21(vec2(a + b*0.0137, uK + b)); }
#define D (uTDOutputInfo.res.zw/uU)
float sigue(vec2 uv){ return mix(1.0, clamp(texture(uMapa, uv).b*1.5, 0.0, 1.4), uSig); }          // where the glitch may bite
float sigueFila(float y){ return max(max(sigue(vec2(0.25, y)), sigue(vec2(0.5, y))), sigue(vec2(0.75, y))); }
vec4 S(vec2 uv){ return texture(sTD2DInputs[0], uv); }
vec3 ycc(vec3 c){ return vec3(luma(c), (c.b - luma(c))*0.564, (c.r - luma(c))*0.713); }
vec3 rgb(vec3 y){ return vec3(y.x + 1.403*y.z, y.x - 0.344*y.y - 0.714*y.z, y.x + 1.773*y.y); }
"""
ANTES = "".join(f"uniform sampler2D uAnt{i};\n" for i in range(ANT)) + "vec4 antes(int i, vec2 uv){ " + \
        " ".join(f"if(i == {i}) return texture(uAnt{i}, uv);" for i in range(ANT - 1)) + f" return texture(uAnt{ANT - 1}, uv); }}\n"

COPIA_SRC = """out vec4 fragColor; void main(){ fragColor = texture(sTD2DInputs[0], vUV.st); }"""

# ------------------------------------------------------------------------------------------------ analysis
LUZ_SRC = GLSL_COMUN + """uniform vec2 uPaso; out vec4 fragColor;
void main(){ float s = 0.0; for(int j = 0; j < 3; j++) for(int i = 0; i < 3; i++) s += luma(texture(sTD2DInputs[0], vUV.st + (vec2(i, j) - 1.0)*uPaso).rgb);
 fragColor = vec4(s/9.0); }"""
# one texel per 16 px block: rg = how far its picture moved since the last frame, b = where glitches bite, a = recent movement
MOV_SRC = """uniform int uModo; uniform float uOlvida; out vec4 fragColor;
void main(){
 vec2 T = vec2(textureSize(sTD2DInputs[0], 0)), c = (floor(gl_FragCoord.xy) + 0.5)*4.0; float v[36], m = 0.0, m2 = 0.0; int n = 0;
 for(int j = 0; j < 6; j++) for(int i = 0; i < 6; i++){ float x = texture(sTD2DInputs[0], (c + vec2(i, j) - 2.5)/T).r; v[n++] = x; m += x; m2 += x*x; }
 vec2 mejor = vec2(0.0); float costo = 0.0; n = 0;
 for(int j = 0; j < 6; j++) for(int i = 0; i < 6; i++) costo += abs(v[n++] - texture(sTD2DInputs[1], (c + vec2(i, j) - 2.5)/T).r);
 float quieto = costo; costo -= 0.10;                                                      // staying still is the first guess
 for(float p = 4.0; p > 0.3; p *= 0.5){ vec2 centro = mejor;
   for(int b = -1; b <= 1; b++) for(int a = -1; a <= 1; a++){ if(a == 0 && b == 0) continue;
     vec2 d = centro + vec2(a, b)*p; float s = 0.012*length(d); int k = 0;
     for(int j = 0; j < 6; j++) for(int i = 0; i < 6; i++) s += abs(v[k++] - texture(sTD2DInputs[1], (c + vec2(i, j) - 2.5 - d)/T).r);
     if(s < costo){ costo = s; mejor = d; } } }
 m /= 36.0; float borde = sqrt(max(m2/36.0 - m*m, 0.0)), mov = clamp((quieto/36.0 - 0.008)*22.0, 0.0, 1.0);
 mov = max(mov, texture(sTD2DInputs[2], vUV.st).a*uOlvida);
 float donde = uModo == 1 ? mov : uModo == 2 ? smoothstep(0.35, 0.8, m) : uModo == 3 ? smoothstep(0.45, 0.08, m) : uModo == 4 ? smoothstep(0.02, 0.14, borde) : 1.0;
 fragColor = vec4(mejor/T, donde, mov);
}"""

# ------------------------------------------------------------------------------------------------ the kinds
# datamosh. Input: the broken picture so far, this frame, the last one. The codec's own arithmetic: move, then add what is left
MOSH_SRC = G + """uniform sampler2D uMov; uniform float uGana, uResto, uIntra, uPierde; out vec4 fragColor;
void main(){
 vec2 g = vec2(textureSize(uMov, 0)), b = floor(vUV.st*g), mv = texture(uMov, (b + 0.5)/g).rg, uv = vUV.st, tira = mv; float mx = dot(mv, mv);
 for(int j = -3; j <= 3; j++) for(int i = -3; i <= 3; i++){ vec2 o = vec2(i, j), v = texture(uMov, (b + 0.5 + o)/g).rg*exp(-dot(o, o)*0.09); float k = dot(v, v); if(k > mx){ mx = k; tira = v; } }   // what moves drags its neighbours
 vec2 z = floor((b + 6.0*h22(floor(b/7.0) + uK))/vec2(9.0, 4.0)), w = h22(z + vec2(uK, 2.0)) - 0.5;                                                                                                   // vectors read from the wrong block
 tira += uPierde*step(h21(z + vec2(uK, 5.0)), 0.55)*w*vec2(1.0, 0.8)/vec2(D.x/D.y, 1.0);
 vec4 roto = texture(sTD2DInputs[0], uv - tira*uGana), ahora = texture(sTD2DInputs[1], uv), resto = ahora - texture(sTD2DInputs[2], uv - mv);
 resto *= smoothstep(vec4(0.035), vec4(0.11), abs(resto))*uResto;                          // the quantizer throws the small differences away
 vec4 c = clamp(roto + resto, 0.0, 1.0);
 if(h21(b + vec2(uS*1.7, uK)) < uIntra) c = ahora;                                         // now and then a block is sent whole
 fragColor = c;
}"""
MOSH_VE_SRC = G + """out vec4 fragColor;                                                       // 1: the broken picture. It heals block by block
void main(){ vec2 g = vec2(textureSize(uMapa, 0)), b = floor(vUV.st*g), q = floor(b/3.0);
 float r = 0.65*h21(q + vec2(uK, 3.0)) + 0.35*h21(b + vec2(uK, 7.0)); fragColor = r < uE*1.05*sigue((b + 0.5)/g) ? texture(sTD2DInputs[1], vUV.st) : S(vUV.st); }"""

CODEC_SRC = G + """uniform sampler2D uMip; out vec4 fragColor;
vec3 media(vec2 uv, float lado){ return textureLod(uMip, uv, max(log2(lado*uU*0.5), 0.0)).rgb; }
void main(){
 float M = 16.0*max(uTam, 0.25); vec2 p = vUV.st*D, b = floor(p/M), f = p - b*M, uv = vUV.st; float paso = floor(uS/2.0), W = D.x/M;
 vec4 c = S(uv); float fila = floor((b.y + h(floor(b.y/7.0), paso)*3.0)/(1.0 + floor(3.0*pow(h(floor(b.y/7.0), 1.5 + paso), 2.0))));
 float largo = mix(3.0, 34.0, pow(h(fila, 1.0 + paso), 1.6)), seg = floor((b.x + h(fila, 2.0 + paso)*40.0)/largo);      // a slice: blocks in a row
 float q = h21(vec2(seg + 0.5, fila + paso*97.0 + uK)), zona = h21(floor(b/vec2(17.0, 7.0)) + vec2(uK, floor(uS/6.0)));
 if(q < uE*mix(1.0, 0.03, smoothstep(0.15, 0.75, zona))*sigue((b + 0.5)*M/D)){
   float t = h21(vec2(seg*3.0 + 1.0, fila + paso*31.0 + uK)), hb = h21(b + vec2(paso + uK, 5.0)); vec2 org = b*M;
   if(t < 0.30){ vec2 s = floor((vec2(h21(vec2(seg, fila + uK)), h21(vec2(seg + 9.0, fila + uK))) - 0.5)*vec2(26.0, 9.0)); c = S(fract(uv + s*M/D)); }      // read from another address
   else if(t < 0.58){ vec2 o = f; float m = floor(hb*4.0);                                 // intra prediction with no data: edges carried across the block
     o = m < 1.0 ? vec2(0.5, f.y) : m < 2.0 ? vec2(f.x, M - 0.5) : m < 3.0 ? vec2(max(f.x + f.y - M, 0.5), min(M - 0.5, f.x + f.y)) : vec2(0.5, mod(f.y + f.x*0.5, M));
     c = S((org + o)/D); if(hb > 0.9) c.rgb = media((org + M*0.5)/D, M); }
   else if(t < 0.82){ float L = M*0.5; vec2 s = floor(p/L), k = (p - s*L)/L; vec3 m = ycc(media((s + 0.5)*L/D, L)), l = ycc(c.rgb) - m;      // coefficients of another block
     vec2 u = floor(h22(s + vec2(paso + uK, 1.0))*vec2(5.0, 5.0)), v = floor(h22(s + vec2(paso + uK, 2.0))*vec2(8.0, 3.0));
     float a = cos((k.x*8.0 + 0.5)*u.x*0.3927)*cos((k.y*8.0 + 0.5)*u.y*0.3927), z = cos((k.x*8.0 + 0.5)*v.x*0.3927)*cos((k.y*8.0 + 0.5)*v.y*0.3927);
     float am = 0.05 + 0.34*h21(s + vec2(uK, paso)); c.rgb = rgb(m + vec3(a*am + z*am*0.6, uCol*0.22*z*(h21(s + 3.5) - 0.5), uCol*0.22*a*(h21(s + 4.5) - 0.5)) + vec3(l.x*0.35, 0.0, 0.0)); }
   else { vec3 y = ycc(c.rgb), o = ycc(S(fract(uv + vec2(h(seg, 6.0) - 0.5, h(fila, 7.0) - 0.5)*0.5)).rgb); float d = h(seg + fila, 8.0) - 0.5;             // the light is right, the colour is not
     c.rgb = rgb(vec3(y.x, mix(y.yz, o.yz*1.6 + d*vec2(0.30, -0.34), min(uCol, 1.0)))); } }
 fragColor = vec4(clamp(c.rgb, 0.0, 1.0), c.a);
}"""

JPEG_SRC = G + """out vec4 fragColor;
void main(){
 float M = 16.0*max(uTam, 0.25), paso = floor(uS/5.0), filas = D.y/M; vec2 p = vec2(vUV.s, 1.0 - vUV.t)*D, b = floor(p/M);
 float pos = (b.y + vUV.s)/filas, ini = h(paso, 1.0)*0.75, fin = ini + (0.12 + 0.75*h(paso, 2.0))*min(uE, 1.3), corre = 0.0; vec3 dc = vec3(0.0); vec4 c;
 if(pos > ini && pos < fin){                                                               // reading order: left to right, top to bottom
   for(int j = 0; j < 7; j++){ float q = mix(ini, fin, j == 0 ? 0.0 : h(paso*7.0 + float(j), 3.0)); if(pos < q) continue;
     float a = h(paso*7.0 + float(j), 4.0) - 0.5; corre += floor(a*D.x/M*0.75);
     dc += (vec3(h(float(j) + paso, 5.0), h(float(j) + paso, 6.0), h(float(j) + paso, 7.0)) - 0.5)*vec3(0.22, 0.34*uCol, 0.34*uCol); }
   float x = p.x + corre*M, vuelta = floor(x/D.x); vec2 o = vec2(x - vuelta*D.x, p.y + vuelta*M);
   c = S(vec2(o.x, D.y - o.y)/D); vec3 y = ycc(c.rgb); vec2 s = floor(p/(M*0.5)), k = fract(p/(M*0.5)); float r = h21(s + vec2(uK, paso));
   if(r < 0.10*uE){ float u = floor(h21(s + 1.5)*6.0) + 1.0; y.x += 0.28*cos((k.x*8.0 + 0.5)*u*0.3927)*(r*20.0 - 0.6); }                     // a broken coefficient here and there
   c.rgb = rgb(clamp(y + dc, vec3(0.0, -0.5, -0.5), vec3(1.0, 0.5, 0.5))); }
 else c = S(vUV.st);
 fragColor = vec4(clamp(c.rgb, 0.0, 1.0), c.a);
}"""

# pixel sort. The line's axis is x here; uVert turns it. key = 2 x stretch number + light, so a sort of the whole line keeps every stretch in place
TRAMO_SRC = G + """uniform int uVert; out vec4 fragColor;
void main(){ vec2 uv = uVert == 1 ? vUV.ts : vUV.st; float l = luma(S(uv).rgb), fila = floor(vUV.t*720.0), haz = floor(vUV.t*720.0/mix(20.0, 90.0, h(1.0, 1.0)));
 float fuerza = uE*sigue(uv)*(0.35 + 1.1*h(haz, 2.0)), bajo = mix(0.95, 0.16, clamp(fuerza, 0.0, 1.0)) + 0.10*(h(fila, 3.0) - 0.5);
 bool dentro = uX > 0.5 ? (1.0 - l > bajo && l > 0.02) : (l > bajo && l < 0.985);
 bool corta = h21(vec2(floor(gl_FragCoord.x), fila + uK)) < 1.0/mix(14.0, 420.0, clamp(fuerza*h(fila, 4.0)*1.4, 0.0, 1.0));
 fragColor = vec4(!dentro || corta ? 1.0 : 0.0, dentro ? 1.0 : 0.0, l, 1.0); }"""
SUMA_SRC = """uniform int uSalto; out vec4 fragColor;                                              // running sum along the line
void main(){ ivec2 p = ivec2(gl_FragCoord.xy); vec4 a = texelFetch(sTD2DInputs[0], p, 0);
 for(int i = 1; i < 4; i++){ int x = p.x - i*uSalto; if(x >= 0) a.r += texelFetch(sTD2DInputs[0], ivec2(x, p.y), 0).r; } fragColor = a; }"""
CLAVE_SRC = """uniform float uBaja; out vec4 fragColor;
void main(){ ivec2 p = ivec2(gl_FragCoord.xy); vec4 a = texelFetch(sTD2DInputs[0], p, 0); float l = clamp(a.b, 0.0, 1.0)*0.98;
 fragColor = vec4(a.r*2.0 + (a.g > 0.5 ? (uBaja > 0.5 ? 0.98 - l : l) : 0.5), float(p.x), 0.0, 1.0); }"""
ORDENA_SRC = """uniform int uA, uB; out vec4 fragColor;                                             // one step of a bitonic sort
void main(){ ivec2 p = ivec2(gl_FragCoord.xy); int o = p.x ^ uB; vec4 a = texelFetch(sTD2DInputs[0], p, 0), b = texelFetch(sTD2DInputs[0], ivec2(o, p.y), 0);
 bool menor = a.r < b.r || (a.r == b.r && a.g < b.g); fragColor = ((p.x < o) == ((p.x & uA) == 0)) == menor ? a : b; }"""
ORDEN_VE_SRC = G + """uniform int uVert; out vec4 fragColor;
void main(){ vec2 q = uVert == 1 ? vUV.ts : vUV.st, T = vec2(textureSize(sTD2DInputs[1], 0)); ivec2 i = ivec2(q*T);
 float x = (texelFetch(sTD2DInputs[1], i, 0).g + fract(q.x*T.x))/T.x; vec2 uv = vec2(x, q.y); fragColor = S(uVert == 1 ? uv.yx : uv); }"""

ESTIRA_SRC = G + """uniform int uVert; out vec4 fragColor;
void main(){
 vec2 q = uVert == 1 ? vUV.ts : vUV.st, d = uVert == 1 ? D.yx : D; vec4 c = S(vUV.st); float linea = floor(q.y*d.y/1.5);
 for(int i = 8; i >= 0; i--){ float f = float(i), s = floor(uS/(4.0 + 2.0*mod(f, 4.0))) + f*10.0; if(i > 2 && h(s, 1.0) > 0.25 + 0.6*uE) continue;
   float al = min(mix(i < 3 ? 0.07 : 0.012, 0.24, pow(h(s, 2.0), 2.0))*max(uTam, 0.3), 0.9), y0 = h(s, 3.0)*(1.0 - al), x0 = h(s, 4.0), L = mix(0.10, 0.75, h(s, 5.0))*(0.4 + 0.6*uE)*(h(s, 6.0) < 0.5 ? -1.0 : 1.0);
   if(q.y < y0 || q.y > y0 + al) continue;
   if(uSig > 0.0 && h(s, 9.0) > sigue(uVert == 1 ? vec2(q.y, x0) : vec2(x0, q.y))) continue;
   float roto = h21(vec2(linea, s + uK)); x0 += 0.030*(roto - 0.5)*step(0.4, h(s, 7.0)); L *= 0.72 + 0.28*h21(vec2(floor(linea/3.0), s + uK + 1.0));       // every line starts and ends where it can
   float t = (q.x - x0)/L; if(t < 0.0 || t > 1.0) continue;
   float x = x0 + (q.x - x0)*0.014 + 0.004*floor(t*mix(2.0, 9.0, h(s, 8.0)));                                                                          // held, with a slip now and then
   vec2 u = vec2(x, q.y); c = S(uVert == 1 ? u.yx : u); c.rgb *= 1.0 + 0.10*(roto - 0.5); }
 fragColor = c;
}"""

CORTE_SRC = G + """out vec4 fragColor;
void main(){
 vec2 uv = vUV.st; float Y = (1.0 - uv.y)*D.y, dx = 0.0, sep = 0.0, tapiz = 0.0, vivo = 0.0, sg = sigueFila(uv.y);
 for(int i = 0; i < 4; i++){ float f = float(i), H = max(uTam, 0.2)*(i == 0 ? 210.0 : i == 1 ? 62.0 : i == 2 ? 15.0 : 3.0), s = floor(uS/(i == 0 ? 5.0 : i == 1 ? 3.0 : i == 2 ? 2.0 : 1.0));
   float b = floor(Y/H + h(s, 10.0 + f)*9.0); if(h21(vec2(b, s + f*50.0 + uK)) < 0.4) b -= 1.0;                                                         // uneven bands
   float p = uE*sg*(i == 3 ? 0.10 + 0.5*vivo : 0.36);
   if(h21(vec2(b + 0.5, s + f*50.0 + uK + 1.0)) < p){ float a = h21(vec2(b + 0.5, s + f*50.0 + uK + 2.0))*2.0 - 1.0; a = sign(a)*pow(abs(a), 1.7);
     dx += a*(i == 0 ? 0.26 : i == 1 ? 0.18 : i == 2 ? 0.10 : 0.035)*min(uE, 1.5); sep += a*0.012; vivo = 1.0;
     if(i > 0 && i < 3 && h21(vec2(b + 0.5, s + uK + 3.0)) < 0.16) tapiz = mix(8.0, 120.0, pow(h21(vec2(b, s + uK + 4.0)), 2.0))*uTam; } }
 float x = fract(uv.x + dx); if(tapiz > 1.0) x = fract(floor(dx*37.0)/37.0 + 0.5 + mod(uv.x*D.x, tapiz)/D.x);                                            // a strip repeated like wallpaper
 sep *= uCol; vec4 c = S(vec2(x, uv.y)); c.r = S(vec2(fract(x + sep), uv.y)).r; c.b = S(vec2(fract(x - sep), uv.y)).b;
 if(vivo > 0.0) c.rgb *= 1.0 + 0.16*(h21(vec2(floor(Y), uS + uK)) - 0.5);
 fragColor = c;
}"""

TIEMPO_SRC = G + ANTES + """out vec4 fragColor;
void main(){
 vec2 uv = vUV.st, p = uv*D; float modo = h(1.0, 1.0), paso = floor(uS/3.0), T = max(uTam, 0.25), q, i; vec4 c = S(uv); vec2 celda; bool canales = h(2.0, 1.0) < 0.55;
 if(modo < 0.34){ float H = T*mix(18.0, 120.0, h(3.0, 1.0)); celda = vec2(0.0, floor(p.y/H + h(paso, 2.0)*5.0)); if(h21(celda + uK) < 0.4) celda.y -= 1.0; }
 else if(modo < 0.62){ float H = T*mix(10.0, 90.0, h(3.0, 1.0)); celda = vec2(floor(p.x/H), 0.0); if(h21(celda + uK) < 0.4) celda.x -= 1.0; }
 else { float H = T*160.0; celda = floor(p/H); float r = h21(celda + uK); if(r < 0.6){ H *= 0.5; celda = floor(p/H) + 100.0; if(h21(celda + uK) < 0.4){ H *= 0.5; celda = floor(p/H) + 300.0; } } }
 q = h21(celda*1.31 + vec2(paso, uK)); i = floor(h21(celda*1.7 + vec2(uK, paso + 5.0))*float(""" + str(ANT) + """));
 if(q < uE*0.85*sigue(uv)){ c = antes(int(i), uv);
   if(canales && uCol > 0.0){ c.r = mix(c.r, antes(int(mod(i + 2.0, """ + str(ANT) + """.0)), uv).r, min(uCol, 1.0)); c.b = mix(c.b, antes(int(mod(i + 4.0, """ + str(ANT) + """.0)), uv).b, min(uCol, 1.0)); } }
 fragColor = c;
}"""

RASTRO_SRC = G + ANTES + """out vec4 fragColor;
void main(){
 vec2 uv = vUV.st, px = 1.0/D; vec4 c = S(uv); bool listo = false;
 for(int w = 1; w >= 0 && !listo; w--){ float f = float(w)*20.0; if(w == 1 && uE < 0.45) continue;
   vec2 t = mix(vec2(0.10, 0.10), vec2(0.34, 0.42), vec2(h(f, 1.0), h(f, 2.0)))*clamp(uTam, 0.4, 2.0), o = vec2(h(f, 3.0), h(f, 4.0))*(1.0 - t);
   float a = 6.2832*h(f, 5.0), cae = -0.0009*(0.4 + h(f, 6.0)); vec2 v = vec2(cos(a), sin(a))*mix(0.006, 0.030, h(f, 7.0)); int N = int(4.0 + 34.0*min(uX, 1.0)*min(uE + 0.25, 1.2));
   for(int i = N; i > 0; i--){ float k = float(i); vec2 r = o + v*k + vec2(0.0, cae*k*k); r += 0.02*(vec2(h(floor(k/7.0) + f, 8.0), h(floor(k/7.0) + f, 9.0)) - 0.5);
     vec2 q = uv - r; if(q.x < 0.0 || q.y < 0.0 || q.x > t.x || q.y > t.y) continue;
     c = antes(int(mod(k, """ + str(ANT) + """.0)), o + q); vec2 b = min(q, t - q)/px;
     if(min(b.x, b.y) < 1.3) c.rgb = mix(c.rgb, vec3(1.0) - c.rgb, 0.55); listo = true; break; } }                                                      // the window's own hairline
 fragColor = c;
}"""

CUADROS_SRC = G + """uniform sampler2D uMip; out vec4 fragColor;
vec3 media(vec2 p, float lado){ return textureLod(uMip, p/D, max(log2(lado*uU*0.5), 0.0)).rgb; }
void main(){
 vec2 p = vUV.st*D; float L = 180.0*clamp(uTam, 0.3, 3.0), paso = floor(uS/4.0); vec2 raiz = floor(p/L), c0; vec4 c = S(vUV.st); float corte = mix(0.02, 0.095, clamp(uE, 0.0, 1.0)); int n = 0;
 for(; n < 5; n++){ c0 = (floor(p/L) + 0.5)*L; float o = L*0.25; vec3 a = media(c0 + vec2(-o, -o), o*2.0), b = media(c0 + vec2(o, -o), o*2.0), d = media(c0 + vec2(-o, o), o*2.0), e = media(c0 + vec2(o, o), o*2.0);
   vec3 mx = max(max(a, b), max(d, e)), mn = min(min(a, b), min(d, e)); float v = max(mx.r - mn.r, max(mx.g - mn.g, mx.b - mn.b));
   if(v < corte && h21(c0 + vec2(uK, paso)) > 0.12) break; L *= 0.5; }
 vec2 cel = floor(p/L), f = p - cel*L; float r = h21(cel + vec2(uK + L, paso));
 if(h21(floor(p/(L*4.0)) + vec2(uK, paso + 3.0))*0.6 + h21(raiz + vec2(uK, 2.0))*0.4 < uE*0.78*sigue(c0/D)){
   vec3 m = media(c0, L); if(r < 0.14) m = S((c0 + (f - L*0.5)*2.6)/D).rgb; else if(r < 0.20) m = mix(m, m.brg, min(uCol, 1.0)); else if(r < 0.24) m = 1.0 - m;
   else m = mix(m, c.rgb, 0.10);
   float b = min(min(f.x, f.y), min(L - f.x, L - f.y)); m = mix(m, luma(m) > 0.45 ? m*0.55 : m*1.5 + 0.10, 0.75*step(b, 0.75)); c.rgb = m; }
 fragColor = c;
}"""

MEMORIA_SRC = G + """out vec4 fragColor;
void main(){
 vec2 uv = vUV.st, p = floor(vec2(uv.x, 1.0 - uv.y)*D); vec4 c = S(uv); float H = 150.0*max(uTam, 0.3), paso = floor(uS/4.0), b = floor(p.y/H + h(paso, 1.0)*4.0); if(h21(vec2(b, paso + uK)) < 0.35) b -= 1.0;
 float ini = h21(vec2(b, paso + uK + 1.0)); 
 if(h21(vec2(b, paso + uK + 2.0)) < uE*0.8*sigueFila(uv.y) && (h21(vec2(b, uK + 8.0)) < 0.6 || uv.x > ini)){
   float t = h21(vec2(b, paso + uK + 3.0)), sesgo = (h21(vec2(b, paso + uK + 4.0)) - 0.5)*7.0, rep = floor(1.0 + 3.0*h21(vec2(b, paso + uK + 5.0)));
   float x = (p.x + p.y*sesgo)*rep/D.x, v = floor(x); vec2 o = vec2(fract(x), fract(uv.y + v*0.013 + 0.2*(h21(vec2(b, uK + 6.0)) - 0.5)));                 // the wrong width: every row starts a little later
   vec3 m = S(o).rgb; int k = int(mod(p.x, 3.0)); vec3 e = k == 0 ? m.rgb : k == 1 ? m.gbr : m.brg;                                                     // and the bytes start one channel late
   m = mix(m, e, 0.75*min(uCol, 1.0));
   if(t < 0.30) m = mix(m, fract(m*mix(2.0, 7.0, h(b, 7.0))), 0.8);                                                                                   // high bits lost: the light folds
   else if(t < 0.55){ vec2 q = floor(p/vec2(2.0, 2.0)); float z = h21(q + uK); m *= step(z, 0.25 + luma(m)*0.9)*1.25; }                                  // raw bytes
   else if(t < 0.70) m = vec3(step(0.5, fract(luma(m)*mix(4.0, 14.0, h(b, 9.0)))))*mix(vec3(1.0), m*1.4, 0.7);
   c.rgb = m; }
 fragColor = vec4(clamp(c.rgb, 0.0, 1.0), c.a);
}"""

PLANOS_SRC = G + """out vec4 fragColor;
void main(){
 float s = uS, a = 6.2832*h(floor(s/2.0), 1.0), Y = floor((1.0 - vUV.t)*D.y/2.0), l = h21(vec2(Y, s + uK)), banda = h21(vec2(floor(Y/mix(9.0, 60.0, h(s, 2.0))), s + uK + 1.0));
 vec2 v = vec2(cos(a), sin(a)*0.45)*0.022*uE*(0.35 + h(s, 3.0)), t = 0.012*uE*(vec2(h(s, 4.0), h(s, 5.0)) - 0.5); float z = 0.036*uE*(h(s, 6.0) - 0.2);
 v.x += uE*(0.05*pow(l, 14.0) + 0.045*step(banda, 0.16))*(h(Y, 7.0) < 0.5 ? -1.0 : 1.0); v *= sigue(vUV.st)*max(uCol, 0.0);
 vec3 c = vec3(0.0), w = vec3(0.0); float A = 0.0; vec2 q = vUV.st - 0.5;
 for(int i = 0; i < 11; i++){ float f = float(i)/5.0 - 1.0; vec3 k = max(1.0 - abs(f - vec3(-0.72, 0.0, 0.72))*vec3(1.75), 0.0);                          // the whole spectrum, not three ghosts
   vec4 m = S(0.5 + q*(1.0 - z*0.5 - z*0.45*f*uCol) + v*f + t); c += m.rgb*k; w += k; A += m.a; }
 fragColor = vec4(c/w, A/11.0);
}"""

BITS_SRC = G + """uniform int uModo; out vec4 fragColor;
const int B[16] = int[16](0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5);
void main(){
 vec2 uv = vUV.st, p = floor(uv*D); vec4 c = S(uv); float paso = floor(uS/4.0), L = mix(40.0, 230.0, h(paso, 1.0))*max(uTam, 0.3), modo = uModo == 0 ? h(3.0, 2.0) : float(uModo)*0.3 - 0.1; vec2 z = floor(p/vec2(L*1.7, L));
 float l = luma(c.rgb), corte = h(paso, 3.0) < 0.5 ? smoothstep(0.30, 0.55, l) : smoothstep(0.55, 0.25, l);                                              // follows the lights or the darks, so it draws the picture
 float q = 0.55*h21(z + vec2(uK, paso)) + 0.45*(1.0 - corte);
 if(q < uE*0.62*sigue(uv)){
   ivec2 x = ivec2(p/max(floor(2.0*uTam + 0.5), 1.0)); ivec3 v = ivec3(clamp(c.rgb, 0.0, 1.0)*255.0);
   if(modo < 0.42){ int k = (x.x ^ x.y), m = h(paso, 4.0) < 0.5 ? 0x70 : 0xE0; ivec3 r = ivec3((k*2) & m, (k*3) & m, (k*5) & m); if(uCol < 0.5) r = r.xxx; v = (v ^ r) & 255; }        // flipped by their own address
   else if(modo < 0.72){ float d = (float(B[(x.x & 3) + 4*(x.y & 3)]) + 0.5)/16.0, n = floor(mix(1.0, 2.0, h(paso, 5.0)) + 0.5); vec3 r = clamp(c.rgb*1.15, 0.0, 1.0); if(uCol < 0.5) r = vec3(l);
     v = ivec3(floor(r*n + d)/n*255.0); }                                                                                                              // hardly any bits left: ordered dither
   else { int n = h(paso, 6.0) < 0.6 ? 1 : 2; v = ivec3((v.r << n) & 255, (v.g << n) & 255, (v.b << n) & 255); if(uCol < 0.5) v = v.ggg; }                 // shifted: the lights fold over
   c.rgb = vec3(v)/255.0; }
 fragColor = c;
}"""

FIN_SRC = G + """uniform float uFranja, uGrano, uNega, uMezE; out vec4 fragColor;
void main(){ float s = uFranja*uMezE*2.6/D.x; vec4 c = S(vUV.st); if(s > 0.0){ c.r = S(vUV.st + vec2(s, 0.0)).r; c.b = S(vUV.st - vec2(s, 0.0)).b; }
 if(uGrano > 0.0){ vec2 q = floor(vUV.st*D); c.rgb += (h21(q + vec2(uS, uK)) - 0.5)*0.22*uGrano*uMezE; }
 if(uNega > 0.0 && h(floor(uS/2.0), 90.0) < uNega*0.45*uMezE) c.rgb = mix(c.rgb, 1.0 - c.rgb, 0.92);
 fragColor = vec4(clamp(c.rgb, 0.0, 1.0)*1.0, c.a); }"""

# ------------------------------------------------------------------------------------------------ kinds, looks
#  key, label, help; in the order they are chained
CLASES = [
    ("mosh", "Datamosh", "The key frame is lost: the movement drags the pixels of an older picture. It needs a video that moves."),
    ("tiempo", "Time", "Pieces of the frame show another moment."),
    ("rastro", "Trail", "A window dragged by a hung computer, copy after copy."),
    ("cuadros", "Quadtree", "Big cells where the picture is flat, small ones where it has detail."),
    ("codec", "Blocks", "Broken macroblocks: moved, smeared, full of patterns, wrong colour."),
    ("jpeg", "Bad File", "Everything after the damage slides by blocks and drifts in colour."),
    ("estira", "Stretch", "Lines of pixels held and dragged."),
    ("orden", "Pix. Sort", "Pixel sort: the bright (or dark) stretches of every line, sorted by their light."),
    ("corte", "Tear", "Bands torn sideways, from a third of the picture to a hair."),
    ("memoria", "Memory", "The picture read with the wrong width and the wrong channel."),
    ("planos", "Prism", "The colours come apart and the frame jumps."),
    ("bits", "Bits", "Bits flipped, shifted or missing, following the light."),
]
TODAS = {k: 1.0 for k, _, _ in CLASES}


def _solo(**k):
    return {**{c: 0.0 for c in TODAS}, **k}


PATRON = dict(cantidad=0.8, tam=1.0, capas=1, paso=12.0, color=1.0, franja=0.0, grano=0.0, nega=0.0, donde="todo", sigue=0.8,
              dir="azar", mosh_m="azar", bits_m="azar", **_solo())
LOOKS = [
    # one glitch each
    ("corte", "Tear", _solo(corte=1.0)),
    ("fino", "Hairline Tear", dict(cantidad=1.0, tam=0.3, paso=20.0, **_solo(corte=1.0))),
    ("mosh", "Datamosh", dict(cantidad=1.0, mosh_m="arrastra", **_solo(mosh=1.0))),
    ("florece", "Datamosh Bloom", dict(cantidad=1.1, mosh_m="florece", **_solo(mosh=1.0))),
    ("orden", "Pixel Sort", dict(paso=8.0, dir="h", **_solo(orden=1.0))),
    ("lluvia", "Pixel Rain", dict(paso=8.0, dir="v", **_solo(orden=1.0))),
    ("estira", "Stretch", dict(dir="h", **_solo(estira=1.0))),
    ("gotea", "Drip", dict(dir="v", **_solo(estira=1.0))),
    ("codec", "Broken Blocks", _solo(codec=1.0)),
    ("gordos", "Big Blocks", dict(tam=3.0, paso=9.0, **_solo(codec=1.0))),
    ("jpeg", "Bad File", dict(paso=10.0, **_solo(jpeg=1.0))),
    ("planos", "Prism", dict(cantidad=1.25, **_solo(planos=1.0))),
    ("tiempo", "Time Slices", dict(cantidad=0.95, **_solo(tiempo=1.0))),
    ("rastro", "Window Trail", dict(cantidad=0.9, **_solo(rastro=1.0))),
    ("cuadros", "Quadtree", _solo(cuadros=1.0)),
    ("memoria", "Memory Dump", dict(paso=10.0, **_solo(memoria=1.0))),
    ("bits", "Bit Flip", dict(bits_m="xor", **_solo(bits=1.0))),
    ("trama", "Dither", dict(cantidad=1.5, tam=1.6, bits_m="trama", **_solo(bits=1.0))),
    ("desborda", "Overflow", dict(cantidad=1.2, bits_m="corre", **_solo(bits=1.0))),
    # mixes: another kind on every hit
    ("sutil", "Mix: Subtle", dict(cantidad=0.32, color=0.6, franja=0.35, **_solo(corte=0.8, planos=0.7, tiempo=0.9, estira=0.6, codec=0.6))),
    ("cortes", "Mix: Clean Cuts", dict(cantidad=0.75, capas=2, color=0.0, **_solo(corte=1.0, tiempo=1.0, rastro=0.9, estira=0.9))),
    ("derrite", "Mix: Melt", dict(cantidad=0.85, capas=2, paso=8.0, **_solo(orden=1.0, estira=0.8, mosh=0.8))),
    ("archivo", "Mix: Broken File", dict(capas=2, paso=10.0, color=1.2, franja=0.2, grano=0.15, **_solo(jpeg=1.0, codec=1.0, memoria=0.6, mosh=0.7))),
    ("movimiento", "Mix: On Movement", dict(cantidad=1.0, capas=2, donde="mov", sigue=1.0, **_solo(orden=1.0, mosh=1.0, codec=1.0, cuadros=1.0, bits=0.7, memoria=0.6))),
    ("duro", "Mix: Hard", dict(cantidad=1.0, capas=3, paso=18.0, color=1.2, franja=0.8, grano=0.3, nega=0.25, **_solo(corte=1.0, planos=1.0, codec=1.0, bits=0.5, jpeg=0.9, estira=1.0))),
    ("todo", "Mix: Everything", dict(cantidad=0.75, capas=2, franja=0.4, grano=0.1, **TODAS)),
    ("colapso", "Mix: Collapse", dict(cantidad=1.25, capas=4, paso=15.0, color=1.3, franja=0.8, grano=0.3, nega=0.15, **TODAS)),
]
SOLOS = [k for k, n, _ in LOOKS if not n.startswith("Mix")]
VALORES_LOOK = {k: dict(PATRON, **v) for k, _, v in LOOKS}
_DEF = VALORES_LOOK["corte"]


def _f(k, label, lo, hi, page, help=""):
    return P(k, "float", _DEF[k], label, lo, hi, page=page, help=help)


@register
class Glitch(FXBase):
    TYPE, LABEL = "fx.glitch", "Glitch"
    BASE = "glitch"
    ORDER = 605
    PAGINAS_RACK = True
    HELP = ("Digital glitches, made of the video's own pixels. Look picks the glitch (19 of them, then 8 mixes). Pulse says when it comes: "
            "all the time, so many times a second, on the beat, on the kick, now and then or only by hand. Hit fires it live: key('g').")
    PARAMS = [
        # Look: everything you need to play it
        P("look", "menu", "corte", "Look", page="Look", options=[k for k, _, _ in LOOKS], option_labels=[n for _, n, _ in LOOKS],
          help="Which glitch. Choosing one sets the knobs of Shape, Mix and Colour; it never touches the pulse. The Mix ones bring another kind on every hit."),
        P("cuando", "menu", "segundo", "Pulse", page="Look", options=["constante", "segundo", "beat", "kick", "azar", "mano"],
          option_labels=["Constant", "Per second", "On the beat", "On the kick", "Now and then", "By hand"],
          help="Constant: it never stops. Per second: Rate hits every second. On the beat: the project's BPM. On the kick: the song in an Audio File In. "
               "Now and then: at random moments, about one every Every seconds. By hand: only the Hit knob."),
        P("compas", "menu", "1", "Beats", page="Look", options=["0.25", "0.5", "1", "2", "4", "8", "16"],
          option_labels=["4 per beat", "2 per beat", "Every beat", "Every 2", "Every 4", "Every 8", "Every 16"]),
        P("auto", "menu", "no", "Auto Looks", page="Look", options=["no", "1", "2", "4", "8", "16"],
          option_labels=["Off", "Every hit", "Every 2 hits", "Every 4 hits", "Every 8 hits", "Every 16 hits"],
          help="Changes the glitch by itself: all of them play, shuffled, before one comes back. Off = always the one in Look."),
        P("hit", "float", 0.0, "Hit", 0, 1, page="Look", help="Hold it up for a glitch now, whatever the pulse. As an expression: key('g')"),
        _f("cantidad", "Amount", 0, 2, "Look", "How much of the picture breaks, and how far."),
        _f("tam", "Size", 0.25, 4, "Look", "Size of blocks, bands and cells."),
        P("vel", "float", 1.0, "Rate", 0.1, 15, page="Look", help="Per second: how many hits every second."),
        P("cada", "float", 2.0, "Every", 0.1, 20, page="Look", help="Now and then: seconds between hits, more or less. Constant: seconds before it takes another shape."),
        P("largo", "float", 0.4, "Length", 0.03, 5, page="Look", help="Seconds a hit lasts."),
        _f("paso", "Speed", 1, 60, "Look", "How many times a second the pieces jump during a hit."),
        # Shape
        P("forma", "menu", "corte", "Envelope", page="Shape", options=["corte", "golpe", "ola", "tartamudo", "mezcla"], option_labels=["Cut", "Punch", "Swell", "Stutter", "Mixed"],
          help="How a hit comes and goes. Cut: on and off. Punch: strong at once, then it dies. Swell: grows and falls. Stutter: it flickers."),
        P("azar", "float", 1.0, "Chance", 0, 1, page="Shape", help="How often a hit really happens. 1 = never misses."),
        P("base", "float", 0.0, "Between", 0, 1, page="Shape", help="What is left between hits. 0 = the clean video."),
        P("donde", "menu", _DEF["donde"], "Where", page="Shape", options=["todo", "mov", "luz", "sombra", "borde"],
          option_labels=["Anywhere", "What moves", "The lights", "The darks", "The detail"], help="Where the glitch bites, so it belongs to the picture."),
        _f("sigue", "Focus", 0, 1, "Shape", "How strictly it stays there."),
        P("dir", "menu", _DEF["dir"], "Direction", page="Shape", options=["azar", "h", "v"], option_labels=["Any", "Sideways", "Up and down"], help="For the pixel sort and the stretch."),
        P("mosh_m", "menu", _DEF["mosh_m"], "Datamosh", page="Shape", options=["azar", "arrastra", "florece"], option_labels=["Any", "Drag", "Bloom"],
          help="Drag: the video's movement pulls an older picture. Bloom: one movement, repeated until it flowers."),
        P("bits_m", "menu", _DEF["bits_m"], "Bits", page="Shape", options=["azar", "xor", "trama", "corre"], option_labels=["Any", "Flip", "Dither", "Overflow"]),
        P("semilla", "int", 1, "Seed", 1, 99, page="Shape", help="Another draw: other shapes, other places."),
        # Mix
        P("capas", "int", _DEF["capas"], "Layers", 1, 5, page="Mix", help="How many kinds play in the same hit, among those over 0."),
        *[_f(k, n, 0, 1.5, "Mix", t + " 0 = never.") for k, n, t in CLASES],
        # Colour
        _f("color", "Colour", 0, 2, "Colour", "Colour errors. 0 = only the shapes break."),
        _f("franja", "Fringe", 0, 3, "Colour", "Red and blue edges during a hit."),
        _f("grano", "Noise", 0, 2, "Colour"),
        _f("nega", "Negative", 0, 1, "Colour", "Flashes of negative. Careful with fast flashing: some people are sensitive to it."),
        # Audio
        P("audio_op", "str", "", "Audio Node", page="Audio", help="Name of an Audio File In (empty = the project's first one)."),
        P("kick_u", "float", 0.35, "Threshold", 0.05, 1, page="Audio", help="On the kick: how strong a kick must be."),
        P("nivel", "float", 0.0, "Level", 0, 1, page="Audio", help="Quiet parts glitch less, loud parts more."),
        P("hat_vel", "float", 0.0, "Hat Jump", 0, 1, page="Audio", help="Every hi-hat makes the pieces jump."),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self.vals["look_puesto"] = "corte"
        self._gl_t = None
        self._gl_auto = None                 # the look dealt by Auto Looks
        self._gl_cero()

    def _gl_cero(self):
        self._gl_antes_n = None              # the slot of the last kept frame
        self._gl_i = 0
        self._gl_kick = (0, -1e9, 1.0, False)      # kicks so far, when the last one was, its force, still up
        self._gl_mano = (0, False)
        self._gl_mosh = None
        self._gl_hat = (0, False)

    # ------------------------------------------------------------------ parameters
    def aplica_look(self):
        """Loads the chosen look's values if they aren't in yet: at cook time, not in on_param_change (see Video Synth)."""
        v, look = self.vals, self.p("look")
        if look != v.get("look_puesto") and look in VALORES_LOOK:
            v["look_puesto"] = look
            v.update(VALORES_LOOK[look])

    def perillas(self):
        m, fuera = self.p("cuando"), set()
        if m != "segundo":
            fuera.add("vel")
        if m not in ("azar", "constante"):
            fuera.add("cada")
        if m in ("constante", "mano"):
            fuera |= {"largo", "azar", "base"}
        if self.q("donde") == "todo":
            fuera.add("sigue")
        return [p for p in super().perillas() if p.name not in fuera]

    def controles(self):
        m, fuera = self.p("cuando"), set()
        if m != "beat":
            fuera.add("compas")
        if m in ("constante", "mano"):
            fuera.add("forma")
        if self.p("auto") == "no":                             # only what the glitch in use understands
            usa = {k for k, _, _ in CLASES if float(self.p(k)) > 0.001}
            fuera |= {c for c, ks in (("dir", {"orden", "estira"}), ("mosh_m", {"mosh"}), ("bits_m", {"bits"})) if not usa & ks}
        return [p for p in super().controles() if p.name not in fuera]

    def q(self, k):
        """A parameter, or what the look dealt by Auto Looks says (a knob with an expression or an animation keeps its own)."""
        a = self._gl_auto
        return VALORES_LOOK[a][k] if a and k in PATRON and not self.exprs.get(k) and k not in self.anims else self.p(k)

    def _reparte(self, i):
        """The look that Auto Looks plays in hit i (None = the chosen one)."""
        if self.p("auto") == "no":
            return None
        c, n = math.floor(i / int(self.p("auto"))), len(SOLOS)

        def bolsa(b):
            return sorted(range(n), key=lambda k: self._r(b * 13 + 7, 20 + k))
        fila = bolsa(c // n)
        if fila[0] == bolsa(c // n - 1)[-1]:                   # never the same one twice in a row
            fila = fila[1:] + fila[:1]
        return SOLOS[fila[c % n]]

    def _audio(self):
        g = self.graph
        nombre = str(self.p("audio_op") or "").strip()
        n = g.find(nombre) if nombre else next((x for x in g.nodes.values() if x.TYPE == "val.audio_archivo"), None)
        if n is None or n.OUT != VAL:
            self.error = "The kick needs a song: add an Audio File In node"
            return 0.0, 0.0, 1.0
        g.cook(n)
        d = dict(zip(n.channel_names(), n.channels()))
        return float(d.get("kick", d.get("beat", 0.0))), float(d.get("hat", d.get("treble", 0.0))), float(d.get("level", 1.0))

    # ------------------------------------------------------------------ the director
    def _r(self, i, k):
        """A fixed random number for hit i."""
        x = math.sin((i % 100003) * 12.9898 + k * 78.233 + float(self.p("semilla")) * 37.719) * 43758.5453
        return x - math.floor(x)

    def _forma(self, i, x, dur, reloj):
        """The hit's strength at x = 0..1 of its life."""
        if not 0.0 <= x < 1.0:
            return 0.0
        f = self.p("forma")
        if f == "mezcla":
            r = self._r(i, 5)
            f = "corte" if r < 0.30 else "golpe" if r < 0.62 else "tartamudo" if r < 0.85 else "ola"
        if f == "golpe":
            return (1.0 - x) ** 0.8
        if f == "ola":
            return math.sin(math.pi * x) ** 0.8
        if f == "tartamudo":
            n = math.floor(x * dur * max(reloj, 4.0) * 0.6)
            return 1.0 if n == 0 or self._r(i * 31 + n, 6) < 0.6 else 0.0
        return 1.0

    def _golpe(self, t, kick, reloj):
        """(number of the hit, strength 0..1, seconds since it began) at second t."""
        g, modo = self.graph, self.p("cuando")
        cada, largo, azar = max(float(self.p("cada")), 0.05), max(float(self.p("largo")), 0.02), float(self.p("azar"))
        base = 0.0 if modo in ("constante", "mano") else float(self.p("base"))
        i, e, edad = 0, 0.0, t
        if modo == "constante":
            i = math.floor(t / cada)
            e, edad = 1.0, t - i * cada
        elif modo in ("azar", "beat", "segundo"):
            if modo == "beat":
                div = float(self.p("compas"))
                ahora, seg = g.beat / div, div * 60.0 / max(g.bpm, 1.0)
            else:
                seg = cada if modo == "azar" else 1.0 / max(float(self.p("vel")), 0.05)
                ahora = t / seg
            n = math.floor(ahora)
            i, edad = n, (ahora - n) * seg
            for j in range(n, n - 4, -1):                    # the last one that began and is still alive
                if self._r(j, 1) > azar:
                    continue
                ini = 0.75 * self._r(j, 2) if modo == "azar" else 0.0
                dur = largo * (0.5 + self._r(j, 3)) if modo == "azar" else min(largo, seg * 0.8)      # regular hits always leave a breath
                x = (ahora - j - ini) * seg
                if 0.0 <= x < dur:
                    i, edad = j, x
                    e = self._forma(j, x / dur, dur, reloj) * (0.75 + 0.25 * self._r(j, 4))
                    break
        elif modo == "kick":
            n, cuando, f, arriba = self._gl_kick
            if kick >= float(self.p("kick_u")) and not arriba:
                if self._r(n + 1, 1) <= azar:
                    cuando, f = t, min(0.6 + 0.4 * kick, 1.0)
                n, arriba = n + 1, True
            elif kick < float(self.p("kick_u")) * 0.6:
                arriba = False
            self._gl_kick = (n, cuando, f, arriba)
            i, edad = n, t - cuando
            e = f * self._forma(n, edad / largo, largo, reloj)
        mano = min(max(float(self.p("hit")), 0.0), 1.0)
        n, arriba = self._gl_mano
        if mano > 0.02 and not arriba:
            n += 1
        self._gl_mano = (n, mano > 0.02)
        if mano > 0.02 and mano >= e:
            i, e = 50000 + n, mano                             # by hand: its own numbers, so it always brings something new
        return i, max(e, base), edad

    def _elenco(self, i):
        """[(kind, strength)] of hit i, in the order they are chained."""
        vivas = [(k, float(self.q(k))) for k, _, _ in CLASES if float(self.q(k)) > 0.001]
        if not vivas:
            return []
        c, n = i, len(vivas)

        def bolsa(b):
            return sorted(range(n), key=lambda k: self._r(b * 13 + 7, 20 + k))
        fila = bolsa(c // n)
        if n > 1 and fila[0] == bolsa(c // n - 1)[-1]:           # never the same one twice in a row
            fila = fila[1:] + fila[:1]
        primera = fila[c % n]
        otras = sorted((k for k in range(n) if k != primera), key=lambda k: self._r(c * 17 + 3, 40 + k))[:max(int(self.q("capas")), 1) - 1]
        fuerza = {primera: 1.0, **{k: 0.45 + 0.35 * self._r(c, 60 + k) for k in otras}}
        return [(vivas[k][0], vivas[k][1] * fuerza[k]) for k in sorted(fuerza)]

    # ------------------------------------------------------------------ drawing
    def _buf(self, attr, size, dtype="f2", filtro=None):
        fbo = self.target(size=size, attr="_gl_" + attr, dtype=dtype)
        tex = getattr(self, "_gl_" + attr)
        if filtro:
            tex.filter = filtro
        return tex, fbo

    def _pasa(self, src, fbo, ins, u=None, extra=None):
        prog = self.gpu.program(src)
        u = dict(self._gl_u, **(u or {}))
        for j, (nombre, tex) in enumerate((extra or {}).items()):
            tex.use(location=5 + j)
            u[nombre] = 5 + j
        self.gpu.run(prog, fbo, ins, u)

    def _vertical(self, clave, p):
        d = self.q("dir")
        return int(h01(clave, 1) < p) if d == "azar" else int(d == "v")

    def _ordena(self, src, fbo, k, off):
        """Pixel sort of src into fbo: marks each line's stretches, numbers them (running sum) and sorts the line."""
        r = self._gl_u["uK"]
        vert = self._vertical(r, 0.5)
        n, filas = 1024, 1080 if off else 720
        cerca = (moderngl.NEAREST, moderngl.NEAREST)
        ta, fa = self._buf("oa", (n, filas), "f4", cerca)
        tb, fb = self._buf("ob", (n, filas), "f4", cerca)
        self._pasa(TRAMO_SRC, fa, [src], {"uVert": vert, "uX": float(h01(r, 2) < 0.35)}, {"uMapa": self._gl_map})
        s = 1
        while s < n:
            self._pasa(SUMA_SRC, fb, [ta], {"uSalto": s})
            ta, fa, tb, fb = tb, fb, ta, fa
            s *= 4
        self._pasa(CLAVE_SRC, fb, [ta], {"uBaja": float(h01(r, 3) < 0.5)})
        ta, fa, tb, fb = tb, fb, ta, fa
        a = 2
        while a <= n:
            b = a // 2
            while b:
                self._pasa(ORDENA_SRC, fb, [ta], {"uA": a, "uB": b})
                ta, fa, tb, fb = tb, fb, ta, fa
                b //= 2
            a *= 2
        self._pasa(ORDEN_VE_SRC, fbo, [src, ta], {"uVert": vert})

    def procesar(self):
        self.aplica_look()
        gpu, g = self.gpu, self.graph
        ent = self.input_tex(0) or gpu.black
        W, H = size = self.out_size()
        t, dt, corto = float(g.t), float(g.dt), float(min(size))
        nuevo = self._gl_t is None or t < self._gl_t - 1e-6 or t > self._gl_t + 1.0
        self._gl_t = t
        if nuevo:
            self._gl_cero()
        self._gl_u = {}

        # --- this frame and the last one
        if dt > 0 or nuevo:
            self._gl_i ^= 1
        ti, fi = self._buf(f"cua{self._gl_i}", size)
        tp, fp = self._buf(f"cua{self._gl_i ^ 1}", size)
        self._pasa(COPIA_SRC, fi, [ent])
        if nuevo:
            self._pasa(COPIA_SRC, fp, [ent])

        # --- older frames, one every ANT_S
        k = min(1.0, 1080.0 / corto)
        ts = (max(int(W * k), 4), max(int(H * k), 4))
        n = math.floor(t / ANT_S + 1e-6)
        if self._gl_antes_n is None:
            for j in range(ANT):
                self._pasa(COPIA_SRC, self._buf(f"ant{j}", ts, "f1")[1], [ti])
        elif n != self._gl_antes_n:
            self._pasa(COPIA_SRC, self._buf(f"ant{n % ANT}", ts, "f1")[1], [ti])
        self._gl_antes_n = n

        # --- when and what
        usa = self.p("cuando") == "kick" or float(self.p("nivel")) > 0 or float(self.p("hat_vel")) > 0
        kick, hat, nivel = self._audio() if usa else (0.0, 0.0, 1.0)
        i, e, edad = self._golpe(t, kick, max(float(self.p("paso")), 0.1))
        self._gl_auto = self._reparte(i)
        reloj = max(float(self.q("paso")), 0.1)
        hn, arriba = self._gl_hat
        self._gl_hat = (hn + (1 if hat > 0.5 and not arriba else 0), hat > 0.5 if hat > 0.5 or hat < 0.25 else arriba)
        e *= 1.0 + float(self.p("nivel")) * (min(nivel, 1.0) * 1.2 - 1.0)
        fuerza = e * max(float(self.q("cantidad")), 0.0)
        elenco = self._elenco(i) if fuerza > 0.004 else []
        sem = float(self.p("semilla"))
        paso = math.floor(t * reloj + 1e-4) + (17 * self._gl_hat[0] if float(self.p("hat_vel")) > 0 else 0)

        # --- block movement (datamosh needs it, and so does Where)
        donde = ["todo", "mov", "luz", "sombra", "borde"].index(self.q("donde"))
        gs = (max(int(round(W / corto * 67.5)), 2), max(int(round(H / corto * 67.5)), 2))
        mosh = float(self.q("mosh")) > 0 or self.p("auto") != "no"
        if mosh or donde:
            ls = (gs[0] * 4, gs[1] * 4)
            la, lb = self._buf(f"luz{self._gl_i}", ls), self._buf(f"luz{self._gl_i ^ 1}", ls)
            self._pasa(LUZ_SRC, la[1], [ti], {"uPaso": (0.33 / ls[0], 0.33 / ls[1])})
            if nuevo:
                self._pasa(LUZ_SRC, lb[1], [ti], {"uPaso": (0.33 / ls[0], 0.33 / ls[1])})
            cerca = (moderngl.NEAREST, moderngl.NEAREST)
            ma, mb = self._buf(f"mov{self._gl_i}", gs, "f4"), self._buf(f"mov{self._gl_i ^ 1}", gs, "f4")
            self._pasa(MOV_SRC, ma[1], [la[0], lb[0], mb[0]], {"uModo": donde, "uOlvida": math.exp(-dt / 0.25)})
            self._gl_map = ma[0]
        else:
            self._gl_map = gpu.black

        self._gl_u = {"uE": fuerza, "uK": 0.0, "uS": float(paso % 65536), "uU": corto / 1080.0, "uTam": float(self.q("tam")), "uCol": max(float(self.q("color")), 0.0),
                      "uSig": float(self.q("sigue")) if donde else 0.0, "uX": 0.0}
        if not elenco:
            self._gl_mosh = None
            self._pasa(COPIA_SRC, self.target(), [ti])
            return

        # --- the chain
        ant = {f"uAnt{j}": self._buf(f"ant{(n - j) % ANT}", ts, "f1")[0] for j in range(ANT)}
        cadena = [self._buf("a", size), self._buf("b", size)]
        img, lado = ti, 0
        if "mosh" not in dict(elenco):
            self._gl_mosh = None
        for clase, peso in elenco:
            self._gl_u["uE"] = min(fuerza * peso, 2.0)
            self._gl_u["uK"] = clave = (i % 9973) * 7.0 + sem * 1009.0 + 0.5 * [c[0] for c in CLASES].index(clase)
            tex, fbo = cadena[lado]
            mapa = {"uMapa": self._gl_map}
            if clase == "mosh":
                self._mosh(img, fbo, ti, tp, ant, i, clave, nuevo or dt == 0.0, size)
            elif clase == "orden":
                self._ordena(img, fbo, clave, g.offline)
            elif clase in ("codec", "cuadros"):
                m, fm = self._buf("mip", (max(W // 2, 1), max(H // 2, 1)))
                self._pasa(COPIA_SRC, fm, [img])
                m.build_mipmaps()
                m.filter = (moderngl.LINEAR_MIPMAP_NEAREST, moderngl.LINEAR)
                self._pasa(CODEC_SRC if clase == "codec" else CUADROS_SRC, fbo, [img], None, dict(mapa, uMip=m))
            elif clase in ("tiempo", "rastro"):
                self._pasa(TIEMPO_SRC if clase == "tiempo" else RASTRO_SRC, fbo, [img], {"uX": 1.0 if edad > 1.0 else edad / 0.35}, dict(mapa, **ant))
            else:
                self._pasa({"jpeg": JPEG_SRC, "estira": ESTIRA_SRC, "corte": CORTE_SRC, "memoria": MEMORIA_SRC, "planos": PLANOS_SRC, "bits": BITS_SRC}[clase],
                           fbo, [img], {"uVert": self._vertical(clave, 0.35), "uModo": ["azar", "xor", "trama", "corre"].index(self.q("bits_m"))}, mapa)
            img, lado = tex, 1 - lado
        self._pasa(FIN_SRC, self.target(), [img], {"uFranja": float(self.q("franja")), "uGrano": float(self.q("grano")), "uNega": float(self.q("nega")),
                                                   "uMezE": min(e, 1.0), "uK": float(i % 9973) + sem}, {"uMapa": self._gl_map})

    def _mosh(self, img, fbo, ahora, antes, ant, i, clave, quieto, size):
        """The broken picture lives as long as the hit: it starts from an older frame (a lost key frame) or from this one."""
        r = [h01(clave, j) for j in range(6)]
        if self._gl_mosh is None or self._gl_mosh[0] != i:
            viejo = ant[f"uAnt{ANT - 1 - int(r[0] * 3)}"] if r[1] < 0.7 else ahora
            self._pasa(COPIA_SRC, self._buf("mo0", size)[1], [viejo])
            ms = self._gl_map.size
            self._pasa(COPIA_SRC, self._buf("mvq", ms, "f4")[1], [self._gl_map])
            self._gl_mosh = [i, 0]
        elif not quieto:
            l = self._gl_mosh[1]
            m = self.q("mosh_m")
            florece = r[2] < 0.35 if m == "azar" else m == "florece"      # bloom: the same movement, over and over
            sa, (sb, fb) = self._buf(f"mo{l}", size)[0], self._buf(f"mo{1 - l}", size)
            mov = self._buf("mvq", self._gl_map.size, "f4")[0] if florece else self._gl_map
            self._pasa(MOSH_SRC, fb, [sa, ahora, antes], {"uGana": 1.0 if florece else 1.0 + 1.3 * r[3], "uResto": 0.10 + 0.40 * r[4] * (0.3 if florece else 1.0),
                                                          "uPierde": float(self.graph.dt) * 0.16 * min(self._gl_u["uE"], 1.5) * (0.4 + r[0]),
                                                          "uIntra": 0.0 if r[5] < 0.6 else 0.004}, {"uMov": mov, "uMapa": self._gl_map})
            self._gl_mosh[1] = 1 - l
        self._pasa(MOSH_VE_SRC, fbo, [img, getattr(self, f"_gl_mo{self._gl_mosh[1]}")], None, {"uMapa": self._gl_map})


def h01(a, b):
    """A fixed random number for a hit's key, on the CPU."""
    x = math.sin(a * 0.731 + b * 91.7 + 4.1) * 43758.5453
    return x - math.floor(x)
