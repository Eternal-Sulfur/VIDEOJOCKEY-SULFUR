"""SULFUR - Visualizador psicodélico.

Recrea la tubería de MilkDrop 2 (Ryan Geiss), el motor detrás de los visualizadores clásicos
de Winamp y de muchos de Windows Media Player, tal como la implementa Butterchurn (MIT):

 1. WARP: el cuadro anterior se deforma con el movimiento por píxel de MilkDrop
    (zoom con zoomexp según el radio, estirar sx/sy, 'warp' de 4 senos animados, rotación,
    desplazamiento dx/dy) + términos "por vértice" (ondas de zoom, remolinos, ondas angulares)
    + los trucos de los shaders de MilkDrop 2: advección por el gradiente del blur (efecto
    líquido), realce (sharpen) que crea texturas orgánicas, ruido y decaimiento.
    La imagen se satura a 0..1 cada cuadro, como el lienzo de 8 bits del original.
 2. Se dibujan las ONDAS (8 modos, a partir de una "señal de audio") y una FORMA
    (polígono que puede llevar textura de la propia pantalla: túneles infinitos).
 3. Se generan blur1, blur2 y blur3.
 4. COMPOSITE (solo para mostrar): eco de video con giros, gamma, hue_shader de 4 esquinas,
    brillo/oscuro/solarizar/invertir, relieve, resplandor, ciclo de color, caleidoscopio.
Las transiciones mezclan los dos visuales con un patrón espacial (radial, plasma o barrido),
igual que MilkDrop.
"""
import math, random, time, moderngl
import numpy as np
from ...engine.core import P, VAL, register
from ._base import TOPBase


# ----------------------------------------------------------------------- índices del preset
CAMPOS = ["zoom", "zoomexp", "rot", "warp", "warpanim", "warpscale", "cx", "cy", "dx", "dy", "sx", "sy", "decay",
          "ripple", "ripplef", "rippless", "swirl", "angw", "angk", "basszoom", "dxw", "dyw", "wavef",
          "advect", "sharpen", "noise", "huespin", "centerdark",
          "wmode", "wscale", "wthick", "walpha", "wdots", "wx", "wy", "wcspeed", "wcphase", "wadd",
          "ssides", "srad", "stex", "salpha", "sorbit", "stexzoom", "sborder", "sspin",
          "echoa", "echoz", "echoo", "gamma", "fshader", "brighten", "darken", "solarize", "invert",
          "emboss", "glow", "huecycle", "sat", "kaleido", "chroma"]


IDX = {k: i for i, k in enumerate(CAMPOS)}


N = 64


DISCRETOS = {"wmode", "wdots", "ssides", "stex", "echoo", "brighten", "darken", "solarize", "invert", "kaleido"}


DEFS = "\n".join(f"#define {k.upper()} {i}" for k, i in IDX.items())


COMUN = DEFS + """
uniform float PW[64];   // parámetros continuos interpolados (warp)
uniform float PA[64];   // visual saliente
uniform float PB[64];   // visual entrante
uniform float uMix, uPatron, uAnchoPatron; uniform int uTipoPatron;
uniform float uT, uBass, uMid, uTreb, uBassAtt, uMidAtt, uTrebAtt;
uniform sampler2D sOnda;
float onda(float x){ return texture(sOnda, vec2(fract(x), 0.5)).r; }
float lum(vec3 c){ return dot(c, vec3(0.32, 0.49, 0.29)); }
float patron(vec2 uv){
  float asp = uTDOutputInfo.res.z/uTDOutputInfo.res.w; vec2 p = uv - 0.5; p.x *= asp; float v;
  if(uTipoPatron == 0) v = length(p)*1.2;
  else if(uTipoPatron == 1) v = TDSimplexNoise(vec3(p*2.5, uPatron))*0.5 + 0.5;
  else if(uTipoPatron == 2) v = uv.x;
  else v = 1.0 - length(p)*1.2;
  return clamp(uMix*(1.0 + uAnchoPatron) - v*uAnchoPatron, 0.0, 1.0);
}
"""


WARP_SRC = COMUN + """
uniform sampler2D sBlur1;
out vec4 fragColor;
float A(int i, float m){ return mix(PA[i], PB[i], m); }

// distancia de p al segmento ab
float dseg(vec2 p, vec2 a, vec2 b){ vec2 pa = p - a, ba = b - a; float h = clamp(dot(pa, ba)/max(dot(ba, ba), 1e-8), 0.0, 1.0); return length(pa - ba*h); }

vec3 colorOnda(float spd, float ph){
  vec3 c = 0.5 + 0.5*sin(uT*spd*vec3(1.13, 1.23, 1.37) + ph + vec3(0.0, 2.1, 4.2));
  return c/max(max(c.r, c.g), max(c.b, 1e-3));
}

// dibuja la onda de un preset (P = PA o PB); devuelve intensidad
float dibujaOnda(float modo, float esc, float grosor, float dots, float wx, float wy, vec2 p, float asp){
  int m = int(modo + 0.5);
  float w = grosor*0.0022 + 0.0012;
  vec2 c = vec2((wx - 0.5)*asp, wy - 0.5);
  vec2 q = p - c;
  float r = length(q), a = atan(q.y, q.x);
  float d = 1e3;
  if(m == 0){ // círculo que respira con la señal
    float R = (0.18 + 0.12*onda(a/6.2831853 + uT*0.03)*esc)*(0.8 + 0.25*uBassAtt);
    d = abs(r - R);
  } else if(m == 1 || m == 2){ // osciloscopio X-Y (figuras de Lissajous)
    vec2 prev = vec2(onda(0.0), onda(0.25))*0.35*esc;
    for(int i = 1; i < 48; i++){ float k = float(i)/48.0;
      vec2 pt = vec2(onda(k), onda(k + 0.25))*0.35*esc;
      pt = mat2(cos(uT*0.4), sin(uT*0.4), -sin(uT*0.4), cos(uT*0.4))*pt;
      d = min(d, m == 2 || dots > 0.5 ? length(q - pt) - w*1.5 : dseg(q, prev, pt)); prev = pt; }
    d = max(d, 0.0);
  } else if(m == 3){ // línea horizontal
    float y = onda(q.x*0.5/asp + 0.5)*0.22*esc*(0.7 + 0.5*uMidAtt); d = abs(q.y - y);
  } else if(m == 4){ // doble línea en espejo
    float y = 0.12 + onda(q.x*0.5/asp + 0.5)*0.15*esc; d = min(abs(q.y - y), abs(q.y + y));
  } else if(m == 5){ // explosión radial (espectro en rayos)
    float k = floor((a/6.2831853 + 0.5)*48.0); float L = 0.08 + abs(onda(k/48.0))*0.35*esc*(0.6 + 0.6*uBass);
    float aa = (k + 0.5)/48.0*6.2831853 - 3.14159265; vec2 dir = vec2(cos(aa), sin(aa));
    d = dseg(q, dir*0.04, dir*L);
  } else if(m == 6){ // espiral de la señal
    vec2 prev = vec2(0.0);
    for(int i = 1; i < 48; i++){ float k = float(i)/48.0; float an = k*12.0 + uT*0.7; float rr = k*0.42*esc + onda(k)*0.04;
      vec2 pt = rr*vec2(cos(an), sin(an)); d = min(d, dseg(q, prev, pt)); prev = pt; }
  } else { // anillos concéntricos que laten
    float R = fract(r*3.0 - uT*0.3)*0.333; d = abs(R - 0.166)*(1.0 + onda(a/6.28)*0.5*esc) + 0.002;
    w *= 1.6;
  }
  return exp(-d*d/(w*w)) + 0.25*exp(-d/(w*3.0));
}

// forma: polígono con relleno degradé, borde y (opcional) textura de la pantalla
vec4 dibujaForma(float lados, float rad, float tex, float alfa, float orbita, float tz, float borde, float giro,
                 float cph, vec2 p, vec2 uv, float asp){
  if(alfa < 0.01) return vec4(0.0);
  vec2 c = orbita*0.25*vec2(sin(uT*0.37 + cph), cos(uT*0.29 + cph*1.3));
  vec2 q = p - c; float ang = uT*giro;
  q = mat2(cos(ang), sin(ang), -sin(ang), cos(ang))*q;
  float R = rad*(0.85 + 0.25*uBassAtt);
  float n = max(lados, 3.0);
  float a = atan(q.y, q.x); float seg = 6.2831853/n;
  float dpol = cos(floor(0.5 + a/seg)*seg - a)*length(q) - R*cos(seg*0.5);
  float dentro = smoothstep(0.004, -0.004, dpol);
  vec3 col;
  if(tex > 0.5){
    vec2 t = q/(R*tz*2.0); t.x /= asp; t = t + 0.5;
    col = texture(sTD2DInputs[0], 1.0 - abs(mod(t, 2.0) - 1.0)).rgb;
  } else {
    vec3 ci = 0.5 + 0.5*sin(uT*vec3(0.71, 0.53, 0.89) + cph);
    vec3 ce = 0.5 + 0.5*sin(uT*vec3(0.43, 0.97, 0.61) + cph + 2.0);
    col = mix(ci, ce, clamp(length(q)/max(R, 1e-3), 0.0, 1.0));
  }
  float b = borde*exp(-dpol*dpol/(0.003*0.003));
  return vec4(col*dentro + vec3(b), clamp(dentro*alfa + b*0.8, 0.0, 1.0));
}

void main(){
  vec2 uv0 = vUV.st; float asp = uTDOutputInfo.res.z/uTDOutputInfo.res.w;
  // ---- movimiento estilo MilkDrop (renderer.js de Butterchurn, por píxel)
  float x = uv0.x*2.0 - 1.0, y = uv0.y*2.0 - 1.0;
  vec2 pa = vec2(x*asp, y);
  float rad = length(pa)/max(asp, 1.0)*1.25;
  float ang = atan(y, x*asp);
  float zoom = PW[ZOOM] + PW[RIPPLE]*sin(rad*PW[RIPPLEF] - uT*PW[RIPPLESS]) + PW[BASSZOOM]*(uBass - 1.0)*(1.0 - rad*0.5);
  float rot = PW[ROT] + PW[SWIRL]*(1.0 - rad) + PW[ANGW]*sin(ang*floor(PW[ANGK]) + uT*0.7);
  float dx = PW[DX] + PW[DXW]*sin(y*PW[WAVEF] + uT*1.1);
  float dy = PW[DY] + PW[DYW]*sin(x*PW[WAVEF] - uT*0.9);
  float zoom2 = pow(max(zoom, 0.01), pow(max(PW[ZOOMEXP], 0.01), rad*2.0 - 1.0));
  float u = x*0.5*asp/zoom2 + 0.5;
  float v = y*0.5/zoom2 + 0.5;
  float cx = PW[CX], cy = PW[CY];
  u = (u - cx)/PW[SX] + cx; v = (v - cy)/PW[SY] + cy;
  float wt = uT*PW[WARPANIM], ws = 1.0/max(PW[WARPSCALE], 0.01);
  float f0 = 11.68 + 4.0*cos(wt*1.413 + 10.0), f1 = 8.77 + 3.0*cos(wt*1.113 + 7.0);
  float f2 = 10.54 + 3.0*cos(wt*1.233 + 3.0), f3 = 11.49 + 4.0*cos(wt*0.933 + 5.0);
  float W = PW[WARP]*0.0035;
  u += W*sin(wt*0.333 + ws*(x*f0 - y*f3)); v += W*cos(wt*0.375 - ws*(x*f2 + y*f1));
  u += W*cos(wt*0.753 - ws*(x*f1 - y*f2)); v += W*sin(wt*0.825 + ws*(x*f0 + y*f3));
  float u2 = u - cx, v2 = v - cy;
  u = u2*cos(rot) - v2*sin(rot) + cx; v = u2*sin(rot) + v2*cos(rot) + cy;
  u -= dx; v -= dy;
  u = (u - 0.5)/asp + 0.5;
  vec2 uv = vec2(u, v);
  // ---- trucos de los warp shaders de MilkDrop 2
  vec2 px = uTDOutputInfo.res.xy;
  if(PW[ADVECT] > 0.0){
    vec2 e = px*3.0;
    vec3 bx = texture(sBlur1, uv + vec2(e.x, 0.0)).rgb - texture(sBlur1, uv - vec2(e.x, 0.0)).rgb;
    vec3 by = texture(sBlur1, uv + vec2(0.0, e.y)).rgb - texture(sBlur1, uv - vec2(0.0, e.y)).rgb;
    vec2 g = vec2(lum(bx), lum(by));
    uv += vec2(-g.y, g.x)*PW[ADVECT] + g*PW[ADVECT]*0.25;   // remolino líquido (rotacional) + empuje
  }
  vec2 uvw = 1.0 - abs(mod(uv, 2.0) - 1.0);
  vec3 ret = texture(sTD2DInputs[0], uvw).rgb;
  vec3 bl = texture(sBlur1, uvw).rgb;
  ret += (ret - bl)*PW[SHARPEN];
  ret += (TDSimplexNoise(vec3(uv0*vec2(asp, 1.0)*90.0, uT*13.0)))*PW[NOISE];
  // girar el tono poco a poco (los colores nunca se quedan quietos)
  float h = PW[HUESPIN]; const vec3 kk = vec3(0.57735);
  ret = ret*cos(h) + cross(kk, ret)*sin(h) + kk*dot(kk, ret)*(1.0 - cos(h));
  float cd = mix(1.0, 0.97 + 0.03*clamp(length(uv - uv0)*200.0, 0.0, 1.0), PW[CENTERDARK]);
  ret = (ret - 0.002)*PW[DECAY]*cd;
  // ---- ondas y formas de los dos visuales (mezcla con el patrón de transición)
  vec2 p = uv0 - 0.5; p.x *= asp;
  float mB = patron(uv0);
  for(int s = 0; s < 2; s++){
    float m = s == 0 ? 1.0 - mB : mB;
    if(m < 0.002) continue;
    float wm = s == 0 ? PA[WMODE] : PB[WMODE];
    float wsc = s == 0 ? PA[WSCALE] : PB[WSCALE];
    float wth = s == 0 ? PA[WTHICK] : PB[WTHICK];
    float wal = s == 0 ? PA[WALPHA] : PB[WALPHA];
    float wdo = s == 0 ? PA[WDOTS] : PB[WDOTS];
    float wxx = s == 0 ? PA[WX] : PB[WX];
    float wyy = s == 0 ? PA[WY] : PB[WY];
    float wcs = s == 0 ? PA[WCSPEED] : PB[WCSPEED];
    float wcp = s == 0 ? PA[WCPHASE] : PB[WCPHASE];
    float wad = s == 0 ? PA[WADD] : PB[WADD];
    float I = dibujaOnda(wm, wsc*(0.8 + 0.4*uTrebAtt), wth, wdo, wxx, wyy, p, asp)*wal*m;
    vec3 wc = colorOnda(wcs, wcp);
    ret = mix(ret, wc, clamp(I*(1.0 - wad), 0.0, 1.0)) + wc*I*wad;
    vec4 f = s == 0 ? dibujaForma(PA[SSIDES], PA[SRAD], PA[STEX], PA[SALPHA], PA[SORBIT], PA[STEXZOOM], PA[SBORDER], PA[SSPIN], PA[WCPHASE], p, uv0, asp)
                    : dibujaForma(PB[SSIDES], PB[SRAD], PB[STEX], PB[SALPHA], PB[SORBIT], PB[STEXZOOM], PB[SBORDER], PB[SSPIN], PB[WCPHASE], p, uv0, asp);
    ret = mix(ret, f.rgb, f.a*m);
  }
  fragColor = vec4(clamp(ret, 0.0, 1.0), 1.0);   // lienzo saturado 0..1 como el original de 8 bits
}"""


BLUR_SRC = """
uniform vec2 uDir; out vec4 fragColor;
void main(){ vec2 px = uTD2DInfos[0].res.xy*uDir; vec2 uv = vUV.st;
  vec3 s = texture(sTD2DInputs[0], uv).rgb*0.2270;
  s += (texture(sTD2DInputs[0], uv + px*1.3846).rgb + texture(sTD2DInputs[0], uv - px*1.3846).rgb)*0.3162;
  s += (texture(sTD2DInputs[0], uv + px*3.2308).rgb + texture(sTD2DInputs[0], uv - px*3.2308).rgb)*0.0703;
  fragColor = vec4(s, 1.0); }"""


COMP_SRC = COMUN + """
uniform sampler2D sBlur1, sBlur2, sBlur3;
uniform vec3 uHue[4];
out vec4 fragColor;
vec3 comp(int s, vec2 uv, float asp){
  float ea = s == 0 ? PA[ECHOA] : PB[ECHOA];   float ez = s == 0 ? PA[ECHOZ] : PB[ECHOZ];
  float eo = s == 0 ? PA[ECHOO] : PB[ECHOO];   float ga = s == 0 ? PA[GAMMA] : PB[GAMMA];
  float fs = s == 0 ? PA[FSHADER] : PB[FSHADER];
  float br = s == 0 ? PA[BRIGHTEN] : PB[BRIGHTEN]; float dk = s == 0 ? PA[DARKEN] : PB[DARKEN];
  float so = s == 0 ? PA[SOLARIZE] : PB[SOLARIZE]; float iv = s == 0 ? PA[INVERT] : PB[INVERT];
  float em = s == 0 ? PA[EMBOSS] : PB[EMBOSS];  float gl = s == 0 ? PA[GLOW] : PB[GLOW];
  float hc = s == 0 ? PA[HUECYCLE] : PB[HUECYCLE]; float sa = s == 0 ? PA[SAT] : PB[SAT];
  float ka = s == 0 ? PA[KALEIDO] : PB[KALEIDO]; float cr = s == 0 ? PA[CHROMA] : PB[CHROMA];
  if(ka > 1.5){ vec2 p = uv - 0.5; p.x *= asp; float r = length(p); float a = atan(p.y, p.x) + uT*0.05;
    float sg = 6.2831853/floor(ka); a = mod(a, sg); a = abs(a - sg*0.5); p = r*vec2(cos(a), sin(a)); p.x /= asp;
    uv = 1.0 - abs(mod(p + 0.5, 2.0) - 1.0); }
  // eco de video (MilkDrop 1): segunda capa con zoom y volteos
  float ox = mod(eo, 2.0) > 0.5 ? -1.0 : 1.0, oy = eo >= 1.5 ? -1.0 : 1.0;
  vec2 ue = (uv - 0.5)*(1.0/max(ez, 0.01))*vec2(ox, oy) + 0.5;
  vec2 off = (uv - 0.5)*cr;
  vec3 ret = vec3(texture(sTD2DInputs[0], uv + off).r, texture(sTD2DInputs[0], uv).g, texture(sTD2DInputs[0], uv - off).b);
  ret = mix(ret, texture(sTD2DInputs[0], 1.0 - abs(mod(ue, 2.0) - 1.0)).rgb, ea);
  ret *= ga;
  // hue_shader: color de 4 esquinas que va cambiando (MilkDrop 1)
  vec3 hs = mix(mix(uHue[3], uHue[2], uv.x), mix(uHue[1], uHue[0], uv.x), uv.y);
  ret *= (1.0 - fs) + fs*hs;
  // relieve con el gradiente del blur (aspecto de metal líquido)
  if(em > 0.0){ vec2 e = uTDOutputInfo.res.xy*4.0;
    float gx = lum(texture(sBlur1, uv + vec2(e.x, 0.0)).rgb) - lum(texture(sBlur1, uv - vec2(e.x, 0.0)).rgb);
    float gy = lum(texture(sBlur1, uv + vec2(0.0, e.y)).rgb) - lum(texture(sBlur1, uv - vec2(0.0, e.y)).rgb);
    ret *= 1.0 + em*(gx*0.7 - gy*0.7)*6.0; }
  ret += (texture(sBlur2, uv).rgb*0.6 + texture(sBlur3, uv).rgb*0.4)*gl;
  // ciclo de color según el brillo (arcoíris psicodélico)
  if(hc > 0.0){ float h = hc*(lum(texture(sBlur3, uv).rgb)*6.2831853 + uT*0.6); const vec3 kk = vec3(0.57735);
    ret = ret*cos(h) + cross(kk, ret)*sin(h) + kk*dot(kk, ret)*(1.0 - cos(h)); }
  ret = max(ret, 0.0);
  if(br > 0.5) ret = sqrt(ret);
  if(dk > 0.5) ret = ret*ret;
  if(so > 0.5) ret = ret*(1.0 - ret)*4.0;
  if(iv > 0.5) ret = 1.0 - ret;
  ret = max(mix(vec3(lum(ret)), ret, sa), 0.0);
  return ret;
}
void main(){
  vec2 uv = vUV.st; float asp = uTDOutputInfo.res.z/uTDOutputInfo.res.w;
  float mB = patron(uv);
  vec3 a = mB < 0.999 ? comp(0, uv, asp) : vec3(0.0);
  vec3 b = mB > 0.001 ? comp(1, uv, asp) : vec3(0.0);
  fragColor = TDOutputSwizzle(vec4(mix(a, b, mB), 1.0));
}"""


# ----------------------------------------------------------------------- generador de presets
def _base():
    d = dict(zoom=1.0, zoomexp=1.0, rot=0.0, warp=1.0, warpanim=1.0, warpscale=1.0, cx=0.5, cy=0.5, dx=0.0, dy=0.0,
             sx=1.0, sy=1.0, decay=0.98, ripple=0.0, ripplef=10.0, rippless=2.0, swirl=0.0, angw=0.0, angk=4.0,
             basszoom=0.0, dxw=0.0, dyw=0.0, wavef=8.0, advect=0.0, sharpen=0.0, noise=0.0, huespin=0.0,
             centerdark=1.0, wmode=0.0, wscale=1.0, wthick=1.0, walpha=0.9, wdots=0.0, wx=0.5, wy=0.5,
             wcspeed=0.5, wcphase=0.0, wadd=0.3, ssides=4.0, srad=0.15, stex=0.0, salpha=0.0, sorbit=0.0,
             stexzoom=1.0, sborder=0.0, sspin=0.2, echoa=0.0, echoz=1.0, echoo=0.0, gamma=1.0, fshader=0.0,
             brighten=0.0, darken=0.0, solarize=0.0, invert=0.0, emboss=0.0, glow=0.0, huecycle=0.0, sat=1.2,
             kaleido=0.0, chroma=0.0)
    return d


RECETAS = ["túnel", "líquido", "remolino", "espejo", "fuego", "ambiente", "plasma", "orgánico", "caleidoscopio",
           "explosión"]


RECETAS_EN = ["tunnel", "liquid", "swirl", "mirror", "fire", "ambience", "plasma", "organic", "kaleidoscope", "explosion"]


def preset_aleatorio(rnd: random.Random, receta=None):
    """Un visual nuevo: elige una receta (túnel, líquido, remolino...) y la varía al azar."""
    u, ch = rnd.uniform, rnd.choice
    r = receta or ch(RECETAS)
    d = _base()
    d.update(warp=u(0.3, 2.0), warpanim=u(0.5, 2.0), warpscale=u(0.6, 2.5), wmode=float(rnd.randrange(8)),
             wscale=u(0.7, 1.5), wthick=u(0.8, 2.5), walpha=u(0.6, 1.0), wcspeed=u(0.2, 1.5), wcphase=u(0, 6.28),
             wadd=u(0.1, 0.9), decay=u(0.96, 0.995), sat=u(1.05, 1.4), huespin=u(-0.01, 0.01),
             gamma=u(1.0, 1.4), sharpen=u(0.0, 0.3), glow=u(0.0, 0.35), ssides=float(rnd.randrange(3, 9)))
    if r == "túnel":
        d.update(zoom=u(1.02, 1.09), zoomexp=u(1.0, 2.2), rot=u(-0.03, 0.03), salpha=u(0.7, 1.0), stex=1.0,
                 srad=u(0.12, 0.3), stexzoom=u(0.8, 1.6), sborder=u(0.0, 0.8), echoa=u(0.0, 0.5), echoo=float(rnd.randrange(4)))
    elif r == "líquido":
        d.update(zoom=u(0.995, 1.015), advect=u(0.004, 0.012), sharpen=u(0.08, 0.35), warp=u(1.0, 2.5),
                 huecycle=u(0.3, 1.0), emboss=u(0.2, 0.8), decay=u(0.985, 1.0), noise=u(0.002, 0.008))
    elif r == "remolino":
        d.update(zoom=u(0.98, 1.04), swirl=u(-0.06, 0.06), angw=u(0.0, 0.03), angk=float(ch([2, 3, 4, 5, 6])),
                 rot=u(-0.02, 0.02), echoa=u(0.0, 0.4), echoo=float(rnd.randrange(4)), fshader=u(0.0, 1.0))
    elif r == "espejo":
        d.update(zoom=u(0.99, 1.05), echoa=u(0.4, 0.6), echoz=u(0.9, 1.3), echoo=float(rnd.randrange(1, 4)),
                 rot=u(-0.03, 0.03), fshader=u(0.3, 1.0), sharpen=u(0.0, 0.3))
    elif r == "fuego":
        d.update(zoom=u(0.99, 1.02), dy=u(0.004, 0.012), dxw=u(0.002, 0.008), wavef=u(4, 14), noise=u(0.004, 0.012),
                 decay=u(0.95, 0.985), fshader=u(0.6, 1.0), warp=u(1.5, 3.0), wy=u(0.2, 0.35), wmode=float(ch([3, 4, 5])))
    elif r == "ambiente":
        d.update(zoom=u(0.995, 1.02), decay=u(0.93, 0.97), glow=u(0.4, 0.9), wthick=u(2.0, 4.0), wadd=u(0.6, 1.0),
                 wmode=float(ch([0, 1, 6, 7])), huecycle=u(0.0, 0.4), centerdark=0.0)
    elif r == "plasma":
        d.update(zoom=u(1.0, 1.03), ripple=u(0.01, 0.04), ripplef=u(6, 25), rippless=u(1, 4), solarize=float(rnd.random() < 0.5),
                 invert=float(rnd.random() < 0.3), fshader=1.0, huecycle=u(0.2, 0.8))
    elif r == "orgánico":
        d.update(zoom=u(0.995, 1.01), sharpen=u(0.25, 0.6), advect=u(0.001, 0.005), noise=u(0.004, 0.01),
                 decay=u(0.99, 1.0), emboss=u(0.3, 1.0), huecycle=u(0.2, 0.7), warp=u(0.5, 1.5))
    elif r == "caleidoscopio":
        d.update(kaleido=float(ch([4, 5, 6, 8, 10, 12])), zoom=u(1.0, 1.05), rot=u(-0.02, 0.02), swirl=u(-0.03, 0.03),
                 echoa=u(0.0, 0.3), huecycle=u(0.0, 0.6), chroma=u(0.0, 0.02))
    elif r == "explosión":
        d.update(zoom=u(1.04, 1.12), basszoom=u(0.02, 0.08), wmode=5.0, wscale=u(1.0, 1.8), centerdark=1.0,
                 chroma=u(0.005, 0.03), fshader=u(0.0, 0.7), invert=float(rnd.random() < 0.2))
    # extras al azar para que ninguno se repita
    if rnd.random() < 0.3:
        d["ripple"] = max(d["ripple"], u(0.005, 0.02))
    if rnd.random() < 0.25:
        d["salpha"] = max(d["salpha"], u(0.5, 1.0))
        d["sorbit"] = u(0.0, 1.2)
    if rnd.random() < 0.2:
        d["kaleido"] = max(d["kaleido"], float(ch([3, 4, 6])))
    if rnd.random() < 0.2:
        d["chroma"] = max(d["chroma"], u(0.004, 0.02))
    if rnd.random() < 0.15:
        d["solarize"] = 1.0
    d["wdots"] = float(rnd.random() < 0.15)
    d["sorbit"] = d["sorbit"] or u(0.0, 0.6)
    d["sspin"] = u(-0.8, 0.8)
    # "ecuaciones por cuadro": parámetros que oscilan con el tiempo y el bajo, como en MilkDrop
    mods = []
    for campo, amp in (("rot", 0.03), ("cx", 0.12), ("cy", 0.12), ("zoom", 0.02), ("wx", 0.15), ("wy", 0.12),
                       ("swirl", 0.03), ("dx", 0.004), ("dy", 0.004)):
        if rnd.random() < 0.45:
            mods.append((campo, u(0.3, 1.0) * amp, u(0.05, 0.6), u(0, 6.28), u(0, 0.5) * amp))
    d["_mods"] = mods
    d["_receta"] = r
    return d


def _vec(d):
    v = [0.0] * N
    for k, i in IDX.items():
        v[i] = float(d[k])
    return v


# ----------------------------------------------------------------------- audio sintético
class AudioFalso:
    """Mientras SULFUR no tenga entrada de audio, imita bass/mid/treb y una forma de onda que late."""
    def __init__(self, rnd):
        self.rnd = rnd
        self.bass = self.mid = self.treb = 1.0
        self.att = [1.0, 1.0, 1.0]
        self.parciales = [(rnd.uniform(1, 9), rnd.uniform(0, 6.28), rnd.uniform(0.2, 1.0)) for _ in range(7)]

    def paso(self, t, dt, bpm, pulso_ext=None):
        b = t * bpm / 60.0
        ph = b % 1.0
        kick = math.exp(-ph * 7.0)
        if int(b) % 4 == 3 and (b * 2) % 1.0 > 0.5:
            kick = max(kick, math.exp(-((b * 2) % 1.0 - 0.5) * 9.0))
        hat = math.exp(-((ph + 0.5) % 1.0) * 14.0)
        if pulso_ext is not None:
            kick = pulso_ext
        n = lambda: self.rnd.uniform(-0.08, 0.08)
        self.bass = 0.7 + 1.1 * kick + n()
        self.mid = 0.8 + 0.4 * math.sin(t * 1.7) ** 2 + 0.3 * kick + n()
        self.treb = 0.7 + 0.9 * hat + n()
        k = 1 - math.exp(-dt / 0.25)
        for i, x in enumerate((self.bass, self.mid, self.treb)):
            self.att[i] += (x - self.att[i]) * k

    def onda(self, t):
        x = np.linspace(0, 1, 256, endpoint=False)
        s = np.zeros_like(x)
        for f, ph, a in self.parciales:
            s += a * np.sin(2 * np.pi * (x * f) + ph + t * f * 0.7)
        s *= 0.35 * (0.5 + 0.5 * self.bass)
        s += np.random.uniform(-0.12, 0.12, x.shape) * self.treb
        s = np.convolve(np.concatenate([s[-2:], s, s[:2]]), np.ones(5) / 5, "valid")
        return np.clip(s, -1, 1).astype("f4")


# ----------------------------------------------------------------------- nodo
@register
class Visualizador(TOPBase):
    TYPE, LABEL, CAT = "top.visualizador", "Visualizer (WMP style)", "Generators"
    BASE = "visualizer"
    ORDER = 430
    HELP = ("Psychedelic visuals that change on their own, built with the same technique as MilkDrop "
            "(Winamp / Windows Media Player): warped feedback, waves, shapes, video echo and color "
            "cycling. Different every time you open it. Connect a value to 'Pulse' to make it beat.")
    INPUTS = [("Pulse", VAL)]
    PARAMS = [
        P("cambiar_cada", "float", 15.0, "Change every (s)", 2, 120),
        P("transicion", "float", 2.5, "Transition (s)", 0.1, 15),
        P("congelar", "bool", False, "Stay on this one"),
        P("receta", "menu", "al azar", "Style", options=["al azar"] + RECETAS,
          option_labels=["random"] + RECETAS_EN),
        P("velocidad", "float", 1.0, "Speed", 0, 3),
        P("bpm", "float", 124.0, "Internal pulse BPM", 40, 200),
        P("pulso", "float", 1.0, "Pulse amount", 0, 2),
        P("calidad", "menu", "completa", "Internal resolution", options=["completa", "media"], option_labels=["full", "half"]),
        P("semilla", "int", 0, "Seed (0 = new every time)", 0, 99999),
        P("siguiente", "button", None, "Next visual"),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self._rnd = None
        self.t_local = 0.0
        self.n_cambios = 0

    def on_button(self, name):
        if name == "siguiente":
            self._nuevo(rapido=True)

    def on_param_change(self, name):
        super().on_param_change(name)
        if name in ("semilla",):
            self._rnd = None
        if name == "receta" and self._rnd is not None:
            self._nuevo(rapido=True)

    def _receta(self):
        r = self.p("receta")
        return None if r == "al azar" else r

    def _iniciar(self):
        sem = int(self.p("semilla")) or self.graph.semilla_toma or (int(time.time() * 1000) & 0x7FFFFFFF)
        self._rnd = random.Random(sem)
        self.audio = AudioFalso(self._rnd)
        self.A = preset_aleatorio(self._rnd, self._receta())
        self.B = self.A
        self.k = 1.0
        self.t_cambio = 0.0
        self.patron = (0, 0.0, 1.0)

    def _nuevo(self, rapido=False):
        if self._rnd is None:
            self._iniciar()
            return
        self.A = self.B if self.k >= 1.0 else self.B
        self.B = preset_aleatorio(self._rnd, self._receta())
        self.k = 0.0
        self.t_cambio = 0.0
        self.rapido = rapido
        self.patron = (self._rnd.randrange(4), self._rnd.uniform(0, 50), self._rnd.uniform(0.5, 2.5))
        self.n_cambios += 1

    def _efectivo(self, d, t):
        e = dict(d)
        for campo, amp, f, ph, bamp in d.get("_mods", []):
            e[campo] = e[campo] + amp * math.sin(t * f * 6.2831853 / 6.0 + ph) + bamp * (self.audio.bass - 1.0)
        return e

    def _tex(self, attr, size):
        t = getattr(self, attr, None)
        if t is None or t.size != size:
            self.gpu.idle()
            if t is not None:
                t.release()
                getattr(self, attr + "_fbo").release()
            t = self.gpu.texture(size, "f2")
            t.repeat_x = t.repeat_y = False
            setattr(self, attr, t)
            setattr(self, attr + "_fbo", self.ctx.framebuffer([t]))
            getattr(self, attr + "_fbo").use()
            self.ctx.clear(0, 0, 0, 1)
        return t

    def cook(self):
        if self._rnd is None:
            self._iniciar()
        g = self.gpu
        dt = self.graph.dt
        vel = self.p("velocidad")
        self.t_local += dt * vel
        t = self.t_local
        self.t_cambio += dt
        if self.k < 1.0:
            self.k = min(1.0, self.k + dt / max(0.1, self.p("transicion") * (0.5 if getattr(self, "rapido", False) else 1)))
        elif not self.p("congelar") and self.t_cambio > self.p("cambiar_cada"):
            self._nuevo()
        k = self.k * self.k * (3 - 2 * self.k)
        src = self.inp(0)
        ext = None
        if src is not None and src.OUT == VAL and src.channels():
            ext = max(0.0, float(src.channels()[0]))
        self.audio.paso(t, dt, self.p("bpm"), ext)
        pa_ = self.audio
        pulso = self.p("pulso")
        bass = 1 + (pa_.bass - 1) * pulso
        A, B = self._efectivo(self.A, t), self._efectivo(self.B, t)
        va, vb = _vec(A), _vec(B)
        fr = max(0.25, min(4.0, dt * 60.0)) * vel if dt > 0 else 0.0
        vw = []
        for i, (x, y) in enumerate(zip(va, vb)):
            vw.append(x + (y - x) * k)
        # movimiento por cuadro normalizado a 60 fps
        for c in ("rot", "dx", "dy", "swirl", "angw", "huespin", "dxw", "dyw"):
            vw[IDX[c]] *= fr
        for c in ("zoom", "decay"):
            vw[IDX[c]] = max(vw[IDX[c]], 1e-3) ** fr if fr > 0 else 1.0
        vw[IDX["advect"]] *= fr
        w, h = self.out_size()
        if self.p("calidad") == "media":
            w, h = max(2, w // 2), max(2, h // 2)
        main = self._tex("m0", (w, h))
        self._tex("m1", (w, h))
        b1 = self._tex("b1", (max(1, w // 2), max(1, h // 2)))
        self._tex("b1t", (max(1, w // 2), max(1, h // 2)))
        b2 = self._tex("b2", (max(1, w // 4), max(1, h // 4)))
        self._tex("b2t", (max(1, w // 4), max(1, h // 4)))
        b3 = self._tex("b3", (max(1, w // 8), max(1, h // 8)))
        self._tex("b3t", (max(1, w // 8), max(1, h // 8)))
        # forma de onda (textura 256x1)
        if getattr(self, "sonda", None) is None:
            self.sonda = self.ctx.texture((256, 1), 1, dtype="f4")
            self.sonda.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.sonda.repeat_x = True
        self.sonda.write(pa_.onda(t).tobytes())
        tipo, semp, ancho = self.patron
        comunes = {"uMix": k, "uPatron": semp, "uAnchoPatron": ancho, "uTipoPatron": tipo, "uT": t,
                   "uBass": bass, "uMid": pa_.mid, "uTreb": pa_.treb,
                   "uBassAtt": 1 + (pa_.att[0] - 1) * pulso, "uMidAtt": pa_.att[1], "uTrebAtt": pa_.att[2]}
        # 1-2) warp + ondas + formas
        prog = g.program(WARP_SRC)
        self.b1.use(4)
        self.sonda.use(5)
        prog["sBlur1"].value = 4
        if "sOnda" in prog:
            prog["sOnda"].value = 5
        for nm, vec in (("PW", vw), ("PA", va), ("PB", vb)):
            if nm in prog:
                prog[nm].value = vec[:prog[nm].array_length]
        g.run(prog, self.m1_fbo, [self.m0], comunes)
        self.m0, self.m1 = self.m1, self.m0
        self.m0_fbo, self.m1_fbo = self.m1_fbo, self.m0_fbo
        # 3) blur1, blur2, blur3
        bp = g.program(BLUR_SRC)
        for src_t, dst, tmp in ((self.m0, "b1", "b1t"), (None, "b2", "b2t"), (None, "b3", "b3t")):
            s = src_t if src_t is not None else prev
            g.run(bp, getattr(self, tmp + "_fbo"), [s], {"uDir": (1.0, 0.0)})
            g.run(bp, getattr(self, dst + "_fbo"), [getattr(self, tmp)], {"uDir": (0.0, 1.0)})
            prev = getattr(self, dst)
        # 4) composite
        cp = g.program(COMP_SRC)
        self.b1.use(4); self.b2.use(6); self.b3.use(7); self.sonda.use(5)
        for nm, unit in (("sBlur1", 4), ("sBlur2", 6), ("sBlur3", 7), ("sOnda", 5)):
            if nm in cp:
                cp[nm].value = unit
        for nm, vec in (("PW", vw), ("PA", va), ("PB", vb)):
            if nm in cp:
                cp[nm].value = vec[:cp[nm].array_length]
        if "uHue" in cp:
            cp["uHue"].value = self._hue(t)
        g.run(cp, self.target(), [self.m0], comunes)

    def _hue(self, t):
        """hue_shader de MilkDrop: 4 colores de esquina que cambian lento (generateHueBase de Butterchurn)."""
        if not hasattr(self, "_rs"):
            self._rs = [self._rnd.uniform(0, 6.28) for _ in range(4)]
        out = []
        for i in range(4):
            r = 0.6 + 0.3 * math.sin(t * 30 * 0.0143 + 3 + i * 21 + self._rs[3])
            g = 0.6 + 0.3 * math.sin(t * 30 * 0.0107 + 1 + i * 13 + self._rs[1])
            b = 0.6 + 0.3 * math.sin(t * 30 * 0.0129 + 6 + i * 9 + self._rs[2])
            m = max(r, g, b)
            out.append(tuple(0.5 + 0.5 * c / m for c in (r, g, b)))
        return out

    def release(self):
        self.gpu.idle()
        for a in ("m0", "m1", "b1", "b1t", "b2", "b2t", "b3", "b3t"):
            t = getattr(self, a, None)
            if t is not None:
                t.release()
                getattr(self, a + "_fbo").release()
            setattr(self, a, None)
        if getattr(self, "sonda", None) is not None:
            self.sonda.release()
            self.sonda = None
        super().release()

    def channels(self):
        return [float(self.n_cambios)]

    def channel_names(self):
        return ["changes"]
