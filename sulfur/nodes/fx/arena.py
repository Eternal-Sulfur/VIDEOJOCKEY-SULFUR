"""SULFUR - fx.arena: 'Sand', a Master FX. Turns the image into 3D sand: a lit point cloud built from a depth map that a
gust blows apart, smoke and wind carry, and that flies home after a while, inside an invisible room.

After be.of.dao's free web tool "Substance 1.0" (studied from its Instagram walkthrough: the Motion, Material,
Stage/Lighting and Room panels, its Murmuration / Chamber / Resonance play modes and its kick/snare/hat routing).
This is SULFUR's own version, built on Particle Image's grid and depth pipeline. It is a Master FX (the owner wanted
it as an effect, not a node): it turns whatever reaches the rack into sand, and in the rack its knobs come in the
same pages as the right panel (Motion, Material, Stage, Room, Film, Play, Resonance; `PAGINAS_RACK`). What used to be
extra inputs are node names: Depth Node, Push Node, and Audio Node (empty = the project's first Audio File In).

  Picture   one grain per cell of a jittered grid over the picture (fitted to the frame, its own aspect). The home
            of a grain is its pixel pushed in depth by the height: the picture's brightness (default, no neural
            network), the neural depth model (opt-in) or a depth map wired to the Depth input. Smooth blurs the
            height, Detail adds the picture's fine light/dark detail to it, Black Cut drops the dark background.
  Motion    Blow breaks grains loose (by a fixed random rank that slowly cycles, so different grains leave while
            others come back); Smoke (curl noise, rising), Flow (a big slow current) and Wind carry the loose ones;
            Linger is how long a grain stays loose before flying home; Return is how hard it flies home; Pace
            speeds the whole simulation up or down; Gravity lets loose sand fall and pile on the room's floor.
  Material  Depth, Size, Vary, Colour (sand-white to the picture's colors), Solid (soft glowing sand or an opaque
            body), Embers (a share of grains glow and flicker, drawn on top) and Glow (bloom).
  Stage     a key light (Angle, Height: how far it rises from the picture's plane; low = long shadows) that casts
            shadows across the relief (a short march through the height map), Fill, Back (rim + backlit dust) and
            Sparkle (glints on each grain's own random facet). Colour Keys: hold A..L to play colored light.
  Room      loose sand stays inside a cube, sphere, cylinder, pyramid or diamond; make it smaller than the picture
            and it squeezes the sand (the 'Chamber' mode: drive Room Size with an expression, MIDI or a hand).
  Film      exposure, contrast, saturation, vignette, aberration and grain.
  Play      Push: a point (Push X/Y) or any image named in Push Node (a webcam with Remove Background = Mask Only:
            your body pushes the sand, the 'Murmuration' mode). Wander: gusts, wind and camera drift by themselves.
            Resonance: put an Audio File In anywhere in the project and route Kick / Snare / Hat / Low / Mid / High to
            any knob with an amount (the defaults: the kick blows, the snare smokes, the hats light the embers).

State (GPU, RGBA32F ping-pong, one texel per grain, one MRT pass): pos.xyz + linger timer, vel.xyz + looseness.
While nothing is loose and the room doesn't squeeze, the simulation is skipped and grains are drawn at home.
Timeline jump back or a new count = restart from the picture; paused = frozen.
"""
import colorsys
import math

import moderngl
import numpy as np

from ...engine.core import P, TOP, VAL, register
from ...engine.gpu import look_at, mat_bytes, perspective
from ...engine.neuronal import DESENFOQUE_SRC, GLSL_COMUN
from ...engine.profundidad import Profundidad
from ._base import FXBase

SALAS = ["ninguna", "cubo", "esfera", "cilindro", "piramide", "diamante"]
DESTINOS = ["ninguno", "soplo", "humo", "flujo", "viento", "profundidad", "tamano", "brasas", "brasa_brillo",
            "glow", "luz", "destello", "sala_tam", "empuje", "exposicion", "orbita"]
DESTINOS_ETIQ = ["None", "Blow", "Smoke", "Flow", "Wind", "Depth", "Size", "Embers", "E Glow", "Glow", "Key Light",
                 "Sparkle", "Room Size", "Push", "Exposure", "Orbit"]
# Resonance routes: (key, label, default target, default amount)
BANDAS = [("kick", "Kick", "soplo", 0.2), ("snare", "Snare", "humo", 0.5), ("hat", "Hat", "brasa_brillo", 0.5),
          ("low", "Low", "profundidad", 0.12), ("mid", "Mid", "flujo", 0.3), ("high", "High", "destello", 0.4)]
TECLAS_COLOR = "asdfghjkl"

# --------------------------------------------------------------------------------------------- shared GLSL
COMUN = GLSL_COMUN + """
vec3 h33(vec3 p){ uvec3 q = floatBitsToUint(p); uint a = _pcg(q.x ^ _pcg(q.y ^ _pcg(q.z + 0x9E3779B9u)));
                  uint b = _pcg(a); return vec3(float(a), float(b), float(_pcg(b)))/4294967295.0; }
// the grain's home: its jittered pixel, pushed in depth. Picture height = 2 units x uEscala, y up, near = +z.
uniform vec2 uTam; uniform float uAspecto, uEscala, uProf, uDetalle;
vec3 casa(ivec2 t, sampler2D campo, out vec2 uv, out float cob){
 vec2 j = (h22(vec2(t) + 0.731) - 0.5)*0.7;      // jittered, but no cell left empty
 uv = (vec2(t) + 0.5 + j)/uTam;
 vec4 c = texture(campo, uv);
 cob = c.g;
 float z = (c.r - 0.5)*uProf*2.0 + c.a*uDetalle*0.6;
 return vec3((uv.x - 0.5)*2.0*uAspecto, (uv.y - 0.5)*2.0, z)*uEscala;
}
// the room, centered on the picture: half sizes uSalaTam, shape uSala (0 none, 1 cube, 2 sphere, 3 cylinder,
// 4 pyramid, 5 diamond). Distance in room units x the smallest half size (good enough to push grains back in).
uniform int uSala; uniform vec3 uSalaTam;
float sdSala(vec3 p){
 vec3 q = p/uSalaTam;
 float s = min(uSalaTam.x, min(uSalaTam.y, uSalaTam.z));
 float d;
 if(uSala == 1){ vec3 a = abs(q) - 1.0; d = length(max(a, 0.0)) + min(max(a.x, max(a.y, a.z)), 0.0); }
 else if(uSala == 2) d = length(q) - 1.0;
 else if(uSala == 3) d = max(length(q.xz) - 1.0, abs(q.y) - 1.0);
 else if(uSala == 4) d = max(-q.y - 1.0, max(abs(q.x) + 0.5*q.y - 0.5, abs(q.z) + 0.5*q.y - 0.5)/1.118);
 else d = (abs(q.x) + abs(q.y) + abs(q.z) - 1.0)/1.732;
 return d*s;
}
vec3 normalSala(vec3 p){
 const vec2 k = vec2(1.0, -1.0); const float e = 0.004;
 return normalize(k.xyy*sdSala(p + k.xyy*e) + k.yyx*sdSala(p + k.yyx*e) + k.yxy*sdSala(p + k.yxy*e)
                  + k.xxx*sdSala(p + k.xxx*e));
}
"""

# height: the picture's brightness (unpremultiplied), a neural depth map or a depth input (input 1)
ALTURA_SRC = GLSL_COMUN + """uniform float uFuente, uInvertir; out vec4 fragColor;
void main(){
 vec4 c = texture(sTD2DInputs[0], vUV.st);
 float h = uFuente > 0.5 ? texture(sTD2DInputs[1], vUV.st).r : luma(clamp(despremult(c), 0.0, 1.0))*c.a;
 if(uInvertir > 0.5) h = 1.0 - h;
 fragColor = vec4(h, 0.0, 0.0, 1.0);
}"""

# the field: r = height (blurred by Smooth), g = coverage (Black Cut x alpha), b = luminance, a = fine detail
CAMPO_SRC = GLSL_COMUN + """uniform float uSuave, uCorte; out vec4 fragColor;
float lum(vec2 uv){ vec4 c = texture(sTD2DInputs[2], uv); return luma(clamp(despremult(c), 0.0, 1.0)); }
void main(){
 float h0 = texture(sTD2DInputs[0], vUV.st).r, hb = texture(sTD2DInputs[1], vUV.st).r;
 vec4 c = texture(sTD2DInputs[2], vUV.st);
 vec3 rgb = clamp(despremult(c), 0.0, 1.0);
 float l = luma(rgb);
 vec2 e = 2.0/vec2(textureSize(sTD2DInputs[2], 0));
 float media = 0.25*(lum(vUV.st + vec2(e.x, 0.0)) + lum(vUV.st - vec2(e.x, 0.0))
                   + lum(vUV.st + vec2(0.0, e.y)) + lum(vUV.st - vec2(0.0, e.y)));
 float cob = c.a*(uCorte > 0.0 ? smoothstep(uCorte, uCorte + 0.06, max(rgb.r, max(rgb.g, rgb.b))) : 1.0);
 fragColor = vec4(mix(h0, hb, uSuave), cob, l, l - media);
}"""

SIM_SRC = COMUN + """
uniform sampler2D uMapaEmpuje;
uniform float uDt, uT, uReset, uSoplo, uCiclo, uDemora, uHumo, uFlujo, uViento, uGravedad, uRegreso, uRebote;
uniform vec2 uVientoDir, uEmpujePos;
uniform float uEmpuje, uEmpujeR, uHayMapa, uFuerzaMapa;
layout(location = 0) out vec4 oPos;
layout(location = 1) out vec4 oVel;
vec3 rizo(vec3 p){
 // curl-like field: cross of the gradients of two noise fields (forward differences)
 const float e = 0.1;
 float a = TDSimplexNoise(p), b = TDSimplexNoise(p + vec3(31.7, 11.3, 7.1));
 vec3 ga = vec3(TDSimplexNoise(p + vec3(e, 0, 0)) - a, TDSimplexNoise(p + vec3(0, e, 0)) - a,
                TDSimplexNoise(p + vec3(0, 0, e)) - a);
 vec3 q = p + vec3(31.7, 11.3, 7.1);
 vec3 gb = vec3(TDSimplexNoise(q + vec3(e, 0, 0)) - b, TDSimplexNoise(q + vec3(0, e, 0)) - b,
                TDSimplexNoise(q + vec3(0, 0, e)) - b);
 vec3 c = cross(ga, gb)/(e*e);
 return c/(1.0 + 0.12*length(c));            // ~unit size, never huge
}
float empujeMapa(vec2 uv){ vec4 c = texture(uMapaEmpuje, uv); return luma(clamp(c.rgb, 0.0, 1.0))*c.a; }
void main(){
 ivec2 t = ivec2(gl_FragCoord.xy);
 vec2 uv; float cob;
 vec3 home = casa(t, sTD2DInputs[2], uv, cob);
 vec4 P = texelFetch(sTD2DInputs[0], t, 0);
 vec4 V = texelFetch(sTD2DInputs[1], t, 0);
 if(uReset > 0.5){ oPos = vec4(home, 0.0); oVel = vec4(0.0); return; }
 vec3 p = P.xyz, v = V.xyz;
 vec3 rnd = h33(vec3(vec2(t), 7.0));
 // Blow: grains whose rank is under Blow break loose; the rank slides with time, so the loose set keeps changing
 // (half the rank is a soft noise over the picture: the gust tears whole patches of sand off, not salt)
 float rn = clamp(TDSimplexNoise(vec3(uv*vec2(uAspecto, 1.0)*2.2, 4.0))*0.5 + 0.5, 0.0, 1.0);
 float rango = fract(mix(h21(vec2(t)*1.37 + 3.1), rn, 0.6) + uCiclo);
 float sopla = step(rango, uSoplo);
 // Push: a point and/or an image (where the grain is now, in the picture's plane)
 vec2 puv = vec2(p.x/(2.0*uAspecto*uEscala) + 0.5, p.y/(2.0*uEscala) + 0.5);
 float pm = 0.0; vec2 pg = vec2(0.0);
 if(uHayMapa > 0.5 && all(greaterThan(puv, vec2(0.0))) && all(lessThan(puv, vec2(1.0)))){
   vec2 e = 3.0/vec2(textureSize(uMapaEmpuje, 0));
   pm = empujeMapa(puv)*uFuerzaMapa;
   pg = vec2(empujeMapa(puv + vec2(e.x, 0.0)) - empujeMapa(puv - vec2(e.x, 0.0)),
             empujeMapa(puv + vec2(0.0, e.y)) - empujeMapa(puv - vec2(0.0, e.y)))*uFuerzaMapa;
 }
 vec2 d = p.xy - uEmpujePos;
 float cae = exp(-dot(d, d)/max(uEmpujeR*uEmpujeR, 1e-4))*uEmpuje;
 float emp = pm + cae;
 float dispara = max(sopla, step(0.12, emp));
 // Linger: a timer that restarts while the grain is blown or pushed, and runs down after
 float timer = dispara > 0.5 ? uDemora : max(P.w - uDt, 0.0);
 float objetivo = timer > 0.0 ? 1.0 : 0.0;
 float f = V.w + (objetivo - V.w)*(1.0 - exp(-uDt*(objetivo > V.w ? 12.0 : 1.4)));
 vec3 F = vec3(0.0);
 // the gust that breaks it: out of the picture, towards the camera, a little sideways
 float rompe = max(objetivo - V.w, 0.0)*sopla;
 F += vec3((rnd.xy - 0.5)*2.4, 0.3 + 0.6*rnd.z)*rompe*30.0*(0.4 + uSoplo);
 // pushed: away from the bright parts of the push image and from the push point, a little into the scene
 F += vec3(-pg*60.0 + normalize(d + 1e-5)*cae*14.0, -emp*4.0)*(0.5 + rnd.x);
 // carried while loose: drag towards a target velocity (smoke swirls up, a big slow current, the wind)
 vec3 vt = vec3(0.0);
 if(f > 0.002){
   vt += (rizo(p*1.7 + vec3(0.0, -uT*0.35, uT*0.2))*0.9 + vec3(0.0, 0.35, 0.0))*uHumo*(0.6 + 0.8*rnd.y);
   vt += rizo(p*0.32 + vec3(17.0, 3.0, uT*0.05))*1.1*uFlujo;
   float rafaga = 0.6 + 0.6*TDSimplexNoise(vec3(p.xy*0.4, uT*0.3));
   vt += vec3(uVientoDir, 0.0)*uViento*2.2*rafaga*(0.7 + 0.6*rnd.z);
   vt.y -= uGravedad*3.0;
 }
 float kd = 2.5*f;
 float k = mix(2.0, 90.0, uRegreso*uRegreso)*(1.0 - f)*(1.0 - f);
 float c = 1.7*sqrt(k) + 0.4;
 v = (v + uDt*(k*(home - p) + kd*vt + F))/(1.0 + uDt*(c + kd) + uDt*uDt*k);   // implicit: never explodes
 p += v*uDt;
 // the room: grains outside are pushed back in, lose the speed into the wall (Bounce gives some back)
 if(uSala > 0){
   float sd = sdSala(p);
   if(sd > 0.0){
     vec3 n = normalSala(p);
     p -= n*sd;
     float vn = dot(v, n);
     if(vn > 0.0) v -= n*vn*(1.0 + uRebote);
     v -= (v - n*dot(v, n))*0.12;              // a little friction along the wall: sand piles up
   }
 }
 oPos = vec4(p, timer);
 oVel = vec4(v, f);
}"""

DIBUJO_VS = "#version 330\n" + """
uniform sampler2D uPos, uVel, uCampo, uImg, uSuaveH;
uniform mat4 uMVP;
uniform vec3 uOjo, uL, uLuzCol, uRelleno, uContra, uBrasaCol;
uniform float uTamPunto, uDist, uVaria, uColor, uLuz, uSombras, uDestello, uContraK, uRellenoK, uEnergia;
uniform float uDirecto, uTodo, uModo, uBrasaPaso, uBrasaTam, uBrasaBrillo, uBrasaParpadeo, uT, uSuaveN;
out vec4 vCol;
""" + COMUN + """
float zc(vec2 uv){ return (texture(uSuaveH, uv).r - 0.5)*uProf*2.0*uEscala; }   // the smooth height: no speckles
void main(){
 int W = int(uTam.x);
 int id = uModo > 0.5 ? int(min((float(gl_VertexID) + 0.5)*uBrasaPaso, uTam.x*uTam.y - 1.0)) : gl_VertexID;
 ivec2 t = ivec2(id % W, id / W);
 vec4 P = texelFetch(uPos, t, 0);
 vec4 V = texelFetch(uVel, t, 0);
 vec2 uv; float cob;
 vec3 home = casa(t, uCampo, uv, cob);
 float f = uDirecto > 0.5 ? 0.0 : V.w;
 vec3 p = uDirecto > 0.5 ? home : mix(home, P.xyz, max(clamp(f*1.5, 0.0, 1.0), uTodo));
 vec4 c = texture(uImg, uv);
 vec3 col = c.a > 1e-4 ? clamp(c.rgb/c.a, 0.0, 1.0) : vec3(0.0);
 float l = dot(col, vec3(0.299, 0.587, 0.114));
 vec3 alb = mix(vec3(l)*vec3(1.0, 0.93, 0.82)*1.1, col, uColor);
 float a = cob;
 vec3 rnd = h33(vec3(vec2(t), 3.0));
 if(uModo > 0.5){
   // an ember: a flickering spark on top of the sand
   float fl = 0.5 + 0.5*sin(uT*(5.0 + 11.0*rnd.x) + rnd.y*6.283);
   fl = mix(1.0, fl*fl*1.6, uBrasaParpadeo);
   vec4 clip = uMVP*vec4(p, 1.0);
   float s = uBrasaTam*(0.6 + 0.8*rnd.z)*uDist/max(clip.w, 0.05);
   gl_PointSize = max(s, 1.0);
   float e = uBrasaBrillo*fl*min(s*s, 1.0)*(0.25 + 0.75*a)*(0.6 + 0.8*f);
   gl_Position = clip;
   vCol = vec4(mix(uBrasaCol, vec3(1.0), 0.25*rnd.y)*e, 0.0);
   return;
 }
 // surface normal from the smooth height (quarter res, blurred: no noise) and the fine detail, compressed so
 // depth jumps don't turn into black/white rims; the grain's own random facet is mixed in
 vec2 e = 1.5/vec2(textureSize(uSuaveH, 0));
 float hx = texture(uSuaveH, uv + vec2(e.x, 0.0)).r - texture(uSuaveH, uv - vec2(e.x, 0.0)).r;
 float hy = texture(uSuaveH, uv + vec2(0.0, e.y)).r - texture(uSuaveH, uv - vec2(0.0, e.y)).r;
 vec2 dz = vec2(hx, hy)*uProf*2.0/(vec2(2.0*e.x*2.0*uAspecto, 2.0*e.y*2.0));
 vec2 e2 = 1.5/vec2(textureSize(uCampo, 0));
 vec2 dd = vec2(texture(uCampo, uv + vec2(e2.x, 0.0)).a - texture(uCampo, uv - vec2(e2.x, 0.0)).a,
                texture(uCampo, uv + vec2(0.0, e2.y)).a - texture(uCampo, uv - vec2(0.0, e2.y)).a);
 dz += dd*uDetalle*(1.0 - 0.6*uSuaveN)*4.0;
 dz /= 1.0 + 0.35*length(dz);
 vec3 nS = normalize(vec3(-dz, 1.0));
 vec3 nG = normalize(rnd*2.0 - 1.0 + vec3(0.0, 0.0, 0.3));
 vec3 n = normalize(mix(nS, nG, mix(0.03 + 0.12*(1.0 - uSuaveN), 0.85, f)));
 if(dot(n, uOjo - p) < 0.0) n = -n;
 vec3 Vd = normalize(uOjo - p);
 // key light shadow: march the height map towards the light (attached grains only)
 float occ = 0.0;
 if(uSombras > 0.0 && f < 0.95){
   vec2 dl = uL.xy/max(length(uL.xy), 1e-4);
   float tanE = uL.z/max(length(uL.xy), 0.02);
   float z0 = zc(uv) + 0.006*uEscala;
   for(int i = 1; i <= 12; i++){
     float s = float(i*i)*0.0028*uEscala;                // denser near the grain, up to ~0.4 units away
     vec2 uvs = uv + vec2(dl.x/(2.0*uAspecto), dl.y*0.5)*s/uEscala;
     float dzs = zc(uvs) - (z0 + s*tanE);
     occ = max(occ, smoothstep(0.0, 0.04*uEscala, dzs));
   }
   occ *= (1.0 - f)*uSombras;
 }
 float dif = max(dot(n, uL), 0.0);
 float difS = mix(dif, 0.5 + 0.5*dot(nG, uL), f);      // loose dust is lit from all its sides
 vec3 Lf = normalize(vec3(-uL.x, -0.2, 0.8));
 float fill = max(dot(n, Lf), 0.0)*0.5 + 0.15;
 float rim = pow(1.0 - clamp(dot(nS, Vd), 0.0, 1.0), 3.0)*(1.0 - f);
 vec3 Lb = normalize(vec3(-uL.x*0.5, 0.35, -1.0));
 float dispersa = pow(max(dot(-Vd, Lb), 0.0), 3.0)*f*1.5 + 0.08*f;   // backlit dust glows
 vec3 H = normalize(uL + Vd);
 float spec = pow(max(dot(normalize(mix(nS, nG, 0.65)), H), 0.0), 90.0)*(1.0 - occ*0.9);
 vec3 luz = uLuzCol*difS*uLuz*(1.0 - occ) + uRelleno*fill*uRellenoK + vec3(0.03);
 col = alb*luz + uLuzCol*spec*uDestello*4.0*uLuz + uContra*(rim*alb*1.5 + dispersa*(0.3 + alb))*uContraK;
 // grains that went far (no room) fade out
 a *= 1.0 - smoothstep(4.0, 7.0, distance(p, home));
 vec4 clip = uMVP*vec4(p, 1.0);
 float s = uTamPunto*min(uDist/max(clip.w, 0.05), 1.5)*max(0.2, 1.0 + uVaria*(rnd.x - 0.5)*1.8)*(1.0 - 0.4*f);
 gl_PointSize = max(s, 1.0);
 a *= min(s*s, 1.0);
 gl_Position = clip;
 vCol = vec4(col*a*uEnergia, a);
}"""

DIBUJO_FS = """#version 330
uniform float uDuro, uModo;
in vec4 vCol;
out vec4 fragColor;
void main(){
 float d = length(gl_PointCoord*2.0 - 1.0);
 if(uModo > 0.5){ if(d > 1.0) discard; fragColor = vCol*(exp(-d*d*7.0) + 0.18*exp(-d*d*1.8)); return; }
 if(uDuro > 0.5){ if(d > 0.95) discard; fragColor = vCol; return; }
 if(d > 1.0) discard;
 fragColor = vCol*exp(-d*d*3.0);
}"""

SALIDA_SRC = GLSL_COMUN + """uniform float uGlow, uExpo, uContraste, uSat, uVineta, uGrano, uAberr, uCuadro; out vec4 fragColor;
void main(){
 vec2 uv = vUV.st;
 vec2 dc = uv - 0.5;
 vec4 c = texture(sTD2DInputs[0], uv);
 if(uAberr > 0.0){
   vec2 o = dc*uAberr*0.012;
   c.r = texture(sTD2DInputs[0], uv + o).r;
   c.b = texture(sTD2DInputs[0], uv - o).b;
 }
 c.rgb += (texture(sTD2DInputs[1], uv).rgb*0.6 + texture(sTD2DInputs[2], uv).rgb*0.8)*uGlow;
 vec3 x = c.rgb*uExpo;
 x = max((x - 0.18)*uContraste + 0.18, 0.0);
 float L = luma(x);
 x = max(mix(vec3(L), x, uSat), 0.0);
 // hue-preserving shoulder: bright sand rolls into white instead of clipping
 float m = max(x.r, max(x.g, x.b));
 if(m > 0.75){ float mm = 0.75 + 0.25*(1.0 - exp(-(m - 0.75)/0.25)); x *= mm/m; x = mix(x, vec3(mm), smoothstep(0.85, 1.0, mm)*0.4); }
 x *= 1.0 - uVineta*smoothstep(0.25, 0.85, length(dc*vec2(1.0, 0.8))*1.25);
 if(uGrano > 0.0){
   float g = h21(gl_FragCoord.xy + vec2(uCuadro*17.0, uCuadro*31.0)) - 0.5;
   x = max(x + g*uGrano*0.12*(0.3 + sqrt(luma(x))), 0.0);
 }
 fragColor = TDOutputSwizzle(vec4(x, clamp(c.a + luma(x), 0.0, 1.0)));
}"""


def _sd_sala(forma, q):
    """The room's distance (in room units) for points q (n, 3), like sdSala in GLSL."""
    if forma == 1:
        a = np.abs(q) - 1.0
        return np.linalg.norm(np.maximum(a, 0), axis=1) + np.minimum(a.max(1), 0)
    if forma == 2:
        return np.linalg.norm(q, axis=1) - 1.0
    if forma == 3:
        return np.maximum(np.linalg.norm(q[:, [0, 2]], axis=1) - 1.0, np.abs(q[:, 1]) - 1.0)
    if forma == 4:
        return np.maximum(-q[:, 1] - 1.0, np.maximum(np.abs(q[:, 0]) + 0.5 * q[:, 1] - 0.5,
                                                     np.abs(q[:, 2]) + 0.5 * q[:, 1] - 0.5) / 1.118)
    return (np.abs(q).sum(1) - 1.0) / 1.732


def _onda(t, sem):
    """Smooth deterministic noise -1..1 (a few sines), for Wander."""
    return (math.sin(t * 0.31 + sem) * 0.5 + math.sin(t * 0.73 + sem * 2.1) * 0.3
            + math.sin(t * 1.37 + sem * 3.7) * 0.2)


_PARAMS = [
    # Motion
    P("soplo", "float", 0.0, "Blow", 0, 1, page="Motion",
      help="Breaks the picture into grains: the share of grains blown loose (drive it with the kick)."),
    P("humo", "float", 0.5, "Smoke", 0, 2, page="Motion", help="Loose grains swirl and rise like smoke."),
    P("flujo", "float", 0.3, "Flow", 0, 2, page="Motion", help="A big slow current carries the loose grains."),
    P("viento", "float", 0.0, "Wind", 0, 2, page="Motion", help="Blows the loose grains one way (Wind Direction)."),
    P("viento_dir", "float", 0.0, "Wind Direction", -180, 180, page="Motion", help="Degrees: 0 = to the right."),
    P("demora", "float", 1.5, "Linger (s)", 0, 20, page="Motion",
      help="How long a grain stays loose after the gust before it flies home."),
    P("regreso", "float", 0.6, "Return", 0, 1, page="Motion", help="How hard grains fly home."),
    P("ritmo", "float", 1.0, "Pace", 0, 4, page="Motion", help="Speeds everything up or slows it down."),
    P("gravedad", "float", 0.0, "Gravity", 0, 2, page="Motion",
      help="Loose sand falls (and piles on the room's floor)."),
    # Material
    P("profundidad", "float", 0.45, "Depth", 0, 2, page="Material", help="Pushes the picture into 3D."),
    P("fuente_prof", "menu", "brillo", "Depth From", page="Material",
      options=["brillo", "rapido", "calidad", "entrada"],
      option_labels=["Brightness", "Neural (Fast)", "Neural (Quality)", "Depth Node"],
      help="Brightness (default, no neural network): bright = near, great for subjects on black. Neural = the depth "
           "model (downloads once). Depth Node = the image of the node named in Depth Node (white = near)."),
    P("prof_op", "str", "", "Depth Node", page="Material", enable_if=("fuente_prof", ["entrada"]),
      help="Name of an image node with a depth map (white = near), for Depth From = Depth Node."),
    P("invertir", "bool", False, "Invert Depth", page="Material"),
    P("suave", "float", 0.35, "Smooth", 0, 1, page="Material",
      help="Blurs the height and calms the grains' facets: the sand turns into a body."),
    P("detalle", "float", 0.5, "Detail", 0, 2, page="Material",
      help="The picture's fine light/dark detail carves the surface too (fur, scales, wrinkles)."),
    P("tamano", "float", 1.7, "Size", 0.2, 6, page="Material",
      help="Grain size in grid cells: 1 = neighbors touch. Same look at any count."),
    P("varia", "float", 0.35, "Vary", 0, 1, page="Material", help="Grains of different sizes."),
    P("color", "float", 1.0, "Colour", 0, 1, page="Material", help="0 = white sand shaded by the picture, 1 = its colors."),
    P("solido", "float", 0.8, "Solid", 0, 1, page="Material",
      help="Under 0.5: soft glowing sand (additive). Over 0.5: an opaque body (grains hide the ones behind)."),
    P("corte", "float", 0.03, "Black Cut", 0, 1, page="Material",
      help="Dark pixels make no grains: a subject on black turns into sand without its background."),
    P("cantidad", "int", 700000, "Points", 20000, 3000000, page="Material", help="Grains while playing live."),
    P("exportar", "int", 2500000, "Export Points", 20000, 6000000, page="Material",
      help="Grains while exporting (finer sand, same look)."),
    P("brasas", "float", 0.015, "Embers", 0, 0.2, page="Material", help="Share of grains that glow like sparks."),
    P("brasa_brillo", "float", 1.2, "E Glow", 0, 6, page="Material"),
    P("brasa_tam", "float", 2.5, "E Size", 0.5, 12, page="Material", help="Ember size in pixels at 1080p."),
    P("brasa_parpadeo", "float", 0.6, "E Flick", 0, 1, page="Material", help="How much embers flicker."),
    P("brasa_color", "rgb", [1.0, 0.62, 0.28], "Ember Colour", page="Material"),
    P("glow", "float", 0.35, "Glow", 0, 2, page="Material", help="Bloom."),
    # Stage
    P("luz_angulo", "float", -40.0, "Key Angle", -180, 180, page="Stage",
      help="Where the key light comes from, around the picture (0 = top, -90 = left)."),
    P("luz_altura", "float", 35.0, "Key Height", 2, 90, page="Stage",
      help="How high the key rises over the picture: low = long shadows that carve the relief."),
    P("luz", "float", 1.2, "Key", 0, 4, page="Stage"),
    P("luz_color", "rgb", [1.0, 0.95, 0.88], "Key Colour", page="Stage"),
    P("relleno", "float", 0.35, "Fill", 0, 2, page="Stage"),
    P("relleno_color", "rgb", [0.72, 0.75, 0.85], "Fill Colour", page="Stage"),
    P("contra", "float", 0.5, "Back", 0, 3, page="Stage", help="Rim light, and backlit loose dust."),
    P("contra_color", "rgb", [0.75, 0.85, 1.0], "Back Colour", page="Stage"),
    P("sombras", "float", 0.75, "Shadows", 0, 1, page="Stage"),
    P("destello", "float", 0.25, "Sparkle", 0, 2, page="Stage", help="Glints on the grains' facets."),
    P("teclas_color", "bool", True, "Colour Keys", page="Stage",
      help="Hold A, S, D, F, G, H, J, K or L to play colored light (red to violet)."),
    P("orbita", "float", 0.0, "Orbit", -180, 180, page="Stage", help="Turns the camera around the sand."),
    P("inclinar", "float", 0.0, "Tilt", -80, 80, page="Stage"),
    P("balanceo", "float", 0.2, "Sway", 0, 1, page="Stage", help="A slow automatic camera drift, so the depth reads."),
    P("zoom", "float", 1.0, "Zoom", 0.3, 4, page="Stage"),
    # Room
    P("sala", "menu", "cubo", "Room", page="Room", options=SALAS,
      option_labels=["None", "Cube", "Sphere", "Cylinder", "Pyramid", "Diamond"],
      help="Everything loose stays inside this invisible room."),
    P("sala_tam", "float", 1.25, "Room Size", 0.1, 4, page="Room",
      help="Smaller than the picture squeezes the sand (drive it to close and open the room)."),
    P("sala_ancho", "float", 1.0, "Room Width", 0.1, 3, page="Room"),
    P("sala_alto", "float", 1.0, "Room Height", 0.1, 3, page="Room"),
    P("sala_fondo", "float", 0.7, "Room Depth", 0.1, 3, page="Room"),
    P("rebote", "float", 0.2, "Bounce", 0, 1, page="Room"),
    # Film
    P("exposicion", "float", 1.0, "Exposure", 0, 4, page="Film"),
    P("contraste", "float", 1.05, "Contrast", 0, 3, page="Film"),
    P("saturacion", "float", 1.0, "Saturation", 0, 2, page="Film"),
    P("vineta", "float", 0.35, "Vignette", 0, 1, page="Film"),
    P("aberracion", "float", 0.0, "Aberration", 0, 2, page="Film"),
    P("grano", "float", 0.25, "Grain", 0, 2, page="Film"),
    # Play
    P("empuje", "float", 0.0, "Push", 0, 2, page="Play",
      help="Pushes the sand away from Push X/Y (drive them with a gamepad, MIDI or an expression)."),
    P("empuje_x", "float", 0.0, "Push X", -1, 1, page="Play"),
    P("empuje_y", "float", 0.0, "Push Y", -1, 1, page="Play"),
    P("empuje_radio", "float", 0.3, "Push Radius", 0.02, 2, page="Play"),
    P("mapa_empuje", "float", 1.0, "Push Map", 0, 3, page="Play",
      help="Strength of the Push Node's image: its bright parts push the sand away (a webcam with Remove "
           "Background = Mask Only, and your body pushes it)."),
    P("empuje_op", "str", "", "Push Node", page="Play",
      help="Name of an image node whose bright parts push the sand (e.g. webcam1 with Remove Background, Mask Only)."),
    P("audio_op", "str", "", "Audio Node", page="Resonance",
      help="Name of the Audio File In (or any value node) that plays the sand. Empty = the project's first Audio File In."),
    P("deambular", "float", 0.0, "Wander", 0, 1, page="Play",
      help="Gusts, wind and a camera drift by themselves (the same every export)."),
    P("semilla", "float", 0.0, "Seed", 0, 100, page="Play"),
]
for _k, _lab, _dest, _amt in BANDAS:
    _PARAMS += [P(f"r_{_k}", "menu", _dest, f"{_lab} ->", page="Resonance", options=DESTINOS,
                  option_labels=DESTINOS_ETIQ,
                  help=f"Knob that the {_lab.lower()} moves (needs an Audio File In in the project)."),
                P(f"r_{_k}_k", "float", _amt, f"{_lab} Amount", -1, 1, page="Resonance",
                  help="How far it moves the knob, as a share of the knob's range (negative = down).")]
_PARAMS.append(P("reiniciar", "button", None, "Restart", page="Play", help="Every grain back to its pixel."))


@register
class ArenaFX(FXBase):
    TYPE, LABEL = "fx.arena", "Sand"
    BASE = "sand"
    ORDER = 615
    PAGINAS_RACK = True        # the rack shows one page of knobs at a time, with tabs, like the right panel
    HELP = ("Turns the image into 3D sand: a lit point cloud built from a depth map (brightness by default). Blow "
            "breaks it into grains, Smoke / Flow / Wind carry them, Linger is how long they stay before flying "
            "home, inside an invisible Room (cube, sphere, cylinder, pyramid, diamond). Key light with real "
            "shadows on the relief, embers, glow and film. Push with a point or an image (your body through a "
            "webcam mask); put an Audio File In in the project and the kick, snare and hats play it (Resonance "
            "page). Hold A..L for colored light. Black Cut turns a subject on black into sand without its "
            "background.")
    PARAMS = _PARAMS

    def __init__(self, *a):
        super().__init__(*a)
        self._est = None
        self._fbos = None
        self._tam = None
        self._t = None
        self._t_sim = 0.0
        self._reset = True
        self._quieto = False
        self._activo_hasta = -1.0
        self._prof = Profundidad(self, pre="_ar")
        self._prog = None
        self._vao = None
        self._mod = {}
        self._color_luz = np.zeros(3)
        self._color_k = 0.0

    # ------------------------------------------------------------------ parameters with Resonance / Wander
    def q(self, key):
        v = self.p(key)
        m = self._mod.get(key)
        if m:
            s = self.pspec(key)
            v = min(max(float(v) + m * (s.hi - s.lo), s.lo), s.hi)
        return float(v)

    def _nodo(self, clave, tipo):
        """The node named in a 'str' parameter (cooked this frame), or None."""
        nombre = str(self.p(clave) or "").strip()
        n = self.graph.find(nombre) if nombre else None
        if n is None or n is self or n.OUT != tipo:
            return None
        self.graph.cook(n)
        return n

    def _imagen(self, clave):
        n = self._nodo(clave, TOP)
        return n.output_tex() if n is not None else None

    def senales(self):
        """kick, snare, hat, low, mid, high from the Audio Node (empty = the first Audio File In), or None."""
        src = self._nodo("audio_op", VAL)
        if src is None and not str(self.p("audio_op") or "").strip():
            src = next((n for n in self.graph.nodes.values() if n.TYPE == "val.audio_archivo"), None)
            if src is not None:
                self.graph.cook(src)
        if src is None:
            return None
        ch = list(src.channels())
        if not ch:
            return None
        d = dict(zip(src.channel_names(), ch))
        c0 = float(ch[0])
        g = lambda *ks: float(next((d[k] for k in ks if k in d), c0))
        return {"kick": g("kick", "beat"), "snare": g("snare", "mid"), "hat": g("hat", "treble"),
                "low": g("bass", "low"), "mid": g("mid"), "high": g("treble", "high")}

    def _modulaciones(self, t):
        self._mod = {}
        s = self.senales()
        if s is not None:
            for k, _, _, _ in BANDAS:
                dest = self.p(f"r_{k}")
                amt = float(self.p(f"r_{k}_k"))
                if dest != "ninguno" and amt:
                    self._mod[dest] = self._mod.get(dest, 0.0) + amt * s[k]
        w = float(self.p("deambular"))
        if w > 0:
            sem = float(self.p("semilla"))
            gusto = max(0.0, _onda(t * 0.8, sem + 1.0)) ** 2
            self._mod["soplo"] = self._mod.get("soplo", 0.0) + w * 0.55 * gusto
            self._mod["viento"] = self._mod.get("viento", 0.0) + w * 0.12 * (0.5 + 0.5 * _onda(t, sem + 5.0))
            self._mod["orbita"] = self._mod.get("orbita", 0.0) + w * 0.08 * _onda(t * 0.5, sem + 9.0)
            self._mod["humo"] = self._mod.get("humo", 0.0) + w * 0.1 * (0.5 + 0.5 * _onda(t * 0.7, sem + 3.0))
            self._mod["_viento_dir"] = w * 60.0 * _onda(t * 0.3, sem + 7.0)

    def _luz_teclas(self, dt):
        """Colour Keys: A..L held = colored light, eased in fast and out slowly."""
        g = self.graph
        hues = [i / float(len(TECLAS_COLOR)) * 0.85 for i, k in enumerate(TECLAS_COLOR)
                if self.p("teclas_color") and k in g.keys]
        if hues:
            obj = np.mean([colorsys.hsv_to_rgb(h, 0.85, 1.0) for h in hues], axis=0)
            self._color_luz = obj if self._color_k < 0.02 else self._color_luz + (obj - self._color_luz) * min(1.0, dt * 12)
            self._color_k += (1.0 - self._color_k) * (1.0 - math.exp(-dt / 0.08))
        else:
            self._color_k *= math.exp(-dt / 0.6)
        return self._color_luz, self._color_k

    # ------------------------------------------------------------------ buffers
    def _buf(self, attr, size, dtype):
        tex = getattr(self, attr, None)
        nuevo = tex is None or tex.size != tuple(size) or tex.dtype != dtype
        fbo = self.target(size=size, attr=attr, dtype=dtype)
        if nuevo:
            fbo.clear(0, 0, 0, 0)
        return getattr(self, attr), fbo

    def _estado(self, tam):
        if self._tam == tam:
            return
        ctx = self.ctx
        self.gpu.idle()
        for par in self._est or []:
            for t in par:
                t.release()
        for fb in self._fbos or []:
            fb.release()
        self._est, self._fbos = [], []
        for _ in range(2):
            par = [ctx.texture(tam, 4, dtype="f4") for _ in range(2)]
            for t in par:
                t.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self._est.append(par)
            fb = ctx.framebuffer(par)
            fb.clear(0, 0, 0, 0)
            self._fbos.append(fb)
        self._tam = tam
        self._reset = True

    def _render(self, size):
        tex = getattr(self, "_ren", None)
        if tex is None or tex.size != tuple(size):
            self.gpu.idle()
            if tex is not None:
                tex.release()
                self._ren_fbo.release()
                self._ren_prof.release()
            self._ren = self.ctx.texture(size, 4, dtype="f2")
            self._ren_prof = self.ctx.depth_renderbuffer(size)
            self._ren_fbo = self.ctx.framebuffer([self._ren], self._ren_prof)
        return self._ren, self._ren_fbo

    def on_button(self, name):
        if name == "reiniciar":
            self._reset = True

    # ------------------------------------------------------------------ cook
    def controles(self):
        """Menus, toggles and colors in the rack (the rack shows the current page's)."""
        return [p for p in self.PARAMS if p.kind in ("menu", "bool", "rgb") and p.name != "activo"
                and p.page != "Common"]

    def procesar(self):
        src = self.input_tex(0)
        if src is None:
            return
        g, gpu, ctx = self.graph, self.gpu, self.ctx
        fbo = self.target()
        w, h = fbo.size
        oa = w / float(h)
        ia = src.width / float(max(1, src.height))
        escala = 1.0 if ia <= oa else oa / ia            # the picture fits inside the frame
        t = float(g.t)
        dt_real = min(max(float(getattr(g, "dt", 1 / 30.0) or 1 / 30.0), 1e-3), 1 / 20.0)
        self._modulaciones(t)
        ritmo = max(0.0, self.q("ritmo"))

        n = int(self.p("exportar")) if g.offline else int(self.p("cantidad"))
        n = max(1000, min(n, 6000000))
        pw = max(8, int(round(math.sqrt(n * ia))))
        ph = max(8, int(round(n / float(pw))))
        self._estado((pw, ph))
        total = pw * ph

        # height and field at half the picture's fitted size
        fw = max(8, int(round(h * escala * ia / 2)))
        fh = max(8, int(round(h * escala / 2)))
        fuente = self.p("fuente_prof")
        alt_src, err = None, None
        if fuente == "entrada":
            alt_src = self._imagen("prof_op")
            if alt_src is None:
                err = "Depth From = Depth Node: type the name of a depth-map node in Depth Node"
        elif fuente in ("rapido", "calidad"):
            alt_src = self._prof.mapa(src, (fw, fh), fuente, 0.3)
            err = self.error
        h0, h0_fbo = self._buf("_ar_h0", (fw, fh), "f2")
        gpu.run(gpu.program(ALTURA_SRC), h0_fbo, [src, alt_src],
                {"uFuente": 1.0 if alt_src is not None else 0.0, "uInvertir": 1.0 if self.p("invertir") else 0.0})
        cuarto = (max(4, fw // 4), max(4, fh // 4))
        ba, ba_fbo = self._buf("_ar_ba", cuarto, "f2")
        bb, bb_fbo = self._buf("_ar_bb", cuarto, "f2")
        blur = gpu.program(DESENFOQUE_SRC)
        gpu.run(blur, ba_fbo, [h0], {"uDir": (1.5, 0.0)})
        gpu.run(blur, bb_fbo, [ba], {"uDir": (0.0, 1.5)})
        gpu.run(blur, ba_fbo, [bb], {"uDir": (3.0, 0.0)})
        gpu.run(blur, bb_fbo, [ba], {"uDir": (0.0, 3.0)})
        suave = float(self.p("suave"))
        campo, campo_fbo = self._buf("_ar_campo", (fw, fh), "f2")
        gpu.run(gpu.program(CAMPO_SRC), campo_fbo, [h0, bb, src],
                {"uSuave": min(1.0, suave * 1.1), "uCorte": float(self.p("corte"))})
        self.error = err

        # room
        sala_i = SALAS.index(self.p("sala"))
        st = max(0.05, self.q("sala_tam"))
        # the room is sized on the picture (as it sits in the frame): 1 = just around it
        sala_tam = (st * float(self.p("sala_ancho")) * ia * escala, st * float(self.p("sala_alto")) * escala,
                    st * float(self.p("sala_fondo")))
        prof = self.q("profundidad")
        aprieta = False
        if sala_i > 0:
            esq = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], "f4")
            esq *= np.array([ia * escala, escala, max(0.05, prof) * escala], "f4")
            aprieta = bool((_sd_sala(sala_i, esq / np.array(sala_tam, "f4")) > 0.0).any())

        # Push
        empuje = self.q("empuje")
        mapa = self._imagen("empuje_op")
        fuerza_mapa = float(self.p("mapa_empuje")) if mapa is not None else 0.0
        soplo = self.q("soplo")
        demora = float(self.p("demora"))

        # simulation clock (Pace), only when the timeline moves; restart on a jump back
        if self._t is not None and t < self._t - 1e-6:
            self._reset = True
        corre = self._t is None or t != self._t or self._reset
        dt = dt_real if self._t is None else min(max(t - self._t, 0.0), 1 / 20.0)
        if self._reset:
            self._t_sim = t * ritmo
        elif corre:
            self._t_sim += dt * ritmo
        self._t = t
        activo = soplo > 0 or empuje > 0 or fuerza_mapa > 0 or aprieta
        if activo:
            self._activo_hasta = t + demora / max(ritmo, 0.05) + 6.0
        quieto = not activo and t > self._activo_hasta and not self._reset
        if quieto:
            corre = False
            self._quieto = True
        elif self._quieto:
            self._quieto = False
            self._reset = corre = True
        sem = float(self.p("semilla"))
        comunes = {"uTam": (float(pw), float(ph)), "uAspecto": ia, "uEscala": escala, "uProf": prof,
                   "uDetalle": float(self.p("detalle")), "uSala": sala_i, "uSalaTam": sala_tam}
        if corre:
            vdir = math.radians(float(self.p("viento_dir")) + self._mod.get("_viento_dir", 0.0))
            prog = gpu.program(SIM_SRC)
            (mapa or gpu.black).use(3)
            previo = self._est[0]
            gpu.run(prog, self._fbos[1], [previo[0], previo[1], campo], dict(comunes, **{
                "uMapaEmpuje": 3, "uHayMapa": 1.0 if mapa is not None else 0.0, "uFuerzaMapa": fuerza_mapa,
                "uDt": dt * ritmo, "uT": self._t_sim, "uReset": 1.0 if self._reset else 0.0,
                "uSoplo": soplo, "uCiclo": self._t_sim * 0.025 + sem * 0.137, "uDemora": demora,
                "uHumo": self.q("humo"), "uFlujo": self.q("flujo"), "uViento": self.q("viento"),
                "uVientoDir": (math.cos(vdir), math.sin(vdir)), "uGravedad": float(self.p("gravedad")),
                "uRegreso": float(self.p("regreso")), "uRebote": float(self.p("rebote")),
                "uEmpuje": empuje, "uEmpujeR": float(self.p("empuje_radio")),
                "uEmpujePos": (float(self.p("empuje_x")) * oa, float(self.p("empuje_y")))}))
            self._est.reverse()
            self._fbos.reverse()
            self._reset = False
        pos, vel = self._est[0]

        # camera
        zoom = max(0.05, float(self.p("zoom")))
        dist = 2.4142 / zoom
        bal = float(self.p("balanceo"))
        orb = self.q("orbita")
        yaw = math.radians(orb + bal * 14.0 * math.sin(t * 0.37))
        pitch = math.radians(float(self.p("inclinar")) + bal * 6.0 * math.sin(t * 0.23 + 1.3))
        ojo = (dist * math.sin(yaw) * math.cos(pitch), dist * math.sin(pitch), dist * math.cos(yaw) * math.cos(pitch))
        mvp = perspective(45.0, oa, 0.05, 60.0) @ look_at(ojo, (0, 0, 0))

        # lights (the key light turns with the camera's yaw, so the relief stays lit the same way)
        az, el = math.radians(float(self.p("luz_angulo"))), math.radians(float(self.p("luz_altura")))
        L = np.array([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)])
        cl, kl = self._luz_teclas(dt_real)
        luz_col = np.array(self.p("luz_color")[:3], "f4") * (1 - kl) + cl * 1.4 * kl
        cont_col = np.array(self.p("contra_color")[:3], "f4") * (1 - kl * 0.6) + cl * 1.2 * kl * 0.6

        # grain size in grid cells; additive energy follows the coverage
        celda = h * escala / float(ph)
        tam_punto = max(0.2, self.q("tamano")) * celda
        solido = float(self.p("solido"))
        duro = solido >= 0.5
        if duro:
            tam_punto = max(tam_punto, 2.2 * h / 1080.0, 2.0)   # small opaque discs leave holes: at least ~2 px
        px = max(tam_punto, 1.0)
        cobertura = total * 0.785 * px * px / float(w * h)
        energia = 1.0 if duro else min(max(0.9 / max(cobertura * 0.4, 1e-3), 0.05), 1.6) * (0.5 + solido)

        if self._prog is None:
            self._prog = ctx.program(vertex_shader=DIBUJO_VS, fragment_shader=DIBUJO_FS)
            self._vao = ctx.vertex_array(self._prog, [])
        pr = self._prog
        ren, ren_fbo = self._render((w, h))
        ren_fbo.use()
        ren_fbo.clear(0, 0, 0, 0, depth=1.0)
        for i, (nombre, tex) in enumerate((("uPos", pos), ("uVel", vel), ("uCampo", campo), ("uImg", src),
                                           ("uSuaveH", bb))):
            tex.use(i)
            if nombre in pr:
                pr[nombre].value = i
        brasas = max(0.0, self.q("brasas"))
        u = dict(comunes, uOjo=ojo, uL=tuple(L), uLuzCol=tuple(luz_col), uLuz=self.q("luz"),
                 uRelleno=tuple(self.p("relleno_color")[:3]), uRellenoK=float(self.p("relleno")),
                 uContra=tuple(cont_col), uContraK=float(self.p("contra")), uSombras=float(self.p("sombras")),
                 uDestello=self.q("destello"), uTamPunto=tam_punto, uDist=dist, uVaria=float(self.p("varia")),
                 uColor=float(self.p("color")), uEnergia=energia, uDirecto=1.0 if quieto else 0.0,
                 uTodo=1.0 if aprieta else 0.0, uSuaveN=suave, uT=t, uDuro=1.0 if duro else 0.0,
                 uBrasaCol=tuple(self.p("brasa_color")[:3]), uBrasaTam=float(self.p("brasa_tam")) * h / 1080.0,
                 uBrasaBrillo=self.q("brasa_brillo"), uBrasaParpadeo=float(self.p("brasa_parpadeo")),
                 uBrasaPaso=1.0 / max(brasas, 1e-6))
        for k, v in u.items():
            if k in pr:
                pr[k].value = v
        pr["uMVP"].write(mat_bytes(mvp))
        ctx.disable(moderngl.CULL_FACE)
        ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        if duro:
            ctx.enable(moderngl.DEPTH_TEST)
            ctx.disable(moderngl.BLEND)
        else:
            ctx.disable(moderngl.DEPTH_TEST)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.ONE, moderngl.ONE
        pr["uModo"].value = 0.0
        self._vao.render(moderngl.POINTS, vertices=total)
        ne = int(total * brasas)
        if ne > 0 and self.q("brasa_brillo") > 0:
            # embers on top: additive, hidden behind the solid body (depth test, no depth write)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.ONE, moderngl.ONE
            if duro:
                ctx.depth_mask = False
            pr["uModo"].value = 1.0
            self._vao.render(moderngl.POINTS, vertices=ne)
            ctx.depth_mask = True
        ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # glow (two sizes, quarter and eighth resolution) and film
        glow = self.q("glow")
        g1 = g2 = gpu.black
        if glow > 0:
            q4 = (max(1, w // 4), max(1, h // 4))
            q8 = (max(1, w // 8), max(1, h // 8))
            a4, a4f = self._buf("_ar_ga", q4, "f2")
            b4, b4f = self._buf("_ar_gb", q4, "f2")
            a8, a8f = self._buf("_ar_gc", q8, "f2")
            b8, b8f = self._buf("_ar_gd", q8, "f2")
            gpu.run(blur, a4f, [ren], {"uDir": (2.0, 0.0)})
            gpu.run(blur, b4f, [a4], {"uDir": (0.0, 2.0)})
            gpu.run(blur, a8f, [b4], {"uDir": (3.0, 0.0)})
            gpu.run(blur, b8f, [a8], {"uDir": (0.0, 3.0)})
            g1, g2 = b4, b8
        gpu.run(gpu.program(SALIDA_SRC), fbo, [ren, g1, g2], {
            "uGlow": glow, "uExpo": self.q("exposicion"), "uContraste": float(self.p("contraste")),
            "uSat": float(self.p("saturacion")), "uVineta": float(self.p("vineta")),
            "uGrano": float(self.p("grano")), "uAberr": float(self.p("aberracion")),
            "uCuadro": float(int(t * 60.0) % 997)})
