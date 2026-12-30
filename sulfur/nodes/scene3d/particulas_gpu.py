"""SULFUR - geo.particulas_gpu: TouchDesigner's particlesGpu (Palette) as one node.

Same simulation as the palette's compute shader (glslmulti1_compute), done as a GPU ping-pong of four
RGBA32F textures (one texel per particle):
  pos  = xyz position, a = alive (1) / dead (0)
  vel  = xyz velocity, a = life left (seconds)
  dat  = max life, size, spin angle, -
  col  = color (rgb, a)
Forces in TD's order: External, Wind (adds up to the wind's own speed, like TD), Turbulence (Brian Sharpe's
SimplexPerlin3D_Deriv, the palette's perlin3DSlope), then max velocity, bounds, Drag, move, age.
Births: like TD's atomic counter. 'Per Frame' births about Birth particles per 1/60 s (TD's frame; scaled by
real time, so a slow frame or a 30 fps export keeps the same density) among the dead slots, using the alive count
read from the position texture's last mip level; 'Total' keeps every slot alive.

Drawing (inside a Render, with any Camera): one billboard per particle facing the camera, sized in world
units like TD's instanced rectangle, with an antialiased circle (or soft dot / square / your sprite), so it
stays sharp at 4K: render at 4K and the dots are drawn at 4K, nothing is upscaled.

Noise: Wombat by Brian Sharpe (https://github.com/BrianSharpe/Wombat), free to use with credit.
"""
import math

import moderngl
import numpy as np

from ...engine.core import PRT, TOP, Node, P, register
from ...engine.gpu import VERT_QUAD, mat_bytes

WOMBAT = """
// SimplexPerlin3D_Deriv - Wombat by Brian Sharpe (https://github.com/BrianSharpe/Wombat), free to use with credit.
vec4 SimplexPerlin3D_Deriv(vec3 P, float seed){
 const float SKEWFACTOR = 1.0/3.0; const float UNSKEWFACTOR = 1.0/6.0;
 const float SIMPLEX_CORNER_POS = 0.5; const float SIMPLEX_TETRAHEDRON_HEIGHT = 0.70710678118654752440084436210485;
 P *= SIMPLEX_TETRAHEDRON_HEIGHT;
 vec3 Pi = floor(P + dot(P, vec3(SKEWFACTOR)));
 vec3 x0 = P - Pi + dot(Pi, vec3(UNSKEWFACTOR));
 vec3 g = step(x0.yzx, x0.xyz); vec3 l = 1.0 - g;
 vec3 Pi_1 = min(g.xyz, l.zxy); vec3 Pi_2 = max(g.xyz, l.zxy);
 vec3 x1 = x0 - Pi_1 + UNSKEWFACTOR; vec3 x2 = x0 - Pi_2 + SKEWFACTOR; vec3 x3 = x0 - SIMPLEX_CORNER_POS;
 vec4 v1234_x = vec4(x0.x, x1.x, x2.x, x3.x); vec4 v1234_y = vec4(x0.y, x1.y, x2.y, x3.y);
 vec4 v1234_z = vec4(x0.z, x1.z, x2.z, x3.z);
 Pi.xyz = Pi.xyz - floor(Pi.xyz*(1.0/69.0))*69.0;
 vec3 Pi_inc1 = step(Pi, vec3(69.0 - 1.5))*(Pi + 1.0);
 vec4 Pt = vec4(Pi.xy, Pi_inc1.xy) + vec2(50.0, 161.0).xyxy; Pt *= Pt;
 vec4 V1xy_V2xy = mix(Pt.xyxy, Pt.zwzw, vec4(Pi_1.xy, Pi_2.xy));
 Pt = vec4(Pt.x, V1xy_V2xy.xz, Pt.z)*vec4(Pt.y, V1xy_V2xy.yw, Pt.w);
 vec3 SOMELARGEFLOATS = vec3(635.298681 + seed, 682.357502, 668.926525);
 const vec3 ZINC = vec3(48.500388, 65.294118, 63.934599);
 vec3 lowz_mods = vec3(1.0/(SOMELARGEFLOATS.xyz + Pi.zzz*ZINC.xyz));
 vec3 highz_mods = vec3(1.0/(SOMELARGEFLOATS.xyz + Pi_inc1.zzz*ZINC.xyz));
 Pi_1 = (Pi_1.z < 0.5) ? lowz_mods : highz_mods; Pi_2 = (Pi_2.z < 0.5) ? lowz_mods : highz_mods;
 vec4 hash_0 = fract(Pt*vec4(lowz_mods.x, Pi_1.x, Pi_2.x, highz_mods.x)) - 0.49999;
 vec4 hash_1 = fract(Pt*vec4(lowz_mods.y, Pi_1.y, Pi_2.y, highz_mods.y)) - 0.49999;
 vec4 hash_2 = fract(Pt*vec4(lowz_mods.z, Pi_1.z, Pi_2.z, highz_mods.z)) - 0.49999;
 vec4 norm = inversesqrt(hash_0*hash_0 + hash_1*hash_1 + hash_2*hash_2);
 hash_0 *= norm; hash_1 *= norm; hash_2 *= norm;
 vec4 grad_results = hash_0*v1234_x + hash_1*v1234_y + hash_2*v1234_z;
 vec4 m = v1234_x*v1234_x + v1234_y*v1234_y + v1234_z*v1234_z;
 m = max(0.5 - m, 0.0); vec4 m2 = m*m; vec4 m3 = m*m2;
 vec4 temp = -6.0*m2*grad_results;
 float xderiv = dot(temp, v1234_x) + dot(m3, hash_0);
 float yderiv = dot(temp, v1234_y) + dot(m3, hash_1);
 float zderiv = dot(temp, v1234_z) + dot(m3, hash_2);
 const float FINAL_NORMALIZATION = 37.837227241611314102871574478976;
 return vec4(dot(m3, grad_results), xderiv, yderiv, zderiv)*FINAL_NORMALIZATION;
}
"""

SIM_FS = """#version 330
in vec3 vUV;
uniform sampler2D uPos, uVel, uDat, uCol, uFuente, uFlujo;
uniform int uTieneFlujo, uLookupModo, uTangente;
uniform float uLookupFuerza, uRadial, uLookupTam, uSujetar;
uniform int uLado, uMax, uNivel, uTotal, uReset, uTieneFuente, uForma, uOrient, uTipoVida, uTipoTam, uTipoColor, uHit;
uniform float uDt, uT, uTSim, uNacer, uSem, uCuadro, uLifeA, uLifeB, uLifeMaxA, uLifeMaxB, uTamMin, uTamMax;
uniform float uWindMag, uWindVar, uTurbMag, uTurbPer, uTurbSem, uDrag, uVmax, uFadeOut, uRotVel, uExtMag;
uniform vec3 uCentro, uTamForma, uRadio, uPA, uPB, uVel0, uExt, uWind, uTurbAmp, uTurbTr, uLimPos, uLimNeg;
uniform vec4 uColor1, uColor2;
layout(location = 0) out vec4 oPos;
layout(location = 1) out vec4 oVel;
layout(location = 2) out vec4 oDat;
layout(location = 3) out vec4 oCol;
""" + WOMBAT + """
uint pcg(uint v){ uint s = v*747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s)*277803737u;
 return (w >> 22u) ^ w; }
float rnd(uint i, uint k){ return float(pcg(i ^ pcg(k + uint(uSem)*7919u)))/4294967295.0; }
vec3 enPlano(float a, float b){          // a point (a, b) of the rectangle/circle in the chosen plane
 if(uOrient == 1) return vec3(0.0, a, b);   // yz
 if(uOrient == 2) return vec3(b, 0.0, a);   // zx
 return vec3(a, b, 0.0);                    // xy
}
void main(){
 ivec2 xy = ivec2(gl_FragCoord.xy);
 int idx = xy.y*uLado + xy.x;
 vec4 P = texelFetch(uPos, xy, 0), V = texelFetch(uVel, xy, 0), D = texelFetch(uDat, xy, 0), C = texelFetch(uCol, xy, 0);
 if(uReset == 1 || idx >= uMax){ oPos = vec4(0.0); oVel = vec4(0.0); oDat = vec4(0.0); oCol = vec4(0.0); return; }
 vec3 pos = P.xyz, vel = V.xyz; float life = V.w; bool vivo = P.a > 0.5;
 if(vivo && uDt > 0.0){
   vec3 f = vec3(0.0);
   vec3 lk = pos; lk.z += uT*0.1;
   vec3 fe = uExt*uExtMag;                                              // External (gravity-like)
   f += fe;
   vec3 fw = uWind*uWindMag;                                            // Wind, with its variance
   fw += SimplexPerlin3D_Deriv(lk, 9.021).yzw*fw*uWindVar;
   bvec3 mismo = greaterThan(vel*fw, vec3(0.0));                        // TD: wind only pushes up to its speed
   bvec3 lim = lessThan(abs(vel)*vec3(mismo), abs(fw));
   f += fw*vec3(lim);
   vec3 lt = pos/uTurbPer + uTurbTr;                                    // Turbulence
   f += SimplexPerlin3D_Deriv(lt, uTurbSem).yzw*uTurbAmp*uTurbMag;
   vec3 rel = pos - uCentro; float rr = length(rel); vec3 nrm0 = rel/max(rr, 1e-5);
   if(uTieneFlujo == 1){                                                // Flow lookup: velocity from a texture
     vec2 luv = uLookupModo == 0
       ? vec2(atan(nrm0.z, nrm0.x)/6.2831853 + 0.5, acos(clamp(nrm0.y, -1.0, 1.0))/3.14159265)
       : rel.xy/uLookupTam + 0.5;
     vec4 lk = texture(uFlujo, luv);
     vec3 fl = (lk.rgb - 0.5)*2.0;
     if(uTangente == 1) fl -= dot(fl, nrm0)*nrm0;                        // slide over the sphere
     fl += nrm0*(lk.g - 0.5)*2.0*uRadial;                               // spray out / sink in
     f += fl*uLookupFuerza;
   }
   if(uSujetar > 0.0) f += -nrm0*(rr - uRadio.x)*uSujetar;             // hold the sphere's shape
   vel += f*uDt;
   if(length(vel) > uVmax) vel = normalize(vel)*uVmax;
   bvec3 lp = greaterThanEqual(pos, uLimPos), ln = lessThanEqual(pos, uLimNeg);
   if(any(lp) || any(ln)){                                              // bounds (Hit Behaviour)
     vec3 nrm = -vec3(lp) + vec3(ln);
     if(uHit == 1) vivo = false;
     else if(uHit == 2) vel = -2.0*dot(vel, nrm)*nrm + vel;
     else if(uHit == 3) vel = vec3(0.0);
     else if(uHit == 4) life = min(uFadeOut, life);
   }
   vel += -uDrag*uDt*vel;
   pos += vel*uDt;
   life -= uDt;
   D.z += uRotVel*uDt;
   if(life < 0.0) vivo = false;
 }
 if(!vivo){
   bool nace = false;
   if(uDt > 0.0){
     if(uTotal == 1) nace = true;
     else {
       float vivos = texelFetch(uPos, ivec2(0), uNivel).a*float(uLado*uLado);   // mean of the last mip level
       float muertos = max(float(uMax) - vivos, 1.0);
       nace = rnd(uint(idx), uint(uCuadro)*3u + 1u) < uNacer/muertos;
     }
   }
   if(nace){
     uint k = uint(uCuadro)*13u;
     float r1 = rnd(uint(idx), k + 2u), r2 = rnd(uint(idx), k + 3u), r3 = rnd(uint(idx), k + 4u);
     float r4 = rnd(uint(idx), k + 5u), r5 = rnd(uint(idx), k + 6u), r6 = rnd(uint(idx), k + 7u);
     vec2 uv = vec2(r1, r2);
     vec3 p;
     if(uForma == 0){                                                   // sphere (volume)
       vec3 d = normalize(vec3(r1, r2, r3)*2.0 - 1.0 + 1e-4); p = d*pow(r4, 1.0/3.0)*uRadio;
       uv = vec2(atan(d.z, d.x)/6.2831853 + 0.5, d.y*0.5 + 0.5);
     } else if(uForma == 1){ p = (vec3(r1, r2, r3) - 0.5)*uTamForma; uv = vec2(r1, r2);               // box
     } else if(uForma == 2){                                            // sphere surface
       float z = r1*2.0 - 1.0, a = r2*6.2831853; p = vec3(sqrt(1.0 - z*z)*cos(a), z, sqrt(1.0 - z*z)*sin(a))*uRadio;
       uv = vec2(r2, r1);
     } else if(uForma == 3){ p = enPlano((r1 - 0.5)*uTamForma.x, (r2 - 0.5)*uTamForma.y);           // rectangle
     } else if(uForma == 4 || uForma == 5){                             // circle / disc
       float a = r1*6.2831853, rr = uForma == 4 ? 1.0 : sqrt(r2);
       p = enPlano(cos(a)*rr*uRadio.x, sin(a)*rr*uRadio.y); uv = vec2(cos(a), sin(a))*rr*0.5 + 0.5;
     } else { p = mix(uPA, uPB, r1); uv = vec2(r1, 0.5); }               // line
     pos = p + uCentro;
     vel = uVel0;
     float ml = uTipoVida == 0 ? mix(uLifeA, uLifeB, r5) : mix(uLifeMaxA, uLifeMaxB, r5);
     life = max(ml, 1e-3);
     float tam = uTipoTam == 0 ? uTamMin : mix(uTamMin, uTamMax, r6);
     vec4 col = uColor1;
     if(uTipoColor == 1) col = mix(uColor1, uColor2, r3);
     else if(uTipoColor == 2 && uTieneFuente == 1) col = texture(uFuente, uv);
     D = vec4(life, tam, 0.0, r4);
     C = col;
     vivo = true;
   }
 }
 if(!vivo){ oPos = vec4(0.0); oVel = vec4(0.0); oDat = vec4(0.0); oCol = vec4(0.0); return; }
 oPos = vec4(pos, 1.0);
 oVel = vec4(vel, life);
 oDat = D;
 oCol = C;
}"""

COMUN_LUZ = """
uniform sampler2D uSombraMapa;
uniform vec3 uCentro, uLx, uLy, uLz;
uniform float uExtSombra;
// light space of the volumetric shadow: x, y across the light, s = depth slice 0..4 (4 = nearest to the light)
vec3 espacioLuz(vec3 p){
 vec3 r = p - uCentro;
 return vec3(dot(r, uLx)/uExtSombra + 0.5, dot(r, uLy)/uExtSombra + 0.5, clamp((dot(r, uLz)/uExtSombra + 0.5)*4.0, 0.0, 4.0));
}
"""

DIBUJO_VS = """#version 330
uniform sampler2D uPos, uVel, uDat, uCol;
uniform mat4 uV, uP;
uniform int uLado, uPuntos;
uniform float uFadeIn, uFadeOut, uAlpha, uAmb, uEstela, uRadio, uAltoPx, uFoco, uDesenfoque, uSombraK;
uniform int uSombra;
uniform vec3 uLuz;
""" + COMUN_LUZ + """
out vec2 vSp; out vec4 vColor; out float vPx;
void main(){
 int i = uPuntos == 1 ? gl_VertexID : gl_InstanceID;
 ivec2 xy = ivec2(i % uLado, i / uLado);
 vec4 p = texelFetch(uPos, xy, 0);
 vPx = 1.0;
 if(p.a < 0.5){ gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 1.0; vSp = vec2(0.0); vColor = vec4(0.0); return; }
 vec4 v = texelFetch(uVel, xy, 0), d = texelFetch(uDat, xy, 0), c = texelFetch(uCol, xy, 0);
 float ml = d.x, gastado = ml - v.w;
 float a = smoothstep(0.0, max(uFadeIn, 1e-4), gastado)*(1.0 - smoothstep(ml - max(uFadeOut, 1e-4), ml, gastado));
 vec4 vp = uV*vec4(p.xyz, 1.0);
 float tam = d.y*0.1;                                   // TD instances a 0.1 x 0.1 rectangle * size
 if(uPuntos == 1){
   // Points (dust): the dot's size in pixels; below 1 px it stays 1 px and its alpha drops by its area, and
   // out of focus it grows and dims the same way: every particle keeps the same amount of light
   float z = max(-vp.z, 1e-3);
   float diam = tam*2.0*uRadio*uP[1][1]*uAltoPx*0.5/z;
   float coc = uDesenfoque*abs(z - uFoco)/z*uAltoPx*0.01;
   float px = max(1.0, sqrt(diam*diam + coc*coc));
   a *= min(1.0, max(diam*diam, 1e-4)/(px*px));
   gl_PointSize = px;
   vPx = px;
   gl_Position = uP*vp;
   vSp = vec2(0.5);
 } else {
   vec2 esq = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) - 0.5;
   float s = sin(d.z), co = cos(d.z);
   vec2 vv = (uV*vec4(v.xyz, 0.0)).xy*uEstela;          // Streak: stretched along the motion on screen
   float lv = length(vv);
   if(lv > 1e-5){ vec2 dx = vv/lv; vec2 dy = vec2(-dx.y, dx.x); vp.xy += dx*esq.x*(tam + lv) + dy*esq.y*tam; }
   else vp.xy += mat2(co, s, -s, co)*esq*tam;
   gl_Position = uP*vp;
   vSp = esq + 0.5;
 }
 vec3 rgb = c.rgb;
 if(uSombra == 1){                                      // Sphere light: lit side bright, far side in shadow
   vec3 n = normalize(p.xyz - uCentro + 1e-6);
   rgb *= uAmb + (1.0 - uAmb)*max(dot(n, normalize(uLuz)), 0.0);
 }
 if(uSombraK > 0.0){                                    // volumetric self-shadow: the dust between it and the light
   vec3 l = espacioLuz(p.xyz);
   vec4 dens = texture(uSombraMapa, l.xy);
   vec4 delante = clamp(vec4(l.z) - vec4(0.0, 1.0, 2.0, 3.0), 0.0, 1.0);   // slices nearer the light than it
   float occ = dot(dens, vec4(1.0) - delante);
   rgb *= exp(-occ*uSombraK);
 }
 vColor = vec4(rgb, c.a*a*uAlpha);
}"""

DIBUJO_FS = """#version 330
in vec2 vSp; in vec4 vColor; in float vPx;
uniform int uTextura, uPuntos; uniform float uRadio; uniform sampler2D uSprite;
out vec4 fragColor;
void main(){
 float m = 1.0;
 vec3 rgb = vColor.rgb;
 if(uPuntos == 1){
   if(vPx > 1.5){ float d = length(gl_PointCoord - 0.5); m = 1.0 - smoothstep(0.5 - 1.0/vPx, 0.5, d); }
 } else {
   float d = length(vSp - 0.5);
   if(uTextura == 0){ float aa = max(fwidth(d), 1e-4); m = 1.0 - smoothstep(uRadio - aa, uRadio + aa, d); }
   else if(uTextura == 1){ float s = uRadio*0.5; m = exp(-d*d/(2.0*s*s))*step(d, 0.5); }
   else if(uTextura == 3){ vec4 t = texture(uSprite, vSp); m = t.a; rgb *= t.a > 1e-4 ? t.rgb/t.a : vec3(0.0); }
 }
 float a = vColor.a*m;
 if(a <= 0.0) discard;
 fragColor = vec4(rgb*a, a);
}"""

SOMBRA_VS = """#version 330
uniform sampler2D uPos, uVel, uDat;
uniform int uLado;
uniform float uFadeIn, uFadeOut, uNorm;
""" + COMUN_LUZ + """
out vec4 vPeso;
void main(){
 int i = gl_VertexID;
 ivec2 xy = ivec2(i % uLado, i / uLado);
 vec4 p = texelFetch(uPos, xy, 0);
 if(p.a < 0.5){ gl_Position = vec4(2.0, 2.0, 2.0, 1.0); vPeso = vec4(0.0); return; }
 vec4 v = texelFetch(uVel, xy, 0), d = texelFetch(uDat, xy, 0);
 float ml = d.x, gastado = ml - v.w;
 float a = smoothstep(0.0, max(uFadeIn, 1e-4), gastado)*(1.0 - smoothstep(ml - max(uFadeOut, 1e-4), ml, gastado));
 vec3 l = espacioLuz(p.xyz);
 gl_Position = vec4(l.xy*2.0 - 1.0, 0.0, 1.0);
 gl_PointSize = 1.0;
 vec4 w = clamp(1.0 - abs(vec4(l.z - 0.5) - vec4(0.0, 1.0, 2.0, 3.0)), 0.0, 1.0);   // split between 2 slices
 vPeso = w*a*uNorm;              // normalized: the same Self Shadow looks the same with 100k or 4M particles
}"""

SOMBRA_FS = """#version 330
in vec4 vPeso; out vec4 fragColor;
void main(){ fragColor = vPeso; }"""

FORMAS = ["esfera", "caja", "esfera_sup", "rectangulo", "circulo", "disco", "linea"]
TEXTURAS = ["circulo", "suave", "cuadrado", "imagen"]


@register
class ParticulasGPU(Node):
    TYPE, LABEL, CAT, OUT = "geo.particulas_gpu", "Particles GPU", "3D", PRT
    BASE = "particlesgpu"
    ORDER = 402
    HELP = ("TouchDesigner's particlesGpu (Palette) as one node: up to millions of particles simulated on the GPU "
            "with Wind, Turbulence, External force, Drag, life and fades, drawn as camera-facing dots. Connect it "
            "to a Render with a Camera. Sizes are in world units like TD, and the dots are antialiased, so a 4K "
            "render or export is sharp, not upscaled. Optional inputs: 'Color source' gives each particle the "
            "color of the image where it is born (Color Type = Source), 'Sprite' replaces the dot (Texture = Image).")
    INPUTS = [("Color source (optional)", TOP), ("Sprite (optional)", TOP), ("Flow lookup (optional)", TOP)]
    PARAMS = [
        # ---- ParticlesGPU page
        P("crear", "menu", "por_cuadro", "Create", options=["por_cuadro", "total"],
          option_labels=["Per Frame", "Total Number"],
          help="Per Frame: about 'Birth' new particles each frame until the system is full. Total Number: every "
               "slot is always alive (dead particles are reborn at once)."),
        P("maximo", "int", 409600, "Max Particles", 1000, 4000000,
          help="How many particles fit (TD's Per Frame mode uses a 640x640 texture = 409,600)."),
        P("nacer", "float", 751.0, "Birth", 0, 20000,
          help="Particles born each frame at 60 fps (TD's rate; Birth x 60 per second at any fps), among the dead ones."),
        P("tipo_vida", "menu", "constante", "Life Type", options=["constante", "aleatoria"],
          option_labels=["Constant", "Random"]),
        P("vida", "float", 10.0, "Life Min", 0.05, 100, help="Seconds a particle lives (± Life Variance)."),
        P("vida_max", "float", 30.0, "Life Max", 0.05, 100, help="With Life Type = Random: up to this many seconds."),
        P("vida_var", "float", 2.0, "Life Variance", 0, 20),
        P("tipo_tam", "menu", "aleatorio", "Size Type", options=["constante", "aleatorio"],
          option_labels=["Constant", "Random"]),
        P("tam_min", "float", 0.05, "Particle Size Min", 0.001, 5,
          help="Like TD: each particle is a 0.1 x 0.1 square (world units) times this size."),
        P("tam_max", "float", 0.2, "Particle Size Max", 0.001, 5),
        P("velocidad", "float", 1.0, "Speed", 0, 4, help="Speeds the whole simulation up or down."),
        P("arrastre", "float", 1.3, "Drag", 0, 5, help="Loss of velocity over time."),
        P("vel_max", "float", 1000.0, "Max Velocity", 0, 1000),
        P("semilla", "float", 2717.0, "Random Seed", 0, 10000),
        P("reiniciar", "button", None, "Reset"),
        # ---- Particle Source page
        P("forma", "menu", "rectangulo", "Shape", options=FORMAS, page="Particle Source",
          option_labels=["Sphere", "Box", "Sphere Surface", "Rectangle", "Circle", "Disc", "Line"]),
        P("orientacion", "menu", "yz", "Orientation", options=["xy", "yz", "zx"], page="Particle Source",
          option_labels=["XY plane", "YZ plane", "ZX plane"], help="Plane of a Rectangle, Circle or Disc."),
        P("centro", "xyz", [0.0, 3.0, 0.0], "Translate", -50, 50, page="Particle Source"),
        P("tam_forma", "xyz", [4.0, 4.0, 4.0], "Shape Size", 0, 50, page="Particle Source",
          help="Size of the Rectangle (first two values) or Box."),
        P("radio", "xyz", [2.0, 2.0, 2.0], "Radius", 0, 50, page="Particle Source",
          help="Radius of the Sphere, Circle or Disc."),
        P("pa", "xyz", [-2.0, 0.0, 0.0], "Line Point A", -50, 50, page="Particle Source"),
        P("pb", "xyz", [2.0, 0.0, 0.0], "Line Point B", -50, 50, page="Particle Source"),
        P("vel_inicial", "xyz", [0.0, 0.0, 0.0], "Initial Velocity", -20, 20, page="Particle Source"),
        # ---- Forces page
        P("externa", "xyz", [0.0, 0.0, 0.0], "External", -10, 10, page="Forces",
          help="A constant push, like gravity (0, -1, 0)."),
        P("externa_mag", "float", 0.8, "External Magnitude", 0, 10, page="Forces"),
        P("viento", "xyz", [0.3, 1.0, 0.0], "Wind", -10, 10, page="Forces",
          help="Pushes particles until they move at the wind's own speed (TD's Wind)."),
        P("viento_mag", "float", 0.757, "Wind Magnitude", 0, 10, page="Forces"),
        P("viento_var", "float", 1.0, "Wind Variance", 0, 5, page="Forces", help="Turbulence inside the wind."),
        P("turb", "xyz", [1.0, 1.0, 1.0], "Turbulence", 0, 10, page="Forces"),
        P("turb_mag", "float", 0.258, "Turbulence Magnitude", 0, 10, page="Forces"),
        P("turb_periodo", "float", 2.11, "Turbulence Period", 0.01, 20, page="Forces",
          help="Size of the turbulence swirls."),
        P("turb_semilla", "float", 0.0, "Turbulence Seed", 0, 100, page="Forces"),
        P("turb_deriva", "xyz", [0.0, 0.2, 0.1], "Turbulence Drift", -5, 5, page="Forces",
          help="How fast the turbulence field moves (per second; the .toe used 0, 0.2, 0.1)."),
        P("lim_pos", "xyz", [2.6, 5.0, 2.0], "Pos Limit Plane", -50, 50, page="Forces"),
        P("lim_neg", "xyz", [-2.0, -5.0, -2.0], "Neg Limit Plane", -50, 50, page="Forces"),
        P("choque", "menu", "nada", "Hit Behaviour", options=["nada", "morir", "rebotar", "pegar", "desvanecer"],
          option_labels=["None", "Die on Contact", "Bounce on Contact", "Stick", "Fade Out"], page="Forces",
          help="What a particle does when it leaves the box between the two limit planes."),
        # ---- Render / Material pages
        P("tipo_color", "menu", "fuente", "Color Type", options=["constante", "aleatorio", "fuente"],
          option_labels=["Constant", "Random", "Source Input"], page="Render",
          help="Source Input: the color of the 'Color source' image where the particle is born (Color 1 if "
               "nothing is connected)."),
        P("color1", "rgb", [1.0, 1.0, 1.0], "Color 1", page="Render"),
        P("color2", "rgb", [0.5, 0.0, 0.276471], "Color 2", page="Render"),
        P("opacidad", "float", 0.321, "Alpha", 0, 1, page="Render", help="Opacity of each dot (the .toe's material)."),
        P("fade_in", "float", 0.452, "Fade In", 0, 5, page="Render"),
        P("fade_out", "float", 1.0, "Fade Out", 0, 5, page="Render"),
        P("textura", "menu", "circulo", "Texture", options=TEXTURAS, page="Material",
          option_labels=["Circle", "Soft Dot", "Square", "Image (Sprite input)"]),
        P("radio_sprite", "float", 0.3, "Dot Radius", 0.01, 0.5, page="Material",
          help="Radius of the circle inside each particle's square (the .toe's Circle TOP: 0.3)."),
        P("giro", "float", 0.5, "Spin", -10, 10, page="Material", help="Turns per second of each dot (radians)."),
        P("mezcla", "menu", "normal", "Blending", options=["normal", "aditiva"], page="Material",
          option_labels=["Over", "Additive"]),
        P("estela", "float", 0.0, "Streak", 0, 2, page="Material",
          help="Stretches each dot along its motion (seconds of movement shown): fibers instead of dots."),
        P("dibujar", "menu", "sprites", "Draw As", options=["sprites", "puntos"], page="Material",
          option_labels=["Sprites (TD)", "Points (dust)"],
          help="Points: each particle is a dot of its real size on screen; smaller than a pixel it stays one pixel "
               "and gets fainter by its area, so millions of them add up like fine dust (and it is much lighter "
               "to draw). Streak and Texture only apply to Sprites."),
        P("desenfoque", "float", 0.0, "Depth Blur", 0, 20, page="Material",
          help="Points only: particles away from Focus Distance grow and dim like an out-of-focus lens "
               "(depth of field). 0 = everything sharp."),
        P("foco", "float", 9.5, "Focus Distance", 0.1, 100, page="Material",
          help="Distance from the camera that stays sharp."),
        P("sombra_vol", "float", 0.0, "Self Shadow", 0, 10, page="Material",
          help="Volumetric shadow: each particle gets darker by the dust between it and the light (Light "
               "Direction), so the inside and the far side of a cloud fall into shade. 0 = off."),
        P("sombra_area", "float", 6.0, "Shadow Area", 0.5, 100, page="Material",
          help="Size (world units) of the box around Translate where the shadow is computed."),
        P("sombra", "menu", "nada", "Shading", options=["nada", "esfera"], option_labels=["None", "Sphere Light"],
          page="Material", help="Sphere Light: particles on the side facing the light are bright and the far side "
          "falls into shadow, like a moon (the normal is the direction from the Translate point)."),
        P("luz", "xyz", [-1.0, 0.5, 0.8], "Light Direction", -1, 1, page="Material", enable_if=("sombra", ["esfera"])),
        P("ambiente", "float", 0.06, "Ambient", 0, 1, page="Material", enable_if=("sombra", ["esfera"]),
          help="Light on the shadow side."),
        # ---- Lookup page (TD POPs' 'lookup texture' motion)
        P("lookup_modo", "menu", "esfera", "Lookup Mapping", options=["esfera", "plano"], page="Lookup",
          option_labels=["Sphere (longitude/latitude)", "XY plane"],
          help="Where each particle reads the 'Flow lookup' image: by its direction from the Translate point "
               "(the image wraps the sphere like a map of the Earth) or by its XY position."),
        P("lookup_fuerza", "float", 2.0, "Lookup Strength", 0, 20, page="Lookup",
          help="How hard the image's colors push: RGB = XYZ velocity (0.5 = still). An animated color Noise "
               "makes ink-like flow."),
        P("tangente", "bool", True, "Along Surface", page="Lookup",
          help="Keeps the push along the sphere's surface, so particles swirl over it instead of leaving it."),
        P("radial", "float", 0.3, "Radial Spray", 0, 5, page="Lookup",
          help="The image's green also pushes particles out of (or into) the sphere: fibers that spray out."),
        P("lookup_tam", "float", 4.0, "Lookup Size", 0.1, 50, page="Lookup",
          help="With XY plane mapping: the area (world units) the image covers."),
        P("sujetar", "float", 0.0, "Hold Shape", 0, 20, page="Lookup",
          help="A spring that pulls particles back to the sphere's Radius, so the ball keeps its shape."),
    ]

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._sim = self._dib = self._vao = None
        self._est = None              # [(pos, vel, dat, col), (pos, vel, dat, col)]
        self._fbos = None
        self._lado = 0
        self._reset = True
        self._tsim = 0.0
        self._cuadro = 0

    def on_button(self, name):
        if name == "reiniciar":
            self._reset = True

    def _gpu(self):
        return self.graph.gpu

    def _texturas(self, lado):
        if self._lado == lado and self._est is not None:
            return
        self.release()
        ctx = self._gpu().ctx
        self._est, self._fbos = [], []
        for _ in range(2):
            ts = [ctx.texture((lado, lado), 4, dtype="f4") for _ in range(4)]
            for t in ts:
                t.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self._est.append(ts)
            self._fbos.append(ctx.framebuffer(ts))
        for fb in self._fbos:
            fb.clear(0, 0, 0, 0)
        self._lado = lado
        self._reset = True

    def cook(self):
        g = self.graph
        gpu = self._gpu()
        ctx = gpu.ctx
        lado = int(math.ceil(math.sqrt(max(1, int(self.p("maximo"))))))
        self._texturas(lado)
        if self._sim is None:
            self._sim = ctx.program(vertex_shader=VERT_QUAD, fragment_shader=SIM_FS)
        vel = max(0.0, float(self.p("velocidad")))
        dt = float(g.dt) * vel
        self._tsim += dt
        self._cuadro += 1
        previo, nuevo = self._est[0], self._est[1]
        previo[0].build_mipmaps()
        niveles = int(math.floor(math.log2(lado)))
        # TD births 'Birth' per frame at its 60 fps: per second that is Birth*60, whatever fps SULFUR or an
        # export runs at, so a 30 fps export has the same density as the .toe
        nacer = float(self.p("nacer")) * max(vel, 1.0) * float(g.dt) * 60.0
        vv, var = float(self.p("vida")), float(self.p("vida_var"))
        vm = float(self.p("vida_max"))
        c1, c2 = self.p("color1"), self.p("color2")
        fuente = self.inp(0)
        ftex = g.tex_de(fuente) if fuente is not None else None
        deriva = np.array(self.p("turb_deriva"), "f4") * self._tsim
        u = {
            "uLado": lado, "uMax": int(self.p("maximo")), "uNivel": niveles, "uTotal": int(self.p("crear") == "total"),
            "uReset": int(self._reset), "uTieneFuente": int(ftex is not None),
            "uForma": FORMAS.index(self.p("forma")), "uOrient": ["xy", "yz", "zx"].index(self.p("orientacion")),
            "uTipoVida": int(self.p("tipo_vida") == "aleatoria"), "uTipoTam": int(self.p("tipo_tam") == "aleatorio"),
            "uTipoColor": ["constante", "aleatorio", "fuente"].index(self.p("tipo_color")),
            "uHit": ["nada", "morir", "rebotar", "pegar", "desvanecer"].index(self.p("choque")),
            "uDt": dt, "uT": float(g.t), "uTSim": self._tsim, "uNacer": nacer, "uSem": float(self.p("semilla")),
            "uCuadro": float(self._cuadro % 1000000), "uLifeA": vv - var, "uLifeB": vv + var,
            "uLifeMaxA": vv - var, "uLifeMaxB": vm + var,
            "uTamMin": float(self.p("tam_min")), "uTamMax": float(self.p("tam_max")),
            "uWindMag": float(self.p("viento_mag")), "uWindVar": float(self.p("viento_var")),
            "uTurbMag": float(self.p("turb_mag")), "uTurbPer": max(1e-3, float(self.p("turb_periodo"))),
            "uTurbSem": float(self.p("turb_semilla")), "uDrag": float(self.p("arrastre")),
            "uVmax": float(self.p("vel_max")), "uFadeOut": float(self.p("fade_out")), "uRotVel": float(self.p("giro")),
            "uExtMag": float(self.p("externa_mag")),
            "uCentro": tuple(self.p("centro")), "uTamForma": tuple(self.p("tam_forma")), "uRadio": tuple(self.p("radio")),
            "uPA": tuple(self.p("pa")), "uPB": tuple(self.p("pb")), "uVel0": tuple(self.p("vel_inicial")),
            "uExt": tuple(self.p("externa")), "uWind": tuple(self.p("viento")), "uTurbAmp": tuple(self.p("turb")),
            "uTurbTr": tuple(float(x) for x in deriva), "uLimPos": tuple(self.p("lim_pos")),
            "uLimNeg": tuple(self.p("lim_neg")),
            "uColor1": (c1[0], c1[1], c1[2], 1.0), "uColor2": (c2[0], c2[1], c2[2], 1.0),
            "uLookupModo": int(self.p("lookup_modo") == "plano"), "uTangente": int(bool(self.p("tangente"))),
            "uLookupFuerza": float(self.p("lookup_fuerza")), "uRadial": float(self.p("radial")),
            "uLookupTam": max(1e-3, float(self.p("lookup_tam"))), "uSujetar": float(self.p("sujetar")),
        }
        flujo = self.inp(2)
        fltex = g.tex_de(flujo) if flujo is not None else None
        u["uTieneFlujo"] = int(fltex is not None)
        pr = self._sim
        for k, v in u.items():
            if k in pr:
                pr[k].value = v
        for i, nombre in enumerate(("uPos", "uVel", "uDat", "uCol")):
            previo[i].use(i)
            if nombre in pr:
                pr[nombre].value = i
        (ftex or gpu.black).use(4)
        if "uFuente" in pr:
            pr["uFuente"].value = 4
        (fltex or gpu.black).use(5)
        if "uFlujo" in pr:
            pr["uFlujo"].value = 5
        fb = self._fbos[1]
        fb.use()
        ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        gpu.quad(pr).render(moderngl.TRIANGLE_STRIP)
        self._est.reverse()
        self._fbos.reverse()
        self._reset = False
        self._pasada_sombra()

    def _base_luz(self):
        lz = np.array(self.p("luz"), "f8")
        lz = lz / max(np.linalg.norm(lz), 1e-6)
        arriba = np.array([0.0, 1.0, 0.0]) if abs(lz[1]) < 0.95 else np.array([1.0, 0.0, 0.0])
        lx = np.cross(arriba, lz)
        lx /= np.linalg.norm(lx)
        ly = np.cross(lz, lx)
        return {"uLx": tuple(lx), "uLy": tuple(ly), "uLz": tuple(lz), "uCentro": tuple(self.p("centro")),
                "uExtSombra": max(1e-3, float(self.p("sombra_area")))}

    def _pasada_sombra(self):
        """Volumetric shadow: from the light, every particle adds its opacity into one of 4 depth slices."""
        if float(self.p("sombra_vol")) <= 0.0:
            return
        gpu = self._gpu()
        ctx = gpu.ctx
        if getattr(self, "_sombra_tex", None) is None:
            self._sombra_tex = ctx.texture((256, 256), 4, dtype="f2")
            self._sombra_fbo = ctx.framebuffer([self._sombra_tex])
            self._sombra_prog = ctx.program(vertex_shader=SOMBRA_VS, fragment_shader=SOMBRA_FS)
            self._sombra_vao = ctx.vertex_array(self._sombra_prog, [])
        pr = self._sombra_prog
        ts = self._est[0]
        for i, nombre in enumerate(("uPos", "uVel", "uDat")):
            ts[i].use(i)
            if nombre in pr:
                pr[nombre].value = i
        n = min(int(self.p("maximo")), self._lado * self._lado)
        u = dict(self._base_luz(), uLado=self._lado, uFadeIn=float(self.p("fade_in")),
                 uFadeOut=float(self.p("fade_out")), uNorm=256.0 * 256.0 / max(n, 1))
        for k, v in u.items():
            if k in pr:
                pr[k].value = v
        self._sombra_fbo.use()
        self._sombra_fbo.clear(0, 0, 0, 0)
        ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        self._sombra_vao.render(moderngl.POINTS, vertices=n)
        ctx.disable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    def draw(self, rc):
        if self._est is None:
            return
        ctx = rc.ctx
        if self._dib is None:
            self._dib = ctx.program(vertex_shader=DIBUJO_VS, fragment_shader=DIBUJO_FS)
            self._vao = ctx.vertex_array(self._dib, [])
        pr = self._dib
        ts = self._est[0]
        for i, nombre in enumerate(("uPos", "uVel", "uDat", "uCol")):
            ts[i].use(i)
            if nombre in pr:
                pr[nombre].value = i
        spr = self.inp(1)
        stex = self.graph.tex_de(spr) if spr is not None else None
        (stex or self.graph.gpu.black).use(4)
        tex_i = TEXTURAS.index(self.p("textura"))
        if tex_i == 3 and stex is None:
            tex_i = 0
        u = {"uSprite": 4, "uLado": self._lado, "uFadeIn": float(self.p("fade_in")),
             "uFadeOut": float(self.p("fade_out")), "uAlpha": float(self.p("opacidad")), "uTextura": tex_i,
             "uRadio": float(self.p("radio_sprite")), "uAmb": float(self.p("ambiente")),
             "uEstela": float(self.p("estela")), "uSombra": int(self.p("sombra") == "esfera"),
             "uLuz": tuple(self.p("luz")), "uPuntos": int(self.p("dibujar") == "puntos"),
             "uAltoPx": float(rc.h), "uFoco": float(self.p("foco")), "uDesenfoque": float(self.p("desenfoque")),
             "uSombraK": float(self.p("sombra_vol")) if getattr(self, "_sombra_tex", None) is not None else 0.0,
             "uSombraMapa": 5}
        u.update(self._base_luz())
        if getattr(self, "_sombra_tex", None) is not None:
            self._sombra_tex.use(5)
        for k, v in u.items():
            if k in pr:
                pr[k].value = v
        pr["uV"].write(mat_bytes(rc.view))
        pr["uP"].write(mat_bytes(rc.proj))
        if self.p("mezcla") == "aditiva":
            ctx.blend_func = moderngl.ONE, moderngl.ONE, moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        else:
            ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        ctx.disable(moderngl.DEPTH_TEST)
        n = min(int(self.p("maximo")), self._lado * self._lado)
        if u["uPuntos"]:
            ctx.enable(moderngl.PROGRAM_POINT_SIZE)
            self._vao.render(moderngl.POINTS, vertices=n)
        else:
            self._vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=n)
        ctx.enable(moderngl.DEPTH_TEST)

    def release(self):
        gpu = self.graph.gpu if self.graph is not None else None
        if gpu is not None:
            gpu.idle()
        for fb in self._fbos or []:
            fb.release()
        for ts in self._est or []:
            for t in ts:
                t.release()
        self._est = self._fbos = None
        self._lado = 0
        for k in ("_vao", "_sim", "_dib", "_sombra_vao", "_sombra_fbo", "_sombra_tex", "_sombra_prog"):
            o = getattr(self, k, None)
            if o is not None:
                o.release()
                setattr(self, k, None)
