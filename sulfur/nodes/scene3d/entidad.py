"""SULFUR - geo.entidad: 'Dust Entity', millions of grains of dust that behave like something alive.

Each grain has a position and a velocity (GPU ping-pong state, one texel per grain) and a "home" on the
current Shape (sphere, the folding smoke sheets of Particle Sheet, a torus, any 3D mesh, any image). Forces:
  - Magnetism: an implicit spring-damper towards home (always stable; low Damping = it overshoots and bounces
    back like a magnet). Each grain's stiffness varies a little, so the shape forms in waves, not all at once.
  - Swirls: a few vortices that travel INSIDE the cloud and drag the dust around them (they come and go).
  - Chaos: divergence-free noise (cross product of two noise gradients) that makes every grain wander.
  - Travel Swirl: grains far from home fly there in spirals, so changing shape looks like a swarm.
  - Explode (trigger): an outward kick, the magnet lets go for 'Hang Time' and then snaps the dust back.
  - Scatter / Magnet Boost: hold-style controls (loosen and drift out / pull together hard).
  - Life: a director on the CPU that, on the project's beat, breathes, beats like a heart and now and then
    decides a gesture (spasm, contraction, swirl burst, twitch). Its random choices are seeded by the beat
    number, so an export repeats exactly what you saw.
Cost: one simulation pass over the grains (a few noise evaluations each) plus the point drawing, like Particle
Sheet. The smoke shape reuses Particle Sheet's surface atlas, computed only while that shape is on.
Lighting and fire are Particle Sheet's; a grain far from home is lit like loose dust instead of a sheet.

Noise: Wombat by Brian Sharpe (https://github.com/BrianSharpe/Wombat), free to use with credit.
"""
import math

import moderngl
import numpy as np

from ...engine.core import GEO, TOP, Node, P, _ruido1d, register
from ...engine.gpu import VERT_QUAD, mat_bytes
from .lamina import DETALLES, LUZ, NORMAL_FS, OCT, SOMBRA_FS, SUPERFICIE_FS, _h
from .particulas_gpu import WOMBAT

ANCHO = 1024          # state textures are ANCHO x ceil(n / ANCHO)
MAX_VORT = 8

RND = """
uint pcg(uint v){ uint s = v*747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s)*277803737u;
 return (w >> 22u) ^ w; }
float rnd(uint i, uint k){ return float(pcg(i ^ pcg(k + uint(uSem)*7919u)))/4294967295.0; }
vec3 rnd3(uint i, uint k){ return vec3(rnd(i, k), rnd(i, k + 1u), rnd(i, k + 2u)); }
vec2 octEncode(vec3 n){
 n /= (abs(n.x) + abs(n.y) + abs(n.z));
 vec2 e = n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx))*vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
 return e*0.5 + 0.5;
}
"""

SIM_FS = """#version 330
in vec3 vUV;
uniform sampler2D uPos, uVel, uSup, uNrm, uMalla, uMallaN, uImg, uAng, uAngN, uHome;
uniform int uAncho, uN, uForma, uCapas, uReset, uNV, uTieneMalla, uTieneImg, uTieneAngel, uSalto;
uniform float uG, uDt, uT, uSem, uRadio, uSep, uEspesor, uEscala, uGiro;
uniform float uK, uC, uCaos, uCaosEsc, uCaosT, uViaje, uVelMax, uImpulso, uDispersar;
uniform float uUmbral, uImgTam, uRelieve, uImgProf, uImgAspecto, uParches, uParcheEsc, uSpray;
uniform vec4 uVort[8], uVortEje[8];
uniform mat4 uAlaM[6];
uniform vec4 uAlaAng[6];
uniform vec3 uRaizOff;
uniform float uRaizRot, uAngelEsc;
layout(location = 0) out vec4 oPos;
layout(location = 1) out vec4 oVel;
layout(location = 2) out vec4 oNrm;
layout(location = 3) out vec4 oHome;
""" + WOMBAT + OCT + RND + """
void hogar(uint i, out vec3 h, out vec3 n, out float vis, out float mask){
 int k = int(i % uint(uCapas));
 float fk = float(k);
 float zz = rnd(i, 1u)*2.0 - 1.0, ang = rnd(i, 2u)*6.2831853;
 vec3 dir = vec3(sqrt(max(1.0 - zz*zz, 0.0))*vec2(cos(ang), sin(ang)), zz);
 float hh = rnd(i, 3u) - 0.5;
 vis = 1.0; mask = -1.0;
 n = dir;
 if(uForma == 1){                                   // smoke sheets (Particle Sheet's atlas)
   vec2 uv = octEncode(dir);
   vec2 at = vec2((fk + clamp(uv.x, 0.5/uG, 1.0 - 0.5/uG))/float(uCapas), clamp(uv.y, 0.5/uG, 1.0 - 0.5/uG));
   vec4 S = texture(uSup, at);
   vec4 NR = texture(uNrm, at);
   n = normalize(NR.xyz);
   h = S.xyz + n*hh*uEspesor;
   mask = NR.w;
 } else if(uForma == 2){                            // torus
   float u = rnd(i, 1u)*6.2831853, v = rnd(i, 2u)*6.2831853;
   float R = uRadio*0.78, r = uRadio*0.3*(1.0 - fk*uSep*1.5);
   n = vec3(cos(v)*cos(u), sin(v), cos(v)*sin(u));
   h = vec3((R + r*cos(v))*cos(u), r*sin(v), (R + r*cos(v))*sin(u)) + n*hh*uEspesor;
   float c = cos(0.45), s = sin(0.45);            // tilted towards the camera
   h.yz = mat2(c, s, -s, c)*h.yz; n.yz = mat2(c, s, -s, c)*n.yz;
 } else if(uForma == 3 && uTieneAngel == 1){       // the winged angel (Blender add-on port), flapping
   ivec2 c = ivec2(int(i % uint(uAncho)), int(i / uint(uAncho)));
   vec4 A = texelFetch(uAng, c, 0);
   vec3 q = A.xyz, nl = texelFetch(uAngN, c, 0).xyz;
   int w = int(A.w + 0.5);
   if(w < 6){
     vec4 an = uAlaAng[w];                           // x: around Z, y: around Y, z: bend, w: wing length
     float th = an.z*max(q.x, 0.0)/an.w;             // bend around local Y, growing along the wing
     float cb = cos(th), sb = sin(th);
     q.xz = vec2(q.x*cb + q.z*sb, -q.x*sb + q.z*cb); nl.xz = vec2(nl.x*cb + nl.z*sb, -nl.x*sb + nl.z*cb);
     float cy = cos(an.y), sy = sin(an.y);
     q.xz = vec2(q.x*cy + q.z*sy, -q.x*sy + q.z*cy); nl.xz = vec2(nl.x*cy + nl.z*sy, -nl.x*sy + nl.z*cy);
     float cz = cos(an.x), sz = sin(an.x);
     q.xy = vec2(q.x*cz - q.y*sz, q.x*sz + q.y*cz); nl.xy = vec2(nl.x*cz - nl.y*sz, nl.x*sz + nl.y*cz);
     q = (uAlaM[w]*vec4(q, 1.0)).xyz;
     nl = mat3(uAlaM[w])*nl;
   }
   float cr = cos(uRaizRot), sr = sin(uRaizRot);      // the body floats and sways
   q.xz = vec2(q.x*cr + q.z*sr, -q.x*sr + q.z*cr); nl.xz = vec2(nl.x*cr + nl.z*sr, -nl.x*sr + nl.z*cr);
   q += uRaizOff;
   n = normalize(vec3(nl.x, nl.z, -nl.y) + 1e-6);    // Blender (Z up) -> SULFUR (Y up)
   if(w >= 6) mask = 1.0;                            // the core glows like the Blender one
   h = vec3(q.x, q.z, -q.y)*uAngelEsc + n*hh*uEspesor*0.3;
 } else if(uForma == 5 && uTieneMalla == 1){        // any 3D mesh (sampled by area on the CPU)
   ivec2 c = ivec2(int(i % uint(uAncho)), int(i / uint(uAncho)));
   n = texelFetch(uMallaN, c, 0).xyz;
   h = texelFetch(uMalla, c, 0).xyz + n*hh*uEspesor*0.5;
 } else if(uForma == 4 && uTieneImg == 1){          // any image: grains land on its bright pixels
   float mejor = -1.0; vec2 buv = vec2(0.5);
   for(int t = 0; t < 10; t++){
     vec2 uv = vec2(rnd(i, 40u + uint(t)*2u), rnd(i, 41u + uint(t)*2u));
     vec4 c = texture(uImg, uv);
     float l = dot(c.rgb, vec3(0.299, 0.587, 0.114));
     if(l > mejor){ mejor = l; buv = uv; }
     if(l > uUmbral) break;
   }
   vis = mejor > uUmbral ? 1.0 : 0.0;
   float esc = uImgTam*2.0*uRadio/max(uImgAspecto, 1.0);
   vec2 xy = (buv - 0.5)*vec2(uImgAspecto, 1.0)*esc;
   n = vec3(0.0, 0.0, 1.0);
   h = vec3(xy, hh*uImgProf*uRadio + mejor*uRelieve*uRadio);
 } else {                                           // nested spheres
   float rk = uRadio*(1.0 - fk*uSep);
   h = dir*rk + n*hh*uEspesor;
 }
 if(uForma != 4 && uForma != 3 && rnd(i, 4u) < uSpray){            // a little loose dust around any shape
   float e = rnd(i, 5u);
   h += n*sign(hh)*e*e*uRadio*0.22 + (rnd3(i, 6u) - 0.5)*e*uRadio*0.12;
 }
 h *= uEscala;
 if(uGiro != 0.0){
   float c = cos(uGiro), s = sin(uGiro);
   h.xz = mat2(c, -s, s, c)*h.xz; n.xz = mat2(c, -s, s, c)*n.xz;
 }
 if(mask < 0.0 || (uForma == 3 && mask < 1.0)){
   float esc = uForma == 3 ? 0.45 : 1.0;
   mask = esc*(uParches > 0.0
        ? smoothstep(0.0, 0.7, SimplexPerlin3D_Deriv(h*uParcheEsc + vec3(0.0, uT*0.35, uT*0.2), 7.0).x)
        : 0.0);
 }
}

void main(){
 ivec2 px = ivec2(gl_FragCoord.xy);
 int idx = px.y*uAncho + px.x;
 if(idx >= uN){ oPos = vec4(0.0); oVel = vec4(0.0); oNrm = vec4(0.0, 0.0, 1.0, 0.0); oHome = vec4(0.0); return; }
 uint i = uint(idx);
 vec3 h, n; float vis, mask;
 hogar(i, h, n, vis, mask);
 oNrm = vec4(n, mask);
 oHome = vec4(h, 1.0);
 if(uReset == 1){                                   // birth: all the dust starts packed at the center
   oPos = vec4((rnd3(i, 11u) - 0.5)*uRadio*0.08, vis);
   oVel = vec4(0.0, 0.0, 0.0, 1.0);
   return;
 }
 vec4 P = texelFetch(uPos, px, 0);
 vec4 V = texelFetch(uVel, px, 0);
 vec3 p = P.xyz, v = V.xyz;
 // grains near their home are carried along when the home moves (flapping wings, folding smoke, spin), so
 // they keep up with any motion; grains flying free (an explosion) are not
 vec4 H0 = texelFetch(uHome, px, 0);
 if(H0.w > 0.5 && uSalto == 0){
   float lleva = clamp(1.6 - length(H0.xyz - p)/uRadio, 0.0, 1.0);
   p += (h - H0.xyz)*lleva;
 }
 vec3 a = vec3(0.0);
 // chaos: divergence-free noise, so the dust swirls instead of clumping
 if(uCaos > 0.0){
   vec3 q = p*uCaosEsc/max(uRadio, 1e-3) + vec3(0.0, uCaosT, uCaosT*0.7);
   vec3 g1 = SimplexPerlin3D_Deriv(q, 21.0).yzw;
   vec3 g2 = SimplexPerlin3D_Deriv(q + vec3(31.4, -17.2, 9.1), 22.0).yzw;
   a += cross(g1, g2)*uCaos*uRadio*0.6;
 }
 // swirls that travel inside the cloud
 for(int j = 0; j < 8; j++){
   if(j >= uNV) break;
   vec3 d = p - uVort[j].xyz;
   vec3 ax = uVortEje[j].xyz;
   float s2 = uVortEje[j].w*uVortEje[j].w;
   float al = dot(d, ax);
   vec3 rv = d - ax*al;
   float r = length(rv);
   float caida = exp(-(r*r + al*al*0.6)/max(s2, 1e-4));
   if(caida < 1e-3) continue;
   vec3 tg = cross(ax, rv)/max(r, 1e-3);
   float S = uVort[j].w*caida;
   a += (tg*4.0 - rv/max(r, 1e-3)*0.9 + ax*0.7)*S*uRadio;
 }
 // far from home: fly there in a spiral, not in a straight line
 vec3 dh = h - p;
 float L = length(dh);
 if(uViaje > 0.0 && L > uRadio*0.05){
   vec3 eje = normalize(rnd3(i, 30u) - 0.5 + vec3(0.0, 0.8, 0.0));
   vec3 tg = cross(dh, eje);
   float lt = length(tg);
   if(lt > 1e-5) a += tg/lt*uViaje*min(L, uRadio*1.5)*uK*0.35;
 }
 // scatter: drift outward while held
 if(uDispersar > 0.0) a += normalize(p + 1e-4)*uDispersar*uRadio*1.2 + (rnd3(i, 50u) - 0.5)*uDispersar*uRadio;
 // explosion kick (one frame)
 if(uImpulso > 0.0){
   vec3 dir = normalize(p + (rnd3(i, 15u) - 0.5)*uRadio*0.6 + 1e-4);
   v += dir*uImpulso*uRadio*(0.25 + 0.75*rnd(i, 18u)) + (rnd3(i, 19u) - 0.5)*uImpulso*uRadio*0.4;
 }
 // magnetism: implicit spring-damper (stable at any stiffness); stiffness varies per grain
 float kk = uK*(0.7 + 0.6*rnd(i, 14u));
 float dt = uDt;
 v = (v + dt*(kk*dh + a))/(1.0 + dt*uC + dt*dt*kk);
 float vl = length(v), vm = uVelMax*uRadio;
 if(vl > vm) v *= vm/vl;
 p += v*dt;
 float vist = P.w + (vis - P.w)*min(1.0, dt*(vis > P.w ? 3.0 : 9.0));   // hidden grains vanish fast, shown ones fade in
 oPos = vec4(p, vist);
 oVel = vec4(v, clamp(L/(uRadio*0.15), 0.0, 1.0));     // w: how loose the grain is (0 = on its sheet)
}"""

SOMBRA_VS = """#version 330
uniform sampler2D uPos;
uniform float uNorm;
uniform int uAncho, uPaso;
""" + LUZ + """
out vec4 vPeso;
void main(){
 int i = gl_VertexID*uPaso;
 vec4 P = texelFetch(uPos, ivec2(i % uAncho, i / uAncho), 0);
 vec3 l = espacioLuz(P.xyz);
 gl_Position = vec4(l.xy*2.0 - 1.0, 0.0, 1.0);
 gl_PointSize = 1.0;
 vPeso = clamp(1.0 - abs(vec4(l.z - 0.5) - vec4(0.0, 1.0, 2.0, 3.0)), 0.0, 1.0)*uNorm*P.w;
}"""

DIBUJO_VS = """#version 330
uniform sampler2D uPos, uVel, uNrmP;
uniform mat4 uV, uP;
uniform int uAncho, uCapas;
uniform float uTam, uAltoPx, uSem;
uniform vec3 uOjo, uAlbedo, uLuzColor, uFuegoColor;
uniform float uLuzInt, uEspec, uRug, uAmb, uSombraK, uCavidad, uTrans;
uniform float uFuego, uParches, uExpo, uRadio, uAditiva, uBrasas, uFuegoCentro;
""" + LUZ + RND + """
out vec3 vColor; out float vPx; out float vA;
float acesS(float x){ return clamp((x*(2.51*x + 0.03))/(x*(2.43*x + 0.59) + 0.14), 0.0, 1.0); }
vec3 tono(vec3 c){ float m = max(c.r, max(c.g, c.b)); return m > 1e-5 ? c*(acesS(m)/m) : c; }
void main(){
 int ii = gl_VertexID;
 uint i = uint(ii);
 ivec2 c = ivec2(ii % uAncho, ii / uAncho);
 vec4 Pp = texelFetch(uPos, c, 0);
 if(Pp.w < 0.02){ gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 1.0; vColor = vec3(0.0); vPx = 1.0; vA = 0.0;
   return; }
 vec4 Vv = texelFetch(uVel, c, 0);
 vec4 NR = texelFetch(uNrmP, c, 0);
 vec3 pos = Pp.xyz;
 vec3 n = normalize(NR.xyz + 1e-6);
 float suelto = Vv.w;
 vec4 vp = uV*vec4(pos, 1.0);
 float z = max(-vp.z, 1e-3);
 float diam = uTam*uP[1][1]*uAltoPx*0.5/z*sqrt(Pp.w);
 float px = max(1.0, diam);
 vA = uAditiva > 0.5 ? min(1.0, diam*diam) : 1.0;
 gl_PointSize = px; vPx = px;
 gl_Position = uP*vp;
 vec3 V = normalize(uOjo - pos);
 if(dot(n, V) < 0.0) n = -n;
 vec3 L = normalize(uLz);
 float ndl = dot(n, L);
 float difHoja = max(ndl, 0.0) + uTrans*max(-ndl, 0.0);
 float difPolvo = 0.35 + 0.4*max(dot(normalize(pos + 1e-5), L), 0.0);    // loose dust: soft, no sheet facing
 float dif = mix(difHoja, difPolvo, suelto);
 vec3 H = normalize(L + V);
 float a2 = max(uRug*uRug, 0.002); a2 *= a2;
 float ndh = max(dot(n, H), 0.0);
 float dd = ndh*ndh*(a2 - 1.0) + 1.0;
 float spec = a2/(3.14159*dd*dd)*(0.04 + 0.96*pow(1.0 - max(dot(H, V), 0.0), 5.0))*max(ndl, 0.0)*uEspec*(1.0 - suelto);
 float sombra = 1.0;
 if(uSombraK > 0.0){
   vec3 l = espacioLuz(pos);
   l.z = clamp(l.z + (rnd(i, 9u) - 0.5)*1.4, 0.0, 4.0);
   vec4 dens = texture(uSombraMapa, l.xy);
   vec4 delante = clamp(vec4(l.z) - vec4(0.0, 1.0, 2.0, 3.0), 0.0, 1.0);
   sombra = exp(-dot(dens, vec4(1.0) - delante)*uSombraK);
 }
 int k = int(i % uint(uCapas));
 float fk = float(k)/max(float(uCapas - 1), 1.0);
 float cav = mix(1.0, 0.55, fk*uCavidad);
 vec3 col = uAlbedo*uLuzColor*uLuzInt*dif*sombra*cav + uLuzColor*uLuzInt*spec*sombra + uAlbedo*uAmb*cav;
 float r = length(pos)/max(uRadio, 1e-3);
 float caida = 1.0/(1.0 + 3.0*r*r);
 float cara = mix(0.45 + 0.55*abs(dot(n, normalize(pos + 1e-5))), 0.8, suelto);
 float mask = NR.w;
 float capa = mix(0.22, 1.0, fk);
 col += uAlbedo*uFuegoColor*uFuego*caida*cara*capa*(0.2 + 0.8*mask)*uFuegoCentro;
 col += uFuegoColor*uFuego*uParches*mask*mask*mask*caida*2.2*mix(0.35, 1.0, fk);
 // fast grains glow like embers
 float rapidez = clamp(length(Vv.xyz)/max(uRadio, 1e-3)*0.25, 0.0, 1.0);
 col += uFuegoColor*uBrasas*rapidez*rapidez*(0.3 + uFuego*0.3)*step(rnd(i, 60u), 0.35);
 vColor = tono(col*uExpo);
}"""

DIBUJO_FS = """#version 330
in vec3 vColor; in float vPx; in float vA;
out vec4 fragColor;
void main(){
 if(vA <= 0.0) discard;
 if(vPx > 1.5){ if(length(gl_PointCoord - 0.5) > 0.5) discard; }
 fragColor = vec4(vColor*vA, vA);
}"""

FORMAS = ["Sphere", "Smoke", "Torus", "Angel", "Image", "Mesh"]


@register
class EntidadPolvo(Node):
    TYPE, LABEL, CAT, OUT = "geo.entidad", "Dust Entity", "3D", GEO
    BASE = "entity"
    ORDER = 404
    HELP = ("Millions of grains of dust that behave like something alive. Every grain is pulled to its place on "
            "the Shape (Sphere, Smoke sheets, Torus, a flapping six-winged Angel, the bright pixels of an Image "
            "or a Mesh from a Geometry) "
            "by Magnetism, while Swirls travel inside the cloud, Chaos makes it wander and Life makes it breathe "
            "and do things on its own on the beat. Explode kicks the dust out and the magnet brings it back. "
            "Shape Keys (1-6 by default) change the shape live: the dust flies there in spirals. "
            "Connect it to a Render with a Camera.")
    INPUTS = [("Mesh", GEO), ("Image", TOP)]
    PARAMS = [
        # ---- Entity
        P("particulas", "int", 1000000, "Particles", 10000, 8000000,
          help="Grains simulated and drawn while you work live (the main GPU cost)."),
        P("particulas_export", "int", 3000000, "Export Particles", 0, 16000000,
          help="Grains used while exporting. Point Size shrinks to keep the same density. 0 = same as Particles. "
               "The simulation restarts when the count changes."),
        P("forma", "int", 1, "Shape", 0, 5,
          help="0 Sphere, 1 Smoke (folding sheets), 2 Torus, 3 Angel (six feathered wings that flap), 4 Image "
               "(input 2: its bright pixels), 5 Mesh (input 1)."),
        P("teclas_forma", "str", "1 2 3 4 5 6", "Shape Keys",
          help="Pressing the n-th key switches to shape n-1. Empty = off."),
        P("radio", "float", 2.0, "Radius", 0.1, 20),
        P("capas", "int", 3, "Layers", 1, 4, help="Nested shells (Sphere, Smoke, Torus)."),
        P("separacion", "float", 0.12, "Layer Gap", 0, 0.3),
        P("espesor", "float", 0.06, "Thickness", 0, 1),
        P("spray", "float", 0.12, "Loose Dust", 0, 1, help="Share of grains floating a little off the shape."),
        P("tam", "float", 0.013, "Point Size", 0.0005, 0.2),
        P("semilla", "float", 0.0, "Seed", 0, 1000),
        P("renacer", "float", 0.0, "Rebirth Trigger", 0, 1,
          help="Above 0.5 all the dust goes back to the center and is born again (e.g. key('r'))."),
        P("repetir", "button", None, "Rebirth"),
        # ---- Life
        P("iman", "float", 1.0, "Magnetism", 0, 5, page="Life", help="How hard the dust is pulled to its shape."),
        P("amortiguar", "float", 0.3, "Damping", 0.02, 3, page="Life",
          help="Low = it overshoots and bounces back like a magnet; high = it settles softly."),
        P("caos", "float", 0.6, "Chaos", 0, 6, page="Life", help="Every grain wanders on its own."),
        P("caos_esc", "float", 1.2, "Chaos Scale", 0.05, 10, page="Life", help="Size of the wandering (higher = finer)."),
        P("caos_vel", "float", 0.25, "Chaos Speed", 0, 5, page="Life"),
        P("remolinos", "float", 1.0, "Swirls", 0, 6, page="Life", help="Strength of the vortices inside the cloud."),
        P("remolino_num", "int", 5, "Swirl Count", 0, MAX_VORT, page="Life"),
        P("remolino_tam", "float", 0.6, "Swirl Size", 0.05, 3, page="Life", help="Relative to the Radius."),
        P("viaje", "float", 0.7, "Travel Swirl", 0, 4, page="Life",
          help="Grains far from home fly there in spirals (shape changes, after an explosion)."),
        P("vida", "float", 0.6, "Life", 0, 1, page="Life",
          help="On the project's beat it breathes, beats like a heart and now and then does something on its "
               "own: a spasm, a contraction, a swirl burst, a twitch. 0 = only what you play."),
        P("giro", "float", 0.0, "Spin", -2, 2, page="Life", help="Turns per second of the shape around the vertical."),
        P("vel_max", "float", 20.0, "Max Speed", 0.5, 80, page="Life", help="In radii per second."),
        # ---- Explode
        P("explotar", "float", 0.0, "Explode Trigger", 0, 1, page="Explode",
          help="Explodes each time this goes above 0.5 (e.g. key('e'))."),
        P("explotar_btn", "button", None, "Explode", page="Explode"),
        P("explosion", "float", 2.5, "Explode Power", 0, 30, page="Explode"),
        P("suspension", "float", 0.45, "Hang Time", 0, 5, page="Explode",
          help="Seconds the dust floats free before the magnet pulls it back."),
        P("regreso", "float", 1.8, "Snap Back", 0, 6, page="Explode",
          help="Extra magnetism right when it comes back (fast and elastic)."),
        P("iman_extra", "float", 0.0, "Magnet Boost", 0, 1, page="Explode",
          help="Hold-style: 1 = pull together hard and fast."),
        P("dispersar", "float", 0.0, "Scatter", 0, 1, page="Explode",
          help="Hold-style: 1 = the magnet lets go and the dust drifts out."),
        # ---- Angel shape
        P("aleteo", "float", 1.0, "Flap", 0, 4, page="Angel",
          help="Strength of the wing beat (1 = the Blender loop). The upper pair leads, the lower ones follow."),
        P("aleteo_vel", "float", 0.5, "Flap Speed", 0, 4, page="Angel",
          help="Wing beats per second (changes smoothly live). Tip: bpm/120 = one beat every two."),
        P("angel_tam", "float", 1.35, "Angel Size", 0.2, 4, page="Angel", help="Wingspan relative to 2 x Radius."),
        P("angel_semilla", "int", 7, "Angel Seed", 0, 99999, page="Angel",
          help="The add-on's seed: 7 is the Blender angel. Other seeds change the feathers."),
        # ---- Smoke shape
        P("turb", "float", 1.0, "Turbulence", 0, 5, page="Smoke"),
        P("frecuencia", "float", 0.42, "Scale", 0.05, 10, page="Smoke"),
        P("velocidad", "float", 0.06, "Speed", 0, 2, page="Smoke"),
        P("plegar", "float", 1.35, "Fold", 0, 5, page="Smoke"),
        P("octavas", "int", 2, "Octaves", 1, 3, page="Smoke"),
        P("detalle", "menu", "384", "Surface Detail", options=DETALLES, page="Smoke",
          help="Only computed while the shape is Smoke."),
        # ---- Image shape
        P("umbral", "float", 0.2, "Threshold", 0, 1, page="Image", help="Pixels brighter than this get dust."),
        P("img_tam", "float", 1.2, "Image Size", 0.1, 5, page="Image", help="Relative to the Radius."),
        P("relieve", "float", 0.25, "Relief", -2, 2, page="Image", help="Bright pixels come forward."),
        P("img_prof", "float", 0.12, "Depth", 0, 2, page="Image"),
        # ---- Light
        P("albedo", "rgb", [0.5, 0.48, 0.47], "Color", page="Light"),
        P("luz", "xyz", [0.25, 1.0, 0.45], "Key Light Direction", -1, 1, page="Light"),
        P("luz_int", "float", 1.6, "Key Light", 0, 10, page="Light"),
        P("luz_color", "rgb", [1.0, 0.96, 0.9], "Key Light Color", page="Light"),
        P("especular", "float", 0.5, "Specular", 0, 5, page="Light"),
        P("rugosidad", "float", 0.32, "Roughness", 0.02, 1, page="Light"),
        P("trans", "float", 0.25, "Translucency", 0, 1, page="Light"),
        P("ambiente", "float", 0.03, "Ambient", 0, 1, page="Light"),
        P("sombra", "float", 1.2, "Self Shadow", 0, 10, page="Light"),
        P("cavidad", "float", 0.8, "Crevices", 0, 2, page="Light"),
        # ---- Fire
        P("fuego_color", "rgb", [1.0, 0.2, 0.035], "Fire Color", page="Fire"),
        P("fuego", "float", 1.8, "Fire", 0, 20, page="Fire"),
        P("parches", "float", 1.2, "Hot Spots", 0, 5, page="Fire"),
        P("parche_esc", "float", 0.75, "Hot Spot Scale", 0.05, 10, page="Fire"),
        P("brasas", "float", 1.0, "Embers", 0, 5, page="Fire", help="Fast grains glow like embers."),
        P("parpadeo", "float", 0.35, "Flicker", 0, 1, page="Fire"),
        P("pulso", "float", 0.8, "Beat Pulse", 0, 5, page="Fire"),
        P("pulso_caida", "float", 5.0, "Pulse Decay", 0.5, 30, page="Fire"),
        P("exposicion", "float", 1.0, "Exposure", 0, 8, page="Fire"),
        P("mezcla", "menu", "opaca", "Blending", options=["opaca", "aditiva"], option_labels=["Opaque", "Additive"],
          page="Fire"),
    ]

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.mesh, self.mesh_version = None, 0
        self._est = None              # (pos[2], vel[2], nrm, fbos[2]) for one capacity
        self._cap = 0
        self._cur = 0
        self._sup = self._nrm_sup = None
        self._malla_tex = None
        self._malla_clave = None
        self._t_previo = None
        self._fase_humo = 0.0
        self._fase_giro = 0.0
        self._caos_t = 0.0
        self._reset = True
        self._previos = {"renacer": 0.0, "explotar": 0.0}
        self._t_explosion = -1e9
        self._impulso = 0.0
        self._beat_previo = None
        self._eventos = []            # Life: (kind, start time, strength)
        self._fino = 0.0              # 0..1, eases in while the shape is thin (angel, image, mesh)
        self._angel_tex = None
        self._angel_clave = None
        self._angel = None            # (rest matrices, pairs, wing lengths, scale)
        self._fase_aleteo = 0.0

    # ------------------------------------------------------------------ helpers
    def _gpu(self):
        return self.graph.gpu

    @staticmethod
    def _poner(pr, u):
        for k, v in u.items():
            if k in pr:
                pr[k].value = v

    def _cuenta(self):
        n_vivo = int(self.p("particulas"))
        n_exp = int(self.p("particulas_export"))
        return n_exp if (self.graph.offline and n_exp > 0) else n_vivo

    def on_button(self, name):
        if name == "repetir":
            self._reset = True
        elif name == "explotar_btn":
            self._explotar_ahora()

    def _explotar_ahora(self):
        self._t_explosion = float(self.graph.t)
        self._impulso = float(self.p("explosion"))

    def _base_luz(self):
        lz = np.array(self.p("luz"), "f8")
        lz /= max(np.linalg.norm(lz), 1e-6)
        arriba = np.array([0.0, 1.0, 0.0]) if abs(lz[1]) < 0.95 else np.array([1.0, 0.0, 0.0])
        lx = np.cross(arriba, lz)
        lx /= np.linalg.norm(lx)
        ly = np.cross(lz, lx)
        r = float(self.p("radio"))
        return {"uLx": tuple(lx), "uLy": tuple(ly), "uLz": tuple(lz), "uExtSombra": r * 3.2 + 1.0}

    # ------------------------------------------------------------------ GPU state
    def _estado(self, n):
        cap = ANCHO * max(1, math.ceil(n / ANCHO))
        if self._est is not None and self._cap == cap:
            return
        self._liberar_estado()
        ctx = self._gpu().ctx
        tam = (ANCHO, cap // ANCHO)
        pos = [ctx.texture(tam, 4, dtype="f4") for _ in range(2)]
        vel = [ctx.texture(tam, 4, dtype="f4") for _ in range(2)]
        nrm = ctx.texture(tam, 4, dtype="f2")
        casa = [ctx.texture(tam, 4, dtype="f4") for _ in range(2)]      # each grain's home last frame
        for t in pos + vel + casa + [nrm]:
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        fbos = [ctx.framebuffer([pos[k], vel[k], nrm, casa[k]]) for k in range(2)]
        self._est = (pos, vel, nrm, fbos)
        self._casa = casa
        self._cap = cap
        self._cur = 0
        self._reset = True
        self._malla_clave = None
        self._angel_clave = None

    def _liberar_estado(self):
        if self._est is None:
            return
        self._gpu().idle()
        pos, vel, nrm, fbos = self._est
        for o in fbos + pos + vel + [nrm] + self._casa:
            o.release()
        self._est = None
        for k in ("_malla_tex", "_angel_tex"):
            if getattr(self, k) is not None:
                for t in getattr(self, k):
                    t.release()
                setattr(self, k, None)

    def _atlas_humo(self):
        """Particle Sheet's folding smoke surface (only while the shape is Smoke)."""
        ctx = self._gpu().ctx
        G = int(self.p("detalle"))
        K = max(1, min(4, int(self.p("capas"))))
        tam = (G * K, G)
        if self._sup is None or self._sup.size != tam:
            if self._sup is not None:
                self._gpu().idle()
                for o in (self._sup_fbo, self._nrm_fbo, self._sup, self._nrm_sup):
                    o.release()
            self._sup = ctx.texture(tam, 4, dtype="f4")
            self._nrm_sup = ctx.texture(tam, 4, dtype="f2")
            for t in (self._sup, self._nrm_sup):
                t.repeat_x = t.repeat_y = False
            self._sup_fbo = ctx.framebuffer([self._sup])
            self._nrm_fbo = ctx.framebuffer([self._nrm_sup])
        if getattr(self, "_p_sup", None) is None:
            self._p_sup = ctx.program(vertex_shader=VERT_QUAD, fragment_shader=SUPERFICIE_FS)
            self._p_nrmsup = ctx.program(vertex_shader=VERT_QUAD, fragment_shader=NORMAL_FS)
        self._poner(self._p_sup, {
            "uCapas": K, "uOctavas": int(self.p("octavas")), "uG": float(G), "uRadio": float(self.p("radio")),
            "uSep": float(self.p("separacion")), "uTurb": float(self.p("turb")),
            "uFrec": float(self.p("frecuencia")), "uT": self._fase_humo, "uPlegar": float(self.p("plegar")),
            "uSem": float(self.p("semilla")), "uAbierto": 1.0, "uExpandir": 0.0, "uAnillo": 0.0,
            "uDesde": (0.0, 0.0, 1.0), "uRemolino": 0.0, "uGiro": 0.0, "uEmbudo": 0.0})
        gpu = self._gpu()
        self._sup_fbo.use()
        gpu.quad(self._p_sup).render(moderngl.TRIANGLE_STRIP)
        self._sup.use(0)
        self._poner(self._p_nrmsup, {"uSup": 0, "uG": float(G), "uT": float(self.graph.t),
                                     "uParcheEsc": float(self.p("parche_esc"))})
        self._nrm_fbo.use()
        gpu.quad(self._p_nrmsup).render(moderngl.TRIANGLE_STRIP)

    def _malla(self):
        """Area-weighted points on the input mesh, one per grain (uploaded only when the mesh changes)."""
        src = self.inp(0)
        m = getattr(src, "mesh", None) if src is not None else None
        if m is None or len(getattr(m, "faces", [])) == 0:
            return False
        try:
            mat = np.asarray(src.matrix(), "f8") if hasattr(src, "matrix") else np.eye(4)
        except Exception:
            mat = np.eye(4)
        clave = (id(src), getattr(src, "mesh_version", 0), self._cap, float(self.p("semilla")),
                 float(self.p("radio")), mat.tobytes())
        if clave == self._malla_clave and self._malla_tex is not None:
            return True
        self._malla_clave = clave
        v = np.asarray(m.vertices, "f8")
        f = np.asarray(m.faces, "i8")
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        cr = np.cross(b - a, c - a)
        area = np.linalg.norm(cr, axis=1)
        nf = cr / np.maximum(area[:, None], 1e-12)
        acum = np.cumsum(area)
        rng = np.random.default_rng(1234 + int(self.p("semilla")))
        n = self._cap
        cara = np.searchsorted(acum, rng.random(n) * acum[-1])
        cara = np.minimum(cara, len(f) - 1)
        r1, r2 = rng.random(n), rng.random(n)
        s = np.sqrt(r1)
        u, w = 1 - s, s * r2
        pts = a[cara] * u[:, None] + b[cara] * (s * (1 - r2))[:, None] + c[cara] * w[:, None]
        nor = nf[cara]
        # the Geometry node's own transform, then fit to the Radius (a Geometry of Size 2 fills the sphere)
        pts = pts @ mat[:3, :3].T + mat[:3, 3]
        nor = nor @ mat[:3, :3].T
        nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-9)
        pts *= float(self.p("radio")) * 1.1
        ctx = self._gpu().ctx
        tam = (ANCHO, n // ANCHO)
        if self._malla_tex is not None:
            self._gpu().idle()
            for t in self._malla_tex:
                t.release()
        datos_p = np.zeros((n, 4), "f4")
        datos_p[:, :3] = pts
        datos_n = np.zeros((n, 4), "f4")
        datos_n[:, :3] = nor
        self._malla_tex = [ctx.texture(tam, 4, datos_p.tobytes(), dtype="f4"),
                           ctx.texture(tam, 4, datos_n.tobytes(), dtype="f4")]
        for t in self._malla_tex:
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        return True

    def _angel_listo(self):
        """Grains on the six wings, in each wing's local frame (built once per count and seed)."""
        from .angel_alas import muestrear
        sem = int(self.p("angel_semilla"))
        clave = (self._cap, sem)
        if clave == self._angel_clave and self._angel_tex is not None:
            return True
        pos, nor, mats, pares, largos = muestrear(self._cap, sem)
        ctx = self._gpu().ctx
        tam = (ANCHO, self._cap // ANCHO)
        if self._angel_tex is not None:
            self._gpu().idle()
            for t in self._angel_tex:
                t.release()
        self._angel_tex = [ctx.texture(tam, 4, pos.tobytes(), dtype="f4"),
                           ctx.texture(tam, 4, nor.tobytes(), dtype="f4")]
        for t in self._angel_tex:
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        # fit: the rest pose's wingspan (Blender X) becomes Angel Size x 2 x Radius
        P = np.concatenate([pos[:, :3], np.ones((len(pos), 1), "f4")], 1)
        w = pos[:, 3].astype(int)
        ancho = 0.0
        for k in range(len(mats)):
            q = P[w == k][:20000] @ mats[k].T
            if len(q):
                ancho = max(ancho, float(np.abs(q[:, 0]).max()))
        self._angel = (mats, pares, largos, 1.0 / max(ancho, 1e-6))
        self._angel_clave = clave
        return True

    def _poner_aleteo(self, pr):
        """The add-on's flapping loop: per wing a rotation around Z and Y and a bend, the upper pair first and
        each lower pair 0.45 rad later and 15% weaker; the body bobs on each beat and sways slowly."""
        mats, pares, largos, ajuste = self._angel
        amp = float(self.p("aleteo"))
        ph0 = self._fase_aleteo
        lento = ph0 / 2.0                          # the add-on loops 2 wing beats per slow sway
        ang = []
        for k, L in zip(pares, largos):
            f = 1.0 - 0.15 * k
            ph = ph0 - 0.45 * k
            ang.append((math.radians(9) * amp * f * math.sin(ph), math.radians(15) * amp * f * math.sin(ph - 0.6),
                        math.radians(20) * amp * f * math.sin(ph - 1.3), float(L)))
        ln = pr["uAlaM"].array_length if "uAlaM" in pr else 0
        if ln:
            pr["uAlaM"].write(np.ascontiguousarray(mats[:ln].transpose(0, 2, 1), "f4").tobytes())
        if "uAlaAng" in pr:
            pr["uAlaAng"].value = ang[:pr["uAlaAng"].array_length]
        R = float(self.p("radio"))
        esc = ajuste * float(self.p("angel_tam")) * R
        self._poner(pr, {"uRaizOff": (0.025 * amp * math.sin(lento + 0.7), 0.0, 0.045 * amp * math.sin(ph0 + 1.9)),
                         "uRaizRot": math.radians(1.5) * amp * math.sin(lento), "uAngelEsc": float(esc)})

    # ------------------------------------------------------------------ the living part (CPU, a few numbers)
    def _disparos(self):
        for k in ("renacer", "explotar"):
            v = float(self.p(k))
            if v >= 0.5 and self._previos[k] < 0.5:
                if k == "renacer":
                    self._reset = True
                else:
                    self._explotar_ahora()
            self._previos[k] = v
        teclas = [x.strip().lower() for x in str(self.p("teclas_forma")).replace(",", " ").split() if x.strip()]
        for j, tecla in enumerate(teclas[:len(FORMAS)]):
            if tecla in self.graph.keys_pressed:
                self.vals["forma"] = j

    def _director(self, t):
        """Life: breathing, heartbeat and gestures chosen on the beat (seeded by the beat number)."""
        g = self.graph
        vida = float(self.p("vida"))
        beat = float(g.beat)
        bi = math.floor(beat)
        if self._beat_previo is not None and bi > self._beat_previo and vida > 0:
            for b in range(max(self._beat_previo + 1, bi - 3), bi + 1):
                sem = float(self.p("semilla"))
                if _h(b * 1.618 + sem * 3.1) < vida * 0.55:
                    tipo = int(_h(b * 2.71 + sem * 1.7 + 9.0) * 4.0)
                    fuerza = 0.5 + _h(b * 0.37 + sem + 5.0)
                    self._eventos.append((tipo, t, fuerza))
        self._beat_previo = bi
        self._eventos = [e for e in self._eventos if t - e[1] < 4.0]
        imp = 0.0
        iman = caos = remol = 1.0
        escala = 1.0 + 0.03 * vida * math.sin(2 * math.pi * beat / 8.0)          # breathing
        escala += 0.035 * vida * math.exp(-(beat - bi) * 6.0)                       # heartbeat
        caos *= 1.0 + 0.6 * vida * _ruido1d(t * 0.1, 77)                            # mood
        for tipo, t0, f in self._eventos:
            dt = t - t0
            if tipo == 0:                       # spasm: a small kick out
                if dt == 0.0:
                    imp += float(self.p("explosion")) * 0.35 * f
            elif tipo == 1:                     # contraction: it squeezes and pulls in
                e = math.exp(-dt * 3.0)
                escala *= 1.0 - 0.12 * f * e
                iman *= 1.0 + 1.5 * f * e
            elif tipo == 2:                     # swirl burst
                remol *= 1.0 + 2.5 * f * math.exp(-dt * 1.2)
            else:                               # twitch: chaos jumps
                caos *= 1.0 + 3.0 * f * math.exp(-dt * 4.0)
        return imp, iman, caos, remol, escala

    def _vortices(self, t, mult):
        R = float(self.p("radio"))
        nv = max(0, min(MAX_VORT, int(self.p("remolino_num"))))
        fuerza = float(self.p("remolinos")) * mult
        tam = float(self.p("remolino_tam")) * R
        sem = int(self.p("semilla"))
        cen, eje = [], []
        for j in range(MAX_VORT):
            if j >= nv:
                cen.append((0.0, 0.0, 0.0, 0.0))
                eje.append((0.0, 1.0, 0.0, 1.0))
                continue
            tt = t * 0.13
            c = [R * 0.55 * _ruido1d(tt + j * 7.13, 11 + j + sem), R * 0.55 * _ruido1d(tt + j * 3.71, 23 + j + sem),
                 R * 0.55 * _ruido1d(tt + j * 5.29, 31 + j + sem)]
            ax = np.array([_ruido1d(t * 0.07 + j * 2.3, 41 + j + sem), 0.8 + _ruido1d(t * 0.05 + j, 53 + j + sem),
                           _ruido1d(t * 0.06 + j * 1.7, 67 + j + sem)])
            ax /= max(np.linalg.norm(ax), 1e-6)
            vive = max(0.0, 0.35 + 0.65 * _ruido1d(t * 0.2 + j * 3.0, 89 + j + sem))     # they come and go
            signo = 1.0 if j % 2 == 0 else -1.0
            cen.append((c[0], c[1], c[2], fuerza * vive * signo))
            eje.append((float(ax[0]), float(ax[1]), float(ax[2]), tam * (0.6 + 0.4 * abs(_ruido1d(t * 0.1 + j, 97 + j)))))
        return nv, cen, eje

    # ------------------------------------------------------------------ cook
    def cook(self):
        g = self.graph
        ctx = self._gpu().ctx
        n = self._cuenta()
        self._estado(n)
        t = float(g.t)
        dt = 0.0 if self._t_previo is None else t - self._t_previo
        if dt < 0 or dt > 1.0:                 # the timeline jumped: start again
            self._reset = True
            self._t_explosion = -1e9
            self._eventos = []
            self._beat_previo = None
            dt = 0.0
        self._t_previo = t
        self._disparos()
        dts = min(dt, 1.0 / 20.0)
        self._fase_humo += dts * float(self.p("velocidad"))
        self._fase_giro += dts * float(self.p("giro"))
        self._fase_aleteo += dts * float(self.p("aleteo_vel")) * 2.0 * math.pi
        imp, m_iman, m_caos, m_remol, escala = self._director(t)
        self._caos_t += dts * float(self.p("caos_vel")) * m_caos ** 0.5
        # explosion: kick now, let go for Hang Time, then snap back
        imp += self._impulso
        self._impulso = 0.0
        de = t - self._t_explosion
        susp = float(self.p("suspension"))
        if de < susp:
            m_iman *= 0.03
        elif de < susp + 2.0:
            x = (de - susp)
            m_iman *= min(1.0, 0.03 + x / 0.25) * (1.0 + float(self.p("regreso")) * math.exp(-x * 2.0))
        boost = float(self.p("iman_extra"))
        disp = float(self.p("dispersar"))
        m_iman *= (1.0 + 3.0 * boost) * (1.0 - 0.95 * disp)
        k = (float(self.p("iman")) * max(m_iman, 0.0)) ** 2 * 30.0 + 1e-4
        c = 2.0 * math.sqrt(k) * (float(self.p("amortiguar")) + 0.6 * boost)
        forma = int(self.p("forma"))
        salto = 1 if forma != getattr(self, "_forma_previa", forma) else 0
        self._forma_previa = forma
        # thin shapes (a figure, letters) need to hold together: chaos and swirls ease off, the magnet firms up
        objetivo = 1.0 if forma in (3, 4, 5) else 0.0
        self._fino += (objetivo - self._fino) * min(1.0, dts * 1.5)
        k *= 1.0 + 1.5 * self._fino
        c = 2.0 * math.sqrt(k) * (float(self.p("amortiguar")) + 0.6 * boost)
        m_caos *= 1.0 - 0.85 * self._fino
        m_remol *= 1.0 - 0.85 * self._fino
        if forma == 1:
            self._atlas_humo()
        tiene_malla = 1 if (forma == 5 and self._malla()) else 0
        tiene_angel = 1 if (forma == 3 and self._angel_listo()) else 0
        img = self.input_tex(1)
        tiene_img = 1 if (forma == 4 and img is not None) else 0
        nv, cen, eje = self._vortices(t, m_remol)
        if getattr(self, "_p_sim", None) is None:
            self._p_sim = ctx.program(vertex_shader=VERT_QUAD, fragment_shader=SIM_FS)
        pr = self._p_sim
        pos, vel, nrm, fbos = self._est
        a, b = self._cur, 1 - self._cur
        pos[a].use(0)
        vel[a].use(1)
        self._casa[a].use(9)
        unidades = {"uPos": 0, "uVel": 1, "uHome": 9}
        if forma == 1 and self._sup is not None:
            self._sup.use(2)
            self._nrm_sup.use(3)
            unidades.update(uSup=2, uNrm=3)
        if tiene_malla:
            self._malla_tex[0].use(4)
            self._malla_tex[1].use(5)
            unidades.update(uMalla=4, uMallaN=5)
        if tiene_angel:
            self._angel_tex[0].use(7)
            self._angel_tex[1].use(8)
            unidades.update(uAng=7, uAngN=8)
        aspecto = 1.0
        if tiene_img:
            img.use(6)
            unidades["uImg"] = 6
            aspecto = img.size[0] / max(img.size[1], 1)
        G = int(self.p("detalle"))
        K = max(1, min(4, int(self.p("capas"))))
        u = dict(unidades, uAncho=ANCHO, uN=n, uForma=forma, uCapas=K, uReset=1 if self._reset else 0, uNV=nv,
                 uTieneMalla=tiene_malla, uTieneImg=tiene_img, uTieneAngel=tiene_angel, uSalto=salto, uG=float(G), uDt=float(dts), uT=t,
                 uSem=float(self.p("semilla")), uRadio=float(self.p("radio")), uSep=float(self.p("separacion")),
                 uEspesor=float(self.p("espesor")), uEscala=float(escala),
                 uGiro=2.0 * math.pi * self._fase_giro, uK=float(k), uC=float(c),
                 uCaos=float(self.p("caos")) * m_caos * (1.0 + disp), uCaosEsc=float(self.p("caos_esc")),
                 uCaosT=self._caos_t, uViaje=float(self.p("viaje")), uVelMax=float(self.p("vel_max")),
                 uImpulso=float(imp), uDispersar=disp, uUmbral=float(self.p("umbral")),
                 uImgTam=float(self.p("img_tam")), uRelieve=float(self.p("relieve")),
                 uImgProf=float(self.p("img_prof")), uImgAspecto=float(aspecto),
                 uParches=float(self.p("parches")),
                 uParcheEsc=float(self.p("parche_esc")) * (1.0 + 1.5 * self._fino),   # smaller spots on a figure
                 uSpray=float(self.p("spray")))
        self._poner(pr, u)
        if tiene_angel:
            self._poner_aleteo(pr)
        if "uVort" in pr:
            ln = pr["uVort"].array_length
            pr["uVort"].value = cen[:ln]
            pr["uVortEje"].value = eje[:ln]
        if dts <= 0.0 and not self._reset:
            return                              # paused: nothing moves (the shadow map stays valid)
        ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        fbos[b].use()
        self._gpu().quad(pr).render(moderngl.TRIANGLE_STRIP)
        self._cur = b
        self._reset = False
        self._sombra(n)

    def _sombra(self, n):
        if float(self.p("sombra")) <= 0.0:
            return
        ctx = self._gpu().ctx
        if getattr(self, "_s_tex", None) is None:
            self._s_tex = ctx.texture((256, 256), 4, dtype="f2")
            self._s_fbo = ctx.framebuffer([self._s_tex])
            self._s_prog = ctx.program(vertex_shader=SOMBRA_VS, fragment_shader=SOMBRA_FS)
            self._s_vao = ctx.vertex_array(self._s_prog, [])
        paso = max(1, n // 400000)              # a sample of the grains is enough for the shadow
        m = n // paso
        pos = self._est[0][self._cur]
        pos.use(0)
        self._poner(self._s_prog, dict(self._base_luz(), uPos=0, uAncho=ANCHO, uPaso=paso,
                                       uNorm=256.0 * 256.0 / max(m, 1) * 1.5))
        self._s_fbo.use()
        self._s_fbo.clear(0, 0, 0, 0)
        ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        self._s_vao.render(moderngl.POINTS, vertices=m)
        ctx.disable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    def _fuego(self):
        g = self.graph
        t = float(g.t)
        f = 0.5 * math.sin(t * 23.1) + 0.3 * math.sin(t * 37.7 + 1.3) + 0.2 * math.sin(t * 61.3 + 2.1)
        f = f * 0.6 + (_h(math.floor(t * 18.0)) - 0.5) * 0.8
        parp = max(0.0, 1.0 + float(self.p("parpadeo")) * f)
        fase = float(g.beat) - math.floor(float(g.beat))
        pulso = 1.0 + float(self.p("pulso")) * math.exp(-fase * float(self.p("pulso_caida")))
        return float(self.p("fuego")) * parp * pulso

    def draw(self, rc):
        if self._est is None:
            return
        ctx = rc.ctx
        if getattr(self, "_p_dib", None) is None:
            self._p_dib = ctx.program(vertex_shader=DIBUJO_VS, fragment_shader=DIBUJO_FS)
            self._vao = ctx.vertex_array(self._p_dib, [])
        pr = self._p_dib
        pos, vel, nrm, _ = self._est
        n = min(self._cuenta(), self._cap)
        pos[self._cur].use(0)
        vel[self._cur].use(1)
        nrm.use(2)
        sombra = float(self.p("sombra")) if getattr(self, "_s_tex", None) is not None else 0.0
        if sombra > 0:
            self._s_tex.use(3)
        aditiva = self.p("mezcla") == "aditiva"
        n_vivo = int(self.p("particulas"))
        tam = float(self.p("tam")) * math.sqrt(max(n_vivo, 1) / max(n, 1))
        u = dict(self._base_luz(), uPos=0, uVel=1, uNrmP=2, uSombraMapa=3, uAncho=ANCHO,
                 uCapas=max(1, min(4, int(self.p("capas")))), uTam=tam, uAltoPx=float(rc.h),
                 uSem=float(self.p("semilla")), uOjo=tuple(float(x) for x in rc.eye),
                 uAlbedo=tuple(self.p("albedo")), uLuzColor=tuple(self.p("luz_color")),
                 uFuegoColor=tuple(self.p("fuego_color")), uLuzInt=float(self.p("luz_int")),
                 uEspec=float(self.p("especular")), uRug=float(self.p("rugosidad")),
                 uAmb=float(self.p("ambiente")) + 0.2 * self._fino, uSombraK=sombra * (1.0 - 0.5 * self._fino),
                 uCavidad=float(self.p("cavidad")), uTrans=float(self.p("trans")) + 0.3 * self._fino,
                 uFuego=self._fuego(), uParches=float(self.p("parches")) * (1.0 - 0.75 * self._fino),
                 uExpo=float(self.p("exposicion")), uRadio=float(self.p("radio")),
                 uAditiva=1.0 if aditiva else 0.0, uBrasas=float(self.p("brasas")),
                 uFuegoCentro=1.0 - 0.8 * self._fino)
        self._poner(pr, u)
        pr["uV"].write(mat_bytes(rc.view))
        pr["uP"].write(mat_bytes(rc.proj))
        ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        if aditiva:
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.ONE, moderngl.ONE
            ctx.disable(moderngl.DEPTH_TEST)
        self._vao.render(moderngl.POINTS, vertices=n)
        if aditiva:
            ctx.disable(moderngl.BLEND)
            ctx.enable(moderngl.DEPTH_TEST)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    def texto_info(self):
        return f"{int(self.p('particulas')):,} grains, {FORMAS[max(0, min(5, int(self.p('forma'))))]}"

    def release(self):
        self._liberar_estado()
        if self._sup is not None:
            self._gpu().idle()
            for o in (self._sup_fbo, self._nrm_fbo, self._sup, self._nrm_sup):
                o.release()
            self._sup = None
        for k in ("_p_sup", "_p_nrmsup", "_p_sim", "_p_dib", "_vao", "_s_vao", "_s_fbo", "_s_tex", "_s_prog"):
            o = getattr(self, k, None)
            if o is not None:
                o.release()
            setattr(self, k, None)
