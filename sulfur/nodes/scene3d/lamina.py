"""SULFUR - geo.lamina: 'Particle Sheet', a sphere of millions of particles that tears open and folds like smoke
or cloth, lit like a PBR material, with fire inside (the look of incrprl.dsgn's "primary fear", made in TD with
PBR materials and lights).

Made to be light on the GPU, because nothing is simulated:
  1. surface pass: a few nested spheres ('Layers') are laid out on an octahedral atlas (one tile per layer,
     Surface Detail x Surface Detail texels). Each texel is a point of the rest sphere, moved by a slow, folded
     3D noise field (domain warp + 1-3 octaves). Neighbors stay neighbors, so the particles form sheets that
     fold instead of scattering. The opening: from 'Open From', a ring sweeps over the sphere and the
     surface behind it starts to move.
  2. normal pass: each texel's normal from its neighbors in the atlas (free: no extra noise).
  3. shadow pass: the surface texels are splatted from the key light into a 4-slice density map.
  4. draw: millions of points, each one at a random spot of a layer (bilinear read of the atlas), so the noise
     cost depends on Surface Detail, not on the particle count.
Lighting per point: key light (Lambert + translucency + GGX specular with Schlick Fresnel), volumetric self
shadow, crevices (darker where the sheet is pushed in and on inner layers), an inner fire light (falls off from
the center, stronger on inner layers, lights faces turned to the center), emissive hot spots, flicker and a
pulse on the beat; ACES tone mapping. Points are opaque and write depth (drawn with the Render's geometry).

Noise: Wombat by Brian Sharpe (https://github.com/BrianSharpe/Wombat), free to use with credit.
"""
import math

import moderngl
import numpy as np

from ...engine.core import GEO, Node, P, _ruido1d, register
from ...engine.gpu import VERT_QUAD, mat_bytes
from .particulas_gpu import WOMBAT

OCT = """
vec3 octDecode(vec2 e){
 e = e*2.0 - 1.0;
 vec3 v = vec3(e, 1.0 - abs(e.x) - abs(e.y));
 float t = max(-v.z, 0.0);
 v.x += v.x >= 0.0 ? -t : t;
 v.y += v.y >= 0.0 ? -t : t;
 return normalize(v);
}
"""
NZ = """
float nz(vec3 p, float s){ return SimplexPerlin3D_Deriv(p, s).x; }
"""

SUPERFICIE_FS = """#version 330
in vec3 vUV;
uniform int uCapas, uOctavas;
uniform float uG, uRadio, uSep, uTurb, uFrec, uT, uPlegar, uSem, uAbierto, uExpandir, uAnillo;
uniform float uRemolino, uGiro, uEmbudo;
uniform vec3 uDesde;
out vec4 oPos;
""" + WOMBAT + OCT + NZ + """
void main(){
 vec2 px = gl_FragCoord.xy;
 int k = int(px.x/uG);
 vec2 uv = vec2(mod(px.x, uG), px.y)/uG;
 vec3 n0 = octDecode(uv);
 float fk = float(k);
 float rk = uRadio*(1.0 - fk*uSep)*(1.0 + uExpandir*uAbierto);
 // the opening: a front sweeps from uDesde over the sphere; behind it the surface moves
 float th = acos(clamp(dot(n0, uDesde), -1.0, 1.0));
 float frente = uAbierto*(3.14159265 + 0.9);
 float w = 1.0 - smoothstep(frente - 0.9, frente, th);
 float anillo = uAnillo*exp(-pow((th - frente)/0.16, 2.0))*(1.0 - uAbierto*uAbierto);
 vec3 q = n0*rk*uFrec + vec3(uSem*1.37, fk*7.31, -uSem*0.71);
 float tt = uT;
 vec3 o = vec3(0.0, 0.0, tt);
 vec3 warp = uPlegar*vec3(nz(q*0.55 + o + vec3(11.3, 0.0, 0.0), 1.0),
                          nz(q*0.55 + o + vec3(0.0, 23.7, 0.0), 2.0),
                          nz(q*0.55 + o + vec3(0.0, 0.0, 37.1), 3.0));
 vec3 d = vec3(0.0); float a = 1.0, f = 1.0, suma = 0.0;
 for(int i = 0; i < 3; i++){
   if(i >= uOctavas) break;
   vec3 p = q*f + warp + vec3(0.0, tt*0.6*f, tt*0.35*f);
   d += a*vec3(nz(p + vec3(3.1, 0.0, 0.0), 4.0), nz(p + vec3(0.0, 5.7, 0.0), 5.0), nz(p + vec3(0.0, 0.0, 9.3), 6.0));
   suma += a; a *= 0.45; f *= 2.2;
 }
 d *= uTurb*w/max(suma, 1e-4);
 vec3 pos = n0*rk + d + n0*anillo*rk*0.22;
 // vortex: funnel (narrow at the bottom, tall), twist with height, spin around Y
 if(uEmbudo > 0.0){
   float h = smoothstep(-1.0, 1.0, pos.y/uRadio);
   pos.xz *= mix(1.0, mix(0.15, 1.35, h), uEmbudo);
   pos.y *= 1.0 + 0.8*uEmbudo;
 }
 float ang = uGiro + uRemolino*pos.y/uRadio;
 if(ang != 0.0){ float c = cos(ang), sn = sin(ang); pos.xz = mat2(c, -sn, sn, c)*pos.xz; }
 oPos = vec4(pos, dot(d, n0)/max(uTurb, 1e-4));
}"""

FLUIDO_FS = """#version 330
in vec3 vUV;
uniform sampler2D uPosF, uVelF, uCasa;
uniform float uDt, uFlujo, uFlujoEsc, uFlujoT, uInercia, uRegreso, uRadio, uReset, uEmpuje, uEmpujeGiro, uVortice;
uniform mat3 uRot, uEstira;
uniform vec3 uEje;
layout(location = 0) out vec4 oP;
layout(location = 1) out vec4 oV;
""" + WOMBAT + """
vec3 curl(vec3 q, float s){                    // divergence-free: the cross of two noise gradients
 vec3 g1 = SimplexPerlin3D_Deriv(q, s).yzw;
 vec3 g2 = SimplexPerlin3D_Deriv(q + vec3(31.4, -17.2, 9.1), s + 1.0).yzw;
 return cross(g1, g2);
}
void main(){
 ivec2 px = ivec2(gl_FragCoord.xy);
 vec4 H = texelFetch(uCasa, px, 0);            // where the classic (noise) surface would be now
 // the whole shape tumbles (an accumulated rotation whose axis wanders) and the inside turns more than the
 // outside around that axis (a vortex): the smoke follows with inertia, so the outer parts trail and smear
 H.xyz = uEstira*(uRot*H.xyz);
 if(uVortice != 0.0){
   vec3 ax = uEje;
   float al = dot(H.xyz, ax);
   vec3 rv = H.xyz - ax*al;
   float r = length(rv)/max(uRadio, 1e-3);
   float a = uVortice*(1.0 - smoothstep(0.0, 1.2, r));
   vec3 b = cross(ax, rv);
   H.xyz = ax*al + rv*cos(a) + b*sin(a);
 }
 if(uReset > 0.5){ oP = H; oV = vec4(0.0); return; }
 vec3 p = texelFetch(uPosF, px, 0).xyz, v = texelFetch(uVelF, px, 0).xyz;
 vec3 q = p*uFlujoEsc/max(uRadio, 1e-3) + vec3(0.0, uFlujoT, uFlujoT*0.6);
 vec3 f = curl(q, 11.0) + 0.3*curl(q*2.3 + vec3(5.0), 13.0);      // big eddies carrying smaller ones
 // the flow carries every point of the sheet (so it stretches, rolls and curls like smoke) while a soft pull
 // keeps it near its shape; velocity has inertia, so nothing changes direction at once
 vec3 objetivo = f*uFlujo*uRadio*0.08 + (H.xyz - p)*uRegreso;   // |f| is ~3.7 on average
 v = mix(v, objetivo, 1.0 - exp(-uDt/max(uInercia, 1e-3)));
 // kicks (the beat): they push the velocity, never the position, so a hit is a punch that the inertia and the
 // pull to the shape absorb, like a gust in smoke. Outward + a twist around the vertical
 v += (normalize(p + 1e-5)*uEmpuje + cross(vec3(0.0, 1.0, 0.0), p)/max(uRadio, 1e-3)*uEmpujeGiro)*uRadio*uDt;
 p += v*uDt;
 vec3 d = p - H.xyz;                            // never further than ~1 radius from its shape (no fog)
 float L = length(d), Lm = uRadio*0.8;
 if(L > Lm) p = H.xyz + d*(Lm + (L - Lm)*0.2)/L;
 oP = vec4(p, H.w);
 oV = vec4(v, 0.0);
}"""

NORMAL_FS = """#version 330
in vec3 vUV;
uniform sampler2D uSup;
uniform float uG, uT, uParcheEsc;
out vec4 oN;
""" + WOMBAT + OCT + """
void main(){
 ivec2 p = ivec2(gl_FragCoord.xy);
 int g = int(uG);
 int k = p.x/g;
 int x = p.x - k*g;
 ivec2 xa = ivec2(k*g + max(x - 1, 0), p.y), xb = ivec2(k*g + min(x + 1, g - 1), p.y);
 ivec2 ya = ivec2(p.x, max(p.y - 1, 0)), yb = ivec2(p.x, min(p.y + 1, g - 1));
 vec3 du = texelFetch(uSup, xb, 0).xyz - texelFetch(uSup, xa, 0).xyz;
 vec3 dv = texelFetch(uSup, yb, 0).xyz - texelFetch(uSup, ya, 0).xyz;
 vec3 n = cross(du, dv);
 vec3 n0 = octDecode((vec2(float(x), float(p.y)) + 0.5)/uG);
 n = length(n) > 1e-12 ? normalize(n) : n0;
 if(dot(n, n0) < 0.0) n = -n;
 // hot spots of the fire, computed here once per surface point instead of once per particle
 vec3 pos = texelFetch(uSup, p, 0).xyz;
 float hn = SimplexPerlin3D_Deriv(pos*uParcheEsc + vec3(0.0, uT*0.35, uT*0.2), 7.0).x;
 float hn2 = SimplexPerlin3D_Deriv(pos*uParcheEsc*2.3 + vec3(uT*0.5, 0.0, 0.0), 8.0).x;
 oN = vec4(n, smoothstep(0.0, 0.7, hn + 0.25*hn2));
}"""

LUZ = """
uniform sampler2D uSombraMapa;
uniform vec3 uLx, uLy, uLz;
uniform float uExtSombra;
vec3 espacioLuz(vec3 p){
 return vec3(dot(p, uLx)/uExtSombra + 0.5, dot(p, uLy)/uExtSombra + 0.5,
             clamp((dot(p, uLz)/uExtSombra + 0.5)*4.0, 0.0, 4.0));
}
"""

SOMBRA_VS = """#version 330
uniform sampler2D uSup;
uniform float uG, uNorm;
uniform int uAncho;
""" + LUZ + """
out vec4 vPeso;
void main(){
 int i = gl_VertexID;
 ivec2 xy = ivec2(i % uAncho, i / uAncho);
 vec3 p = texelFetch(uSup, xy, 0).xyz;
 vec3 l = espacioLuz(p);
 gl_Position = vec4(l.xy*2.0 - 1.0, 0.0, 1.0);
 gl_PointSize = 1.0;
 vPeso = clamp(1.0 - abs(vec4(l.z - 0.5) - vec4(0.0, 1.0, 2.0, 3.0)), 0.0, 1.0)*uNorm;
}"""

SOMBRA_FS = """#version 330
in vec4 vPeso; out vec4 fragColor;
void main(){ fragColor = vPeso; }"""

DIBUJO_VS = """#version 330
uniform sampler2D uSup, uNrm, uVelF;
uniform int uLineas;
uniform float uObturador;
uniform mat4 uV, uP;
uniform int uCapas;
uniform float uG, uEspesor, uTam, uAltoPx, uT, uSem;
uniform vec3 uOjo, uAlbedo, uLuzColor, uFuegoColor;
uniform float uLuzInt, uEspec, uRug, uAmb, uSombraK, uCavidad, uTrans;
uniform float uFuego, uParches, uParcheEsc, uExpo, uRadio, uAditiva, uAbierto, uSpray, uSprayDist, uTemblor, uCuadro, uBlanco;
""" + LUZ + """
out vec3 vColor; out float vPx; out float vA; out float vOp; out float vSem;
uniform float uEsponja, uEsponjaDist;
uniform int uNSolido;
uint pcg(uint v){ uint s = v*747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s)*277803737u;
 return (w >> 22u) ^ w; }
float rnd(uint i, uint k){ return float(pcg(i ^ pcg(k + uint(uSem)*7919u)))/4294967295.0; }
float acesS(float x){ return clamp((x*(2.51*x + 0.03))/(x*(2.43*x + 0.59) + 0.14), 0.0, 1.0); }
vec2 octEncode(vec3 n){                  // direction -> octahedral atlas uv (inverse of octDecode)
 n /= (abs(n.x) + abs(n.y) + abs(n.z));
 vec2 e = n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx))*vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
 return e*0.5 + 0.5;
}
vec3 tono(vec3 c){                       // ACES on the brightest channel: keeps the fire red instead of yellow
 float m = max(c.r, max(c.g, c.b));
 return m > 1e-5 ? c*(acesS(m)/m) : c;
}
void main(){
 int vid = uLineas == 1 ? gl_VertexID/2 : gl_VertexID;    // streaks: 2 vertices per particle
 int extremo = uLineas == 1 ? gl_VertexID - vid*2 : 0;
 uint i = uint(vid);
 int k = int(i % uint(uCapas));
 // a uniform random direction on the sphere (a plain random uv would crowd some areas of the atlas)
 float zz = rnd(i, 1u)*2.0 - 1.0, ang = rnd(i, 2u)*6.2831853;
 vec2 uv = octEncode(vec3(sqrt(max(1.0 - zz*zz, 0.0))*vec2(cos(ang), sin(ang)), zz));
 vec2 at = vec2((float(k) + clamp(uv.x, 0.5/uG, 1.0 - 0.5/uG))/float(uCapas), clamp(uv.y, 0.5/uG, 1.0 - 0.5/uG));
 vec4 S = texture(uSup, at);
 vec4 NR = texture(uNrm, at);
 vec3 n = normalize(NR.xyz);
 float h = rnd(i, 3u) - 0.5;
 vec3 pos = S.xyz + n*h*uEspesor;
 float rs = rnd(i, 4u);
 if(rs < uSpray){                                   // frayed edges: a few particles drift off the sheet
   float e = rnd(i, 5u);
   pos += n*sign(h)*e*e*uSprayDist + (vec3(rnd(i, 6u), rnd(i, 7u), rnd(i, 8u)) - 0.5)*e*uSprayDist*0.6;
 }
 // fluff: the last particles (index >= uNSolido) float in a soft veil around the sheet (gaussian in depth),
 // fainter the further they are; they are drawn in a second, additive pass as soft blobs (volumetric haze)
 float fluff = 0.0;
 vOp = 1.0;
 if(vid >= uNSolido){
   fluff = 1.0;
   float g = (rnd(i, 21u) + rnd(i, 22u) + rnd(i, 23u) + rnd(i, 24u) - 2.0)*1.7;
   vec3 rd = normalize(vec3(rnd(i, 25u), rnd(i, 26u), rnd(i, 27u)) - 0.5 + 1e-4);
   pos = S.xyz + (n*g + rd*abs(g)*0.7)*uEsponjaDist*uRadio;
   vOp = exp(-g*g*0.9);
 }
 vSem = fluff > 0.5 ? -1.0 : 1.0;
 if(extremo == 1)                                   // the tail of the streak: where it was a moment ago
   pos -= texture(uVelF, at).xyz*uObturador/30.0;
 if(uTemblor > 0.0)                                  // vibration: a new tiny random offset every frame
   pos += (vec3(rnd(i, 80u + uint(uCuadro)*3u), rnd(i, 81u + uint(uCuadro)*3u), rnd(i, 82u + uint(uCuadro)*3u)) - 0.5)
          *uTemblor*uRadio*0.04*(0.3 + 0.7*rnd(i, 79u));
 vec4 vp = uV*vec4(pos, 1.0);
 float z = max(-vp.z, 1e-3);
 float diam = uTam*uP[1][1]*uAltoPx*0.5/z*(1.0 + 2.0*fluff);
 float px = max(1.0, diam);
 vA = uAditiva > 0.5 ? min(1.0, diam*diam) : 1.0;
 if(fluff > 0.5) vA = vOp*0.22*min(1.0, diam*diam);         // the veil adds up softly
 gl_PointSize = px; vPx = uLineas == 1 ? 1.0 : px;
 gl_Position = uP*vp;
 // ---- lighting
 vec3 V = normalize(uOjo - pos);
 if(dot(n, V) < 0.0) n = -n;                                   // thin sheet: lit from the side we see
 vec3 L = normalize(uLz);
 float ndl = dot(n, L);
 float dif = max(ndl, 0.0) + uTrans*max(-ndl, 0.0);            // a little light through the sheet
 dif = mix(dif, 0.35 + 0.35*ndl, fluff);                          // the veil is lit softly, like fog
 vec3 H = normalize(L + V);
 float a2 = max(uRug*uRug, 0.002); a2 *= a2;
 float ndh = max(dot(n, H), 0.0);
 float dd = ndh*ndh*(a2 - 1.0) + 1.0;
 float ggx = a2/(3.14159*dd*dd);
 float fres = 0.04 + 0.96*pow(1.0 - max(dot(H, V), 0.0), 5.0);
 float spec = ggx*fres*max(ndl, 0.0)*uEspec*(1.0 - fluff);
 float sombra = 1.0;
 if(uSombraK > 0.0){
   vec3 l = espacioLuz(pos);
   l.z = clamp(l.z + (rnd(i, 9u) - 0.5)*1.4, 0.0, 4.0);      // dither between the 4 depth slices (no bands)
   vec4 dens = texture(uSombraMapa, l.xy);
   vec4 delante = clamp(vec4(l.z) - vec4(0.0, 1.0, 2.0, 3.0), 0.0, 1.0);
   sombra = exp(-dot(dens, vec4(1.0) - delante)*uSombraK);
 }
 float fk = float(k)/max(float(uCapas - 1), 1.0);              // 0 = outer layer, 1 = innermost
 float cav = clamp(1.0 + S.w*uCavidad, 0.12, 1.0)*mix(1.0, 0.55, fk*uCavidad);
 vec3 col = uAlbedo*uLuzColor*uLuzInt*dif*sombra*cav + uLuzColor*uLuzInt*spec*sombra;
 col += uAlbedo*uAmb*cav;
 // ---- fire inside: a light at the center plus glowing hot spots
 float r = length(pos)/max(uRadio, 1e-3);
 float caida = 1.0/(1.0 + 3.0*r*r);
 float cara = 0.45 + 0.55*abs(dot(n, normalize(pos + 1e-5)));   // thin sheets glow on both sides
 float mask = NR.w;
 float capa = mix(0.22, 1.0, fk);
 float fuego = uFuego*mix(0.05, 1.0, uAbierto);                // the fire shows as the sphere opens
 col += uAlbedo*uFuegoColor*fuego*caida*cara*capa*(0.2 + 0.8*mask)*(1.0 + 0.8*fluff);   // the veil glows
 col += uFuegoColor*fuego*uParches*mask*mask*mask*caida*2.2*mix(0.35, 1.0, fk);
 vec3 ce = col*uExpo;                              // Hot White: the hottest light burns towards white
 vColor = mix(tono(ce), vec3(acesS(ce.r), acesS(ce.g), acesS(ce.b)), uBlanco);
}"""

DIBUJO_FS = """#version 330
in vec3 vColor; in float vPx; in float vA; in float vOp; in float vSem;
out vec4 fragColor;
void main(){
 if(vOp < 0.999 || vSem < 0.0){                     // veil: a soft gaussian blob, added
   float r = length(gl_PointCoord - 0.5)*2.0;
   if(r > 1.0) discard;
   float a = vA*exp(-r*r*3.0);
   fragColor = vec4(vColor*a, a);
   return;
 }
 if(vPx > 1.5){ if(length(gl_PointCoord - 0.5) > 0.5) discard; }
 fragColor = vec4(vColor*vA, vA);
}"""

DETALLES = ["256", "384", "512", "768", "1024"]


def _h(x):
    v = math.sin(x * 127.1 + 0.37) * 43758.5453
    return v - math.floor(v)


@register
class LaminaParticulas(Node):
    TYPE, LABEL, CAT, OUT = "geo.lamina", "Particle Sheet", "3D", GEO
    BASE = "sheet"
    ORDER = 403
    HELP = ("A sphere of millions of particles that tears open with a ring and then folds slowly like smoke or "
            "cloth, lit like a PBR material (key light, specular, self shadow, dark crevices) with fire glowing "
            "inside (hot spots, flicker, pulse on the beat). Nothing is simulated: the folds come from a 3D noise "
            "computed only on 'Surface Detail' points per layer and the particles just read it, so millions of "
            "particles stay light on the GPU. Connect it to a Render with a Camera. Replay Opening starts the "
            "tear again from now.")
    INPUTS = []
    PARAMS = [
        # ---- Sheet
        P("particulas", "int", 1200000, "Particles", 10000, 8000000,
          help="Points drawn while you work live. Drawing them is the main GPU cost; the noise depends on "
               "Surface Detail, not on this."),
        P("particulas_export", "int", 3500000, "Export Particles", 0, 16000000,
          help="Points used while exporting (Export window or Movie File Out Render), where speed doesn't "
               "matter. Point Size shrinks to keep the same density, so the export is finer, not brighter. "
               "0 = same as Particles."),
        P("capas", "int", 3, "Layers", 1, 4, help="Nested spheres that fold on their own (depth and volume)."),
        P("detalle", "menu", "512", "Surface Detail", options=DETALLES,
          help="Points of folded surface computed per layer (512 = 512x512). The real GPU cost."),
        P("radio", "float", 2.0, "Radius", 0.1, 20),
        P("separacion", "float", 0.16, "Layer Gap", 0, 0.3, help="Space between layers, as a fraction of the radius."),
        P("espesor", "float", 0.07, "Thickness", 0, 1, help="How thick each sheet of particles is (world units)."),
        P("tam", "float", 0.0125, "Point Size", 0.001, 0.2, help="Diameter of each particle (world units)."),
        P("spray", "float", 0.18, "Spray", 0, 1, help="Share of particles that drift off the sheets (frayed edges)."),
        P("esponja", "float", 0.0, "Fluff", 0, 1,
          help="Share of particles floating in a soft, transparent veil around the sheets: volumetric smoke."),
        P("esponja_dist", "float", 0.1, "Fluff Size", 0, 1, help="How thick the veil is (relative to the Radius)."),
        P("spray_dist", "float", 0.6, "Spray Distance", 0, 5, help="How far those particles drift."),
        P("semilla", "float", 0.0, "Seed", 0, 1000),
        # ---- Motion
        P("turb", "float", 1.15, "Turbulence", 0, 5, page="Motion", help="How far the surface is pushed."),
        P("frecuencia", "float", 0.42, "Scale", 0.05, 10, page="Motion", help="Size of the folds (lower = bigger)."),
        P("velocidad", "float", 0.06, "Speed", 0, 2, page="Motion", help="How fast the folds change (slow = viscous)."),
        P("plegar", "float", 1.35, "Fold", 0, 5, page="Motion", help="Domain warp: how much the folds curl over."),
        P("octavas", "int", 2, "Octaves", 1, 3, page="Motion", help="Detail of the folds (each adds GPU cost)."),
        P("remolino", "float", 0.0, "Twist", -10, 10, page="Motion",
          help="Tornado: twists the shape around the vertical axis, more the higher it goes."),
        P("giro", "float", 0.0, "Spin", -2, 2, page="Motion",
          help="Turns per second around the vertical axis (negative = the other way). Changes smoothly live."),
        P("modo_mov", "menu", "ruido", "Motion", options=["ruido", "fluido"],
          option_labels=["Noise (classic)", "Fluid (advected)"], page="Motion",
          help="Fluid: a flow field carries every point of the sheets, with inertia, so they stretch, roll and "
               "curl like real smoke instead of wobbling in place."),
        P("flujo", "float", 1.0, "Flow", 0, 6, page="Motion", enable_if=("modo_mov", ["fluido"]),
          help="Strength of the currents that carry the smoke."),
        P("flujo_esc", "float", 0.45, "Flow Scale", 0.05, 5, page="Motion", enable_if=("modo_mov", ["fluido"]),
          help="Size of the eddies (lower = bigger)."),
        P("flujo_vel", "float", 0.12, "Flow Change", 0, 3, page="Motion", enable_if=("modo_mov", ["fluido"]),
          help="How fast the currents themselves change (changes smoothly live)."),
        P("inercia", "float", 0.4, "Inertia (s)", 0.02, 5, page="Motion", enable_if=("modo_mov", ["fluido"]),
          help="How long the smoke takes to change direction (higher = heavier, smoother)."),
        P("regreso", "float", 1.5, "Hold Shape", 0, 10, page="Motion", enable_if=("modo_mov", ["fluido"]),
          help="How strongly the smoke is pulled back to the sphere (lower = it drifts further)."),
        P("rotacion", "float", 0.0, "Rotation", -3, 3, page="Motion", enable_if=("modo_mov", ["fluido"]),
          help="Turns per second of the whole smoke (it tumbles; the smoke trails behind with its inertia)."),
        P("eje_vaga", "float", 0.6, "Axis Wander", 0, 1, page="Motion", enable_if=("modo_mov", ["fluido"]),
          help="0 = it turns around the vertical; 1 = the axis drifts freely, so it tumbles in every direction."),
        P("eje_vel", "float", 0.1, "Axis Speed", 0, 3, page="Motion", enable_if=("modo_mov", ["fluido"]),
          help="How fast the rotation axis drifts to other directions."),
        P("eje_salto", "float", 0.0, "Axis Jump", 0, 1, page="Motion", enable_if=("modo_mov", ["fluido"]),
          help="Each time this goes above 0.5 the rotation picks a new random axis (it eases there). Drive it "
               "with strong hits, e.g. op('audio1')['beat']*op('audio1')['level']."),
        P("estirar", "float", 0.0, "Stretch", -0.85, 3, page="Motion", enable_if=("modo_mov", ["fluido"]),
          help="Stretches the smoke along a drifting direction (negative = squashes it), keeping its volume."),
        P("estirar_vel", "float", 0.15, "Stretch Drift", 0, 3, page="Motion", enable_if=("modo_mov", ["fluido"]),
          help="How fast the stretch direction changes."),
        P("vortice", "float", 0.0, "Vortex", -12, 12, page="Motion", enable_if=("modo_mov", ["fluido"]),
          help="The inside turns more than the outside around the rotation axis (radians): a whirl."),
        P("obturador", "float", 0.0, "Motion Blur", 0, 3, page="Motion", enable_if=("modo_mov", ["fluido"]),
          help="Each particle is drawn as a streak along its motion (shutter length; 1 = one frame at 30 fps)."),
        P("empuje", "float", 0.0, "Kick", -30, 60, page="Motion", enable_if=("modo_mov", ["fluido"]),
          help="Pushes the smoke outward (negative = inward); it pushes the velocity, so drive it with the beat "
               "(e.g. 20*op('audio1')['beat']) for punches that stay fluid."),
        P("empuje_giro", "float", 0.0, "Swirl Kick", -30, 30, page="Motion", enable_if=("modo_mov", ["fluido"]),
          help="Like Kick but it twists the smoke around the vertical."),
        P("temblor", "float", 0.0, "Vibration", 0, 5, page="Motion",
          help="Every particle shakes a little every frame (drive it with an Audio File In's bass)."),
        P("embudo", "float", 0.0, "Funnel", 0, 1, page="Motion",
          help="Pulls the sphere into a funnel: narrow at the bottom, wide and tall at the top."),
        # ---- Opening
        P("intro_dur", "float", 4.0, "Opening Time", 0, 60, page="Opening",
          help="Seconds the ring takes to sweep the sphere (0 = already open)."),
        P("intro_ini", "float", 0.0, "Opening Start", 0, 100000, page="Opening",
          help="Second of the timeline when the opening starts (Replay Opening sets it to now)."),
        P("desde", "xyz", [0.0, 0.15, 1.0], "Open From", -1, 1, page="Opening",
          help="Direction from the center where the sphere tears first."),
        P("anillo", "float", 0.5, "Ring", 0, 3, page="Opening", help="Bulge of the ring as it sweeps."),
        P("expandir", "float", 0.12, "Expand", 0, 2, page="Opening", help="How much the sphere grows once open."),
        P("repetir", "button", None, "Replay Opening", page="Opening"),
        P("disparo", "float", 0.0, "Replay Trigger", 0, 1, page="Opening",
          help="Replays the opening each time this goes above 0.5. Put an expression here, e.g. key('r')."),
        # ---- Light
        P("albedo", "rgb", [0.5, 0.48, 0.47], "Color", page="Light"),
        P("luz", "xyz", [0.25, 1.0, 0.45], "Key Light Direction", -1, 1, page="Light"),
        P("luz_int", "float", 1.6, "Key Light", 0, 10, page="Light"),
        P("luz_color", "rgb", [1.0, 0.96, 0.9], "Key Light Color", page="Light"),
        P("especular", "float", 0.5, "Specular", 0, 5, page="Light"),
        P("rugosidad", "float", 0.32, "Roughness", 0.02, 1, page="Light"),
        P("trans", "float", 0.25, "Translucency", 0, 1, page="Light", help="Light that passes through the sheets."),
        P("ambiente", "float", 0.03, "Ambient", 0, 1, page="Light"),
        P("sombra", "float", 1.2, "Self Shadow", 0, 10, page="Light",
          help="The particles between each point and the key light shade it."),
        P("cavidad", "float", 0.8, "Crevices", 0, 2, page="Light",
          help="Darker where the sheet folds inward and on the inner layers."),
        # ---- Fire
        P("fuego_color", "rgb", [1.0, 0.2, 0.035], "Fire Color", page="Fire"),
        P("fuego", "float", 1.8, "Fire", 0, 20, page="Fire", help="Light from the center of the sphere."),
        P("parches", "float", 1.2, "Hot Spots", 0, 5, page="Fire", help="Patches that glow on their own."),
        P("parche_esc", "float", 0.75, "Hot Spot Scale", 0.05, 10, page="Fire"),
        P("parpadeo", "float", 0.35, "Flicker", 0, 1, page="Fire", help="Fast random change of the fire."),
        P("pulso", "float", 0.8, "Beat Pulse", 0, 5, page="Fire",
          help="The fire jumps on every beat of the project tempo (BPM in the status bar)."),
        P("pulso_caida", "float", 5.0, "Pulse Decay", 0.5, 30, page="Fire", help="How fast each pulse fades."),
        P("exposicion", "float", 1.0, "Exposure", 0, 8, page="Fire"),
        P("blanco", "float", 0.0, "Hot White", 0, 1, page="Fire",
          help="0 = the fire stays red however bright; 1 = the brightest light burns towards white."),
        P("mezcla", "menu", "opaca", "Blending", options=["opaca", "aditiva"], option_labels=["Opaque", "Additive"],
          page="Fire", help="Opaque: particles hide what is behind them (solid sheets). Additive: they add up."),
    ]

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._sup = self._nrm = None
        self._vista = None            # the surface the particles read: _sup (classic) or the advected state
        self._fl = None               # fluid state: (pos[2], vel[2], fbos[2])
        self._fl_cur = 0
        self._fl_reset = True
        self._dt_fl = 0.0
        self._rot = np.eye(3)         # accumulated tumble of the fluid shape
        self._eje = np.array([0.0, 1.0, 0.0])
        self._estira = np.eye(3)
        self._fase_eje = 0.0
        self._salto_eje = 0
        self._salto_previo = 0.0
        self._fases, self._t_previo = {}, None
        self._disparo_previo = 0.0   # Speed and Spin are integrated so moving them live never jumps
        self.mesh, self.mesh_version = None, 0     # it has no triangle mesh (the Particles node checks this)

    def on_button(self, name):
        if name == "repetir":
            self.vals["intro_ini"] = float(self.graph.t)

    def _gpu(self):
        return self.graph.gpu

    def _atlas(self, G, K):
        tam = (G * K, G)
        if self._sup is not None and self._sup.size == tam:
            return
        self._liberar_atlas()
        ctx = self._gpu().ctx
        self._sup = ctx.texture(tam, 4, dtype="f4")
        self._nrm = ctx.texture(tam, 4, dtype="f2")
        for t in (self._sup, self._nrm):
            t.repeat_x = t.repeat_y = False
        self._sup_fbo = ctx.framebuffer([self._sup])
        self._nrm_fbo = ctx.framebuffer([self._nrm])
        pos = [ctx.texture(tam, 4, dtype="f4") for _ in range(2)]
        vel = [ctx.texture(tam, 4, dtype="f4") for _ in range(2)]
        for t in pos + vel:
            t.repeat_x = t.repeat_y = False
        self._fl = (pos, vel, [ctx.framebuffer([pos[k], vel[k]]) for k in range(2)])
        self._fl_cur = 0
        self._fl_reset = True

    def _liberar_atlas(self):
        if self._sup is None:
            return
        self._gpu().idle()
        for k in ("_sup_fbo", "_nrm_fbo", "_sup", "_nrm"):
            o = getattr(self, k, None)
            if o is not None:
                o.release()
            setattr(self, k, None)
        if self._fl is not None:
            pos, vel, fbos = self._fl
            for o in fbos + pos + vel:
                o.release()
            self._fl = None
        self._vista = None

    def _revisar_disparo(self):
        v = float(self.p("disparo"))
        if v >= 0.5 and self._disparo_previo < 0.5:
            self.vals["intro_ini"] = float(self.graph.t)
        self._disparo_previo = v

    def _avanzar_fases(self):
        """Phase = integral of the rate over time. Playing (small steps forward) it accumulates, so changing
        Speed or Spin live only changes how fast it goes; a jump in the timeline resets it to t * rate."""
        t = float(self.graph.t)
        d = None if self._t_previo is None else t - self._t_previo
        if d is None or not (0.0 <= d <= 0.5):
            self._fl_reset = True                # the timeline jumped: the fluid starts again from the shape
            self._dt_fl = 0.0
        else:
            self._dt_fl = d
        for k in ("velocidad", "giro", "flujo_vel"):
            r = float(self.p(k))
            if d is None or not (0.0 <= d <= 0.5) or k not in self._fases:
                self._fases[k] = t * r
            else:
                self._fases[k] += d * r
        self._t_previo = t

    def _abierto(self):
        dur = float(self.p("intro_dur"))
        if dur <= 0:
            return 1.0
        x = (float(self.graph.t) - float(self.p("intro_ini"))) / dur
        x = min(1.0, max(0.0, x))
        return x * x * (3 - 2 * x)

    def _base_luz(self):
        lz = np.array(self.p("luz"), "f8")
        lz /= max(np.linalg.norm(lz), 1e-6)
        arriba = np.array([0.0, 1.0, 0.0]) if abs(lz[1]) < 0.95 else np.array([1.0, 0.0, 0.0])
        lx = np.cross(arriba, lz)
        lx /= np.linalg.norm(lx)
        ly = np.cross(lz, lx)
        r = float(self.p("radio"))
        return {"uLx": tuple(lx), "uLy": tuple(ly), "uLz": tuple(lz),
                "uExtSombra": r * 2.0 * (1.0 + float(self.p("expandir"))) + 2.0 * float(self.p("turb")) + 0.5
                + 1.6 * r * float(self.p("embudo"))}

    @staticmethod
    def _poner(pr, u):
        for k, v in u.items():
            if k in pr:
                pr[k].value = v

    def cook(self):
        gpu = self._gpu()
        ctx = gpu.ctx
        G = int(self.p("detalle"))
        K = max(1, min(4, int(self.p("capas"))))
        self._atlas(G, K)
        if getattr(self, "_p_sup", None) is None or getattr(self, "_p_nrm", None) is None:
            self._p_sup = ctx.program(vertex_shader=VERT_QUAD, fragment_shader=SUPERFICIE_FS)
            self._p_nrm = ctx.program(vertex_shader=VERT_QUAD, fragment_shader=NORMAL_FS)
        desde = np.array(self.p("desde"), "f8")
        desde /= max(np.linalg.norm(desde), 1e-6)
        self._revisar_disparo()
        self._avanzar_fases()
        t = self._fases["velocidad"]
        self._poner(self._p_sup, {
            "uCapas": K, "uOctavas": int(self.p("octavas")), "uG": float(G), "uRadio": float(self.p("radio")),
            "uSep": float(self.p("separacion")), "uTurb": float(self.p("turb")),
            "uFrec": float(self.p("frecuencia")), "uT": t, "uPlegar": float(self.p("plegar")),
            "uSem": float(self.p("semilla")), "uAbierto": self._abierto(), "uExpandir": float(self.p("expandir")),
            "uAnillo": float(self.p("anillo")), "uDesde": tuple(desde),
            "uRemolino": float(self.p("remolino")), "uGiro": 2.0 * math.pi * self._fases["giro"],
            "uEmbudo": float(self.p("embudo"))})
        ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self._sup_fbo.use()
        gpu.quad(self._p_sup).render(moderngl.TRIANGLE_STRIP)
        self._vista = self._sup
        if self.p("modo_mov") == "fluido":
            self._fluir()
        self._vista.use(0)
        self._poner(self._p_nrm, {"uSup": 0, "uG": float(G), "uT": float(self.graph.t),
                                  "uParcheEsc": float(self.p("parche_esc"))})
        self._nrm_fbo.use()
        gpu.quad(self._p_nrm).render(moderngl.TRIANGLE_STRIP)
        self._sombra(G, K)

    def _girar(self, dt):
        """Tumble: rotate the accumulated orientation around an axis that wanders (Axis Speed) and jumps to a new
        random direction on Axis Jump, easing there in ~0.35 s; plus a volume-keeping Stretch along a direction
        that wanders too. Everything here is a few numbers on the CPU; the GPU applies them to the home."""
        if self._fl_reset:
            self._rot = np.eye(3)
            self._eje = np.array([0.0, 1.0, 0.0])
            self._fase_eje = 0.0
            self._salto_eje = 0
        sem = int(self.p("semilla"))
        # Axis Jump: a rising edge picks a new random axis (seeded by the jump count, so exports repeat)
        v = float(self.p("eje_salto"))
        if v >= 0.5 and self._salto_previo < 0.5:
            self._salto_eje += 1
        self._salto_previo = v
        self._fase_eje += dt * float(self.p("eje_vel"))
        t = self._fase_eje + self._salto_eje * 17.31
        obj = np.array([_ruido1d(t, 301 + sem), _ruido1d(t * 0.83 + 5.0, 302 + sem),
                        _ruido1d(t * 0.91 + 9.0, 303 + sem)])
        obj /= max(np.linalg.norm(obj), 1e-6)
        mezcla = float(self.p("eje_vaga"))       # 0 = always around the vertical, 1 = the axis wanders freely
        obj = np.array([0.0, 1.0, 0.0]) * (1 - mezcla) + obj * mezcla
        obj /= max(np.linalg.norm(obj), 1e-6)
        k = 1.0 - math.exp(-dt / 0.35) if dt > 0 else 0.0
        ax = self._eje + (obj - self._eje) * k
        ax /= max(np.linalg.norm(ax), 1e-6)
        self._eje = ax
        ang = 2 * math.pi * float(self.p("rotacion")) * dt
        if ang != 0.0:
            x, y, z = ax
            c, s_ = math.cos(ang), math.sin(ang)
            K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            R = np.eye(3) + s_ * K + (1 - c) * (K @ K)
            self._rot = R @ self._rot
            u, _, vt = np.linalg.svd(self._rot)      # keep it a pure rotation over time
            self._rot = u @ vt
        # Stretch: k along a wandering direction, 1/sqrt(k) across it (volume stays the same)
        e = max(-0.85, float(self.p("estirar")))
        te = float(self.graph.t) * float(self.p("estirar_vel"))
        d = np.array([_ruido1d(te, 311 + sem), _ruido1d(te * 0.87 + 3.0, 312 + sem),
                      _ruido1d(te * 0.79 + 7.0, 313 + sem)])
        d /= max(np.linalg.norm(d), 1e-6)
        kk = 1.0 + e
        self._estira = np.eye(3) / math.sqrt(kk) + (kk - 1.0 / math.sqrt(kk)) * np.outer(d, d)

    def _fluir(self):
        """Advect the sheet's points through the flow (ping-pong): the particles then read this surface."""
        ctx = self._gpu().ctx
        if getattr(self, "_p_fl", None) is None:
            self._p_fl = ctx.program(vertex_shader=VERT_QUAD, fragment_shader=FLUIDO_FS)
        pos, vel, fbos = self._fl
        a, b = self._fl_cur, 1 - self._fl_cur
        if self._dt_fl <= 0.0 and not self._fl_reset:
            self._vista = pos[a]                 # paused: keep the current state
            return
        self._girar(min(self._dt_fl, 1.0 / 20.0))
        pos[a].use(1)
        vel[a].use(2)
        self._sup.use(3)
        abierto = self._abierto()
        self._poner(self._p_fl, {
            "uPosF": 1, "uVelF": 2, "uCasa": 3, "uDt": float(min(self._dt_fl, 1.0 / 20.0)),
            "uFlujo": float(self.p("flujo")) * (0.15 + 0.85 * abierto), "uFlujoEsc": float(self.p("flujo_esc")),
            "uFlujoT": float(self._fases["flujo_vel"]), "uInercia": float(self.p("inercia")),
            "uRegreso": float(self.p("regreso")), "uRadio": float(self.p("radio")),
            "uReset": 1.0 if self._fl_reset else 0.0,
            "uEmpuje": float(self.p("empuje")) * abierto, "uEmpujeGiro": float(self.p("empuje_giro")) * abierto,
            "uVortice": float(self.p("vortice")) * abierto, "uEje": tuple(float(x) for x in self._eje),
            "uRot": tuple(float(x) for x in self._rot.T.ravel()),
            "uEstira": tuple(float(x) for x in self._estira.T.ravel())})
        fbos[b].use()
        self._gpu().quad(self._p_fl).render(moderngl.TRIANGLE_STRIP)
        self._fl_cur = b
        self._fl_reset = False
        self._vista = pos[b]

    def _sombra(self, G, K):
        if float(self.p("sombra")) <= 0.0:
            return
        ctx = self._gpu().ctx
        if getattr(self, "_s_tex", None) is None:
            self._s_tex = ctx.texture((256, 256), 4, dtype="f2")
            self._s_fbo = ctx.framebuffer([self._s_tex])
            self._s_prog = ctx.program(vertex_shader=SOMBRA_VS, fragment_shader=SOMBRA_FS)
            self._s_vao = ctx.vertex_array(self._s_prog, [])
        n = G * G * K
        self._vista.use(0)
        self._poner(self._s_prog, dict(self._base_luz(), uSup=0, uG=float(G), uAncho=G * K,
                                       uNorm=256.0 * 256.0 / n * 1.5))
        self._s_fbo.use()
        self._s_fbo.clear(0, 0, 0, 0)
        ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        self._s_vao.render(moderngl.POINTS, vertices=n)
        ctx.disable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    def _fuego(self):
        """Fire intensity now: flicker + a pulse on every beat."""
        g = self.graph
        t = float(g.t)
        f = 0.5 * math.sin(t * 23.1) + 0.3 * math.sin(t * 37.7 + 1.3) + 0.2 * math.sin(t * 61.3 + 2.1)
        f = f * 0.6 + (_h(math.floor(t * 18.0)) - 0.5) * 0.8
        parp = max(0.0, 1.0 + float(self.p("parpadeo")) * f)
        fase = float(g.beat) - math.floor(float(g.beat))
        pulso = 1.0 + float(self.p("pulso")) * math.exp(-fase * float(self.p("pulso_caida")))
        return float(self.p("fuego")) * parp * pulso

    def draw(self, rc):
        if self._sup is None or self._vista is None:
            return
        ctx = rc.ctx
        if getattr(self, "_p_dib", None) is None:
            self._p_dib = ctx.program(vertex_shader=DIBUJO_VS, fragment_shader=DIBUJO_FS)
            self._vao = ctx.vertex_array(self._p_dib, [])
        pr = self._p_dib
        G = int(self.p("detalle"))
        K = max(1, min(4, int(self.p("capas"))))
        if self._sup.size != (G * K, G):
            return
        self._vista.use(0)
        self._nrm.use(1)
        sombra = float(self.p("sombra")) if getattr(self, "_s_tex", None) is not None else 0.0
        if sombra > 0:
            self._s_tex.use(2)
        aditiva = self.p("mezcla") == "aditiva"
        n_vivo = int(self.p("particulas"))
        n_exp = int(self.p("particulas_export"))
        n = n_exp if (self.graph.offline and n_exp > 0) else n_vivo
        tam = float(self.p("tam")) * math.sqrt(max(n_vivo, 1) / max(n, 1))   # same density live and in export
        u = dict(self._base_luz(), uSup=0, uNrm=1, uSombraMapa=2, uCapas=K, uG=float(G),
                 uEspesor=float(self.p("espesor")), uTam=tam, uAltoPx=float(rc.h),
                 uT=float(self.graph.t), uSem=float(self.p("semilla")), uOjo=tuple(float(x) for x in rc.eye),
                 uAlbedo=tuple(self.p("albedo")), uLuzColor=tuple(self.p("luz_color")),
                 uFuegoColor=tuple(self.p("fuego_color")), uLuzInt=float(self.p("luz_int")),
                 uEspec=float(self.p("especular")), uRug=float(self.p("rugosidad")),
                 uAmb=float(self.p("ambiente")), uSombraK=sombra, uCavidad=float(self.p("cavidad")),
                 uTrans=float(self.p("trans")), uFuego=self._fuego(), uParches=float(self.p("parches")),
                 uParcheEsc=float(self.p("parche_esc")), uExpo=float(self.p("exposicion")),
                 uRadio=float(self.p("radio")), uAditiva=1.0 if aditiva else 0.0, uAbierto=self._abierto(),
                 uSpray=float(self.p("spray")), uSprayDist=float(self.p("spray_dist")),
                 uTemblor=float(self.p("temblor")), uCuadro=float(self.graph.frame % 100000),
                 uBlanco=float(self.p("blanco")), uEsponja=float(self.p("esponja")),
                 uEsponjaDist=float(self.p("esponja_dist")))
        self._poner(pr, u)
        pr["uV"].write(mat_bytes(rc.view))
        pr["uP"].write(mat_bytes(rc.proj))
        ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        if aditiva:
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.ONE, moderngl.ONE
            ctx.disable(moderngl.DEPTH_TEST)
        n_velo = int(n * max(0.0, min(1.0, float(self.p("esponja")))))
        n_sol = n - n_velo
        if "uNSolido" in pr:
            pr["uNSolido"].value = n_sol
        obt = float(self.p("obturador"))
        lineas = obt > 0.0 and self.p("modo_mov") == "fluido" and self._fl is not None
        if lineas:                           # motion blur: each particle is a streak back along its velocity
            self._fl[1][self._fl_cur].use(3)
            self._poner(pr, {"uVelF": 3, "uLineas": 1, "uObturador": obt})
            self._vao.render(moderngl.LINES, vertices=2 * n_sol)
            self._poner(pr, {"uLineas": 0})
        else:
            self._poner(pr, {"uLineas": 0})
            self._vao.render(moderngl.POINTS, vertices=n_sol)
        if n_velo > 0:                       # the veil: additive soft blobs, tested against depth but not writing it
            fbo = ctx.fbo
            mascara = fbo.depth_mask
            fbo.depth_mask = False
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.ONE, moderngl.ONE
            self._vao.render(moderngl.POINTS, vertices=n_velo, first=n_sol)
            fbo.depth_mask = mascara
            if not aditiva:
                ctx.disable(moderngl.BLEND)
                ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        if aditiva:
            ctx.disable(moderngl.BLEND)
            ctx.enable(moderngl.DEPTH_TEST)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    def texto_info(self):
        return f"{int(self.p('particulas')):,} points x {int(self.p('capas'))} layers"

    def release(self):
        self._liberar_atlas()
        for k in ("_p_sup", "_p_nrm", "_p_fl", "_p_dib", "_vao", "_s_vao", "_s_fbo", "_s_tex", "_s_prog"):
            o = getattr(self, k, None)
            if o is not None:
                o.release()
            setattr(self, k, None)
