"""SULFUR - fx.vision: thermal camera, night vision and X-ray, driven by a depth map estimated from the image.

Depth: a neural monocular depth model run with onnxruntime in a background thread (DirectML on the GPU in
Windows, else the CPU). Two models, both free and downloaded once on first use:
  - Fast: MiDaS v2.1 small, 256x256 (MIT, Intel ISL). ~66 MB.
  - Quality: Depth Anything V2 Small, any size multiple of 14 (Apache-2.0; ONNX export by fabio-sim). ~99 MB.
Auto uses Quality (Fast live if this computer needs more than ~220 ms per frame for it); exports always use
Quality and wait for every frame's depth, so they are exact.
Without onnxruntime or a model the effect still works with a rough depth guessed from the image.

GPU passes:
  1. model input: the input at the model's size (8-bit), read back for the worker.
  2. joint bilateral upsampling: the model's low-res depth to half res, guided by the full-res colors (edges of
     the depth snap to the edges of the picture), then a temporal blend (Depth Smooth).
  3. signal (half res): heat / intensified light / density, plus the depth and a subject mask.
  4. glow: two separable blurs at quarter res (halos, bloom, X-ray thickness).
  5. output: palette, phosphor or film, sensor noise, tube, HUD.
"""
import numpy as np

from ...engine.core import P, register
from ...engine import neuronal
from ...engine.neuronal import DESENFOQUE_SRC, GLSL_COMUN as COMUN
from ...engine.profundidad import MOTOR, Profundidad
from ._base import FXBase

# signal: r = heat / light / density, g = halo source, b = nearness, a = subject mask
SENAL_SRC = COMUN + """uniform int uModo; uniform float uProf, uPiel, uGanancia, uIR, uABC; out vec4 fragColor;
void main(){
 vec3 c = clamp(despremult(texture(sTD2DInputs[0], vUV.st)), 0.0, 4.0);
 float l = luma(c);
 float n = texture(sTD2DInputs[1], vUV.st).r;
 // subject mask: near AND upright. The ground also gets near towards the bottom of the frame, but its depth
 // changes fast going up; people, posts and walls keep the same depth along their height.
 vec2 tx = 1.0/vec2(textureSize(sTD2DInputs[1], 0));
 float n1 = texture(sTD2DInputs[1], vUV.st + vec2(0.0, 6.0*tx.y)).r;
 float n0 = texture(sTD2DInputs[1], vUV.st - vec2(0.0, 6.0*tx.y)).r;
 float dy = 2.0*max(abs(n1 - n), abs(n - n0));     // one-sided too, so the frame's edge rows are not "upright"
 float erguido = 1.0 - smoothstep(0.02, 0.06, dy);
 float mascara = smoothstep(0.3, 0.65, n)*erguido;
 float s = 0.0, halo = 0.0;
 if(uModo == 0){                        // thermal base: light and skin (depth is added in the output pass)
   float y = l, cb = 0.5 - 0.169*c.r - 0.331*c.g + 0.5*c.b, cr = 0.5 + 0.5*c.r - 0.419*c.g - 0.081*c.b;
   float piel = smoothstep(0.02, 0.0, abs(cb - 0.40) - 0.08)*smoothstep(0.02, 0.0, abs(cr - 0.60) - 0.07)
              * smoothstep(0.12, 0.3, y);
   s = 0.1 + 0.42*l*(1.0 - 0.4*uProf);
   s += piel*uPiel*0.45*(0.35 + 0.65*n);
   s += smoothstep(0.88, 1.0, l)*0.35;            // lamps and lit windows burn
   halo = max(s - 0.6, 0.0);
 } else if(uModo == 1){                 // night vision: intensified light plus an IR lamp that falls off with depth
   // IR response (red-heavy: skin reads bright and smooth), tube gain x ABC, and the IR lamp: what is near is
   // lit, the background falls into darkness (that is what the depth is for)
   float lir = dot(c, vec3(0.55, 0.35, 0.10));
   float caida = mix(1.0, 0.2 + 0.8*pow(clamp(n, 0.0, 1.0), 1.6), uIR);
   s = lir*uGanancia*uABC*caida;
   halo = max(s - 0.75, 0.0);
 } else if(uModo == 2){                 // X-ray: dark cloth and shadows read dense
   s = 1.0 - clamp(l, 0.0, 1.0);
   halo = mascara;
 } else {
   s = n;
 }
 fragColor = vec4(s, halo, n, mascara);
}"""



SALIDA_SRC = COMUN + """uniform int uModo, uPaleta, uFosforo, uTubo, uHud, uInvertir;
uniform float uIR, uABC, uPielBlanca, uProf, uGanancia, uContraste, uDetalle, uBrillo, uRuido, uResol, uNiebla, uFrame, uTmin, uTmax;
out vec4 fragColor;
vec2 RES; vec2 TX;
const int GLIFOS[14] = int[14](31599, 11415, 29671, 29647, 23497, 31183, 31215, 29257, 31727, 31695, 2, 31015,
                               27648, 448);

vec3 paleta(float t){
 t = clamp(t, 0.0, 1.0);
 if(uInvertir > 0) t = 1.0 - t;
 vec3 k[7];
 if(uPaleta == 0) return vec3(t);
 if(uPaleta == 1) return vec3(1.0 - t);
 if(uPaleta == 2){ k[0]=vec3(0.0); k[1]=vec3(0.10,0.0,0.36); k[2]=vec3(0.50,0.0,0.56); k[3]=vec3(0.86,0.16,0.20);
   k[4]=vec3(0.98,0.50,0.0); k[5]=vec3(1.0,0.86,0.20); k[6]=vec3(1.0,1.0,0.92); }
 else if(uPaleta == 3){ k[0]=vec3(0.0); k[1]=vec3(0.0,0.0,0.75); k[2]=vec3(0.0,0.75,1.0); k[3]=vec3(0.0,0.9,0.2);
   k[4]=vec3(1.0,0.95,0.0); k[5]=vec3(1.0,0.15,0.0); k[6]=vec3(1.0,1.0,1.0); }
 else if(uPaleta == 4){ k[0]=vec3(0.0,0.02,0.10); k[1]=vec3(0.0,0.12,0.40); k[2]=vec3(0.05,0.40,0.80);
   k[3]=vec3(0.35,0.80,1.0); k[4]=vec3(0.85,0.75,0.40); k[5]=vec3(1.0,0.62,0.10); k[6]=vec3(1.0,0.95,0.80); }
 else { k[0]=vec3(0.0); k[1]=vec3(0.25,0.0,0.0); k[2]=vec3(0.62,0.02,0.0); k[3]=vec3(0.92,0.18,0.0);
   k[4]=vec3(1.0,0.48,0.0); k[5]=vec3(1.0,0.80,0.25); k[6]=vec3(1.0,1.0,0.95); }
 float x = t*6.0; int i = int(min(floor(x), 5.0));
 return mix(k[i], k[i + 1], smoothstep(0.0, 1.0, x - float(i)));
}

// one 3x5 glyph cell: px in glyph pixels from its top-left
float glifo(int g, vec2 px){
 if(px.x < 0.0 || px.y < 0.0 || px.x >= 3.0 || px.y >= 5.0) return 0.0;
 int bit = 14 - (int(px.y)*3 + int(px.x));
 return float((GLIFOS[g] >> bit) & 1);
}
// a temperature like 36.4 C at top-left o (pixels, y down), glyphs s pixels big
float temperatura(float v, vec2 frag, vec2 o, float s){
 vec2 p = (frag - o)/s;
 int g[7]; int n = 0;
 float a = abs(v);
 int d10 = int(floor(a/10.0)) % 10, d1 = int(floor(a)) % 10, d01 = int(floor(a*10.0)) % 10;
 if(v < 0.0) g[n++] = 13;
 if(d10 > 0) g[n++] = d10;
 g[n++] = d1; g[n++] = 10; g[n++] = d01; g[n++] = 12; g[n++] = 11;
 float c = 0.0;
 for(int i = 0; i < 7; i++){ if(i < n) c = max(c, glifo(g[i], p - vec2(float(i)*4.0, 0.0))); }
 return c;
}

// skin by color (YCbCr), on a slightly blurred sample, only where the depth says there is a subject
// (beige walls and wood have skin colors too)
float pielBlanca(vec2 uv, float sujeto){
 vec3 c = vec3(0.0);
 for(int k = 0; k < 4; k++){
   vec2 o = vec2(k == 0 ? 2.0 : (k == 1 ? -2.0 : 0.0), k == 2 ? 2.0 : (k == 3 ? -2.0 : 0.0))*TX;
   c += clamp(despremult(texture(sTD2DInputs[0], uv + o)), 0.0, 1.0);
 }
 c *= 0.25;
 float y = luma(c), cb = 0.5 - 0.169*c.r - 0.331*c.g + 0.5*c.b, cr = 0.5 + 0.5*c.r - 0.419*c.g - 0.081*c.b;
 float piel = smoothstep(0.025, 0.0, abs(cb - 0.40) - 0.07)*smoothstep(0.025, 0.0, abs(cr - 0.60) - 0.065)
            * smoothstep(0.1, 0.25, y);
 return piel*smoothstep(0.05, 0.35, sujeto);
}

float calor(vec2 uv){
 // thermal sensor: soft low resolution (Sensor Res), halo around hot things
 vec4 g = texture(sTD2DInputs[2], uv);
 vec4 s = texture(sTD2DInputs[1], uv);
 s.rg = mix(s.rg, g.rg, 0.75*uResol);        // a small sensor: soft, not blocky
 // what stands out in depth is warm: the subject mask, or anything nearer than its surroundings
 float objeto = max(s.a, smoothstep(0.02, 0.12, s.b - g.b));
 float h = s.r + uProf*(0.6*objeto + 0.12*s.b);
 h += (g.g + 0.35*g.a*uProf)*uBrillo*0.9;
 h = (h - 0.45)*uContraste + 0.45 + (uGanancia - 1.0)*0.2;
 return h;
}

void main(){
 RES = uTDOutputInfo.res.zw; TX = uTDOutputInfo.res.xy;
 vec2 uv = vUV.st;
 vec2 frag = vec2(gl_FragCoord.x, RES.y - gl_FragCoord.y);
 vec3 c;
 // visible-light detail (high-pass of the input), used by every mode
 float lc = luma(despremult(texture(sTD2DInputs[0], uv)));
 float lv = 0.25*(luma(despremult(texture(sTD2DInputs[0], uv + vec2(2.0, 0.0)*TX)))
                + luma(despremult(texture(sTD2DInputs[0], uv - vec2(2.0, 0.0)*TX)))
                + luma(despremult(texture(sTD2DInputs[0], uv + vec2(0.0, 2.0)*TX)))
                + luma(despremult(texture(sTD2DInputs[0], uv - vec2(0.0, 2.0)*TX))));
 float hp = lc - lv;
 float grano = h21(floor(frag) + vec2(uFrame*0.618, uFrame*1.37)) - 0.5;

 if(uModo == 0){
   float h = calor(uv);
   h += abs(hp)*uDetalle*2.2;                                       // MSX-style visible edges
   h += (h21(vec2(floor(frag.x), 7.0)) - 0.5)*0.025*uRuido;         // fixed-pattern column noise
   h += grano*0.07*uRuido;
   c = paleta(h);
   if(uHud > 0){
     // crosshair and spot temperature at the center, palette bar with the range on the right
     vec2 m = RES*0.5;
     vec2 d = abs(frag - m);
     float s = max(1.0, floor(RES.y/360.0));
     float cruz = (d.y < 0.75*s && d.x > 5.0*s && d.x < 20.0*s) || (d.x < 0.75*s && d.y > 5.0*s && d.y < 20.0*s)
                ? 1.0 : 0.0;
     float hc = 0.0;
     for(int j = -1; j <= 1; j++) for(int i = -1; i <= 1; i++) hc += calor(vec2(0.5) + vec2(i, j)*TX*6.0);
     hc /= 9.0;
     float tc = mix(uTmin, uTmax, clamp(hc, 0.0, 1.0));
     float txt = temperatura(tc, frag, m + vec2(24.0, 8.0)*s, 2.0*s);
     float x0 = RES.x - 30.0*s, x1 = RES.x - 22.0*s, y0 = RES.y*0.18, y1 = RES.y*0.82;
     if(frag.x > x0 && frag.x < x1 && frag.y > y0 && frag.y < y1) c = paleta(1.0 - (frag.y - y0)/(y1 - y0));
     float marco = (frag.x > x0 - s && frag.x < x1 + s && frag.y > y0 - s && frag.y < y1 + s)
                 && !(frag.x > x0 && frag.x < x1 && frag.y > y0 && frag.y < y1) ? 1.0 : 0.0;
     txt = max(txt, temperatura(uTmax, frag, vec2(x0 - 34.0*s, y0 - 2.0*s), 1.5*s));
     txt = max(txt, temperatura(uTmin, frag, vec2(x0 - 34.0*s, y1 - 6.0*s), 1.5*s));
     float hud = max(max(cruz, txt), marco);
     // a dark outline so the HUD reads on any palette
     float sombra = 0.0;
     for(int k = 0; k < 4; k++){
       vec2 o = vec2(k == 0 ? s : (k == 1 ? -s : 0.0), k == 2 ? s : (k == 3 ? -s : 0.0));
       sombra = max(sombra, temperatura(tc, frag + o, m + vec2(24.0, 8.0)*s, 2.0*s));
     }
     c = mix(c, vec3(0.0), sombra*0.6);
     c = mix(c, vec3(1.0), hud);
   }
 } else if(uModo == 1){
   // full-resolution picture (the signal is half res: only its depth and glow are used here)
   vec2 dc = uv - 0.5;
   vec2 uvd = 0.5 + dc*(1.0 - 0.03*dot(dc, dc)*4.0);              // slight lens barrel
   vec3 ci = clamp(despremult(texture(sTD2DInputs[0], uvd)), 0.0, 4.0);
   vec4 s = texture(sTD2DInputs[1], uvd);
   vec4 g = texture(sTD2DInputs[2], uvd);
   float lir = dot(ci, vec3(0.55, 0.35, 0.10));
   float caida = mix(1.0, 0.2 + 0.95*pow(clamp(s.b, 0.0, 1.0), 1.6), uIR);
   float L = lir*uGanancia*uABC*caida;
   L = mix(L, g.r, 0.12*uBrillo);                                  // soft focus, only with Bloom
   L += g.g*uBrillo*1.1 + g.r*uBrillo*0.22;                        // halos on highlights + a soft mist
   L += hp*uDetalle*0.6;
   L = mix(L, 0.06*uGanancia, uNiebla*(1.0 - clamp(s.b, 0.0, 1.0))*0.8);   // the far distance sinks into murk
   L = clamp((L - 0.42)*uContraste + 0.42, 0.0, 3.0);
   if(uInvertir > 0) L = max(1.05 - L, 0.0);                       // negative, still in the phosphor's colors
   L += grano*uRuido*(0.05 + 0.13*(1.0 - clamp(L, 0.0, 1.0)));     // fine tube grain, stronger in the dark
   if(h21(floor(frag) + uFrame*3.1) < 0.0002*uRuido) L += 0.8;      // rare sparkles
   L = 1.0 - exp(-L*1.4);                                           // soft shoulder: highlights bloom, never clip
   // phosphor as a 4-key ramp (dark green-black -> deep green -> mint -> almost white), not a flat neon tint
   vec3 k0, k1, k2, k3;
   // vivid P43 green (the owner: "more alive"), white only at the very top
   if(uFosforo == 0){ k0 = vec3(0.0, 0.025, 0.004); k1 = vec3(0.02, 0.26, 0.04); k2 = vec3(0.20, 0.86, 0.18);
                      k3 = vec3(0.72, 1.0, 0.60); }
   else { k0 = vec3(0.008, 0.010, 0.014); k1 = vec3(0.15, 0.17, 0.21); k2 = vec3(0.58, 0.62, 0.68);
          k3 = vec3(0.95, 0.97, 1.0); }
   c = L < 0.33 ? mix(k0, k1, L/0.33) : (L < 0.7 ? mix(k1, k2, (L - 0.33)/0.37) : mix(k2, k3, (L - 0.7)/0.3));
   // skin glows white over the phosphor (with Invert too), the rest keeps the effect
   float pb = pielBlanca(uvd, g.a)*uPielBlanca;
   c = mix(c, vec3(0.93, 1.0, 0.94)*(0.55 + 0.55*clamp(lir*1.6, 0.0, 1.0)), pb);   // keeps the skin's own shading
   // tube: one or two circles
   float v = 1.0;
   if(uTubo == 0){ vec2 q = (uv - 0.5)*vec2(RES.x/RES.y, 1.0); v = smoothstep(0.49, 0.44, length(q)); }
   else if(uTubo == 1){ vec2 q = (uv - 0.5)*vec2(RES.x/RES.y, 1.0);
     float r = 0.42; float a = smoothstep(r + 0.02, r - 0.03, length(q - vec2(-0.3, 0.0)));
     float b = smoothstep(r + 0.02, r - 0.03, length(q - vec2(0.3, 0.0))); v = max(a, b); }
   else { vec2 q = (uv - 0.5)*vec2(1.0, 0.8); v = 1.0 - smoothstep(0.12, 0.5, dot(q, q))*0.55; }
   c *= v;
 } else if(uModo == 2){
   vec4 s = texture(sTD2DInputs[1], uv);
   vec4 g = texture(sTD2DInputs[2], uv);
   // thickness = how deep inside a near subject (blurred mask); rim = depth edges
   float grueso = g.a;
   vec2 e = TX*3.0;
   float gx = texture(sTD2DInputs[1], uv + vec2(e.x, 0.0)).b - texture(sTD2DInputs[1], uv - vec2(e.x, 0.0)).b;
   float gy = texture(sTD2DInputs[1], uv + vec2(0.0, e.y)).b - texture(sTD2DInputs[1], uv - vec2(0.0, e.y)).b;
   float borde = smoothstep(0.03, 0.14, length(vec2(gx, gy)));
   float dens = mix(s.r*0.55, s.r*0.3 + grueso*1.1 + s.r*s.a*0.35, uProf) + abs(hp)*uDetalle*3.0 + borde*0.35*uProf;
   dens *= uGanancia*0.85;
   dens = pow(clamp(dens, 0.0, 1.6), 1.0/max(uContraste, 0.1));
   if(uInvertir > 0) dens = 1.05 - min(dens, 1.05);
   dens = max(dens, pielBlanca(uv, g.a)*uPielBlanca*1.1);
   c = mix(vec3(0.005, 0.012, 0.03), vec3(0.78, 0.92, 1.0), clamp(dens, 0.0, 1.0)) + vec3(0.6, 0.85, 1.0)*max(dens - 1.0, 0.0);
   c += vec3(0.25, 0.5, 0.8)*g.a*uBrillo*0.25;
   c += grano*0.05*uRuido;
   vec2 q = uv - 0.5; c *= 1.0 - dot(q, q)*0.8;
 } else {
   float n = texture(sTD2DInputs[1], uv).b;
   c = vec3(uInvertir > 0 ? 1.0 - clamp(n, 0.0, 1.0) : clamp(n, 0.0, 1.0));
 }
 fragColor = TDOutputSwizzle(vec4(max(c, 0.0), 1.0));
}"""


@register
class Vision(FXBase):
    TYPE, LABEL = "fx.vision", "Vision"
    BASE = "vision"
    ORDER = 600
    HELP = ("Thermal camera, night vision or X-ray, built on a depth map estimated from the picture by a neural "
            "network (MiDaS v2.1 small, MIT, or Depth Anything V2 Small, Apache-2.0; downloaded once, 66 / 99 MB). "
            "Thermal: near things and skin are warm, the far distance cold, with a palette, sensor blur and noise, "
            "visible edges (Detail, like FLIR MSX) and a HUD. Night Vision: intensified light plus an IR lamp "
            "that falls off with depth, phosphor, tube, scintillation and halos. X-Ray: subjects become "
            "translucent, thicker inside, with depth edges. Depth Map shows the estimated depth (white = near). "
            "Depth Model Auto uses Quality, or Fast live if the computer is too slow for it; exports always use "
            "Quality, frame by frame.")
    KNOBS = ["profundidad", "ganancia", "contraste", "detalle", "bloom", "ruido", "resolucion", "calor_piel",
             "iluminador", "niebla", "piel_blanca", "suave_prof", "mezcla"]
    PARAMS = [
        P("modo", "menu", "termica", "Mode", options=["termica", "nocturna", "rayosx", "profundidad"],
          option_labels=["Thermal", "Night Vision", "X-Ray", "Depth Map"]),
        P("paleta", "menu", "hierro", "Palette", options=["blanco", "negro", "hierro", "arcoiris", "artico", "lava"],
          option_labels=["White Hot", "Black Hot", "Ironbow", "Rainbow", "Arctic", "Lava"],
          help="Thermal colors, from cold to hot."),
        P("fosforo", "menu", "verde", "Phosphor", options=["verde", "blanco"], option_labels=["Green", "White"],
          help="Night vision tube: classic green (P43) or white phosphor (P45)."),
        P("tubo", "menu", "ninguno", "Tube", options=["mono", "binocular", "ninguno"],
          option_labels=["Mono", "Binocular", "None"], help="Night vision eyepiece mask (None = full frame, soft vignette)."),
        P("modelo", "menu", "ninguno", "Depth Model", options=["auto", "rapido", "calidad", "ninguno"],
          option_labels=["Auto", "Fast", "Quality", "Off"],
          help="Off (default): a rough depth from the picture, no neural network. Turn a model on when the project "
               "needs real depth: Auto = Quality, or Fast live if this computer takes over ~220 ms for it (exports always Quality, "
               "frame by frame). Fast: MiDaS small (light, blurry). Quality: Depth Anything V2 Small (sharp; live "
               "it updates as often as the computer allows). Off: a rough depth from the picture, no network."),
        P("invertir", "bool", False, "Invert",
          help="Negative image that keeps the effect: night vision stays in its phosphor color, thermal swaps hot and "
               "cold, X-ray turns into a negative. Combine with Skin Glow so people's skin still reads white."),
        P("hud", "bool", True, "HUD", help="Thermal: crosshair, spot temperature and the palette's range."),
        P("profundidad", "float", 0.8, "Depth", 0, 1,
          help="How much the depth map drives the effect (heat of near things, IR lamp falloff, X-ray thickness)."),
        P("ganancia", "float", 1.0, "Gain", 0, 4, help="Exposure / tube gain."),
        P("contraste", "float", 1.2, "Contrast", 0.2, 3),
        P("detalle", "float", 0.35, "Detail", 0, 1, help="Visible-light edges laid into the image."),
        # key "bloom" (was "brillo", default 0.6): the owner wanted the effects crisp, so old projects lose it too
        P("bloom", "float", 0.0, "Bloom", 0, 1, help="Halos around hot or bright things, and in night vision a soft "
          "mist over the whole picture. Off by default: the effects stay crisp."),
        P("ruido", "float", 0.4, "Noise", 0, 1, help="Sensor noise, scintillation and grain."),
        P("resolucion", "float", 0.35, "Sensor Res", 0, 1, help="Thermal: lower sensor resolution as it grows."),
        P("calor_piel", "float", 0.7, "Skin Heat", 0, 1, help="Thermal: faces and hands glow hotter."),
        P("iluminador", "float", 0.4, "IR Light", 0, 1, help="Night vision: an infrared lamp lighting near things."),
        P("niebla", "float", 0.15, "Depth Fog", 0, 1, help="Night vision: the far distance fades into the tube's glow."),
        P("piel_blanca", "float", 0.0, "Skin Glow", 0, 1,
          help="Night vision / X-ray: skin glows white on top of the effect (found by color, only on near subjects; "
               "needs color footage)."),
        P("suave_prof", "float", 0.3, "Depth Smooth", 0, 1, help="Smooths the depth over time (less flicker, more lag)."),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self._prof = Profundidad(self)
        self._abc = 1.0
        self._t_abc = None

    # the rack shows only what the current mode uses (the right panel still shows everything)
    _SOLO = {"termica": {"resolucion", "calor_piel", "paleta", "hud"},
             "nocturna": {"iluminador", "niebla", "fosforo", "tubo", "piel_blanca"},
             "rayosx": {"piel_blanca"}, "profundidad": set()}
    _DE_MODO = {"resolucion", "calor_piel", "paleta", "hud", "iluminador", "niebla", "fosforo", "tubo", "piel_blanca"}

    def _visible(self, p):
        return p.name not in self._DE_MODO or p.name in self._SOLO.get(self.p("modo"), set())

    def perillas(self):
        if self.p("modo") == "profundidad":
            return [p for p in super().perillas() if p.name in ("suave_prof", "mezcla")]
        return [p for p in super().perillas() if self._visible(p)]

    def controles(self):
        return [p for p in super().controles() if self._visible(p)]

    def _buf(self, attr, size, dtype):
        tex = getattr(self, attr, None)
        nuevo = tex is None or tex.size != tuple(size) or tex.dtype != dtype
        fbo = self.target(size=size, attr=attr, dtype=dtype)
        if nuevo:
            fbo.clear(0, 0, 0, 0)
        return getattr(self, attr), fbo

    def procesar(self):
        g, gpu = self.graph, self.gpu
        src = self.input_tex(0)
        if src is None:
            return
        w, h = (int(x) for x in self.out_size())
        medio = (max(1, w // 2), max(1, h // 2))
        prof = self._prof.mapa(src, medio, self.p("modelo"), self.p("suave_prof"))
        guia = self._prof.guia

        modo = ["termica", "nocturna", "rayosx", "profundidad"].index(self.p("modo"))
        if modo == 1 and (self._t_abc is None or abs(g.t - self._t_abc) > 0.1 or g.offline):
            # night vision ABC from the small copy: aims the average at mid-gray, eased like a real tube
            self._t_abc = g.t
            media = float(neuronal.leer_rgb(guia).mean()) / 255.0
            meta = min(5.0, max(0.2, 0.46 / max(media, 0.01)))
            self._abc += (meta - self._abc) * (0.5 if self._abc != 1.0 else 1.0)
        senal, senal_fbo = self._buf("_senal", medio, "f2")
        gpu.run(gpu.program(SENAL_SRC), senal_fbo, [src, prof],
                {"uModo": modo, "uProf": float(self.p("profundidad")), "uPiel": float(self.p("calor_piel")),
                 "uGanancia": float(self.p("ganancia")), "uIR": float(self.p("iluminador")), "uABC": self._abc})
        cuarto = (max(1, w // 4), max(1, h // 4))
        ga, ga_fbo = self._buf("_glow_a", cuarto, "f2")
        gb, gb_fbo = self._buf("_glow_b", cuarto, "f2")
        blur = gpu.program(DESENFOQUE_SRC)
        gpu.run(blur, ga_fbo, [senal], {"uDir": (2.0, 0.0)})
        gpu.run(blur, gb_fbo, [ga], {"uDir": (0.0, 2.0)})
        gpu.run(blur, ga_fbo, [gb], {"uDir": (4.0, 0.0)})
        gpu.run(blur, gb_fbo, [ga], {"uDir": (0.0, 4.0)})

        fbo = self.target()
        gpu.run(gpu.program(SALIDA_SRC), fbo, [src, senal, gb], {
            "uModo": modo, "uPaleta": ["blanco", "negro", "hierro", "arcoiris", "artico", "lava"].index(self.p("paleta")),
            "uFosforo": 0 if self.p("fosforo") == "verde" else 1,
            "uTubo": ["mono", "binocular", "ninguno"].index(self.p("tubo")), "uHud": 1 if self.p("hud") else 0,
            "uInvertir": 1 if self.p("invertir") else 0, "uPielBlanca": float(self.p("piel_blanca")),
            "uProf": float(self.p("profundidad")), "uGanancia": float(self.p("ganancia")),
            "uContraste": float(self.p("contraste")), "uDetalle": float(self.p("detalle")),
            "uBrillo": float(self.p("bloom")), "uRuido": float(self.p("ruido")),
            "uResol": float(self.p("resolucion")), "uNiebla": float(self.p("niebla")),
            "uFrame": float(int(round(g.t * 60.0)) % 100000), "uTmin": 16.0, "uTmax": 40.0,
            "uIR": float(self.p("iluminador")), "uABC": self._abc})
