"""SULFUR - Analog Feedback: an analog video feedback loop (camera -> monitor -> camera, through SD composite video)
seeded by a worked noise instead of a camera, after the owner's reference (studio.kono's "silky smooth but slightly
aggressive feedback loops", read frame by frame in the built-in browser: composite cross-luma zig-zags on the bright
areas, dot-crawl glitter growing on the edges like coral, dark peaking halos, soft dark areas, ~25 fps steps, a
hand-held camera that keeps zooming in and out and turning a little, so shapes bloom and fold like liquid).

The node (`top.feedback_analogo`, Generators) and the Master FX (`fx.feedback_analogo`) share AnalogFeedbackMixin.

Every loop step (Loop Rate per second of the timeline, so preview and export match; paused = frozen; a jump back
restarts), at SD size (Lines x Lines*aspect):
  SEED      domain-warped fBm + ridged fBm (Scale, Detail, Warp, Ridges), carried by a slow flow (Flow, Evolve), cut
            into big dark / bright shapes (Threshold, Softness), plus sparse glitter (Sparkle).
  LOOP      the virtual camera: zoom / turn / drift that wander by themselves (the "hand", smooth sines integrated
            per step) around a wandering center, a slow local warp and Melt (pushed along the previous frame's
            light: liquid); focus blur; Edge = 2D unsharp mask (coral, dark halos); the monitor: Brightness /
            Contrast / Gain on the luma with an S-curve and clip (Gain over 1 = the loop grows, at the edge of chaos),
            Hue Drift / Saturation on the chroma (YIQ); Snow; the seed (and the input) luma-keyed in.
  SIGNAL    NTSC composite encode + decode along each line: Y + carrier x (I cos + Q sin), the carrier phase flips
            every line and every step (dot crawl). Decode: luma = sharp sample mixed with the one-period box by
            Notch (Dot Crawl = what is left of the carrier: the zig-zag), chroma = demodulated and blurred by Chroma
            Bandwidth, Comb mixes in the line above, Chroma Delay, Enhance = horizontal peaking with overshoot, Line
            Jitter + rare tears. The result is the loop's state, so the artifacts are filmed again and grow.
  OUTPUT    upscaled to the output size with scanlines, a rolling hum bar, vignette, exposure, saturation and Tint.
"""
import copy
import math

import numpy as np

from ...engine.core import P, TOP, VAL, register
from ...engine.neuronal import GLSL_COMUN
from . import paletas
from ._base import COMMON_PARAMS, TOPBase

YIQ = """
vec3 rgb2yiq(vec3 c){ return vec3(dot(c, vec3(0.299, 0.587, 0.114)), dot(c, vec3(0.596, -0.274, -0.322)),
                                  dot(c, vec3(0.211, -0.523, 0.312))); }
vec3 yiq2rgb(vec3 y){ return vec3(y.x + 0.956*y.y + 0.621*y.z, y.x - 0.272*y.y - 0.647*y.z, y.x - 1.106*y.y + 1.703*y.z); }
"""

SEMILLA_SRC = GLSL_COMUN + """uniform float uEscala, uOct, uWarp, uCresta, uUmbral, uSuave, uTau, uBrillos, uAspecto, uSemilla, uColorRuido;
uniform vec2 uFlujo; uniform float uPaso, uSemEnt, uHayEnt; out vec4 fragColor;
float fbm(vec3 p, float oct){ float a = 0.5, s = 0.0;
 for(int i = 0; i < 6; i++){ if(float(i) >= oct) break; s += a*TDSimplexNoise(p); p = p*2.03 + vec3(1.7, 9.2, 3.1); a *= 0.5; }
 return s; }
float billow(vec3 p, float oct){ float a = 0.5, s = 0.0;   // |noise| octaves: cauliflower clouds
 for(int i = 0; i < 6; i++){ if(float(i) >= oct) break; s += a*abs(TDSimplexNoise(p)); p = p*2.07 + vec3(5.1, 2.3, 7.7); a *= 0.5; }
 return s; }
void main(){
 vec2 p = (vUV.st - 0.5)*vec2(uAspecto, 1.0)*uEscala + uFlujo + uSemilla*7.31;
 vec3 P = vec3(p, uTau);
 // one gentle domain warp (a slow fBm bends the shapes: folds and smoke, never marble rings)
 vec2 q = vec2(fbm(P*0.6, 3.0), fbm(P*0.6 + vec3(5.2, 1.3, 2.1), 3.0));
 vec3 W = P + vec3(q*uWarp*1.2, 0.0);
 float f = clamp(fbm(W, uOct)*0.9 + 0.5, 0.0, 1.0);          // big soft masses
 float b = clamp(billow(W*1.3, uOct)*1.6, 0.0, 1.0);         // cauliflower detail
 float v = mix(f, f*0.55 + b*0.6, uCresta);
 v = smoothstep(uUmbral - uSuave, uUmbral + uSuave, v);
 // Seed Shape: the input's light shapes the noise (the clouds grow where the picture is lit)
 if(uHayEnt > 0.5) v *= mix(1.0, smoothstep(0.02, 0.7, luma(texture(sTD2DInputs[0], vUV.st).rgb))*1.6, uSemEnt);
 // sparse glitter on the bright shapes' edges
 vec2 celda = floor(gl_FragCoord.xy*0.5);
 float borde = v*(1.0 - v)*4.0;
 float sp = step(1.0 - uBrillos*0.015, h21(celda + floor(uPaso)*0.73))*borde;
 // a little chroma that drifts over the shapes: the composite carrier needs color to draw its zig-zag
 float hue = TDSimplexNoise(vec3(p*0.35, uTau*0.5 + 11.0))*3.1416 + 1.0;
 float Y = clamp(v + sp*1.5, 0.0, 2.0);
 vec2 iq = vec2(cos(hue), sin(hue))*0.22*uColorRuido*Y;
 vec3 rgb = vec3(Y + 0.956*iq.x + 0.621*iq.y, Y - 0.272*iq.x - 0.647*iq.y, Y - 1.106*iq.x + 1.703*iq.y);
 fragColor = vec4(max(rgb, 0.0), 1.0);
}"""

LAZO_SRC = GLSL_COMUN + YIQ + """
uniform float uAspecto, uZoom, uAng, uWarpL, uEscWarp, uTau, uDerrite, uFoco, uBorde;
uniform vec2 uCentro, uDesp;
uniform float uBrillo, uContraste, uGanancia, uSat, uTono, uNieve, uPaso, uAuto, uObjetivo;
uniform sampler2D uMedia;
uniform float uCurva, uMezSemilla, uKeySemilla, uKey, uKeySuave, uMezEntrada, uHayEntrada, uReset;
uniform float uEntForma, uEntWarp, uEntKey;
uniform int uDespModo, uDespMapa; uniform float uDespK, uDespBandas, uDespPaso, uDespN, uDespT;
out vec4 fragColor;
vec3 lee(vec2 uv){ if(any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return vec3(0.0);
                   return texture(sTD2DInputs[0], uv).rgb; }
void main(){
 vec2 uv = vUV.st;
 vec3 semilla = texture(sTD2DInputs[1], uv).rgb;
 if(uReset > 0.5){ fragColor = vec4(semilla*0.8, 1.0); return; }
 vec2 px = 1.0/vec2(textureSize(sTD2DInputs[0], 0));
 // where the virtual camera looks: around a wandering center, a slow local warp and the melt (liquid)
 vec2 d = (uv - uCentro)*vec2(uAspecto, 1.0);
 vec2 w = vec2(TDSimplexNoise(vec3(d*uEscWarp, uTau*0.35)), TDSimplexNoise(vec3(d*uEscWarp + 7.3, uTau*0.35 + 3.1)));
 float lx = luma(lee(uv + vec2(2.0*px.x, 0.0))) - luma(lee(uv - vec2(2.0*px.x, 0.0)));
 float ly = luma(lee(uv + vec2(0.0, 2.0*px.y))) - luma(lee(uv - vec2(0.0, 2.0*px.y)));
 d += w*uWarpL*0.006 + vec2(lx, ly)*uDerrite*0.004;
 // Input Warp: the picture's light bends where the camera looks, so the loop flows along the picture's shapes
 float li = 0.0;
 if(uHayEntrada > 0.5){
   li = luma(texture(sTD2DInputs[2], uv).rgb);
   vec2 pe = 2.5/vec2(textureSize(sTD2DInputs[2], 0));
   vec2 ge = vec2(luma(texture(sTD2DInputs[2], uv + vec2(pe.x, 0.0)).rgb) - luma(texture(sTD2DInputs[2], uv - vec2(pe.x, 0.0)).rgb),
                  luma(texture(sTD2DInputs[2], uv + vec2(0.0, pe.y)).rgb) - luma(texture(sTD2DInputs[2], uv - vec2(0.0, pe.y)).rgb));
   d -= ge*uEntWarp*0.012;
 }
 float c = cos(uAng), s = sin(uAng);
 vec2 src = mat2(c, s, -s, c)*d/uZoom - uDesp;
 vec2 suv = src/vec2(uAspecto, 1.0) + uCentro;
 // Displace: every step the camera reads a little further along a direction, by a map, so the picture streams that
 // way and the loop compounds it into trails (TouchDesigner's displace-inside-a-feedback glitch). Bands = only some
 // horizontal strips move, changing on the glitch clock.
 if(uDespK > 0.0){
   float m;
   if(uDespMapa == 0) m = luma(lee(uv));                                         // the loop's own light
   else if(uDespMapa == 1) m = TDSimplexNoise(vec3(d*2.2, uDespT))*0.5 + 0.5;   // a moving noise
   else m = uHayEntrada > 0.5 ? luma(texture(sTD2DInputs[2], uv).rgb) : luma(lee(uv));   // the picture's light
   if(uDespBandas > 0.0){
     float fila = floor(uv.y*uDespN);
     float on = step(h21(vec2(fila, uDespPaso)), uDespBandas*0.8 + 0.1);
     m *= mix(1.0, on*(0.5 + h21(vec2(fila + 0.5, uDespPaso))), uDespBandas);
   }
   vec2 dr = (uv - uCentro)*vec2(uAspecto, 1.0);
   vec2 dir;
   if(uDespModo == 0) dir = dr*2.0;                       // into the depth: the picture keeps falling to the center
   else if(uDespModo == 1) dir = -dr*2.0;                 // outward: it keeps coming at you
   else if(uDespModo == 2) dir = vec2(-1.0, 0.0);         // to the right (reads from the left)
   else if(uDespModo == 3) dir = vec2(1.0, 0.0);          // to the left
   else if(uDespModo == 4) dir = vec2(0.0, -1.0);         // up
   else if(uDespModo == 5) dir = vec2(0.0, 1.0);          // down
   else dir = vec2(-dr.y, dr.x)*2.0;                      // swirl
   suv += dir/vec2(uAspecto, 1.0)*m*uDespK*0.012;
 }
 // lens: a little out of focus; Edge = unsharp mask on the same taps (coral edges, dark halos)
 vec2 r = px*max(uFoco, 0.3);
 vec3 c0 = lee(suv);
 vec3 cb = 0.25*(lee(suv + vec2(r.x, 0.0)) + lee(suv - vec2(r.x, 0.0)) + lee(suv + vec2(0.0, r.y)) + lee(suv - vec2(0.0, r.y)));
 vec3 col = mix(c0, cb, clamp(uFoco*0.35, 0.0, 0.8));
 col += (c0 - cb)*uBorde;
 // the monitor: an S-curve on the luma, clipped like a real screen; the chroma turned and scaled
 vec3 y = rgb2yiq(max(col, -0.2));
 // the camera's automatic gain (AGC): the picture's mean light (top mipmap of the last state) pulls the
 // brightness toward Level Target, so the loop lives at the edge of chaos instead of dying or burning
 float media = texture(uMedia, vec2(0.5)).r;
 float L = (y.x - 0.5)*uContraste + 0.5 + uBrillo + uAuto*(uObjetivo - media)*2.0;
 L *= uGanancia;
 // Input Shape: the monitor's gain follows the picture: the loop's texture lives where the picture is lit and
 // dies where it is dark, so the picture appears from inside the feedback instead of on top of it
 if(uHayEntrada > 0.5) L *= mix(1.0, 0.35 + 1.3*smoothstep(0.0, 0.8, li), uEntForma);
 L = max(L, 0.0);
 L = L < 0.7 ? L : 0.7 + 0.3*(1.0 - exp(-(L - 0.7)/0.3));   // a soft shoulder: bright areas keep their texture
 L = mix(L, L*L*(3.0 - 2.0*L), uCurva);                    // S-curve: hard contrast that the loop compounds
 float ct = cos(uTono), st = sin(uTono);
 vec2 iq = mat2(ct, st, -st, ct)*y.yz*uSat;
 iq *= min(1.0, 0.24/max(length(iq), 1e-4));               // the chroma grows up to a limit (and keeps the carrier)
 col = yiq2rgb(vec3(L, iq));
 col += (h21(gl_FragCoord.xy + vec2(uPaso*13.1, uPaso*7.7)) - 0.5)*uNieve;
 // the seed comes in twice: a soft crossfade (the loop relaxes toward the noise, dark parts too) and a luma key
 // (its bright parts burn in); so the loop always has new matter and never fills with one color
 col = mix(col, semilla, uMezSemilla);
 float k = smoothstep(uKey - uKeySuave, uKey + uKeySuave, luma(semilla))*uKeySemilla;
 col = mix(col, max(col, semilla), k);
 if(uHayEntrada > 0.5){
   // Input Mix: a little of the picture every step (an analog mixer at low level): the loop's zoom, warp, blur and
   // composite carrier eat it, so it is absorbed into the texture. Hard Key = the old luma key (a crisp layer).
   vec3 ec = clamp(texture(sTD2DInputs[2], uv).rgb, 0.0, 1.0);
   col = mix(col, ec, uMezEntrada);
   float ke = smoothstep(uKey - uKeySuave, uKey + uKeySuave, luma(ec))*uEntKey;
   col = mix(col, ec, ke);
 }
 fragColor = vec4(clamp(col, 0.0, 1.2), 1.0);
}"""

ENTRADA_SRC = GLSL_COMUN + """out vec4 fragColor;
void main(){ vec4 c = texture(sTD2DInputs[0], vUV.st); fragColor = vec4(clamp(despremult(c), 0.0, 1.0)*c.a, 1.0); }"""

# the state's mean light for the automatic gain, into a 1x1 texture: a 6x6 grid on mip level 4 (the 1x1 mip level of a
# non-power-of-two texture is a biased sample: 0.39 for a 0.22 mean)
MEDIA_SRC = GLSL_COMUN + """out vec4 fragColor;
void main(){
 float m = 0.0;
 for(int j = 0; j < 6; j++) for(int i = 0; i < 6; i++)
   m += luma(textureLod(sTD2DInputs[0], (vec2(i, j) + 0.5)/6.0, 4.0).rgb);
 fragColor = vec4(m/36.0);
}"""

SENAL_SRC = GLSL_COMUN + YIQ + """
uniform float uCiclos, uNotch, uBandaC, uPeine, uRetrasoC, uRealce, uTemblor, uPaso, uTirones, uTextura, uChevron, uCrawl, uAngulo;
uniform float uStreak, uStreakLargo, uStreakEstira, uStreakColor, uStreakT;
out vec4 fragColor;
float W;
// the carrier's phase: along the line, plus a jump of Line Phase every Chevron lines
float fase(float x, float linea){
 // the reference (8x zoom): vertical carrier stripes ~128 a line, in bricks of a couple of lines shifted half a period
 return 6.2831853*x*uCiclos/W + uAngulo*floor(linea/max(uChevron, 1.0)) + uCrawl;
}
vec3 lee(float x, float linea){ return texture(sTD2DInputs[0], vec2((x + 0.5)/W, (linea + 0.5)/float(textureSize(sTD2DInputs[0], 0).y))).rgb; }
// Texture adds a carrier that follows the light (as if every bright area were strongly colored, like the reference's
// red): the decoder's leftover then draws the chevrons evenly over everything that is lit
vec2 senal2(float x, float linea){ vec3 y = rgb2yiq(lee(x, linea)); float ph = fase(x, linea);
                                   float s = y.x + y.y*cos(ph) + y.z*sin(ph);
                                   return vec2(s + uTextura*y.x*cos(ph), s); }   // (with Texture, without)
// Streak, after the reference read at 8x over consecutive frames: the violet streaks are NOT displaced pixels. They
// are single lines whose chroma phase is off (hue error), a little hotter, with soft ends that fade in and out along
// the line; the carrier stripes run straight through them, and they live for many frames, drifting and growing.
// So: a smooth per-line selection (simplex across lines, slow in time), a soft envelope along the line whose start
// and length drift, and inside it the chroma is turned toward violet and the light lifted a bit. Optional Stretch
// also drags the line's pixels (mapX). All inside the state, so the loop films the streaks again.
float gA = -1.0, gLen = 0.0, gK = 1.0;
float mapX(float xr){
 if(gLen <= 0.0) return xr;
 float d = xr - gA;
 return d <= 0.0 ? xr : xr - min(d, gLen)*(1.0 - gK)*smoothstep(0.0, gLen*0.3, d);
}
void main(){
 W = float(textureSize(sTD2DInputs[0], 0).x);
 float x = floor(gl_FragCoord.x), linea = floor(gl_FragCoord.y);
 float E = 0.0;                                         // this pixel's streak strength
 if(uStreak > 0.0){
   float n = TDSimplexNoise(vec2(linea*0.83, uStreakT*0.5))*0.5 + 0.5;
   float sel = smoothstep(1.0 - uStreak*0.55, 1.0 - uStreak*0.55 + 0.1, n);
   if(sel > 0.0){
     float c0 = (TDSimplexNoise(vec2(linea*0.11 + 3.0, uStreakT*0.25))*0.5 + 0.5)*W*1.3 - W*0.3;
     float len = uStreakLargo*(0.5 + (TDSimplexNoise(vec2(linea*0.17, uStreakT*0.3 + 9.0))*0.5 + 0.5));
     float r = W*0.07;
     E = sel*smoothstep(c0 - r, c0 + r, x)*(1.0 - smoothstep(c0 + len, c0 + len + r*2.5, x));
     if(uStreakEstira > 0.001 && sel > 0.5){ gA = c0; gLen = len; gK = mix(1.0, 0.05, uStreakEstira); }
   }
 }
 // line timing: a small wobble on every line, and now and then a torn line
 float tj = TDSimplexNoise(vec2(linea*0.045, uPaso*0.37))*uTemblor;
 float hr = h21(vec2(linea, floor(uPaso)));
 tj += step(1.0 - uTirones*0.02, hr)*(hr - 0.5)*40.0*uTirones;
 float xs = x + tj;
 float xd = mapX(xs);                                   // where this pixel is read from (Streak drags it)
 float P = W/uCiclos;                                   // one carrier period in pixels
 float s0 = senal2(xd, linea).x;
 float box = 0.0, wbox = 0.0, ys = 0.0, wy = 0.0;
 vec2 iq = vec2(0.0); float wc = 0.0;
 float sc = max(uBandaC, 0.5);
 for(int k = -7; k <= 7; k++){
   float xk = xd + float(k);       // the decoder reads around the dragged position at its normal spacing (clean colors)
   vec2 s2 = senal2(xk, linea);
   float sk = s2.x;
   float wb = clamp(P*0.5 + 0.5 - abs(float(k)), 0.0, 1.0);   // box over one period: the carrier cancels
   box += sk*wb; wbox += wb;
   float wk = exp(-0.5*float(k*k)/(sc*sc));
   float ph = fase(xk + uRetrasoC, linea);
   float skc = s2.y;                                     // the chroma never sees the Texture carrier
   if(uPeine > 0.0) skc = mix(skc, 0.5*(skc - senal2(xk, linea - 1.0).y), uPeine);   // comb with the line above
   iq += vec2(cos(ph), sin(ph))*skc*wk*2.0; wc += wk;
   float wl = exp(-0.5*float(k*k)/2.2);
   ys += sk*wl; wy += wl;
 }
 box /= wbox; iq /= wc; ys /= wy;
 // luma: Notch keeps the box (clean), the rest lets the carrier through (cross-luma zig-zag, dot crawl)
 float Y = mix(s0, box, uNotch);
 // enhance: horizontal peaking with overshoot (bright edges, dark halos)
 Y += (Y - mix(ys, box, 0.5))*uRealce;
 if(E > 0.0){
   float a = E*uStreakColor*1.1;                         // chroma phase error: the hue turns along the streak
   iq = mat2(cos(a), sin(a), -sin(a), cos(a))*iq + E*uStreakColor*vec2(-0.045, 0.13);   // toward violet
   Y += E*0.06;                                          // and the line runs a little hot
 }
 vec3 rgb = yiq2rgb(vec3(Y, iq));
 fragColor = vec4(clamp(rgb, -0.1, 1.3), 1.0);
}"""

SALIDA_SRC = GLSL_COMUN + paletas.GLSL + """uniform float uLineas, uScan, uHum, uHumVel, uT, uVineta, uExpo, uSatOut; uniform vec3 uTinte;
uniform int uPaleta; uniform float uPalMezcla, uPalDesp, uPalColor;
uniform float uBrillo, uBrilloTam, uBrilloColor, uCuadro;
out vec4 fragColor;
float ls(vec2 p){ return luma(texelFetch(sTD2DInputs[0], ivec2(clamp(p, vec2(0.0), vec2(textureSize(sTD2DInputs[0], 0)) - 1.0)), 0).rgb); }
void main(){
 vec2 uv = vUV.st;
 float lf = uv.y*uLineas;
 vec2 uvl = vec2(uv.x, (floor(lf) + 0.5)/uLineas);
 vec3 c = mix(texture(sTD2DInputs[0], uv).rgb, texture(sTD2DInputs[0], uvl).rgb, uScan);
 // Glitter (the reference's flickering sparkle): bright points on the loop's crumbly edges (where the light jumps
 // from its neighbours, and it is lit), a new random set every frame, white with cyan/violet tints, a soft dot each
 if(uBrillo > 0.0){
   vec2 ts = vec2(textureSize(sTD2DInputs[0], 0));
   vec2 sp = uv*ts/vec2(max(uBrilloTam, 1.0), 1.0);
   vec2 celda = floor(sp);
   vec2 cen = (celda + 0.5)*vec2(max(uBrilloTam, 1.0), 1.0);
   // where bright crumbs sit in a darker neighbourhood (the reference's crusty edges): the light at a small scale
   // (mip 1.5, past the carrier stripes) against the region's light (mip 4.5)
   vec2 uc = cen/ts;
   float lc = luma(textureLod(sTD2DInputs[0], uc, 1.5).rgb), lr = luma(textureLod(sTD2DInputs[0], uc, 4.5).rgb);
   float borde = smoothstep(0.04, 0.22, lc - lr)*smoothstep(0.15, 0.45, lc);
   float hz = h21(celda + vec2(uCuadro*7.13, uCuadro*3.71));
   float on = step(1.0 - uBrillo*0.5*borde, hz);
   vec2 f2 = fract(sp) - 0.5;
   float pt = exp(-dot(f2, f2)*10.0);
   float k = h21(celda + vec2(uCuadro*1.9, 9.1));
   vec3 tono = mix(vec3(1.0), k < 0.5 ? vec3(0.55, 0.9, 1.0) : vec3(0.85, 0.6, 1.0), uBrilloColor*0.7);
   c += tono*on*pt*(0.8 + 1.0*h21(celda + vec2(4.2, uCuadro)));
 }
 float f = fract(lf) - 0.5;
 c *= mix(1.0, 0.6 + 0.8*exp(-f*f*14.0), uScan);
 float hb = 0.5 + 0.5*sin(6.2831853*(uv.y*0.9 - uT*uHumVel));
 c *= 1.0 - uHum*0.45*hb*hb;
 vec2 dc = uv - 0.5;
 c *= 1.0 - uVineta*smoothstep(0.2, 0.75, length(dc*vec2(1.0, 0.85)));
 c *= uExpo;
 float L = luma(c);
 c = max(mix(vec3(L), c, uSatOut), 0.0);
 // Palette: a gradient map of the light (the carrier stripes, sparkles and streaks all live in the light, so the
 // texture survives); Shift slides along the ramp and bounces at its ends (animate it for colour cycling);
 // Keep Colour lets the loop's own chroma tint the ramp's colour a little.
 if(uPaleta == 1){
   float x = 1.0 - abs(fract((clamp(L, 0.0, 1.5) + uPalDesp)*0.5)*2.0 - 1.0);
   vec3 pc = rampa(x).rgb*max(L/max(x, 1e-3), 1.0);          // over-white light keeps burning past the ramp
   vec3 cro = c - vec3(L);
   pc = max(pc + cro*uPalColor, 0.0);
   c = mix(c, pc, uPalMezcla);
 }
 c *= uTinte;
 fragColor = TDOutputSwizzle(vec4(c, 1.0));
}"""


def _onda(t, sem):
    """Smooth deterministic noise -1..1 (a few sines)."""
    return (math.sin(t * 0.83 + sem) * 0.5 + math.sin(t * 1.91 + sem * 2.3) * 0.3
            + math.sin(t * 3.37 + sem * 4.1) * 0.2)


PARAMS_FA = [
    # Noise (the seed)
    P("escala", "float", 1.3, "Scale", 0.2, 12, page="Noise", help="Size of the noise shapes (bigger = smaller shapes)."),
    P("octavas", "float", 5.0, "Detail", 1, 6, page="Noise", help="Noise octaves: fine detail inside the shapes."),
    P("warp", "float", 0.6, "Warp", 0, 3, page="Noise", help="Domain warping: the noise folds like smoke."),
    P("cresta", "float", 0.6, "Billow", 0, 1, page="Noise", help="Cauliflower clouds inside the big shapes."),
    P("umbral", "float", 0.5, "Threshold", 0, 1, page="Noise", help="Where the noise turns from dark to bright."),
    P("suavidad", "float", 0.25, "Softness", 0.01, 0.5, page="Noise"),
    P("flujo", "float", 0.8, "Flow", 0, 3, page="Noise", help="How fast the noise travels (integrated: no jumps)."),
    P("evolucion", "float", 0.8, "Evolve", 0, 3, page="Noise", help="How fast the noise changes shape."),
    P("color_ruido", "float", 0.6, "Noise Colour", 0, 2, page="Noise",
      help="Chroma in the noise. The composite carrier draws its zig-zag where there is color (Out Saturation 0 "
           "keeps the texture in black and white)."),
    P("brillos", "float", 0.1, "Sparkle", 0, 1, page="Noise", help="Sparse glitter on the shapes' edges."),
    P("mezcla_semilla", "float", 0.08, "Seed Mix", 0, 1, page="Noise",
      help="Crossfade toward the noise every step: higher = closer to the noise, lower = the loop takes over."),
    P("key_semilla", "float", 0.1, "Seed Key", 0, 1, page="Noise",
      help="The noise's bright parts burn into the loop every step (luma key)."),
    P("key", "float", 0.6, "Key Level", 0, 1, page="Noise", help="Only the noise brighter than this is keyed in."),
    P("key_suave", "float", 0.2, "Key Softness", 0.01, 0.5, page="Noise"),
    # Motion (the virtual camera)
    P("zoom", "float", 0.08, "Zoom", -2, 2, page="Motion", help="Zoom per second (+ = in: shapes grow out)."),
    P("zoom_deriva", "float", 1.0, "Zoom Wander", 0, 2, page="Motion",
      help="The 'hand': the zoom keeps going in and out by itself."),
    P("giro", "float", 0.0, "Rotate", -90, 90, page="Motion", help="Degrees per second."),
    P("giro_deriva", "float", 25.0, "Rotate Wander", 0, 90, page="Motion"),
    P("deriva", "float", 0.1, "Drift Wander", 0, 0.5, page="Motion", help="The picture slides around by itself."),
    P("centro_deriva", "float", 0.12, "Center Wander", 0, 0.5, page="Motion", help="The zoom's center wanders."),
    P("mano", "float", 0.6, "Hand Speed", 0.01, 3, page="Motion", help="How fast the wander changes."),
    P("warp_lazo", "float", 1.0, "Liquid Warp", 0, 4, page="Motion", help="A slow local bend every step."),
    P("warp_escala", "float", 1.6, "Warp Scale", 0.2, 8, page="Motion"),
    P("derrite", "float", 0.8, "Melt", -4, 4, page="Motion", help="Every step pushes the picture along its own light."),
    P("ritmo", "float", 50.0, "Loop Rate", 5, 60, page="Motion",
      help="Loop steps per second (more = the texture grows faster). The same at any fps and in exports."),
    # Monitor
    P("brillo", "float", -0.06, "Brightness", -0.5, 0.5, page="Monitor"),
    P("contraste", "float", 0.95, "Contrast", 0, 3, page="Monitor"),
    P("ganancia", "float", 1.0, "Gain", 0.5, 1.6, page="Monitor",
      help="Over 1 the loop grows and burns; under 1 it fades. Just over 1 = 'slightly aggressive'."),
    P("curva", "float", 0.1, "Hardness", 0, 1, page="Monitor",
      help="S-curve of the monitor: higher = the loop splits into hard black and white shapes."),
    P("auto", "float", 0.7, "Auto Level", 0, 1, page="Monitor",
      help="The camera's automatic gain: keeps the loop's mean light near Level Target (0 = only the knobs)."),
    P("objetivo", "float", 0.4, "Level Target", 0.05, 0.8, page="Monitor"),
    P("foco", "float", 0.8, "Focus Blur", 0, 4, page="Monitor"),
    P("borde", "float", 0.35, "Edge", 0, 4, page="Monitor", help="Unsharp mask: coral edges and dark halos."),
    P("saturacion", "float", 1.0, "Saturation", 0, 2, page="Monitor", help="Chroma kept every step (color grows over 1)."),
    P("tono", "float", 0.5, "Hue Drift", -45, 45, page="Monitor", help="Degrees the chroma turns every step."),
    P("nieve", "float", 0.01, "Snow", 0, 0.5, page="Monitor"),
    # Signal (composite video)
    P("lineas", "int", 240, "Lines", 120, 1080, page="Signal",
      help="Lines of the loop: 240 = one SD field, like the reference (the texture's scale). Exports keep it."),
    P("ciclos", "float", 128.0, "Carrier Cycles", 16, 300, page="Signal",
      help="Carrier stripes across a line (the reference has ~128; real NTSC ~188)."),
    P("textura", "float", 0.2, "Texture", 0, 2, page="Signal",
      help="Chevron texture over everything that is lit (the leftover carrier, as if every bright area were colored)."),
    P("crawl", "float", 0.4, "Crawl", -10, 10, page="Signal",
      help="How fast the texture crawls along the lines (turns per second; a real NTSC frame flips it 30 times a second)."),
    P("chevron", "float", 2.0, "Brick Lines", 1, 8, page="Signal", help="Lines in each brick of stripes."),
    P("angulo", "float", 180.0, "Brick Shift", 0, 180, page="Signal",
      help="How far each brick of stripes is shifted (degrees of the carrier: 180 = half a stripe)."),
    P("notch", "float", 0.2, "Notch", 0, 1, page="Signal",
      help="How well the decoder removes the carrier from the light: lower = more zig-zag and dot crawl."),
    P("banda_c", "float", 2.5, "Chroma Bandwidth", 0.5, 8, page="Signal", help="Chroma blur along the line."),
    P("peine", "float", 0.3, "Comb", 0, 1, page="Signal", help="Comb filter with the line above (vertical color artifacts)."),
    P("retraso_c", "float", 1.0, "Chroma Delay", -6, 6, page="Signal"),
    P("realce", "float", 0.4, "Enhance", 0, 3, page="Signal", help="Horizontal peaking with overshoot."),
    P("temblor", "float", 0.6, "Line Jitter", 0, 6, page="Signal"),
    P("tirones", "float", 0.15, "Tears", 0, 1, page="Signal", help="Now and then a line is torn sideways."),
    P("streak", "float", 0.45, "Streak", 0, 1, page="Signal",
      help="Lines whose color phase slips (violet streaks with soft ends that drift), inside the signal like the reference's."),
    P("streak_largo", "float", 0.45, "Streak Length", 0.02, 1.5, page="Signal", help="Streak length, as a share of the line."),
    P("streak_color", "float", 1.0, "Streak Color", 0, 3, page="Signal", help="How far the hue slips toward violet."),
    P("streak_estira", "float", 0.0, "Streak Stretch", 0, 1, page="Signal",
      help="Also drag the streaked lines' pixels to the right (0 = only the color slips, like the reference)."),
    P("streak_vel", "float", 0.5, "Streak Speed", 0, 5, page="Signal", help="How fast the streaked bands move and change."),
    # Displace
    P("desp", "float", 0.0, "Displace", 0, 3, page="Displace",
      help="Every loop step the picture is read a little further along Direction, so it streams and trails (0 = off)."),
    P("desp_modo", "menu", "fondo", "Direction", page="Displace",
      options=["fondo", "afuera", "derecha", "izquierda", "arriba", "abajo", "remolino"],
      option_labels=["Into the depth", "Outward", "Right", "Left", "Up", "Down", "Swirl"]),
    P("desp_mapa", "menu", "luz", "Displace Map", page="Displace", options=["luz", "ruido", "entrada"],
      option_labels=["Loop light", "Noise", "Input light"],
      help="What moves more: the loop's bright parts, a moving noise, or the picture's bright parts."),
    P("desp_bandas", "float", 0.0, "Glitch Bands", 0, 1, page="Displace",
      help="Only some horizontal strips move, and they change on the glitch clock (blocky glitch)."),
    P("desp_n", "float", 18.0, "Band Count", 2, 80, page="Displace"),
    P("desp_vel", "float", 6.0, "Band Rate", 0.2, 30, page="Displace", help="How often the strips change (per second)."),
    # Output
    P("brillo_glitter", "float", 0.8, "Glitter", 0, 2, page="Output",
      help="Flickering sparkles on the loop's crumbly edges (a new set every frame)."),
    P("brillo_tam", "float", 2.5, "Glitter Size", 1, 6, page="Output", help="Sparkle width in loop pixels."),
    P("brillo_color", "float", 0.6, "Glitter Colour", 0, 1, page="Output", help="Cyan / violet tints on the sparkles."),
    P("scan", "float", 0.4, "Scanlines", 0, 1, page="Output"),
    P("hum", "float", 0.25, "Hum Bar", 0, 1, page="Output"),
    P("hum_vel", "float", 0.12, "Hum Speed", -2, 2, page="Output"),
    P("vineta", "float", 0.35, "Vignette", 0, 1, page="Output"),
    P("exposicion", "float", 1.0, "Exposure", 0, 3, page="Output"),
    P("sat_salida", "float", 0.7, "Out Saturation", 0, 2, page="Output"),
    P("tinte", "rgb", [1.0, 1.0, 1.0], "Tint", page="Output"),
    P("tinte_modo", "menu", "color", "Tint Mode", page="Output", options=["color", "paleta"],
      option_labels=["Colour", "Palette"],
      help="Colour = multiply by Tint. Palette = map the loop's light through a colour palette (then Tint)."),
    P("paleta", "menu", "neon", "Palette", page="Output", options=paletas.IDS, option_labels=paletas.NOMBRES),
    P("pal_mezcla", "float", 1.0, "Palette Mix", 0, 1, page="Output", enable_if=("tinte_modo", ["paleta"])),
    P("pal_desp", "float", 0.0, "Palette Shift", -2, 2, page="Output", enable_if=("tinte_modo", ["paleta"]),
      help="Slides along the palette (bouncing at its ends); animate it to cycle the colours."),
    P("pal_color", "float", 0.3, "Keep Colour", 0, 1, page="Output", enable_if=("tinte_modo", ["paleta"]),
      help="How much of the loop's own colour stays on top of the palette."),
    # Audio
    P("audio_op", "str", "", "Audio Node", page="Audio",
      help="Name of an Audio File In (empty = the project's first one). Without one the knobs below do nothing."),
    P("kick_zoom", "float", 0.0, "Kick Zoom", -6, 6, page="Audio", help="Each kick punches the zoom (per second)."),
    P("nivel_ganancia", "float", 0.0, "Level Gain", -0.3, 0.3, page="Audio", help="The song's level raises the Gain."),
    P("semilla", "float", 0.0, "Seed", 0, 100, page="Audio"),
    P("reiniciar", "button", None, "Restart", page="Audio", help="Starts the loop again from the noise."),
]


PARAMS_ENTRADA = [
    P("entrada_mezcla", "float", 0.2, "Input Mix", 0, 1, page="Input",
      help="A little of the picture every loop step: the feedback absorbs it into its texture (high = it shows through)."),
    P("entrada_forma", "float", 0.7, "Input Shape", 0, 1, page="Input",
      help="The monitor's gain follows the picture: the feedback lives where the picture is lit and dies in its dark."),
    P("entrada_warp", "float", 0.4, "Input Warp", 0, 3, page="Input",
      help="The picture's light bends the loop, so the feedback flows along the picture's shapes."),
    P("entrada_semilla", "float", 0.5, "Seed Shape", 0, 1, page="Input",
      help="The picture's light shapes the noise seed (the clouds grow where the picture is lit)."),
    P("entrada_key", "float", 0.0, "Hard Key", 0, 1, page="Input",
      help="The picture's bright parts pasted in every step (a crisp layer on top; 0 = fully absorbed)."),
]


class AnalogFeedbackMixin:
    """Shared engine of the Analog Feedback node and Master FX."""

    def _fa_init(self):
        self._fa_paso = None
        self._fa_t = None
        self._fa_reset = True
        self._fa_tau = 0.0
        self._fa_flujo = np.zeros(2)
        self._fa_est = 0

    def _fa_con_ruido(self):
        return 0.0 if (self.vals.get("fuente") == "entrada") else 1.0

    def on_button(self, name):
        if name == "reiniciar":
            self._fa_reset = True

    def _fa_buf(self, attr, size):
        tex = getattr(self, attr, None)
        nuevo = tex is None or tex.size != tuple(size)
        fbo = self.target(size=size, attr=attr, dtype="f2")
        if nuevo:
            fbo.clear(0, 0, 0, 1)
            self._fa_reset = True
        return getattr(self, attr), fbo

    def _fa_buf_simple(self, attr, size):
        fbo = self.target(size=size, attr=attr, dtype="f2")
        return getattr(self, attr), fbo

    def _fa_audio(self):
        g = self.graph
        nombre = str(self.p("audio_op") or "").strip()
        n = g.find(nombre) if nombre else next((x for x in g.nodes.values() if x.TYPE == "val.audio_archivo"), None)
        if n is None or n.OUT != VAL:
            return 0.0, 0.0
        g.cook(n)
        d = dict(zip(n.channel_names(), n.channels()))
        return float(d.get("kick", d.get("beat", 0.0))), float(d.get("level", 0.0))

    def _fa_paleta(self, prog):
        """Uniforms of the Palette tint (the ramp arrays sliced to what the compiler kept)."""
        u = {"uPaleta": 1 if self.p("tinte_modo") == "paleta" else 0, "uPalMezcla": float(self.p("pal_mezcla")),
             "uPalDesp": float(self.p("pal_desp")), "uPalColor": float(self.p("pal_color"))}
        rampa = paletas.uniforms(paletas.claves(self.p("paleta")))
        for k in ("uRPos", "uRCol"):
            if k in prog:
                rampa[k] = rampa[k][:prog[k].array_length]
        u.update(rampa)
        return u

    def _fa_render(self, entrada, fbo):
        """Runs the loop steps due at this time and draws the output into fbo."""
        g, gpu = self.graph, self.gpu
        w, h = fbo.size
        aspecto = w / float(h)
        L = max(60, int(self.p("lineas")))
        W = max(80, int(round(L * aspecto * 2)))   # an analog line is continuous: twice the samples of the lines
        semilla, sem_fbo = self._fa_buf("_fa_sem", (W, L))
        _, a_fbo = self._fa_buf("_fa_a", (W, L))
        e0, e0_fbo = self._fa_buf("_fa_e0", (W, L))
        e1, e1_fbo = self._fa_buf("_fa_e1", (W, L))
        estados = [(e0, e0_fbo), (e1, e1_fbo)]
        t = float(g.t)
        ritmo = max(1.0, float(self.p("ritmo")))
        paso = int(math.floor(t * ritmo + 1e-6))
        if self._fa_t is not None and t < self._fa_t - 1e-6:
            self._fa_reset = True
        if self._fa_paso is None or self._fa_reset:
            pasos = [paso]
        else:
            n = paso - self._fa_paso
            pasos = list(range(paso - min(n, 4) + 1, paso + 1)) if n > 0 else []
        self._fa_t = t
        kick, nivel = self._fa_audio()
        sem = float(self.p("semilla"))
        mano = float(self.p("mano"))
        prog_s, prog_l, prog_c = gpu.program(SEMILLA_SRC), gpu.program(LAZO_SRC), gpu.program(SENAL_SRC)
        prog_m = gpu.program(MEDIA_SRC)
        if entrada is not None:
            # the picture at the loop's size (SD), unpremultiplied, read by the seed and the loop
            ent, ent_fbo = self._fa_buf_simple("_fa_ent", (W, L))
            gpu.run(gpu.program(ENTRADA_SRC), ent_fbo, [entrada], {})
            entrada = ent
        media, media_fbo = self._fa_buf_simple("_fa_media", (1, 1))
        for k in pasos:
            tk = k / ritmo
            if self._fa_reset:
                self._fa_tau = tk * float(self.p("evolucion")) * 0.2
                self._fa_flujo = np.array([tk, tk * 0.6]) * float(self.p("flujo")) * 0.1
            else:
                self._fa_tau += float(self.p("evolucion")) * 0.2 / ritmo
                ang_f = _onda(tk * 0.07, sem + 11.0) * 3.1416
                self._fa_flujo += np.array([math.cos(ang_f), math.sin(ang_f)]) * float(self.p("flujo")) * 0.1 / ritmo
            gpu.run(prog_s, sem_fbo, [entrada], {
                "uEscala": float(self.p("escala")), "uOct": float(self.p("octavas")), "uWarp": float(self.p("warp")),
                "uCresta": float(self.p("cresta")), "uUmbral": float(self.p("umbral")),
                "uSuave": float(self.p("suavidad")), "uTau": self._fa_tau, "uBrillos": float(self.p("brillos")),
                "uAspecto": aspecto, "uSemilla": sem, "uFlujo": tuple(self._fa_flujo), "uPaso": float(k),
                "uColorRuido": float(self.p("color_ruido")),
                "uHayEnt": 1.0 if entrada is not None else 0.0, "uSemEnt": float(self.p("entrada_semilla"))})
            # the hand: zoom / turn / drift / center wander smoothly by themselves (deterministic by the step's time)
            m = tk * mano
            zoom_s = float(self.p("zoom")) + float(self.p("zoom_deriva")) * _onda(m, sem + 1.0) + kick * float(self.p("kick_zoom"))
            giro_s = float(self.p("giro")) + float(self.p("giro_deriva")) * _onda(m * 0.8, sem + 2.0)
            dv = float(self.p("deriva"))
            desp = (dv * _onda(m * 0.9, sem + 3.0) / ritmo, dv * _onda(m * 0.7, sem + 4.0) / ritmo)
            cd = float(self.p("centro_deriva"))
            centro = (0.5 + cd * _onda(m * 0.3, sem + 5.0), 0.5 + cd * _onda(m * 0.35, sem + 6.0))
            previo = estados[self._fa_est][0]
            previo.build_mipmaps()                 # its mean light, for the automatic gain
            gpu.run(prog_m, media_fbo, [previo], {})
            media.use(3)
            gpu.run(prog_l, a_fbo, [previo, semilla, entrada], {
                "uAspecto": aspecto, "uZoom": math.exp(zoom_s / ritmo), "uAng": math.radians(giro_s) / ritmo,
                "uWarpL": float(self.p("warp_lazo")), "uEscWarp": float(self.p("warp_escala")), "uTau": tk * mano,
                "uDerrite": float(self.p("derrite")), "uFoco": float(self.p("foco")), "uBorde": float(self.p("borde")),
                "uCentro": centro, "uDesp": desp, "uBrillo": float(self.p("brillo")),
                "uContraste": float(self.p("contraste")),
                "uGanancia": float(self.p("ganancia")) + nivel * float(self.p("nivel_ganancia")),
                "uSat": float(self.p("saturacion")), "uTono": math.radians(float(self.p("tono"))),
                "uNieve": float(self.p("nieve")), "uPaso": float(k % 9973),
                "uMedia": 3, "uAuto": float(self.p("auto")), "uCurva": float(self.p("curva")), "uObjetivo": float(self.p("objetivo")),
                "uMezSemilla": float(self.p("mezcla_semilla")) * self._fa_con_ruido(),
                "uKeySemilla": float(self.p("key_semilla")) * self._fa_con_ruido(),
                "uKey": float(self.p("key")),
                "uKeySuave": float(self.p("key_suave")), "uMezEntrada": float(self.p("entrada_mezcla")),
                "uEntForma": float(self.p("entrada_forma")), "uEntWarp": float(self.p("entrada_warp")),
                "uEntKey": float(self.p("entrada_key")),
                "uDespK": float(self.p("desp")),
                "uDespModo": ["fondo", "afuera", "derecha", "izquierda", "arriba", "abajo", "remolino"].index(
                    self.p("desp_modo")) if self.p("desp_modo") in ("fondo", "afuera", "derecha", "izquierda", "arriba",
                                                                     "abajo", "remolino") else 0,
                "uDespMapa": {"luz": 0, "ruido": 1, "entrada": 2}.get(self.p("desp_mapa"), 0),
                "uDespBandas": float(self.p("desp_bandas")), "uDespN": float(self.p("desp_n")),
                "uDespPaso": float(math.floor(tk * float(self.p("desp_vel")))), "uDespT": tk * 0.4,
                "uHayEntrada": 1.0 if entrada is not None else 0.0, "uReset": 1.0 if self._fa_reset else 0.0})
            self._fa_est ^= 1
            gpu.run(prog_c, estados[self._fa_est][1], [self._fa_a], {
                "uCiclos": float(self.p("ciclos")),
                "uNotch": float(self.p("notch")),
                "uBandaC": float(self.p("banda_c")), "uPeine": float(self.p("peine")),
                "uRetrasoC": float(self.p("retraso_c")), "uRealce": float(self.p("realce")),
                "uTemblor": float(self.p("temblor")), "uPaso": float(k % 9973), "uTirones": float(self.p("tirones")),
                "uCrawl": (tk * float(self.p("crawl")) * 6.2831853) % 6.2831853,
                "uTextura": float(self.p("textura")), "uChevron": float(self.p("chevron")),
                "uAngulo": math.radians(float(self.p("angulo"))),
                "uStreak": float(self.p("streak")), "uStreakLargo": float(self.p("streak_largo")) * W,
                "uStreakEstira": float(self.p("streak_estira")), "uStreakColor": float(self.p("streak_color")),
                "uStreakT": tk * float(self.p("streak_vel"))})
            self._fa_reset = False
            self._fa_paso = k
        estado = estados[self._fa_est][0]
        estado.build_mipmaps()                      # the glitter compares small and regional light
        gpu.run(gpu.program(SALIDA_SRC), fbo, [estado], {
            "uLineas": float(L), "uScan": float(self.p("scan")), "uHum": float(self.p("hum")),
            "uHumVel": float(self.p("hum_vel")), "uT": t, "uVineta": float(self.p("vineta")),
            "uExpo": float(self.p("exposicion")), "uSatOut": float(self.p("sat_salida")),
            "uTinte": tuple(float(x) for x in self.p("tinte")[:3]),
            **self._fa_paleta(gpu.program(SALIDA_SRC)),
            "uBrillo": float(self.p("brillo_glitter")), "uBrilloTam": float(self.p("brillo_tam")),
            "uBrilloColor": float(self.p("brillo_color")), "uCuadro": float(int(t * 60.0) % 4999)})


_COMUNES = [copy.copy(p) for p in COMMON_PARAMS]
for _p in _COMUNES:
    if _p.name == "res_modo":
        _p.default = "proyecto"


@register
class FeedbackAnalogo(AnalogFeedbackMixin, TOPBase):
    TYPE, LABEL, CAT = "top.feedback_analogo", "Analog Feedback", "Generators"
    BASE = "analogfeedback"
    ORDER = 32
    HELP = ("An analog video feedback loop (camera -> monitor -> camera through SD composite video) seeded by a "
            "worked noise: shapes bloom, fold and flow like liquid while the composite signal grows zig-zag "
            "textures and glittering coral edges. No input needed; a picture on the input is absorbed into the loop (Input page). "
            "Pages: Noise (the seed), Motion (the virtual hand-held camera), Monitor (gain at the edge of chaos), "
            "Signal (composite artifacts), Output (scanlines, hum bar), Audio (kick punches the zoom).")
    INPUTS = [("Input", TOP)]
    PARAMS = PARAMS_FA + PARAMS_ENTRADA + _COMUNES

    def __init__(self, *a):
        super().__init__(*a)
        self._fa_init()

    def cook(self):
        self._fa_render(self.input_tex(0), self.target())
