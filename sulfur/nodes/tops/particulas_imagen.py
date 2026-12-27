"""SULFUR - top.particulas_img: turns any image (a video, the webcam, the whole show) into 3D particles.

One particle per cell of a jittered grid over the picture (Particles live, Export Particles while exporting,
Point Size is in grid cells, so more particles = finer grain with the same look). Each particle's home is its pixel pushed
in depth by the neural depth map (engine/profundidad.py) and it takes that pixel's color every frame, so the
video keeps playing on the cloud. The neural background removal (tops/quitar_fondo.py) can hide the
background or blow it away.

Simulation (GPU, RGBA32F ping-pong, one texel per particle, one MRT pass): implicit spring-damper to the home
(Hold Shape; stable at any stiffness), curl noise (Turbulence, stronger on free particles), Dissolve (a growing
share of particles, picked by a fixed random rank, breaks free and drifts up like smoke; turning it down brings
them back), Scatter (outward push), background Disperse. Freedom is eased per particle, so nothing jumps.
Drawing: GL_POINTS with perspective size (1 px minimum, alpha by area below that), soft round sprites,
additive (energy normalized by coverage) or solid (depth tested); Motion Blur draws GL_LINES along the
velocity. Camera: Orbit / Tilt / Zoom plus an automatic Sway, so the depth reads as parallax. Glow adds a
quarter-res blur. Timeline jump back or a new count = restart from the picture; paused = frozen.

The same code is the Master FX effect "Particles" (fx/particulas.py), which turns the whole output into
particles.
"""
import math

import moderngl
import numpy as np

from ...engine.core import P, TOP, register
from ...engine.gpu import look_at, mat_bytes, perspective
from ...engine.neuronal import DESENFOQUE_SRC
from ...engine.profundidad import Profundidad
from ._base import TOPBase

# the field: r = nearness, g = person mask, b = luminance, a = luminance detail (high-pass, for the relief)
# local shape: the depth minus its wide blur, so the person's own relief (nose, chin, shoulders) is not lost in
# the frame's depth range (input 0 = depth, input 1 = its blur)
FORMA_SRC = """uniform float uForma; out vec4 fragColor;
void main(){
 float n = texture(sTD2DInputs[0], vUV.st).r;
 float nb = texture(sTD2DInputs[1], vUV.st).r;
 fragColor = vec4(n + (n - nb)*uForma*2.0, 0.0, 0.0, 1.0);
}"""

CAMPO_SRC = """uniform float uHayProf, uHayMasc; out vec4 fragColor;
float lum(vec2 uv){ vec4 c = texture(sTD2DInputs[2], uv); vec3 r = c.a > 1e-4 ? c.rgb/c.a : vec3(0.0);
                    return dot(clamp(r, 0.0, 1.0), vec3(0.299, 0.587, 0.114)); }
void main(){
 float n = uHayProf > 0.5 ? texture(sTD2DInputs[0], vUV.st).r : 0.5;
 float m = uHayMasc > 0.5 ? texture(sTD2DInputs[1], vUV.st).r : 1.0;
 vec2 e = 3.0/vec2(textureSize(sTD2DInputs[2], 0));
 float l = lum(vUV.st);
 float media = 0.25*(lum(vUV.st + vec2(e.x, 0.0)) + lum(vUV.st - vec2(e.x, 0.0))
                   + lum(vUV.st + vec2(0.0, e.y)) + lum(vUV.st - vec2(0.0, e.y)));
 fragColor = vec4(n, m, l, l - media);
}"""

# exposure: the subject's luminance (field b x mask g) and its area, averaged by the mipmaps (no read back)
EXPO_SRC = """out vec4 fragColor;
void main(){ vec4 c = texture(sTD2DInputs[0], vUV.st); fragColor = vec4(c.b*c.g, c.g, 0.0, 1.0); }"""

COMUN = """
// integer hash (PCG) on the float's bits: the usual fract(sin(...)) hash loses precision on real GPUs with big
// arguments (pixel coordinates x 300) and draws diagonal stripes; this one is exact everywhere
uint _pcg(uint v){ uint s = v*747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s)*277803737u;
                   return (w >> 22u) ^ w; }
float h21(vec2 p){ uvec2 q = floatBitsToUint(p); return float(_pcg(q.x ^ _pcg(q.y + 0x9E3779B9u)))/4294967295.0; }
vec2 h22(vec2 p){ uvec2 q = floatBitsToUint(p); uint a = _pcg(q.x ^ _pcg(q.y + 0x9E3779B9u));
                  return vec2(float(a), float(_pcg(a)))/4294967295.0; }
// the particle's home: its jittered pixel, pushed in depth (image height = 2 units, y up, near = +z)
uniform float uJitter, uRelieve, uRocio;
vec3 casa(ivec2 t, vec2 tam, float aspecto, float prof, float sem, sampler2D campo, out vec2 uv, out float masc){
 vec2 j = h22(vec2(t) + sem*7.31) - 0.5;
 uv = (vec2(t) + 0.5 + j*uJitter)/tam;
 vec4 c = texture(campo, uv);
 masc = c.g;
 // Relief: the picture's fine light/dark detail pushes the surface too (folds, features), so a face is not a
 // smooth balloon; Edge Spray: grains on depth jumps scatter in depth like a depth camera's noisy silhouette
 float z = (c.r - 0.5)*prof*2.0 + c.a*uRelieve*1.2;
 if(uRocio > 0.0){
   vec2 e = 2.0/vec2(textureSize(campo, 0));
   float g = abs(texture(campo, uv + vec2(e.x, 0.0)).r - texture(campo, uv - vec2(e.x, 0.0)).r)
           + abs(texture(campo, uv + vec2(0.0, e.y)).r - texture(campo, uv - vec2(0.0, e.y)).r);
   vec2 r = h22(vec2(t)*1.7 + 5.3) - 0.5;
   float k = smoothstep(0.01, 0.12, g)*uRocio;
   z -= k*abs(r.x)*prof*1.5;
   uv += r.yx*k*0.025;
 }
 return vec3((uv.x - 0.5)*2.0*aspecto, (uv.y - 0.5)*2.0, z);
}
"""

SIM_SRC = COMUN + """
uniform vec2 uTam; uniform float uAspecto, uProf, uDt, uT, uReset, uRegreso, uTurb, uDisolver, uDispersar, uSem;
uniform int uFondo;
layout(location = 0) out vec4 oPos;
layout(location = 1) out vec4 oVel;
vec3 rizo(vec3 p){
 // curl-like field: cross of the gradients of two noise fields (forward differences, 8 lookups)
 const float e = 0.08;
 float a = TDSimplexNoise(p), b = TDSimplexNoise(p + vec3(31.7, 11.3, 7.1));
 vec3 ga = vec3(TDSimplexNoise(p + vec3(e, 0, 0)) - a, TDSimplexNoise(p + vec3(0, e, 0)) - a,
                TDSimplexNoise(p + vec3(0, 0, e)) - a);
 vec3 q = p + vec3(31.7, 11.3, 7.1);
 vec3 gb = vec3(TDSimplexNoise(q + vec3(e, 0, 0)) - b, TDSimplexNoise(q + vec3(0, e, 0)) - b,
                TDSimplexNoise(q + vec3(0, 0, e)) - b);
 return cross(ga, gb)/(e*e);
}
void main(){
 ivec2 t = ivec2(gl_FragCoord.xy);
 vec2 uv; float m;
 vec3 home = casa(t, uTam, uAspecto, uProf, uSem, sTD2DInputs[2], uv, m);
 vec4 P = texelFetch(sTD2DInputs[0], t, 0);
 vec4 V = texelFetch(sTD2DInputs[1], t, 0);
 if(uReset > 0.5 || P.w <= 0.0){ oPos = vec4(home, 1.0); oVel = vec4(0.0); return; }
 float r = h21(vec2(t)*1.37 + 3.1 + uSem);
 // free particles: Dissolve picks them by their fixed rank; Disperse frees the background
 float libre = smoothstep(r - 0.04, r + 0.04, uDisolver*1.08 - 0.04);
 if(uFondo == 2) libre = max(libre, 1.0 - smoothstep(0.3, 0.6, m));
 float f = mix(V.w, libre, 1.0 - exp(-uDt*3.0));
 vec3 p = P.xyz, v = V.xyz;
 vec3 F = rizo(p*1.1 + vec3(0.0, 0.0, uT*0.12))*(uTurb*(0.08 + 1.6*f) + 1.4*f);
 F += vec3(0.25, 1.1, 0.0)*f*(0.5 + r);                       // freed grains rise like smoke
 F += normalize(p + vec3(1e-4))*uDispersar*7.0*(0.4 + 0.6*r);  // Scatter: outward
 float k = mix(4.0, 160.0, uRegreso*uRegreso)*(1.0 - f);
 float c = 1.6*sqrt(k) + 0.5;
 v = (v + uDt*(k*(home - p) + F))/(1.0 + uDt*c + uDt*uDt*k);    // implicit spring-damper: never explodes
 p += v*uDt;
 oPos = vec4(p, 1.0);
 oVel = vec4(v, f);
}"""

DIBUJO_VS = "#version 330\n" + """
uniform sampler2D uPos, uVel, uCampo, uImg, uExpo;
uniform vec2 uTam; uniform mat4 uMVP;
uniform float uAspecto, uProf, uSem, uTamPunto, uAlto, uDist, uObturador, uLineas, uEnergia, uCorte, uLejos;
uniform float uDirecto, uSim, uVaria;
uniform int uFondo, uColorModo;
uniform vec3 uTinte;
out vec4 vCol;
""" + COMUN + """
void main(){
 int id = uLineas > 0.5 ? gl_VertexID/2 : gl_VertexID;
 int W = int(uTam.x);
 ivec2 t = ivec2(id % W, id / W);
 vec4 P = texelFetch(uPos, t, 0);
 vec4 V = texelFetch(uVel, t, 0);
 vec2 uv; float m;
 vec3 home = casa(t, uTam, uAspecto, uProf, uSem, uCampo, uv, m);
 vec4 c = texture(uImg, uv);
 vec3 col = c.a > 1e-4 ? c.rgb/c.a : vec3(0.0);
 float a = c.a;
 float l = dot(col, vec3(0.299, 0.587, 0.114));
 float n = texture(uCampo, uv).r;
 if(uColorModo == 1){                                                          // white plaster, lit by its relief
   // normals from the depth (and a little from the luminance detail), taken over a few texels so they are smooth;
   // a strong key light from the upper left and little ambient: the shading carves the face like a statue
   vec2 e = 2.5/vec2(textureSize(uCampo, 0));
   vec4 cx1 = texture(uCampo, uv + vec2(e.x, 0.0)), cx0 = texture(uCampo, uv - vec2(e.x, 0.0));
   vec4 cy1 = texture(uCampo, uv + vec2(0.0, e.y)), cy0 = texture(uCampo, uv - vec2(0.0, e.y));
   // a face's relief is a few hundredths of the depth range: a strong gain shows it, and the gradient is
   // compressed so the depth jumps at the silhouette don't turn into bright embossed rims
   vec2 gr = vec2(cx1.r - cx0.r, cy1.r - cy0.r)*uProf*55.0 + vec2(cx1.b - cx0.b, cy1.b - cy0.b)*uRelieve*3.0;
   gr /= 1.0 + 0.6*length(gr);
   vec3 nrm = normalize(vec3(-gr, 1.0));
   float dif = max(dot(nrm, normalize(vec3(-0.45, 0.55, 0.7))), 0.0);
   float relleno = max(dot(nrm, normalize(vec3(0.6, -0.1, 0.8))), 0.0);
   float luz = 0.45 + 0.7*dif + 0.15*relleno;
   // features (eyes, brows, nostrils, lips) are darker than the skin around them: the luminance detail darkens or
   // brightens each grain, so a face keeps them where the depth is smooth; the albedo is mostly white
   float det = clamp(1.0 + texture(uCampo, uv).a*(1.5 + 5.0*uRelieve), 0.2, 1.6);
   // the picture's own light does most of the modelling (a lit face is darker at its sides, under the brows and
   // the nose), stretched so skin goes white like plaster and the shadows go deep
   vec2 ex = textureLod(uExpo, vec2(0.5), 12.0).rg;
   float lm = ex.y > 1e-3 ? ex.x/ex.y : 0.45;                  // the subject's mean luminance: auto exposure
   float alb = smoothstep(0.03, 0.8, l*clamp(0.5/max(lm, 0.02), 0.6, 3.0));
   col = vec3(0.96, 0.98, 1.0)*(0.08 + 2.0*alb*alb*(1.6 - 0.6*alb))*luz*det;   // bright: whites burn like plaster
 }
 else if(uColorModo == 2){                                                     // depth, Kinect-style
   vec3 lejos = vec3(0.0, 0.03, 0.42), medio = vec3(0.0, 0.35, 0.85), cerca = vec3(0.25, 0.95, 1.0);
   float k = clamp(n, 0.0, 1.0);
   col = (k < 0.5 ? mix(lejos, medio, k*2.0) : mix(medio, cerca, k*2.0 - 1.0))*(0.55 + 0.6*l);
 } else if(uColorModo == 3) col = uTinte*(0.25 + 0.9*l);                         // tint
 // Far Cut: like a depth camera, only what is near enough is seen (the far wall fades out)
 if(uLejos > 0.0) a *= smoothstep(uLejos - 0.12, uLejos + 0.12, n);
 // Edge Cut: drop the grains that sit on a depth jump (the stretched "curtains" between near and far),
 // like a Kinect's depth shadows
 if(uCorte > 0.0){
   vec2 e = 1.5/vec2(textureSize(uCampo, 0));
   float g = abs(texture(uCampo, uv + vec2(e.x, 0.0)).r - texture(uCampo, uv - vec2(e.x, 0.0)).r)
           + abs(texture(uCampo, uv + vec2(0.0, e.y)).r - texture(uCampo, uv - vec2(0.0, e.y)).r);
   a *= 1.0 - smoothstep(0.03, 0.09, g*uProf)*uCorte;
 }
 if(uFondo == 1) a *= smoothstep(0.3, 0.6, m);
 if(uDirecto < 1.5) a *= 1.0 - smoothstep(1.2, 3.5, distance(P.xyz, home))*V.w;   // far-gone free grains fade out
 vec3 p = P.xyz;
 // Depth Camera look: attached grains sit exactly on their pixel's depth this frame (no spring lag, no wobble),
 // like a Kinect point cloud; only freed grains (Dissolve, background Disperse) and Scatter use the simulation
 if(uDirecto > 1.5) p = home;                      // nothing free: the simulation is not even running
 else if(uDirecto > 0.5) p = mix(home, P.xyz, clamp(V.w*1.5 + uSim, 0.0, 1.0));
 if(uLineas > 0.5 && (gl_VertexID & 1) == 1) p -= V.xyz*uObturador/30.0;
 vec4 clip = uMVP*vec4(p, 1.0);
 float s = uTamPunto*uDist/max(clip.w, 0.05)*(1.0 + uVaria*(h21(vec2(t) + 9.1) - 0.5));  // pixels at the picture's plane (varied in Free look)
 gl_PointSize = max(s, 1.0);
 a *= min(s*s, 1.0);                                           // below 1 px: alpha by area (energy kept)
 gl_Position = clip;
 vCol = vec4(col*a*uEnergia, a);
}"""

DIBUJO_FS = """#version 330
uniform float uLineas, uSolido;
in vec4 vCol;
out vec4 fragColor;
void main(){
 float w = 1.0;
 if(uLineas < 0.5){
   float d = length(gl_PointCoord*2.0 - 1.0);
   if(uSolido > 0.5){ if(d > 0.9) discard; }
   else w = smoothstep(1.0, 0.45, d);
 }
 fragColor = vCol*w;
}"""

SALIDA_SRC = """uniform float uGlow; out vec4 fragColor;
void main(){
 vec4 c = texture(sTD2DInputs[0], vUV.st) + texture(sTD2DInputs[1], vUV.st)*uGlow;
 // soft shoulder above 0.8: piled-up grains roll off into white instead of clipping into salt-and-pepper
 vec3 x = max(c.rgb - 0.8, 0.0);
 c.rgb = min(c.rgb, 0.8) + 0.2*(1.0 - exp(-x/0.2));
 fragColor = TDOutputSwizzle(vec4(c.rgb, clamp(c.a, 0.0, 1.0)));
}"""

PARAMS_PARTICULAS = [
    # key "estilo": missing in older projects, so they get the new Depth Camera look too
    P("estilo", "menu", "kinect", "Look", options=["kinect", "libre"], option_labels=["Depth Camera", "Free"],
      help="Depth Camera: a clean Kinect-style point cloud: one grain per cell of a straight grid, all the same "
           "size, sitting exactly on this frame's depth (no lag). Free: organic scattered grains on springs "
           "(Jitter, Edge Spray and Turbulence apply)."),
    P("cantidad", "int", 900000, "Particles", 20000, 2000000, help="Particles while playing live."),
    P("exportar", "int", 2000000, "Export Particles", 20000, 4000000,
      help="Particles while exporting (finer grain, same look)."),
    P("tamano", "float", 2.5, "Point Size", 0.2, 6,
      help="In grid cells: 1 = neighbors touch, less = visible gaps, more = soft overlapping splats (smooth, no "
           "noise: each pixel is the sum of several grains). Same look at any count."),
    P("profundidad", "float", 0.35, "Depth", 0, 2, help="How far the neural depth pushes near things forward."),
    P("modelo", "menu", "ninguno", "Depth Model", options=["auto", "rapido", "calidad", "ninguno"],
      option_labels=["Auto", "Fast", "Quality", "Off"],
      help="Off (default): depth comes from the picture's brightness, no neural network. Turn a model on when the "
           "project needs real depth. Like Vision's: Auto = Quality (or Fast live on a slow computer); exports always Quality."),
    P("fondo", "menu", "mantener", "Background", options=["mantener", "ocultar", "dispersar"],
      option_labels=["Keep", "Hide", "Disperse"],
      help="Keep (default) shows the whole picture. Hide or Disperse blow away everything that is not a person "
           "(neural background removal): turn it on when the project needs it."),
    P("disolver", "float", 0.0, "Dissolve", 0, 1,
      help="Share of particles that break free and drift away like smoke (lower it to bring them back)."),
    P("dispersar", "float", 0.0, "Scatter", 0, 1, help="Pushes every particle outward (drive it with the beat)."),
    P("turbulencia", "float", 0.2, "Turbulence", 0, 1, help="Curl noise; free particles feel it much more."),
    P("regreso", "float", 0.6, "Hold Shape", 0, 1, help="How hard particles pull back to their pixel."),
    P("orbita", "float", 0.0, "Orbit", -180, 180, help="Turns the cloud around (degrees)."),
    P("inclinar", "float", 0.0, "Tilt", -80, 80),
    P("balanceo", "float", 0.25, "Sway", 0, 1, help="A slow automatic camera drift, so the depth reads."),
    P("zoom", "float", 1.0, "Zoom", 0.3, 4),
    P("obturador", "float", 0.0, "Motion Blur", 0, 1, help="Streaks along the motion."),
    P("bloom", "float", 0.0, "Bloom", 0, 1),   # key was "glow" (0.6): crisp by default, old projects too
    P("forma", "float", 1.0, "Shape", 0, 3,
      help="Brings out the subject's own depth (nose, chin, shoulders) over the depth of the whole frame."),
    P("relieve", "float", 0.5, "Relief", 0, 2,
      help="The picture's fine detail pushes the surface too (folds, features): no smooth 'balloon' faces."),
    P("lejos", "float", 0.0, "Far Cut", 0, 1,
      help="Hides what is far (by the neural depth), like a depth camera that only sees what is near: 0 = all."),
    P("rocio", "float", 0.5, "Edge Spray", 0, 1,
      help="Grains on the silhouette scatter in depth, like a depth camera's noisy edges."),
    P("brillo", "float", 1.0, "Brightness", 0, 3),
    P("color", "menu", "blanco", "Color", options=["video", "blanco", "profundidad", "tinte"],
      option_labels=["Video", "White", "Depth (Kinect)", "Tint"],
      help="Video: each grain keeps its pixel's color. White: glowing white dust shaded by the picture. "
           "Depth: Kinect point-cloud colors, deep blue far to cyan near. Tint: one color shaded by the picture."),
    P("tinte", "rgb", [1.0, 0.45, 0.1], "Tint Color", enable_if=("color", ["tinte"])),
    P("rejilla", "float", 1.0, "Jitter", 0, 1,
      help="0 = grains in straight rows like a Kinect/depth camera scan, 1 = organic scatter."),
    P("corte", "float", 0.0, "Edge Cut", 0, 1,
      help="Drops the grains stretched between near and far (depth jumps), like a Kinect's depth shadows."),
    P("mezcla_modo", "menu", "aditivo", "Blend", options=["aditivo", "solido"], option_labels=["Additive", "Solid"]),
    P("semilla", "float", 0.0, "Seed", 0, 100),
]
KNOBS_PARTICULAS = ["tamano", "profundidad", "disolver", "dispersar", "turbulencia", "regreso", "orbita",
                    "inclinar", "balanceo", "zoom", "obturador", "bloom", "brillo", "forma", "relieve", "rocio", "lejos", "rejilla", "corte",
                    "cantidad"]


class ParticulasImagenMixin:
    """The whole system; the node and the Master FX call `_particulas(src, fbo)`."""

    def _pi_init(self):
        self._pi_est = None            # [(pos, vel), (pos, vel)] ping-pong
        self._pi_fbos = None
        self._pi_tam = None
        self._pi_t = None
        self._pi_reset = True
        self._pi_prof = Profundidad(self, pre="_pi")
        self._pi_recorte = None
        self._pi_prog = None
        self._pi_vao = None

    def _pi_buf(self, attr, size, dtype):
        tex = getattr(self, attr, None)
        nuevo = tex is None or tex.size != tuple(size) or tex.dtype != dtype
        fbo = self.target(size=size, attr=attr, dtype=dtype)
        if nuevo:
            fbo.clear(0, 0, 0, 0)
        return getattr(self, attr), fbo

    def _pi_estado(self, tam):
        if self._pi_tam == tam:
            return
        ctx = self.ctx
        self.gpu.idle()
        for par in self._pi_est or []:
            for t in par:
                t.release()
        for fb in self._pi_fbos or []:
            fb.release()
        self._pi_est, self._pi_fbos = [], []
        for _ in range(2):
            par = [ctx.texture(tam, 4, dtype="f4") for _ in range(2)]
            for t in par:
                t.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self._pi_est.append(par)
            fb = ctx.framebuffer(par)
            fb.clear(0, 0, 0, 0)
            self._pi_fbos.append(fb)
        self._pi_tam = tam
        self._pi_reset = True

    def _pi_render(self, size):
        """Float render target with its own depth buffer (for Solid blending)."""
        tex = getattr(self, "_pi_ren", None)
        if tex is None or tex.size != tuple(size):
            self.gpu.idle()
            if tex is not None:
                tex.release()
                self._pi_ren_fbo.release()
                self._pi_ren_prof.release()
            self._pi_ren = self.ctx.texture(size, 4, dtype="f2")
            self._pi_ren_prof = self.ctx.depth_renderbuffer(size)
            self._pi_ren_fbo = self.ctx.framebuffer([self._pi_ren], self._pi_ren_prof)
        return self._pi_ren, self._pi_ren_fbo

    def _particulas(self, src, fbo):
        g, gpu, ctx = self.graph, self.gpu, self.ctx
        w, h = fbo.size
        aspecto = w / float(h)
        vivas = int(self.p("cantidad"))
        n = int(self.p("exportar")) if g.offline else vivas
        n = max(1000, min(n, 4000000))
        pw = max(8, int(round(math.sqrt(n * aspecto))))
        ph = max(8, int(round(n / float(pw))))
        self._pi_estado((pw, ph))
        total = pw * ph

        # depth and person mask, at half resolution, packed in one "field" texture
        medio = (max(1, w // 2), max(1, h // 2))
        prof_k = float(self.p("profundidad"))
        masc, caja, error = None, None, None
        if self.p("fondo") != "mantener":
            from .quitar_fondo import Recortador
            if self._pi_recorte is None:
                self._pi_recorte = Recortador(self)
            _, mfbo = self._pi_buf("_pi_masc", medio, "f2")
            self._pi_recorte.procesar(src, mfbo, fondo="mascara")
            masc = self._pi_masc
            error = self.error
            # the background is hidden anyway: the depth model works on the person's box only, so a face gets
            # many more depth pixels (eyes, nose, mouth instead of a smooth blob)
            caja = self._pi_recorte.caja
        prof = self._pi_prof.mapa(src, medio, self.p("modelo"), 0.3, caja=caja) if prof_k > 0 else None
        error = error or self.error
        forma = float(self.p("forma"))
        if prof is not None and forma > 0:
            cuarto = (max(1, w // 8), max(1, h // 8))
            fa, fa_fbo = self._pi_buf("_pi_fa", cuarto, "f2")
            fb, fb_fbo = self._pi_buf("_pi_fb", cuarto, "f2")
            blur = gpu.program(DESENFOQUE_SRC)
            gpu.run(blur, fa_fbo, [prof], {"uDir": (3.0, 0.0)})
            gpu.run(blur, fb_fbo, [fa], {"uDir": (0.0, 3.0)})
            _, forma_fbo = self._pi_buf("_pi_forma", medio, "f2")
            gpu.run(gpu.program(FORMA_SRC), forma_fbo, [prof, fb], {"uForma": forma})
            prof = self._pi_forma
        self.error = error
        campo, campo_fbo = self._pi_buf("_pi_campo", medio, "f2")
        gpu.run(gpu.program(CAMPO_SRC), campo_fbo, [prof or gpu.black, masc or gpu.black, src],
                {"uHayProf": 1.0 if prof is not None else 0.0, "uHayMasc": 1.0 if masc is not None else 0.0})

        # simulation: only when the timeline moves (paused = frozen), restart on a jump back
        t = g.t
        if self._pi_t is not None and t < self._pi_t - 1e-6:
            self._pi_reset = True
        corre = self._pi_t is None or t != self._pi_t or self._pi_reset
        self._pi_t = t
        fondo_i = ["mantener", "ocultar", "dispersar"].index(self.p("fondo"))
        kinect = self.p("estilo") == "kinect"
        # Depth Camera look with nothing set free: every grain is drawn at its home, so the simulation (8 noise
        # lookups per grain) is skipped; when something is freed again it restarts from the homes
        quieto = kinect and float(self.p("disolver")) <= 0 and float(self.p("dispersar")) <= 0 and fondo_i != 2
        if quieto:
            corre = False
            self._pi_quieto = True
        elif getattr(self, "_pi_quieto", False):
            self._pi_quieto = False
            self._pi_reset = corre = True
        sem = float(self.p("semilla"))
        comunes = {"uTam": (float(pw), float(ph)), "uAspecto": aspecto, "uProf": prof_k, "uSem": sem,
                   "uFondo": fondo_i, "uJitter": 1.0 if kinect else float(self.p("rejilla")),
                   "uRelieve": float(self.p("relieve")), "uRocio": 0.0 if kinect else float(self.p("rocio"))}
        if corre:
            dt = min(max(float(getattr(g, "dt", 1 / 30.0) or 1 / 30.0), 1e-3), 1 / 20.0)
            previo, nuevo = self._pi_est[0], self._pi_est[1]
            gpu.run(gpu.program(SIM_SRC), self._pi_fbos[1], [previo[0], previo[1], campo], dict(comunes, **{
                "uDt": dt, "uT": t, "uReset": 1.0 if self._pi_reset else 0.0,
                "uRegreso": float(self.p("regreso")), "uTurb": float(self.p("turbulencia")),
                "uDisolver": float(self.p("disolver")), "uDispersar": float(self.p("dispersar"))}))
            self._pi_est.reverse()
            self._pi_fbos.reverse()
            self._pi_reset = False
        pos, vel = self._pi_est[0]

        # camera: orbit / tilt / sway around the picture, the picture fills the frame at zoom 1
        zoom = max(0.05, float(self.p("zoom")))
        dist = 2.4142 / zoom
        bal = float(self.p("balanceo"))
        yaw = math.radians(float(self.p("orbita")) + bal * 18.0 * math.sin(t * 0.37))
        pitch = math.radians(float(self.p("inclinar")) + bal * 7.0 * math.sin(t * 0.23 + 1.3))
        ojo = (dist * math.sin(yaw) * math.cos(pitch), dist * math.sin(pitch), dist * math.cos(yaw) * math.cos(pitch))
        mvp = perspective(45.0, aspecto, 0.05, 50.0) @ look_at(ojo, (0, 0, 0))

        # Point Size is in grid cells (1 = neighbors touch), so more particles = finer grain, same coverage
        celda = h / float(ph)
        tam_punto = float(self.p("tamano")) * celda
        if self.p("estilo") == "kinect" and self.p("mezcla_modo") == "aditivo":
            tam_punto = max(tam_punto, 2.6)      # a splat always spans a few pixels: smooth at any count
        aditivo = self.p("mezcla_modo") == "aditivo"
        px = max(tam_punto, 1.0)
        cobertura = total * 0.785 * px * px / float(w * h)
        if kinect and aditivo:
            # soft overlapping splats (each covers several pixels, so no pixel depends on one random grain):
            # the energy follows the real coverage (the splat's mean weight is ~0.45)
            energia = float(self.p("brillo")) * min(max(0.5 / max(cobertura * 0.45, 1e-3), 0.02), 1.6)
        else:
            energia = float(self.p("brillo")) * (min(max(1.0 / max(cobertura, 1e-3), 0.5), 1.6) if aditivo else 1.0)
        if self._pi_prog is None:
            self._pi_prog = ctx.program(vertex_shader=DIBUJO_VS, fragment_shader=DIBUJO_FS)
            self._pi_vao = ctx.vertex_array(self._pi_prog, [])
        pr = self._pi_prog
        ren, ren_fbo = self._pi_render((w, h))
        ren_fbo.use()
        ren_fbo.clear(0, 0, 0, 0, depth=1.0)
        expo, expo_fbo = self._pi_buf("_pi_expo", (64, 32), "f2")
        gpu.run(gpu.program(EXPO_SRC), expo_fbo, [campo])
        expo.build_mipmaps()
        expo.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        ren_fbo.use()
        for i, (nombre, tex) in enumerate((("uPos", pos), ("uVel", vel), ("uCampo", campo), ("uImg", src),
                                           ("uExpo", expo))):
            tex.use(i)
            if nombre in pr:
                pr[nombre].value = i
        u = dict(comunes, uMVP=None, uTamPunto=tam_punto, uAlto=float(h), uDist=dist,
                 uObturador=float(self.p("obturador")), uEnergia=energia, uSolido=0.0 if aditivo else 1.0,
                 uColorModo=["video", "blanco", "profundidad", "tinte"].index(self.p("color")),
                 uTinte=tuple(self.p("tinte"))[:3], uCorte=(0.6 + 0.4 * float(self.p("corte"))) if kinect else float(self.p("corte")), uLejos=float(self.p("lejos")),
                 uDirecto=(2.0 if quieto else 1.0) if kinect else 0.0, uSim=min(1.0, float(self.p("dispersar")) * 20.0),
                 uVaria=0.0 if kinect else 0.3)
        for k, v in u.items():
            if k in pr and v is not None:
                pr[k].value = v
        pr["uMVP"].write(mat_bytes(mvp))
        lineas = float(self.p("obturador")) > 0.0
        ctx.disable(moderngl.CULL_FACE)
        if aditivo:
            ctx.disable(moderngl.DEPTH_TEST)
            ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
            ctx.blend_func = moderngl.ONE, moderngl.ONE
        else:
            ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
            ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        if "uLineas" in pr:
            pr["uLineas"].value = 0.0
        self._pi_vao.render(moderngl.POINTS, vertices=total)
        if lineas:
            pr["uLineas"].value = 1.0
            self._pi_vao.render(moderngl.LINES, vertices=total * 2)
        ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        glow = float(self.p("bloom"))
        brillo_tex = gpu.black
        if glow > 0:
            cuarto = (max(1, w // 4), max(1, h // 4))
            ga, ga_fbo = self._pi_buf("_pi_ga", cuarto, "f2")
            gb, gb_fbo = self._pi_buf("_pi_gb", cuarto, "f2")
            blur = gpu.program(DESENFOQUE_SRC)
            gpu.run(blur, ga_fbo, [ren], {"uDir": (2.0, 0.0)})
            gpu.run(blur, gb_fbo, [ga], {"uDir": (0.0, 2.0)})
            gpu.run(blur, ga_fbo, [gb], {"uDir": (4.0, 0.0)})
            gpu.run(blur, gb_fbo, [ga], {"uDir": (0.0, 4.0)})
            brillo_tex = gb
        gpu.run(gpu.program(SALIDA_SRC), fbo, [ren, brillo_tex], {"uGlow": glow * 1.5})

    def on_button(self, name):
        if name == "reiniciar":
            self._pi_reset = True


@register
class ParticulasImagen(ParticulasImagenMixin, TOPBase):
    TYPE, LABEL, CAT = "top.particulas_img", "Particle Image", "Filters"
    BASE = "particleimg"
    ORDER = 92
    HELP = ("Turns any image (video, webcam, a whole network) into hundreds of thousands of 3D particles: each one "
            "is a pixel, pushed forward by a neural depth map and colored by the video every frame. Dissolve lets "
            "particles break free like smoke, Scatter blows them out, Turbulence stirs them, Hold Shape pulls them "
            "back; Background can hide or disperse everything that is not a person. Orbit / Tilt / Sway / Zoom "
            "move the camera, so the depth shows. Light on the GPU: Particles live, more while exporting.")
    INPUTS = [("Input", TOP)]
    PARAMS = list(PARAMS_PARTICULAS) + [P("reiniciar", "button", None, "Restart",
                                          help="Every particle back to its pixel.")]

    def __init__(self, *a):
        super().__init__(*a)
        self._pi_init()

    def cook(self):
        src = self.input_tex(0)
        if src is None:
            return
        self._particulas(src, self.target())
