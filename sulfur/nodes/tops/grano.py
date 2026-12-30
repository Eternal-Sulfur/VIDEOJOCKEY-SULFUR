"""SULFUR - top.grano node (Grain: film grain, dust and flicker)."""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP


@register
class Grano(ShaderTOP):
    TYPE, LABEL, CAT = "top.grano", "Grain", "Filters"
    BASE = "grain"
    ORDER = 114
    HELP = ("Film grain over the image: Amount, Size (px), mono or color, how often it changes (Speed), "
            "more in the midtones like real film (Response), plus dust specks and brightness flicker.")
    INPUTS = [("Input", TOP)]
    PARAMS = [
        P("cantidad", "float", 0.15, "Amount", 0, 1), P("tamano", "float", 1.5, "Size (px)", 0.5, 8),
        P("color", "bool", False, "Color grain"),
        P("velocidad", "float", 24.0, "Speed (changes/s)", 0, 60, help="0 = still grain."),
        P("respuesta", "float", 0.7, "Midtone response", 0, 1, help="0 = same everywhere, 1 = mostly in midtones."),
        P("polvo", "float", 0.0, "Dust", 0, 1, page="Extra"),
        P("parpadeo", "float", 0.0, "Flicker", 0, 0.5, page="Extra", help="Random brightness change per frame."),
        P("semilla", "float", 0.0, "Seed", 0, 100, page="Extra"),
    ]
    SRC = """uniform float uCant, uTam, uVel, uResp, uPolvo, uParp, uSem; uniform int uColor; out vec4 fragColor;
float h(vec3 p){ p = fract(p*vec3(443.897, 441.423, 437.195)); p += dot(p, p.yzx + 19.19); return fract((p.x + p.y)*p.z); }
float vnoise(vec2 p, float s){ vec2 i = floor(p), f = fract(p); f = f*f*(3.0 - 2.0*f);
 return mix(mix(h(vec3(i, s)), h(vec3(i + vec2(1, 0), s)), f.x), mix(h(vec3(i + vec2(0, 1), s)), h(vec3(i + vec2(1, 1), s)), f.x), f.y); }
void main(){
 vec4 c = texture(sTD2DInputs[0], vUV.st);
 vec2 res = uTDOutputInfo.res.zw; float px = res.y/1080.0;
 float paso = uVel > 0.0 ? floor(uTDTime*uVel) : 0.0;
 float s = paso*0.137 + uSem*7.31;
 vec2 p = vUV.st*res/(uTam*px);
 vec3 g = uColor == 1 ? vec3(vnoise(p, s), vnoise(p + 17.3, s + 1.0), vnoise(p - 9.1, s + 2.0)) : vec3(vnoise(p, s));
 g = g - 0.5;
 vec3 rgb = c.a > 0.0 ? c.rgb/c.a : vec3(0.0);
 float y = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
 float peso = mix(1.0, 4.0*y*(1.0 - y), uResp);
 rgb += g*uCant*2.0*peso;
 if(uPolvo > 0.0){
   vec2 q = vUV.st*res/(6.0*px); float m = h(vec3(floor(q), s + 5.0));
   float mota = step(1.0 - uPolvo*0.004, m)*smoothstep(0.5, 0.0, length(fract(q) - 0.5));
   rgb = mix(rgb, vec3(h(vec3(floor(q), s + 9.0)) > 0.5 ? 1.0 : 0.0), mota); }
 rgb *= 1.0 + (h(vec3(paso, uSem, 3.0)) - 0.5)*2.0*uParp;
 fragColor = TDOutputSwizzle(vec4(max(rgb, 0.0)*c.a, c.a)); }"""

    def uniforms(self):
        return {"uCant": self.p("cantidad"), "uTam": self.p("tamano"), "uVel": self.p("velocidad"),
                "uResp": self.p("respuesta"), "uPolvo": self.p("polvo"), "uParp": self.p("parpadeo"),
                "uSem": self.p("semilla"), "uColor": int(bool(self.p("color")))}
