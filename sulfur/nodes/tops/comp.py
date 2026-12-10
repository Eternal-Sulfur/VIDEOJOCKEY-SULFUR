"""SULFUR - top.comp node."""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP


MODOS_COMP = ["sobre", "suma", "multiplicar", "pantalla", "diferencia", "resta", "aclarar", "oscurecer",
              "superponer", "mezcla"]


MODOS_COMP_EN = ["over", "add", "multiply", "screen", "difference", "subtract", "lighten", "darken", "overlay", "mix"]


@register
class Composicion(ShaderTOP):
    TYPE, LABEL, CAT = "top.comp", "Composite", "Compositing"
    BASE = "comp"
    ORDER = 100
    HELP = "Layers the Foreground over the Background with blend modes (over, add, multiply...)."
    INPUTS = [("Background", TOP), ("Foreground", TOP)]
    PARAMS = [
        P("modo", "menu", "sobre", "Mode", options=MODOS_COMP, option_labels=MODOS_COMP_EN),
        P("opacidad", "float", 1.0, "Foreground opacity", 0, 1),
        P("mezcla", "float", 0.5, "Mix (mix mode)", 0, 1),
    ]
    SRC = """uniform int uModo; uniform float uO, uM; out vec4 fragColor;
void main(){ vec4 A = texture(sTD2DInputs[0], vUV.st); vec4 B = texture(sTD2DInputs[1], vUV.st);
 if(uModo==9){ fragColor = TDOutputSwizzle(mix(A, B, uM)); return; }
 B *= uO;
 if(uModo==0){ fragColor = TDOutputSwizzle(B + A*(1.0 - B.a)); return; }
 if(uModo==1){ fragColor = TDOutputSwizzle(vec4(A.rgb + B.rgb, min(A.a + B.a, 1.0))); return; }
 float ab = A.a, as = B.a; vec3 cb = ab > 1e-5 ? A.rgb/ab : vec3(0.0); vec3 cs = as > 1e-5 ? B.rgb/as : vec3(0.0);
 vec3 r;
 if(uModo==2) r = cs*cb;
 else if(uModo==3) r = cs + cb - cs*cb;
 else if(uModo==4) r = abs(cb - cs);
 else if(uModo==5) r = max(cb - cs, 0.0);
 else if(uModo==6) r = max(cb, cs);
 else if(uModo==7) r = min(cb, cs);
 else r = mix(2.0*cb*cs, 1.0 - 2.0*(1.0 - cb)*(1.0 - cs), step(0.5, cb));
 vec3 co = (1.0 - ab)*as*cs + (1.0 - as)*ab*cb + as*ab*r;
 fragColor = TDOutputSwizzle(vec4(co, as + ab - as*ab)); }"""

    def uniforms(self):
        return {"uModo": self.pi("modo"), "uO": self.p("opacidad"), "uM": self.p("mezcla")}
