"""SULFUR - top.comp node."""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP


MODOS_COMP = ["sobre", "suma", "multiplicar", "pantalla", "diferencia", "resta", "aclarar", "oscurecer",
              "superponer", "mezcla", "dif_luma", "promedio"]


MODOS_COMP_EN = ["over", "add", "multiply", "screen", "difference", "subtract", "lighten (brightest)", "darken",
                 "overlay", "mix", "luminance difference", "average"]


@register
class Composicion(ShaderTOP):
    TYPE, LABEL, CAT = "top.comp", "Composite", "Compositing"
    BASE = "comp"
    ORDER = 100
    HELP = ("Layers its inputs with a blend mode (over, add, difference, luminance difference...). Like TD's "
            "Composite it has ONE input that takes any number of wires: the first wire is the background and "
            "each next one goes on top with the same mode. Drag more wires onto the same input.")
    INPUTS = [("Inputs", TOP)]
    MULTI = True
    PARAMS = [
        P("modo", "menu", "sobre", "Mode", options=MODOS_COMP, option_labels=MODOS_COMP_EN),
        P("opacidad", "float", 1.0, "Foreground opacity", 0, 1,
          help="Opacity of every wire after the first one."),
        P("mezcla", "float", 0.5, "Mix (mix mode)", 0, 1),
    ]
    SRC = """uniform int uModo, uN; uniform float uO, uM; out vec4 fragColor;
vec4 componer(vec4 A, vec4 B){
 if(uModo==9) return mix(A, B, uM);
 B *= uO;
 if(uModo==0) return B + A*(1.0 - B.a);
 if(uModo==1) return vec4(A.rgb + B.rgb, min(A.a + B.a, 1.0));
 if(uModo==11) return (A + B)*0.5;
 float ab = A.a, as = B.a; vec3 cb = ab > 1e-5 ? A.rgb/ab : vec3(0.0); vec3 cs = as > 1e-5 ? B.rgb/as : vec3(0.0);
 if(uModo==4) return vec4(abs(A.rgb - B.rgb), 1.0);                       // como TD: alfa siempre 1
 if(uModo==10){ float d = abs(sf_luma(A.rgb) - sf_luma(B.rgb)); return vec4(vec3(d), 1.0); }
 vec3 r;
 if(uModo==2) r = cs*cb;
 else if(uModo==3) r = cs + cb - cs*cb;
 else if(uModo==5) r = max(cb - cs, 0.0);
 else if(uModo==6) r = max(cb, cs);
 else if(uModo==7) r = min(cb, cs);
 else r = mix(2.0*cb*cs, 1.0 - 2.0*(1.0 - cb)*(1.0 - cs), step(0.5, cb));
 vec3 co = (1.0 - ab)*as*cs + (1.0 - as)*ab*cb + as*ab*r;
 return vec4(co, as + ab - as*ab); }
void main(){ vec4 c = texture(sTD2DInputs[0], vUV.st);
 if(uN >= 2) c = componer(c, texture(sTD2DInputs[1], vUV.st));
 if(uN >= 3) c = componer(c, texture(sTD2DInputs[2], vUV.st));
 fragColor = TDOutputSwizzle(c); }"""

    def cook(self):
        """Up to 3 wires per pass; with more, it keeps compositing the result with the next 2 (ping-pong)."""
        texs = [self.graph.tex_de(s) for s in self.inputs]
        texs = [t for t in texs if t is not None]
        if self.p("suavizado") == "mipmap":
            for t in texs:
                t.build_mipmaps()
        u = {"uModo": self.pi("modo"), "uO": self.p("opacidad"), "uM": self.p("mezcla"), "uTDTime": self.graph.t}
        prog = self.gpu.program(self.SRC)
        if not texs:
            self.target().use()
            self.ctx.clear(0, 0, 0, 0)
            return
        grupos = [texs[:3]] + [texs[k:k + 2] for k in range(3, len(texs), 2)]
        for j, grupo in enumerate(grupos):
            # the last pass writes to self.tex; earlier ones alternate so they never read what they write
            attr = "tex" if (len(grupos) - 1 - j) % 2 == 0 else "_tmp"
            fbo = self.target(attr=attr)
            ins = grupo if j == 0 else [previo] + grupo
            self.gpu.run(prog, fbo, ins, dict(u, uN=len(ins)), sampler=self.sampler())
            previo = getattr(self, attr)
