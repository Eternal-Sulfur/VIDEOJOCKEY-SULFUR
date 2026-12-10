"""SULFUR - top.glsl node."""
from ...engine.core import DAT, P, TOP, register
from ...engine.gpu import limpiar_glsl
from ._base import TOPBase


GLSL_DEFAULT = """// TouchDesigner-style GLSL: vUV, sTD2DInputs[], uTDOutputInfo and TDOutputSwizzle work the same.
// uTime is filled in automatically. u1..u4 are set on the Uniforms page.
uniform float uTime;
uniform vec4 u1;
out vec4 fragColor;
void main(){
    vec2 uv = vUV.st;
    vec4 c = texture(sTD2DInputs[0], uv);
    float onda = 0.5 + 0.5*sin(uv.x*20.0*u1.x + uTime*3.0);
    vec3 col = mix(c.rgb, vec3(uv, 0.5 + 0.5*sin(uTime)), onda*0.5);
    fragColor = TDOutputSwizzle(vec4(col, 1.0));
}
"""


@register
class GLSL(TOPBase):
    TYPE, LABEL, CAT = "top.glsl", "GLSL", "Code"
    BASE = "glsl"
    ORDER = 240
    HELP = "Your own pixel shader. Paste your TouchDesigner GLSL almost unchanged."
    INPUTS = [("Input 0", TOP), ("Input 1", TOP), ("Input 2", TOP), ("Code DAT", DAT)]
    PARAMS = [P("codigo", "code", GLSL_DEFAULT, "Code")] + [
        x for i in range(1, 5) for x in (P(f"n{i}", "str", f"u{i}", f"Name {i}", page="Uniforms"),
                                         P(f"v{i}", "xyzw", [1.0, 0.0, 0.0, 0.0], f"Value {i}", -10, 10, page="Uniforms"))]

    def cook(self):
        dat = self.inp(3)
        code = dat.text() if dat is not None and hasattr(dat, "text") else self.p("codigo")
        src = limpiar_glsl(code)
        if src == getattr(self, "_bad", None):
            raise RuntimeError(self._bad_msg)
        try:
            prog = self.gpu.program(src)
        except Exception as ex:
            self._bad, self._bad_msg = src, "compile error:\n" + str(ex).strip()[-600:]
            raise RuntimeError(self._bad_msg)
        u = {"uTime": self.graph.t, "uTDTime": self.graph.t}
        for i in range(1, 5):
            name = (self.p(f"n{i}") or "").strip()
            if name and name in prog:
                v = list(self.p(f"v{i}"))
                n = getattr(prog[name], "dimension", 4)
                u[name] = v[0] if n == 1 else tuple(v[:n])
        ins = self.inputs_for_shader(3)
        self.gpu.run(prog, self.target(), ins, u, sampler=self.sampler())
