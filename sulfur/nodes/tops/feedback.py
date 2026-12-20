"""SULFUR - top.feedback node."""
from ...engine.core import P, TOP, register
from ._base import TOPBase


FB_SRC = """uniform float uDecay, uZoom, uRot; uniform vec2 uDesp; uniform vec3 uTinte; out vec4 fragColor;
void main(){ float asp = uTDOutputInfo.res.z/uTDOutputInfo.res.w; vec2 p = vUV.st - 0.5 - uDesp; p.x *= asp;
 float a = -radians(uRot); p = mat2(cos(a), sin(a), -sin(a), cos(a))*p; p.x /= asp; p = p/uZoom + 0.5;
 vec4 c = (any(lessThan(p, vec2(0.0))) || any(greaterThan(p, vec2(1.0)))) ? vec4(0.0) : texture(sTD2DInputs[0], p);
 fragColor = c*vec4(uTinte, 1.0)*uDecay; }"""


@register
class Feedback(TOPBase):
    TYPE, LABEL, CAT = "top.feedback", "Feedback", "Compositing"
    BASE = "feedback"
    ORDER = 160
    HELP = ("Outputs the previous frame of whatever you connect. Use it in a loop: "
            "Composite(Background=video, Foreground=feedback) -> feedback. "
            "Zoom, rotation and decay built in.")
    INPUTS = [("Source (previous frame)", TOP)]
    COOK_INPUTS = False
    PARAMS = [
        P("decaimiento", "float", 0.92, "Decay", 0, 1.0), P("zoom", "float", 1.01, "Zoom", 0.8, 1.2),
        P("rotar", "float", 0.0, "Rotate (deg/frame)", -10, 10), P("desplazar", "xy", [0, 0], "Offset"),
        P("tinte", "rgb", [1, 1, 1], "Tint"), P("reiniciar", "button", None, "Reset"),
        P("reinicio", "bool", False, "Reset while on",
          help="Clears the feedback every frame while on. Use an expression like key('1'), as in TD."),
    ]

    def on_button(self, name):
        if name == "reiniciar":
            for f in (getattr(self, "tex_fbo", None), getattr(self, "back_fbo", None)):
                if f is not None:
                    f.use(); self.ctx.clear(0, 0, 0, 0)

    def cook(self):
        self.target()
        self.target(attr="back")

    def post_frame(self):
        src_node = self.inp(0)
        if src_node is None:
            return
        self.graph.cook(src_node)
        src = self.graph.tex_de(src_node)
        if src is None or src is self.tex:
            return
        if self.p("reinicio"):
            self.on_button("reiniciar")
            return
        self.target(attr="back")
        self.gpu.run(self.gpu.program(FB_SRC), self.back_fbo, [src],
                     sampler=self.sampler(), uniforms={"uDecay": self.p("decaimiento"), "uZoom": self.p("zoom"), "uRot": self.p("rotar"),
                      "uDesp": tuple(self.p("desplazar")), "uTinte": tuple(self.p("tinte"))})
        self.tex, self.back = self.back, self.tex
        self.tex_fbo, self.back_fbo = self.back_fbo, self.tex_fbo
