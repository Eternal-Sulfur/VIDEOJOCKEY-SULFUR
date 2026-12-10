"""SULFUR - top.constante node."""
from ...engine.core import P, register
from ._base import ShaderTOP


@register
class Constante(ShaderTOP):
    TYPE, LABEL, CAT = "top.constante", "Constant", "Generators"
    BASE = "constant"
    ORDER = 10
    HELP = "A solid color."
    PARAMS = [P("color", "rgba", [0.1, 0.1, 0.1, 1.0], "Color")]
    SRC = """uniform vec4 uColor; out vec4 fragColor;
void main(){ fragColor = TDOutputSwizzle(vec4(uColor.rgb*uColor.a, uColor.a)); }"""

    def uniforms(self):
        return {"uColor": tuple(self.p("color"))}
