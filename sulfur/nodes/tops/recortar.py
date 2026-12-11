"""SULFUR - top.recortar node (Crop, like TD's Crop TOP)."""
from ...engine.core import P, TOP, register
from ._base import ShaderTOP


@register
class Recortar(ShaderTOP):
    TYPE, LABEL, CAT = "top.recortar", "Crop", "Filters"
    BASE = "crop"
    ORDER = 105
    HELP = ("Cuts out a rectangle of the image (fractions 0-1, like TD). Output: Crop gives an image of just "
            "that piece (its own size); Window keeps the full frame and makes everything outside transparent.")
    INPUTS = [("Input", TOP)]
    PARAMS = [
        P("izq", "float", 0.0, "Left", 0, 1), P("der", "float", 1.0, "Right", 0, 1),
        P("abajo", "float", 0.0, "Bottom", 0, 1), P("arriba", "float", 1.0, "Top", 0, 1),
        P("salida", "menu", "recortar", "Output", options=["recortar", "ventana"],
          option_labels=["Crop (new size)", "Window (keep size, transparent outside)"]),
        P("suave", "float", 0.0, "Edge softness (Window)", 0, 0.1, enable_if=("salida", ["ventana"])),
    ]
    SRC = """uniform vec4 uR; uniform int uModo; uniform float uSuave; out vec4 fragColor;
void main(){
 vec2 lo = uR.xy, hi = uR.zw;
 if(uModo == 0){ fragColor = TDOutputSwizzle(texture(sTD2DInputs[0], mix(lo, hi, vUV.st))); return; }
 vec2 uv = vUV.st;
 vec2 d = min(uv - lo, hi - uv);
 float k = uSuave > 0.0 ? smoothstep(0.0, uSuave, min(d.x, d.y)) : step(0.0, min(d.x, d.y));
 fragColor = TDOutputSwizzle(texture(sTD2DInputs[0], uv)*k); }"""

    def _rect(self):
        l, r, b, t = self.p("izq"), self.p("der"), self.p("abajo"), self.p("arriba")
        return min(l, r), min(b, t), max(l, r), max(b, t)

    def native_size(self):
        """Use Input: in Crop mode the output is the size of the piece."""
        ref = self.ref_tex()
        if ref is None:
            return None
        w, h = ref.size
        if self.p("salida") == "ventana":
            return (w, h)
        l, b, r, t = self._rect()
        return (max(1, int(round(w * (r - l)))), max(1, int(round(h * (t - b)))))

    def uniforms(self):
        return {"uR": self._rect(), "uModo": self.pi("salida"), "uSuave": self.p("suave")}
