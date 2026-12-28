"""SULFUR - fx.feedback_analogo: the Analog Feedback loop as a Master FX (same engine as the node,
tops/feedback_analogo.py). Source = Noise (the loop lives on its worked noise, the rack's image is ignored),
Input (the rack's image is keyed into the loop instead of the noise) or Both."""
from ...engine.core import P, register
from ..tops.feedback_analogo import AnalogFeedbackMixin, PARAMS_FA
from ._base import FXBase


@register
class FeedbackAnalogoFX(AnalogFeedbackMixin, FXBase):
    TYPE, LABEL = "fx.feedback_analogo", "Analog Feedback"
    BASE = "analogfeedback"
    ORDER = 620
    PAGINAS_RACK = True
    HELP = ("An analog video feedback loop through SD composite video, seeded by a worked noise and/or the image "
            "that reaches the rack (Source): shapes bloom and fold like liquid while the signal grows zig-zag "
            "textures and glittering coral edges. Pages: Noise, Motion (the virtual hand-held camera), Monitor, "
            "Signal, Output, Audio.")
    PARAMS = PARAMS_FA + [
        P("fuente", "menu", "ruido", "Source", page="Noise", options=["ruido", "entrada", "ambos"],
          option_labels=["Noise", "Input", "Both"],
          help="What feeds the loop: the noise, the rack's image (luma-keyed in), or both."),
        P("mezcla_entrada", "float", 1.0, "Input Mix", 0, 1, page="Noise",
          help="How much of the rack's image is keyed into the loop (Source = Input or Both).")]

    def __init__(self, *a):
        super().__init__(*a)
        self._fa_init()

    def _fa_mez_entrada(self):
        return float(self.p("mezcla_entrada"))

    def controles(self):
        return [p for p in self.PARAMS if p.kind in ("menu", "bool", "rgb") and p.name != "activo"
                and p.page != "Common"]

    def procesar(self):
        fuente = self.p("fuente")
        entrada = self.input_tex(0) if fuente in ("entrada", "ambos") else None
        self._fa_render(entrada, self.target())
