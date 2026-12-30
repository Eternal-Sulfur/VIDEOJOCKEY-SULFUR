"""SULFUR - fx.particulas: the Master FX version of Particle Image (turns the whole output into particles).

All the work is tops/particulas_imagen.py's `ParticulasImagenMixin`.
"""
from ...engine.core import P, register
from ..tops.particulas_imagen import KNOBS_PARTICULAS, PARAMS_PARTICULAS, ParticulasImagenMixin
from ._base import FXBase


@register
class ParticulasFX(ParticulasImagenMixin, FXBase):
    TYPE, LABEL = "fx.particulas", "Particles"
    BASE = "particles"
    ORDER = 610
    HELP = ("Turns everything into 3D particles: every pixel of the output becomes a particle pushed forward by a "
            "neural depth map and colored by the image every frame. Dissolve, Scatter, Turbulence and Hold Shape "
            "move them; Background can hide or disperse what is not a person; Orbit / Tilt / Sway / Zoom move the "
            "camera. Same as the Particle Image node.")
    KNOBS = KNOBS_PARTICULAS + ["mezcla"]
    PARAMS = list(PARAMS_PARTICULAS) + [P("reiniciar", "button", None, "Restart",
                                          help="Every particle back to its pixel.")]

    def __init__(self, *a):
        super().__init__(*a)
        self._pi_init()

    def procesar(self):
        src = self.input_tex(0)
        if src is None:
            return
        self._particulas(src, self.target())
