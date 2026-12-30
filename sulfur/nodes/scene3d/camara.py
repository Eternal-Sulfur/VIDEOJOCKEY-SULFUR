"""SULFUR - geo.camara node."""
import math
import numpy as np
from ...engine.core import CAM, Node, P, register
from ...engine.gpu import look_at, perspective


@register
class Camara3D(Node):
    TYPE, LABEL, CAT, OUT = "geo.camara", "Camera", "3D", CAM
    BASE = "cam"
    ORDER = 390
    HELP = ("Orbit camera around a target ('Spin' makes it circle on its own), or Free (TD): position, rotation "
            "and pivot like TouchDesigner's Camera COMP, to copy a camera from a .toe.")
    PARAMS = [
        P("modo", "menu", "orbita", "Mode", options=["orbita", "td"], option_labels=["orbit", "free (TD)"]),
        P("distancia", "float", 4.0, "Distance", 0.2, 50), P("azimut", "float", 0.0, "Azimuth (deg)", -180, 180),
        P("elevacion", "float", 8.0, "Elevation (deg)", -89, 89), P("objetivo", "xyz", [0, 0, 0], "Look at"),
        P("girar", "float", 0.0, "Spin (deg/s)", -90, 90), P("fov", "float", 40.0, "Field of view (deg)", 5, 120),
        P("cerca", "float", 0.05, "Near plane", 0.001, 10), P("lejos", "float", 200.0, "Far plane", 1, 5000),
        P("fov_eje", "menu", "vertical", "Field of view is", options=["vertical", "horizontal"],
          option_labels=["vertical", "horizontal (TD)"]),
        P("t", "xyz", [0.0, 0.0, 5.0], "Translate", -50, 50, page="Free (TD)", enable_if=("modo", ["td"])),
        P("r", "xyz", [0.0, 0.0, 0.0], "Rotate (deg)", -180, 180, page="Free (TD)", enable_if=("modo", ["td"])),
        P("pivote", "xyz", [0.0, 0.0, 0.0], "Pivot", -50, 50, page="Free (TD)", enable_if=("modo", ["td"])),
    ]

    def _mundo(self):
        """TD camera transform: translate * pivot * rotate (X, then Y, then Z) * -pivot."""
        from .nube import _rot, _tras
        p = np.array(self.p("pivote"), "f4")
        return _tras(np.array(self.p("t"), "f4") + p) @ _rot(*self.p("r")) @ _tras(-p)

    def eye(self):
        if self.p("modo") == "td":
            return self._mundo()[:3, 3].astype("f4")
        az = math.radians(self.p("azimut") + self.p("girar") * self.graph.t)
        el = math.radians(self.p("elevacion"))
        d = self.p("distancia")
        o = np.array(self.p("objetivo"), "f4")
        return o + d * np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)], "f4")

    def view(self):
        if self.p("modo") == "td":
            return np.linalg.inv(self._mundo()).astype("f4")
        return look_at(self.eye(), self.p("objetivo"))

    def proj(self, aspect):
        fov = self.p("fov")
        if self.p("fov_eje") == "horizontal":            # TD: Field of View is horizontal
            fov = math.degrees(2 * math.atan(math.tan(math.radians(fov) / 2) / aspect))
        return perspective(fov, aspect, self.p("cerca"), self.p("lejos"))
