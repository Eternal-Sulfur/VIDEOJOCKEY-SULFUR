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
    HELP = "Orbit camera around a target. 'Spin' makes it circle on its own."
    PARAMS = [
        P("distancia", "float", 4.0, "Distance", 0.2, 50), P("azimut", "float", 0.0, "Azimuth (deg)", -180, 180),
        P("elevacion", "float", 8.0, "Elevation (deg)", -89, 89), P("objetivo", "xyz", [0, 0, 0], "Look at"),
        P("girar", "float", 0.0, "Spin (deg/s)", -90, 90), P("fov", "float", 40.0, "Field of view (deg)", 5, 120),
        P("cerca", "float", 0.05, "Near plane", 0.001, 10), P("lejos", "float", 200.0, "Far plane", 1, 5000),
    ]

    def eye(self):
        az = math.radians(self.p("azimut") + self.p("girar") * self.graph.t)
        el = math.radians(self.p("elevacion"))
        d = self.p("distancia")
        o = np.array(self.p("objetivo"), "f4")
        return o + d * np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)], "f4")

    def view(self):
        return look_at(self.eye(), self.p("objetivo"))

    def proj(self, aspect):
        return perspective(self.p("fov"), aspect, self.p("cerca"), self.p("lejos"))
