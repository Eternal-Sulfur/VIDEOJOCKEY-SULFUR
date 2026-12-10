"""SULFUR - geo.luz node."""
import math
from ...engine.core import LUZ, Node, P, register


@register
class Luz(Node):
    TYPE, LABEL, CAT, OUT = "geo.luz", "Light", "3D", LUZ
    BASE = "light"
    ORDER = 400
    HELP = "Directional light (like the sun) or point light (like a bulb)."
    PARAMS = [
        P("tipo", "menu", "direccional", "Type", options=["direccional", "puntual"], option_labels=["directional", "point"]),
        P("color", "rgb", [1, 1, 1], "Color"), P("intensidad", "float", 1.0, "Intensity", 0, 10),
        P("azimut", "float", 35.0, "Azimuth (deg)", -180, 180), P("elevacion", "float", 40.0, "Elevation (deg)", -90, 90),
        P("posicion", "xyz", [2, 2, 2], "Position (point)"),
    ]

    def data(self):
        c = tuple(float(x) * self.p("intensidad") for x in self.p("color"))
        if self.p("tipo") == "direccional":
            az, el = math.radians(self.p("azimut")), math.radians(self.p("elevacion"))
            d = (math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el))
            return ((*d, 0.0), c)
        return ((*map(float, self.p("posicion")), 1.0), c)
