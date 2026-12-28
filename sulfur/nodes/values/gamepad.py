"""SULFUR - val.gamepad node (Gamepad In, like TD's Joystick CHOP)."""
from ...engine.core import P, register
from ._base import ValBase

# nombres de los ejes como el Joystick CHOP de TD (en el orden en que el control los reporta)
EJES_TD = ["xaxis", "yaxis", "zaxis", "xrot", "yrot", "zrot", "slider1", "slider2"]
N_BOTONES = 16


@register
class Gamepad(ValBase):
    TYPE, LABEL = "val.gamepad", "Gamepad In"
    BASE = "gamepad"
    ORDER = 345
    HELP = ("A game controller (Xbox, PlayStation, generic USB) as channels, like TD's Joystick CHOP: "
            "xaxis, yaxis, zaxis, xrot, yrot, zrot, slider1, slider2 and b1..b16. "
            "Use them in expressions, e.g. op('gamepad1')['b6'] or op('gamepad1')['slider1']. "
            "Sliders and triggers go 0..1, sticks -1..1.")
    PARAMS = [P("control", "int", 1, "Controller number", 1, 16),
              P("zona_muerta", "float", 0.08, "Dead zone (sticks)", 0, 0.5),
              P("botones", "menu", "mantener", "Buttons", options=["mantener", "alternar", "pulso"],
                option_labels=["hold", "toggle (each press flips 0/1)", "pulse (1 on the press)"])]

    def __init__(self, *a):
        super().__init__(*a)
        self.ch = [0.0] * (len(EJES_TD) + N_BOTONES)
        self._prev = [0] * N_BOTONES
        self._alt = [0.0] * N_BOTONES
        self.nombre_control = ""

    def channel_names(self):
        return EJES_TD + [f"b{i}" for i in range(1, N_BOTONES + 1)]

    def cook(self):
        ejes, botones = [], []
        try:
            import glfw
            jid = glfw.JOYSTICK_1 + int(self.p("control")) - 1
            if glfw.joystick_present(jid):
                ejes = list(glfw.get_joystick_axes(jid)[0] or [])
                botones = list(glfw.get_joystick_buttons(jid)[0] or [])
                self.nombre_control = glfw.get_joystick_name(jid) or ""
                self.error = None
            else:
                self.error = "No controller connected (plug it in; it is detected on the fly)"
        except Exception as ex:                  # sin ventana / sin glfw (pruebas, exportación)
            self.error = f"Gamepad unavailable: {ex}"
        if self.graph.toma is not None:          # takes: recorded while playing, read back when exporting
            ejes, botones = self.graph.toma.dato(self, [ejes, botones]) or ([], [])
            if self.graph.toma.repite:
                self.error = None
        dz = self.p("zona_muerta")
        out = []
        for i in range(len(EJES_TD)):
            if i >= len(ejes):
                out.append(0.0)                  # sin control: todo en 0 (sliders también)
                continue
            v = float(ejes[i])
            if EJES_TD[i].startswith("slider"):
                v = (v + 1.0) * 0.5              # gatillos / sliders: 0..1 como en TD
            elif abs(v) < dz:
                v = 0.0
            out.append(v)
        modo = self.p("botones")
        for i in range(N_BOTONES):
            b = int(botones[i]) if i < len(botones) else 0
            if modo == "alternar":
                if b and not self._prev[i]:
                    self._alt[i] = 1.0 - self._alt[i]
                v = self._alt[i]
            elif modo == "pulso":
                v = 1.0 if (b and not self._prev[i]) else 0.0
            else:
                v = float(b)
            self._prev[i] = b
            out.append(v)
        self.ch = out
