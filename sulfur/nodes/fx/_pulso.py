"""SULFUR - the pulse of the FX family: WHEN an effect hits (used by Glitch and RGB Corrupt; shared file).

`PulsoMixin.pulso(t)` = (number of the hit, strength 0..1, seconds since it began, steps per second, number of the step),
from Pulse (constant, per second, beat, kick, now and then, by hand), Envelope, Chance and Between. It also deals the
looks (Auto Looks) without touching the knobs. Everything is hashed from the hit's number and Seed: exports repeat.

The class using it goes first in the bases and sets PATRON (keys a look sets, with their defaults), VALORES (look ->
values), SOLOS (looks that Auto Looks deals) and the parameters `look`, `paso` (steps per second) and `semilla`, plus
the lists below; `__init__` sets `vals["look_puesto"]` and calls `pulso_cero()`, and `procesar()` calls `aplica_look()`.
"""
import math

from ...engine.core import P, VAL


def pulso_look(cuando):
    """Pulse, Beats, Auto Looks and Hit; cuando = the default pulse."""
    return [
        P("cuando", "menu", cuando, "Pulse", page="Look", options=["constante", "segundo", "beat", "kick", "azar", "mano"],
          option_labels=["Constant", "Per second", "On the beat", "On the kick", "Now and then", "By hand"],
          help="Constant: it never stops. Per second: Rate hits every second. On the beat: the project's BPM. On the kick: the song in an Audio File In. "
               "Now and then: at random moments, about one every Every seconds. By hand: only the Hit knob."),
        P("compas", "menu", "1", "Beats", page="Look", options=["0.25", "0.5", "1", "2", "4", "8", "16"],
          option_labels=["4 per beat", "2 per beat", "Every beat", "Every 2", "Every 4", "Every 8", "Every 16"]),
        P("auto", "menu", "no", "Auto Looks", page="Look", options=["no", "1", "2", "4", "8", "16"],
          option_labels=["Off", "Every hit", "Every 2 hits", "Every 4 hits", "Every 8 hits", "Every 16 hits"],
          help="Changes the glitch by itself: all of them play, shuffled, before one comes back. Off = always the one in Look."),
        P("hit", "float", 0.0, "Hit", 0, 1, page="Look", help="Hold it up for a glitch now, whatever the pulse. As an expression: key('g')"),
    ]


PULSO_RITMO = [
    P("vel", "float", 1.0, "Rate", 0.1, 15, page="Look", help="Per second: how many hits every second."),
    P("cada", "float", 2.0, "Every", 0.1, 20, page="Look", help="Now and then: seconds between hits, more or less. Constant: seconds before it takes another shape."),
    P("largo", "float", 0.4, "Length", 0.03, 5, page="Look", help="Seconds a hit lasts."),
]
PULSO_FORMA = [
    P("forma", "menu", "corte", "Envelope", page="Shape", options=["corte", "golpe", "ola", "tartamudo", "mezcla"], option_labels=["Cut", "Punch", "Swell", "Stutter", "Mixed"],
      help="How a hit comes and goes. Cut: on and off. Punch: strong at once, then it dies. Swell: grows and falls. Stutter: it flickers."),
    P("azar", "float", 1.0, "Chance", 0, 1, page="Shape", help="How often a hit really happens. 1 = never misses."),
    P("base", "float", 0.0, "Between", 0, 1, page="Shape", help="What is left between hits. 0 = the clean video."),
]
PULSO_AUDIO = [
    P("audio_op", "str", "", "Audio Node", page="Audio", help="Name of an Audio File In (empty = the project's first one)."),
    P("kick_u", "float", 0.35, "Threshold", 0.05, 1, page="Audio", help="On the kick: how strong a kick must be."),
    P("nivel", "float", 0.0, "Level", 0, 1, page="Audio", help="Quiet parts glitch less, loud parts more."),
    P("hat_vel", "float", 0.0, "Hat Jump", 0, 1, page="Audio", help="Every hi-hat makes the pieces jump."),
]


class PulsoMixin:
    PATRON, VALORES, SOLOS = {}, {}, []

    def pulso_cero(self):
        """The timeline jumped (or it starts): nothing has happened yet."""
        self._pu_auto = None                       # the look dealt by Auto Looks
        self._pu_kick = (0, -1e9, 1.0, False)      # kicks so far, when the last one was, its force, still up
        self._pu_mano = (0, False)
        self._pu_hat = (0, False)

    def aplica_look(self):
        """Loads the chosen look's values if they aren't in yet: at cook time, not in on_param_change (see Video Synth)."""
        v, look = self.vals, self.p("look")
        if look != v.get("look_puesto") and look in self.VALORES:
            v["look_puesto"] = look
            v.update(self.VALORES[look])

    def q(self, k):
        """A parameter, or what the look dealt by Auto Looks says (a knob with an expression or an animation keeps its own)."""
        a = self._pu_auto
        return self.VALORES[a][k] if a and k in self.PATRON and not self.exprs.get(k) and k not in self.anims else self.p(k)

    def _reparte(self, i):
        """The look that Auto Looks plays in hit i (None = the chosen one)."""
        if self.p("auto") == "no":
            return None
        c, n = math.floor(i / int(self.p("auto"))), len(self.SOLOS)

        def bolsa(b):
            return sorted(range(n), key=lambda k: self._r(b * 13 + 7, 20 + k))
        fila = bolsa(c // n)
        if fila[0] == bolsa(c // n - 1)[-1]:                   # never the same one twice in a row
            fila = fila[1:] + fila[:1]
        return self.SOLOS[fila[c % n]]

    def _audio(self):
        g = self.graph
        nombre = str(self.p("audio_op") or "").strip()
        n = g.find(nombre) if nombre else next((x for x in g.nodes.values() if x.TYPE == "val.audio_archivo"), None)
        if n is None or n.OUT != VAL:
            self.error = "The kick needs a song: add an Audio File In node"
            return 0.0, 0.0, 1.0
        g.cook(n)
        d = dict(zip(n.channel_names(), n.channels()))
        return float(d.get("kick", d.get("beat", 0.0))), float(d.get("hat", d.get("treble", 0.0))), float(d.get("level", 1.0))

    def _r(self, i, k):
        """A fixed random number for hit i."""
        x = math.sin((i % 100003) * 12.9898 + k * 78.233 + float(self.p("semilla")) * 37.719) * 43758.5453
        return x - math.floor(x)

    def _forma(self, i, x, dur, reloj):
        """The hit's strength at x = 0..1 of its life."""
        if not 0.0 <= x < 1.0:
            return 0.0
        f = self.p("forma")
        if f == "mezcla":
            r = self._r(i, 5)
            f = "corte" if r < 0.30 else "golpe" if r < 0.62 else "tartamudo" if r < 0.85 else "ola"
        if f == "golpe":
            return (1.0 - x) ** 0.8
        if f == "ola":
            return math.sin(math.pi * x) ** 0.8
        if f == "tartamudo":
            n = math.floor(x * dur * max(reloj, 4.0) * 0.6)
            return 1.0 if n == 0 or self._r(i * 31 + n, 6) < 0.6 else 0.0
        return 1.0

    def _golpe(self, t, kick, reloj):
        """(number of the hit, strength 0..1, seconds since it began) at second t."""
        g, modo = self.graph, self.p("cuando")
        cada, largo, azar = max(float(self.p("cada")), 0.05), max(float(self.p("largo")), 0.02), float(self.p("azar"))
        base = 0.0 if modo in ("constante", "mano") else float(self.p("base"))
        i, e, edad = 0, 0.0, t
        if modo == "constante":
            i = math.floor(t / cada)
            e, edad = 1.0, t - i * cada
        elif modo in ("azar", "beat", "segundo"):
            if modo == "beat":
                div = float(self.p("compas"))
                ahora, seg = g.beat / div, div * 60.0 / max(g.bpm, 1.0)
            else:
                seg = cada if modo == "azar" else 1.0 / max(float(self.p("vel")), 0.05)
                ahora = t / seg
            n = math.floor(ahora)
            i, edad = n, (ahora - n) * seg
            for j in range(n, n - 4, -1):                    # the last one that began and is still alive
                if self._r(j, 1) > azar:
                    continue
                ini = 0.75 * self._r(j, 2) if modo == "azar" else 0.0
                dur = largo * (0.5 + self._r(j, 3)) if modo == "azar" else min(largo, seg * 0.8)      # regular hits always leave a breath
                x = (ahora - j - ini) * seg
                if 0.0 <= x < dur:
                    i, edad = j, x
                    e = self._forma(j, x / dur, dur, reloj) * (0.75 + 0.25 * self._r(j, 4))
                    break
        elif modo == "kick":
            n, cuando, f, arriba = self._pu_kick
            if kick >= float(self.p("kick_u")) and not arriba:
                if self._r(n + 1, 1) <= azar:
                    cuando, f = t, min(0.6 + 0.4 * kick, 1.0)
                n, arriba = n + 1, True
            elif kick < float(self.p("kick_u")) * 0.6:
                arriba = False
            self._pu_kick = (n, cuando, f, arriba)
            i, edad = n, t - cuando
            e = f * self._forma(n, edad / largo, largo, reloj)
        mano = min(max(float(self.p("hit")), 0.0), 1.0)
        n, arriba = self._pu_mano
        if mano > 0.02 and not arriba:
            n += 1
        self._pu_mano = (n, mano > 0.02)
        if mano > 0.02 and mano >= e:
            i, e = 50000 + n, mano                             # by hand: its own numbers, so it always brings something new
        return i, max(e, base), edad

    def pulso(self, t):
        """Call it once per frame."""
        usa = self.p("cuando") == "kick" or float(self.p("nivel")) > 0 or float(self.p("hat_vel")) > 0
        kick, hat, nivel = self._audio() if usa else (0.0, 0.0, 1.0)
        i, e, edad = self._golpe(t, kick, max(float(self.p("paso")), 0.1))
        self._pu_auto = self._reparte(i)
        reloj = max(float(self.q("paso")), 0.1)
        hn, arriba = self._pu_hat
        self._pu_hat = (hn + (1 if hat > 0.5 and not arriba else 0), hat > 0.5 if hat > 0.5 or hat < 0.25 else arriba)
        e *= 1.0 + float(self.p("nivel")) * (min(nivel, 1.0) * 1.2 - 1.0)
        paso = math.floor(t * reloj + 1e-4) + (17 * self._pu_hat[0] if float(self.p("hat_vel")) > 0 else 0)
        return i, e, edad, reloj, paso
