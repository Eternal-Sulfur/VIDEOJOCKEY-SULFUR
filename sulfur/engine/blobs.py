"""SULFUR - blob tracking (shared file): finds regions in a small copy of the picture and follows them over time.

No interface and no drawing here: the Blob Track effect (nodes/fx/blobs.py) uses it, and a tracking node can too.

    s = Seguidor()
    blobs = s.paso(rgb, dt, cfg)      # rgb: uint8, top row first (about 180-360 lines is plenty); cfg: Ajustes

Positions and sizes are in "heights": x from 0 to the picture's aspect, y from 0 (top) to 1, so shapes keep their
proportions and nothing depends on the output's resolution. Everything is a function of the pictures and of dt, never of
the clock, so an export gives the same boxes as the preview.

What makes a tracker look professional is not the detection but the patience: a blob is shown once it has been seen for a
while (`confirma`), keeps gliding for a moment when it gets lost (`persiste`), keeps its number, and its box follows
through an alpha-beta filter (it predicts with the blob's own speed, so smoothing doesn't mean lagging behind).
"""
import math

import cv2
import numpy as np

MODOS = ["movimiento", "claro", "oscuro", "detalle", "color", "bordes", "puntos"]


class Ajustes:
    modo = "movimiento"
    umbral = 0.35          # 0..1, how clear a region must be
    niveles = 2            # nested thresholds (bright / dark / detail): a face inside a body
    color = (1.0, 0.1, 0.1)
    tolerancia = 0.12      # hue distance
    memoria = 0.35         # s, motion: how long the picture is remembered
    desenfoque = 0.008     # heights
    unir = 0.015           # heights: gaps smaller than this are closed
    minimo, maximo = 0.03, 0.8       # box size, heights
    cantidad = 24
    suave = 0.12           # s
    confirma = 0.08        # s
    persiste = 0.3         # s
    salto = 0.25           # heights: how far a blob can be from where it was expected
    solo_mueve = False     # points: only on what moves
    rotacion = 0.35        # points: share of them replaced per second
    rastro = 1.5           # s of history kept
    contornos = False


class Blob:
    __slots__ = ("id", "x", "y", "w", "h", "vx", "vy", "mx", "my", "mw", "mh", "edad", "perdido", "visto", "alfa",
                 "conf", "color", "rastro", "contorno", "azar", "area", "vida")

    def __init__(self, nid, m, azar):
        self.id = nid
        self.x, self.y, self.w, self.h = m[:4]
        self.mx, self.my, self.mw, self.mh = m[:4]
        self.vx = self.vy = 0.0
        self.edad = self.perdido = self.visto = self.alfa = 0.0
        self.conf = m[4]
        self.area = m[2] * m[3]
        self.color = (1.0, 1.0, 1.0)
        self.rastro = []
        self.contorno = None
        self.azar = azar
        self.vida = 1e9

    @property
    def velocidad(self):
        return math.hypot(self.vx, self.vy)


def _azar(n):
    """Four numbers 0..1 that belong to an id (the same in every run)."""
    r = []
    v = (int(n) * 2654435761 + 12345) & 0xFFFFFFFF
    for _ in range(4):
        v ^= (v << 13) & 0xFFFFFFFF
        v ^= v >> 17
        v ^= (v << 5) & 0xFFFFFFFF
        r.append(v / 4294967296.0)
    return r


class Seguidor:
    def __init__(self):
        self.reiniciar()

    def reiniciar(self):
        self.blobs, self.n = [], 0
        self.t = 0.0
        self._fondo = None
        self._gris = None
        self._rango = None
        self._modo = None
        self.mascara = None

    # ---------------------------------------------------------------- detection
    def _medidas(self, m, c, H, W, fuerza):
        """Regions of a binary mask -> [x, y, w, h, confidence, contour]."""
        r = []
        cs, _ = cv2.findContours(m, cv2.RETR_LIST if c.niveles > 1 else cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for k in cs:
            x, y, w, h = cv2.boundingRect(k)
            mayor, menor = max(w, h) / H, min(w, h) / H
            if mayor < c.minimo or mayor > c.maximo or menor < c.minimo * 0.25:
                continue
            parche = fuerza[y:y + h:max(h // 12, 1), x:x + w:max(w // 12, 1)]
            r.append(((x + w * 0.5) / H, (y + h * 0.5) / H, w / H, h / H, float(min(parche.mean() * 1.4, 1.0)), k))
        return r

    def _detecta(self, rgb, dt, c):
        H, W = rgb.shape[:2]
        gris = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        s = max(c.desenfoque * H, 0.0)
        g = cv2.GaussianBlur(gris, (0, 0), s) if s > 0.3 else gris
        f = g.astype(np.float32) * (1.0 / 255.0)
        if c.modo in ("claro", "oscuro"):
            # the threshold is relative to the shot's own darks and lights, eased so it doesn't pump
            a, b = np.percentile(f[::3, ::3], (3, 97))
            if self._rango is None:
                self._rango = [a, b]
            k = 1.0 - math.exp(-dt * 3.0)
            if abs(a - self._rango[0]) > 0.2 or abs(b - self._rango[1]) > 0.2:
                k = 1.0                                       # another shot
            self._rango = [self._rango[0] + (a - self._rango[0]) * k, self._rango[1] + (b - self._rango[1]) * k]
            a, b = self._rango
            f = np.clip((f - a) / max(b - a, 0.08), 0.0, 1.0)
            if c.modo == "oscuro":
                f = 1.0 - f
            cortes = [c.umbral + (1.0 - c.umbral) * i / (c.niveles + 0.6) for i in range(c.niveles)]
        elif c.modo == "movimiento":
            if self._fondo is None or self._fondo.shape != f.shape:
                self._fondo = f.copy()
            d = cv2.absdiff(f, self._fondo)
            if dt > 0:
                # another shot: everything changed at once, so nothing really moved
                k = 1.0 if float(d.mean()) > 0.22 else 1.0 - math.exp(-dt / max(c.memoria, 0.02))
                cv2.accumulateWeighted(f, self._fondo, k)
                if k == 1.0:
                    d[:] = 0.0
            f = np.minimum(d * 5.0, 1.0)
            cortes = [0.08 + c.umbral * 0.8 + 0.25 * i for i in range(c.niveles)]
        elif c.modo == "detalle":
            # what stands out from its surroundings, bright or dark: eyes, mouth, hands, letters, lamps
            p = cv2.resize(f, (max(W // 4, 8), max(H // 4, 8)), interpolation=cv2.INTER_AREA)
            p = cv2.resize(cv2.GaussianBlur(p, (0, 0), max(H * 0.022, 1.0)), (W, H), interpolation=cv2.INTER_LINEAR)
            f = np.minimum(cv2.absdiff(f, p) * 4.0, 1.0)
            cortes = [0.1 + c.umbral * 0.9 + 0.22 * i for i in range(c.niveles)]
        elif c.modo == "color":
            hsv = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), max(s, 0.8)), cv2.COLOR_RGB2HSV).astype(np.float32)
            o = cv2.cvtColor(np.uint8([[[int(min(max(x, 0), 1) * 255) for x in c.color]]]), cv2.COLOR_RGB2HSV)[0, 0]
            dh = np.abs(hsv[..., 0] - float(o[0])) / 90.0
            dh = np.minimum(dh, 2.0 - dh)
            vivo = np.clip(hsv[..., 1] / 255.0 * 2.2 - 0.25, 0, 1) * np.clip(hsv[..., 2] / 255.0 * 4.0 - 0.4, 0, 1)
            f = np.clip(1.0 - dh / max(c.tolerancia * 2.0, 0.01), 0.0, 1.0) * vivo
            cortes = [0.15 + c.umbral * 0.6]
        else:                                                 # edges
            hi = 40.0 + 200.0 * c.umbral
            f = cv2.Canny(g, hi * 0.45, hi).astype(np.float32) / 255.0
            cortes = [0.5]
        junta = int(round(c.unir * H))
        r = []
        for i, corte in enumerate(cortes):
            m = (f > corte).astype(np.uint8)
            if junta > 0:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (junta * 2 + 1, junta * 2 + 1))
                m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k) if c.modo != "bordes" else cv2.dilate(m, k)
            if i == 0:
                self.mascara = m
            r += self._medidas(m, c, H, W, f)
        return self._sin_repetir(r)

    @staticmethod
    def _sin_repetir(r):
        """Nearly equal boxes (the same thing seen at two thresholds) become one: the larger."""
        r.sort(key=lambda b: -b[2] * b[3])
        q = []
        for b in r:
            for a in q:
                iw = min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2)
                ih = min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2)
                if iw > 0 and ih > 0:
                    i = iw * ih
                    if i / (a[2] * a[3] + b[2] * b[3] - i) > 0.45:
                        break
            else:
                q.append(b)
            if len(q) >= 400:
                break
        return q

    # ---------------------------------------------------------------- following regions
    def _nuevo(self, m):
        self.n += 1
        b = Blob(self.n, m, _azar(self.n))
        self.blobs.append(b)
        return b

    def _empareja(self, med, dt, c):
        """Each measured box goes to the blob that expected it: nearest first, by distance and change of size."""
        bs = self.blobs
        libres = set(range(len(med)))
        if bs and med:
            M = np.array([m[:4] for m in med], np.float32)
            B = np.array([[b.x + b.vx * dt, b.y + b.vy * dt, b.w, b.h] for b in bs], np.float32)
            d = np.hypot(B[:, None, 0] - M[None, :, 0], B[:, None, 1] - M[None, :, 1])
            tb, tm = np.sqrt(B[:, 2] * B[:, 3])[:, None], np.sqrt(M[:, 2] * M[:, 3])[None]
            costo = d + 0.10 * np.abs(np.log(np.maximum(tb, 1e-3) / np.maximum(tm, 1e-3)))
            lim = np.minimum(c.salto, 0.05 + 0.9 * np.maximum(tb, tm))          # a small thing can't jump far
            costo[d > lim] = 9.0
            hechos = set()
            for i in np.argsort(costo, axis=None, kind="stable"):
                ib, im = divmod(int(i), len(med))
                if costo[ib, im] >= 9.0:
                    break
                if ib in hechos or im not in libres:
                    continue
                hechos.add(ib)
                libres.discard(im)
                self._mide(bs[ib], med[im], dt, c)
            for i, b in enumerate(bs):
                if i not in hechos:
                    b.perdido += dt
        else:
            for b in bs:
                b.perdido += dt
        hueco = c.cantidad - sum(1 for b in bs if b.perdido == 0.0)
        for im in sorted(libres, key=lambda i: -med[i][2] * med[i][3])[:max(hueco, 0)]:
            self._nuevo(med[im]).contorno = med[im][5]

    def _mide(self, b, m, dt, c):
        b.mx, b.my, b.mw, b.mh = m[:4]
        b.conf += (m[4] - b.conf) * 0.2
        b.contorno = m[5]
        b.perdido = 0.0
        b.visto += dt

    def _mueve(self, dt, c):
        """Alpha-beta filter towards the last measure; the size eases twice as slowly (boxes that pump look cheap)."""
        a = 1.0 - math.exp(-dt / max(c.suave, 1e-3)) if dt > 0 else 0.0
        beta = a * a / (2.0 - a) if a > 0 else 0.0
        s = 1.0 - math.exp(-dt / max(c.suave * 2.0, 1e-3)) if dt > 0 else 0.0
        for b in self.blobs:
            b.edad += dt
            px, py = b.x + b.vx * dt, b.y + b.vy * dt
            if b.perdido == 0.0 and dt > 0:
                rx, ry = b.mx - px, b.my - py
                b.x, b.y = px + a * rx, py + a * ry
                b.vx += beta * rx / dt
                b.vy += beta * ry / dt
                b.w += (b.mw - b.w) * s
                b.h += (b.mh - b.h) * s
            else:                                             # lost: it glides on and slows down
                b.x, b.y = px, py
                k = math.exp(-dt * 6.0)
                b.vx, b.vy = b.vx * k, b.vy * k
            v = math.hypot(b.vx, b.vy)
            if v > 4.0:
                b.vx, b.vy = b.vx * 4.0 / v, b.vy * 4.0 / v
            b.area = b.w * b.h

    # ---------------------------------------------------------------- following points
    def _puntos(self, gris, dt, c):
        """Corners followed one by one (pyramidal Lucas-Kanade, checked backwards): hundreds of steady little marks."""
        H, W = gris.shape
        zona = None
        if c.solo_mueve:
            f = cv2.GaussianBlur(gris, (0, 0), 1.5).astype(np.float32) / 255.0
            if self._fondo is None or self._fondo.shape != f.shape:
                self._fondo = f.copy()
            zona = (cv2.absdiff(f, self._fondo) > 0.05).astype(np.uint8) * 255
            zona = cv2.dilate(zona, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            if dt > 0:
                cv2.accumulateWeighted(f, self._fondo, 1.0 - math.exp(-dt / max(c.memoria, 0.02)))
        vivos = [b for b in self.blobs if b.perdido == 0.0]
        if vivos and self._gris is not None and self._gris.shape == gris.shape and dt > 0:
            p0 = np.array([[b.mx * H, b.my * H] for b in vivos], np.float32).reshape(-1, 1, 2)
            op = dict(winSize=(15, 15), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.03))
            p1, ok, _ = cv2.calcOpticalFlowPyrLK(self._gris, gris, p0, None, **op)
            p2, ok2, _ = cv2.calcOpticalFlowPyrLK(gris, self._gris, p1, None, **op)
            vuelta = np.abs(p2 - p0).reshape(-1, 2).max(axis=1)
            for b, q, bien, e in zip(vivos, p1.reshape(-1, 2), (ok & ok2).ravel(), vuelta):
                dentro = 2 < q[0] < W - 3 and 2 < q[1] < H - 3
                b.vida -= dt
                if zona is not None and dentro and not zona[int(q[1]), int(q[0])]:
                    b.vida -= dt * 5.0                       # it stopped: let it go soon
                if bien and e < 1.5 and dentro and b.vida > 0:
                    b.mx, b.my, b.perdido = float(q[0]) / H, float(q[1]) / H, 0.0
                    b.visto += dt
                else:
                    b.perdido = max(dt, 1e-3)
        for b in self.blobs:
            if b.perdido > 0:
                b.perdido += dt
        vivos = [b for b in self.blobs if b.perdido == 0.0]
        falta = c.cantidad - len(vivos)
        if falta > 0:
            sep = max(math.sqrt(W * H / max(c.cantidad, 1)) * 0.45, 3.0)
            m = np.full((H, W), 255, np.uint8) if zona is None else zona
            for b in vivos:
                cv2.circle(m, (int(b.mx * H), int(b.my * H)), int(sep), 0, -1)
            q = cv2.goodFeaturesToTrack(gris, int(falta), 0.004 + 0.12 * c.umbral ** 2, sep, mask=m, blockSize=5)
            if q is not None:
                for x, y in q.reshape(-1, 2):
                    b = self._nuevo((float(x) / H, float(y) / H, 0.0, 0.0, 1.0, None))
                    t = c.minimo * (max(c.maximo, c.minimo) / c.minimo) ** (b.azar[0] ** 2.2)    # few big, many small
                    b.w = b.mw = t * (0.75 + 0.7 * b.azar[1])
                    b.h = b.mh = t * (0.75 + 0.7 * b.azar[2])
                    b.conf = 0.6 + 0.4 * b.azar[3]
                    b.vida = (0.4 + 1.6 * b.azar[3]) / max(c.rotacion, 1e-3)
        self._gris = gris

    # ---------------------------------------------------------------- takes (engine/toma.py)
    def guardar(self):
        """The visible state as plain lists, to be recorded in a take."""
        return [[b.id, *(round(v, 5) for v in (b.x, b.y, b.w, b.h, b.vx, b.vy, b.edad, b.perdido, b.visto, b.alfa, b.conf, *b.color,
                                               b.x - b.mx, b.y - b.my)),
                 b.contorno.reshape(-1).tolist() if b.contorno is not None else None] for b in self.blobs]

    def poner(self, antes, despues, k, dt, rastro, alto):
        """Shows recorded states instead of looking for blobs: the ones before and after this moment, blended. A take is
        rendered with the very numbers and boxes that were on screen (at 4K the same picture can be cut a little
        differently, and one blob more or less changes every number after it). alto = lines contours are measured in."""
        self.t += dt
        otros, viejos = {b[0]: b for b in despues}, {b.id: b for b in self.blobs}
        self.blobs = []
        for a in antes:
            z = otros.get(a[0])
            v = [p + (q - p) * k for p, q in zip(a[1:17], z[1:17])] if z else list(a[1:17])
            b = viejos.get(a[0]) or Blob(a[0], (*v[:4], v[10], None), _azar(a[0]))
            b.x, b.y, b.w, b.h, b.vx, b.vy, b.edad, b.perdido, b.visto, b.alfa, b.conf = v[:11]
            b.color, b.mx, b.my, b.area = tuple(v[11:14]), b.x - v[14], b.y - v[15], b.w * b.h
            b.contorno = np.array(a[17], np.float32).reshape(-1, 1, 2) if a[17] else None
            b.rastro.append((self.t, b.x, b.y))
            while b.rastro[0][0] < self.t - rastro:
                b.rastro.pop(0)
            self.blobs.append(b)
        self.mascara = None
        return self.blobs

    # ---------------------------------------------------------------- a step
    def paso(self, rgb, dt, c):
        if c.modo != self._modo:
            for b in self.blobs:                              # the old ones say goodbye, they don't jump to the new rule
                b.perdido = max(b.perdido, 1e-3)
                b.vida = 0.0
            self._modo, self._gris, self._rango = c.modo, None, None
        H, W = rgb.shape[:2]
        self.t += dt
        if c.modo == "puntos":
            self._puntos(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), dt, c)
            self.mascara = None
        else:
            self._empareja(self._detecta(rgb, dt, c), dt, c)
        self._mueve(dt, c)
        for b in self.blobs:
            x0, x1 = int((b.x - b.w * 0.3) * H), int((b.x + b.w * 0.3) * H) + 1
            y0, y1 = int((b.y - b.h * 0.3) * H), int((b.y + b.h * 0.3) * H) + 1
            z = rgb[max(y0, 0):max(y1, 1), max(x0, 0):max(x1, 1)]
            if z.size:
                k = 1.0 if b.edad <= dt else min(dt * 6.0, 1.0)
                m = z[::max(z.shape[0] // 8, 1), ::max(z.shape[1] // 8, 1)].reshape(-1, 3).mean(axis=0) / 255.0
                b.color = tuple(float(o + (n - o) * k) for o, n in zip(b.color, m))
            visible = b.visto >= c.confirma and b.perdido <= c.persiste
            b.alfa = min(b.alfa + dt / 0.12, 1.0) if visible else max(b.alfa - dt / 0.18, 0.0)
            b.rastro.append((self.t, b.x, b.y))
            while b.rastro and b.rastro[0][0] < self.t - c.rastro:
                b.rastro.pop(0)
            if not c.contornos:
                b.contorno = None
        self.blobs = [b for b in self.blobs
                      if (b.perdido <= c.persiste and not (b.perdido > 0 and b.visto < c.confirma)) or b.alfa > 0.0]
        return self.blobs
