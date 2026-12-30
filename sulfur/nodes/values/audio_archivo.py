"""SULFUR - val.audio_archivo: 'Audio File In'. Plays an audio file (or the sound of a video) in sync with the
timeline and gives its energy as channels to drive anything with expressions: op('audio1')['bass'].

The whole file is analysed once when it loads (in a background thread), at 100 frames per second:
  level   overall loudness (RMS)
  bass    20-150 Hz (kick, bass line)
  mid     150-2000 Hz (voice, snare body, synths)
  treble  2-12 kHz (hats, cymbals, air)
  beat    1 on each detected kick/onset, falling to 0 in about a quarter of a second
  kick    the kick drum alone (onsets of 40-120 Hz), 1 on each hit, ~0.15 s fall
  snare   snare/claps (onsets of 150-400 Hz body + 1.5-6 kHz rattle at once), ~0.15 s fall
  hat     hi-hats and shakers (onsets of 7-16 kHz), ~0.07 s fall
Each band is normalized to the song itself (its loud parts reach about 1), then smoothed with Attack/Release.
Because the analysis is a table read at the timeline's time, an export (offline, frame by frame) reacts exactly
like the live preview, and nothing needs to be heard while exporting.

Sound output: sounddevice (PortAudio), installed by INSTALL.bat. Without it the node still gives its channels,
it only stays silent.
"""
import logging
import os
import subprocess
import threading

import numpy as np

from ...engine.core import P, register
from ._base import ValBase

SR = 44100
FPS_ANALISIS = 100
BANDAS = {"bass": (20, 150), "mid": (150, 2000), "treble": (2000, 12000),
          "_k": (40, 120), "_sc": (150, 400), "_sr": (1500, 6000), "_h": (7000, 16000)}
# drum envelopes: name -> (rise terms (band, weight; negative = that band's rise cancels it), threshold over the
# local mean, min gap s, fall s). The cancelling keeps a snare (broadband noise) from firing the kick and the hats.
GOLPES = {"kick": ((("_k", 1.0), ("_sr", -0.7)), 1.5, 0.15, 0.15),
          "snare": ((("_sc", 0.45), ("_sr", 0.55), ("_k", -0.4), ("_h", -0.6)), 1.6, 0.12, 0.15),
          "hat": ((("_h", 1.0), ("_sr", -0.8)), 1.6, 0.06, 0.07)}
FORMATOS = ["*.mp3", "*.wav", "*.flac", "*.ogg", "*.m4a", "*.aac", "*.aif", "*.aiff", "*.mp4", "*.mov", "*.mkv",
            "*.webm", "*.*"]
log = logging.getLogger("sulfur")


def _ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _decodificar(ruta):
    """Whole file -> float32 stereo at 44.1 kHz."""
    cmd = [_ffmpeg(), "-v", "error", "-i", ruta, "-vn", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"]
    banderas = 0x08000000 if os.name == "nt" else 0          # CREATE_NO_WINDOW: no console flashing on Windows
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=banderas)
    if r.returncode != 0 or not r.stdout:
        raise ValueError(r.stderr.decode("utf-8", "replace").strip()[-300:] or "could not read the audio")
    return np.frombuffer(r.stdout, "f4").reshape(-1, 2).copy()


def _analizar(estereo):
    """Raw (unsmoothed, normalized) level/bass/mid/treble and onset strength at FPS_ANALISIS."""
    mono = estereo.mean(1)
    hop = SR // FPS_ANALISIS
    N = 2048
    n = max(1, len(mono) // hop)
    pad = np.concatenate([np.zeros(N // 2, "f4"), mono, np.zeros(N, "f4")])
    ventana = np.hanning(N).astype("f4")
    freqs = np.fft.rfftfreq(N, 1.0 / SR)
    idx = {k: (freqs >= a) & (freqs < b) for k, (a, b) in BANDAS.items()}
    out = {k: np.zeros(n, "f4") for k in ["level"] + list(BANDAS)}
    for i0 in range(0, n, 2000):                        # in chunks, to keep memory low on long songs
        i1 = min(n, i0 + 2000)
        pos = np.arange(i0, i1) * hop
        marcos = np.lib.stride_tricks.sliding_window_view(pad, N)[pos] * ventana
        pot = np.abs(np.fft.rfft(marcos, axis=1)) ** 2
        for k, m in idx.items():
            out[k][i0:i1] = np.sqrt(pot[:, m].mean(1))
        out["level"][i0:i1] = np.sqrt((marcos ** 2).mean(1))
    for k in out:                                       # loud parts of this song reach ~1
        ref = float(np.percentile(out[k], 97)) or 1.0
        out[k] = np.clip(out[k] / ref, 0.0, 1.5).astype("f4")
    # onsets: the rise of the bass and of the whole level over their recent average
    b = out["bass"] * 0.7 + out["level"] * 0.3
    sube = np.maximum(0.0, np.diff(b, prepend=b[:1]))
    ref = float(np.percentile(sube, 99)) or 1.0
    out["onset"] = np.clip(sube / ref, 0.0, 2.0).astype("f4")
    # one onset curve per drum: the rise of its bands (log-compressed, so quiet hats count too)
    sube = {}
    for b in BANDAS:
        if b.startswith("_"):
            x = np.log1p(out[b] * 10.0)
            r = np.maximum(0.0, np.diff(x, prepend=x[:1]))
            sube[b] = r / (float(np.percentile(r, 99)) or 1.0)
    for nombre, (bandas, _, _, _) in GOLPES.items():
        o = np.zeros(n, "f4")
        for b, peso in bandas:
            o += peso * sube[b]
        o = np.maximum(o, 0.0)
        ref = float(np.percentile(o, 99)) or 1.0
        out["o_" + nombre] = np.clip(o / ref, 0.0, 2.0).astype("f4")
    for b in BANDAS:
        if b.startswith("_"):
            del out[b]
    return out


def _suavizar(x, ataque, caida):
    """Asymmetric one-pole follower (fast up, slow down), at FPS_ANALISIS."""
    dt = 1.0 / FPS_ANALISIS
    ka = 1.0 if ataque <= 1e-4 else 1.0 - np.exp(-dt / ataque)
    kc = 1.0 if caida <= 1e-4 else 1.0 - np.exp(-dt / caida)
    y = np.empty_like(x)
    v = 0.0
    for i, s in enumerate(x.tolist()):
        v += (s - v) * (ka if s > v else kc)
        y[i] = v
    return y


def _beats(onset, umbral, hueco=0.18, caida_s=0.08):
    """Beat envelope: 1 on each onset above the threshold (at most one every `hueco` s), then it decays."""
    n = len(onset)
    env = np.zeros(n, "f4")
    media = np.convolve(onset, np.ones(50) / 50.0, mode="same")
    ultimo = -10_000
    v = 0.0
    caida = np.exp(-1.0 / FPS_ANALISIS / caida_s)
    for i in range(n):
        if onset[i] > umbral * (media[i] + 0.15) and i - ultimo > hueco * FPS_ANALISIS:
            v = 1.0
            ultimo = i
        else:
            v *= caida
        env[i] = v
    return env


@register
class AudioArchivo(ValBase):
    TYPE, LABEL = "val.audio_archivo", "Audio File In"
    BASE = "audio"
    ORDER = 345
    HELP = ("Plays an audio file (or a video's sound) in sync with the timeline and gives level, bass, mid, "
            "treble, beat and the drums (kick, snare, hat) as channels, e.g. op('audio1')['bass'] in any parameter. Space pauses it with the "
            "rest; an export reacts to the music exactly like the preview (it is analysed ahead of time).")
    NAMES = ["level", "bass", "mid", "treble", "beat", "kick", "snare", "hat"]
    PARAMS = [
        P("archivo", "file", "", "File", filetypes=FORMATOS),
        P("sonar", "bool", True, "Play Sound", help="Hear it while you work (never while exporting)."),
        P("volumen", "float", 1.0, "Volume", 0, 2),
        P("inicio", "float", 0.0, "Start At (s)", -600, 3600,
          help="Timeline second where the song starts (negative = it is already playing at 0)."),
        P("desde", "float", 0.0, "Song Start (s)", 0, 3600,
          help="Second of the song that plays at Start At: skip the intro and start where you want."),
        P("bucle", "bool", True, "Loop"),
        P("ganancia", "float", 1.0, "Gain", 0, 10, help="Multiplies level, bass, mid and treble."),
        P("ataque", "float", 0.02, "Attack (s)", 0, 2, help="How fast a channel rises."),
        P("caida", "float", 0.18, "Release (s)", 0, 5, help="How slowly it falls back."),
        P("umbral_beat", "float", 1.6, "Beat Threshold", 0.5, 5, help="Higher = only the strongest hits."),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self._ruta = None
        self._datos = None           # stereo float32
        self._crudo = None           # raw analysis
        self._tabla = None           # smoothed channels (5, n)
        self._clave_tabla = None
        self._hilo = None
        self._cargando = False
        self.aviso = ""
        self._stream = None
        self._cursor = 0
        self._objetivo = 0
        self._sonando = False
        self._vol = 1.0

    # ---------------------------------------------------------------- loading (background)
    def _cargar(self, ruta):
        try:
            datos = _decodificar(ruta)
            crudo = _analizar(datos)
            if ruta == self._ruta:
                self._datos, self._crudo, self._clave_tabla = datos, crudo, None
                self.aviso = ""
        except Exception as e:
            if ruta == self._ruta:
                self._datos = self._crudo = None
                self.aviso = f"can't read the audio: {e}"
        finally:
            self._cargando = False

    def _resolver(self, ruta):
        if ruta and not os.path.isabs(ruta) and not os.path.exists(ruta):
            raiz = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
            if os.path.exists(os.path.join(raiz, ruta)):
                return os.path.join(raiz, ruta)
        return ruta

    def esperar_carga(self, segundos=60.0):
        """Tests and exports: block until the file is analysed."""
        h = self._hilo
        if h is not None:
            h.join(segundos)

    def _tabla_lista(self):
        clave = (float(self.p("ataque")), float(self.p("caida")), float(self.p("umbral_beat")))
        if self._crudo is None:
            return None
        if clave != self._clave_tabla:
            c = self._crudo
            filas = [_suavizar(c[k], clave[0], clave[1]) for k in ("level", "bass", "mid", "treble")]
            filas.append(_beats(c["onset"], clave[2]))
            for nombre, (_, umbral, hueco, caida) in GOLPES.items():     # the Beat Threshold scales them too
                filas.append(_beats(c["o_" + nombre], umbral * clave[2] / 1.6, hueco, caida))
            self._tabla = np.array(filas, "f4")
            self._clave_tabla = clave
        return self._tabla

    # ---------------------------------------------------------------- sound output
    def _callback(self, salida, frames, tiempo, estado):
        d = self._datos
        if d is None or not self._sonando:
            salida.fill(0)
            return
        if abs(self._cursor - self._objetivo) > SR * 0.12:   # seek, loop or drift: jump to the timeline
            self._cursor = self._objetivo
        c = self._cursor
        n = len(d)
        bucle = bool(self.vals.get("bucle", True))
        trozo = np.zeros((frames, 2), "f4")
        a = c
        escrito = 0
        while escrito < frames:
            if a < 0:
                paso = min(frames - escrito, -a)
                a += paso
                escrito += paso
                continue
            if a >= n:
                if not bucle or n == 0:
                    break
                a %= n
            paso = min(frames - escrito, n - a)
            trozo[escrito:escrito + paso] = d[a:a + paso]
            escrito += paso
            a += paso
        salida[:] = trozo * self._vol
        self._cursor = c + frames
        self._objetivo += frames                        # until the next cook says where the timeline is

    def _abrir_salida(self):
        if self._stream is not None:
            return
        try:
            import sounddevice as sd
            self._stream = sd.OutputStream(samplerate=SR, channels=2, dtype="float32", callback=self._callback,
                                           blocksize=512, latency="low")
            self._stream.start()
        except Exception as e:
            self._stream = False                        # don't retry every frame
            self.aviso = ("no sound output (run INSTALL.bat to add 'sounddevice'); the channels still work"
                          if isinstance(e, (ImportError, OSError)) else f"no sound output: {e}")
            log.warning("Audio File In: %s", e)

    # ---------------------------------------------------------------- cook
    def cook(self):
        g = self.graph
        ruta = self._resolver(str(self.p("archivo") or ""))
        if ruta != self._ruta:
            self._ruta = ruta
            self._datos = self._crudo = self._tabla = None
            if ruta:
                self._cargando = True
                self.aviso = "analysing the audio..."
                self._hilo = threading.Thread(target=self._cargar, args=(ruta,), daemon=True)
                self._hilo.start()
        if self.aviso.startswith("can't read"):
            self.error = self.aviso
        tabla = self._tabla_lista()
        if tabla is None:
            self.ch = [0.0] * len(self.NAMES)
            self._sonando = False
            return
        n = tabla.shape[1]
        dur = len(self._datos) / SR if self._datos is not None else n / FPS_ANALISIS
        t = float(g.t) - float(self.p("inicio"))
        if t >= 0:
            t += float(self.p("desde"))
        if self.p("bucle") and dur > 0:
            t %= dur
        x = t * FPS_ANALISIS
        if x < 0 or x > n - 1:
            vals = np.zeros(len(self.NAMES), "f4")
        else:
            i = int(x)
            f = x - i
            j = min(i + 1, n - 1)
            vals = tabla[:, i] * (1 - f) + tabla[:, j] * f
        gan = float(self.p("ganancia"))
        self.ch = [float(v) * gan for v in vals[:4]] + [float(v) for v in vals[4:]]
        # sound: follow the timeline, silent while paused or exporting
        quiere = bool(self.p("sonar")) and g.playing and not g.offline and self._datos is not None
        if quiere:
            self._abrir_salida()
        self._vol = float(self.p("volumen"))
        self._objetivo = int(t * SR)
        self._sonando = quiere

    def pista(self, t0, dur, sr=SR):
        """The exact sound this node plays from timeline second t0 for dur seconds (stereo float32, sr Hz), so an
        export carries the song in sync with the picture (same Start At, Song Start, Loop and Volume)."""
        n = max(0, int(round(dur * sr)))
        out = np.zeros((n, 2), "f4")
        d = self._datos
        if d is None or n == 0 or len(d) == 0:
            return out
        t = t0 + np.arange(n) / sr - float(self.p("inicio"))
        idx = np.floor((t + float(self.p("desde"))) * SR).astype(np.int64)
        idx[t < 0] = -1                                 # before Start At: silence
        if self.p("bucle"):
            idx = np.where(idx >= 0, idx % len(d), idx)
        ok = (idx >= 0) & (idx < len(d))
        out[ok] = d[idx[ok]] * float(self.p("volumen"))
        return out

    def texto_info(self):
        return self.aviso

    def release(self):
        self._sonando = False
        s = self._stream
        self._stream = None
        if s:
            try:
                s.stop()
                s.close()
            except Exception:
                pass
