"""SULFUR - Offline frame-exact export through ffmpeg."""
import os, queue, subprocess, sys, threading, time
from imgui_bundle import imgui
from .comun import CONV_SRC, FORMATOS, ImVec2, RESOLUCIONES


def escribir_imagen(tex, ruta):
    """Guarda una textura (la salida de un nodo) a su resolución completa, como el "Save Image" de TD.
    .png 8-bit (con alfa si la imagen tiene transparencia), .tif/.tiff 16-bit, .jpg/.jpeg calidad 95.
    Devuelve la ruta escrita (con .png agregado si no tenía extensión)."""
    import numpy as np
    import cv2
    base, ext = os.path.splitext(ruta)
    ext = ext.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        ruta, ext = ruta + ".png", ".png"
    w, h = tex.size
    tipo = {"f1": np.uint8, "f2": np.float16, "f4": np.float32}[tex.dtype]
    a = np.frombuffer(tex.read(), dtype=tipo).reshape(h, w, tex.components)
    a = a.astype(np.float32) / (255.0 if tex.dtype == "f1" else 1.0)
    if a.shape[2] < 4:
        a = np.concatenate([a, np.ones((h, w, 4 - a.shape[2]), np.float32)], axis=2)
    a = a[::-1]                                         # en GL la fila 0 es la de abajo
    alfa = np.clip(a[..., 3:4], 0.0, 1.0)
    rgb = np.where(alfa > 1e-5, a[..., :3] / np.maximum(alfa, 1e-5), 0.0)   # las texturas son premultiplicadas
    img = np.clip(np.concatenate([rgb, alfa], axis=2), 0.0, 1.0)[..., [2, 1, 0, 3]]   # RGBA -> BGRA (OpenCV)
    con_alfa = ext != ".jpg" and ext != ".jpeg" and float(alfa.min()) < 0.999
    if not con_alfa:
        img = img[..., :3]
    if ext in (".tif", ".tiff"):
        datos, params = (img * 65535.0 + 0.5).astype(np.uint16), []
    elif ext in (".jpg", ".jpeg"):
        datos, params = (img * 255.0 + 0.5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95]
    else:
        datos, params = (img * 255.0 + 0.5).astype(np.uint8), []
    ok, buf = cv2.imencode(ext, datos, params)
    if not ok:
        raise RuntimeError("could not encode the image")
    buf.tofile(ruta)                                    # tofile: funciona con tildes en la ruta (Windows)
    return ruta


def _ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


SIN_VENTANA = 0x08000000 if sys.platform == "win32" else 0        # no console window
_rapido = None


def formato_rapido():
    """The quickest good H.264 encoder that really works here (same tuple as FORMATOS): the NVIDIA, Intel or AMD chip,
    else x264 with a fast preset. Tried once with a real 4K-sized frame, since a listed encoder may have no driver."""
    global _rapido
    if _rapido is None:
        fin = ["-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        for nombre, args in (
                ("NVIDIA", ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "17", "-b:v", "0"]),
                ("Intel", ["-c:v", "h264_qsv", "-preset", "medium", "-global_quality", "17"]),
                ("AMD", ["-c:v", "h264_amf", "-quality", "balanced", "-rc", "cqp", "-qp_i", "17", "-qp_p", "19"])):
            fin_n = ["-pix_fmt", "nv12", "-movflags", "+faststart"] if nombre != "NVIDIA" else fin
            try:
                r = subprocess.run([_ffmpeg(), "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                                    "color=c=gray:s=2160x3840:r=30", "-frames:v", "3"] + args + fin_n + ["-f", "null", "-"],
                                   capture_output=True, timeout=25, creationflags=SIN_VENTANA)
                if r.returncode == 0:
                    _rapido = (f"MP4 H.264, fast ({nombre})", ".mp4", args + fin_n, False)
                    break
            except Exception:
                pass
        if _rapido is None:
            _rapido = ("MP4 H.264, fast", ".mp4", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16"] + fin, False)
    return _rapido


class Exportacion:
    def __init__(self, app, ruta, fmt_i, dur, fps, res, reiniciar, nodo=None, audio=True, toma=None, suave=0.1):
        """nodo: what is recorded: an Out, or a Movie File Out (its input); None = the Out on the screen. audio: mux the sound of
        every Audio File In of the project into the file (exactly what the timeline plays during the export).
        fmt_i: position in FORMATOS, or a tuple like its items. toma: a take (engine/toma.py) to perform again: it is
        rendered on its own copy of the project, so the open one is not touched."""
        self.app, self.ruta, self.nodo = app, ruta, nodo
        self.fmt = fmt_i if isinstance(fmt_i, tuple) else FORMATOS[fmt_i]
        self.total = max(1, int(round(dur * fps)))
        self.i, self.fps, self.res = 0, fps, res
        self.rep = None
        if toma is not None:
            from ..engine.toma import Reproductor
            self.rep = Reproductor(app.gpu, toma, res, fps, suave)
            g = self.g = self.rep.g
            self.t_primero = toma.t_ini + toma.pre
        else:
            g = self.g = app.graph
            self.prev = (g.res, g.fps, g.t, g.playing)
            g.set_res(*res)
            g.fps = fps
            if reiniciar:
                g.t = 0.0
            g.offline = True
            self.t_primero = float(g.t)
        self.audio = audio
        self.t_audio = self.t_primero + 1.0 / fps          # frame 0 shows the timeline after one advance()
        self.audio_aviso = ""
        ctx = app.ctx
        self.tex = ctx.texture(res, 4, dtype="f1")
        self.fbo = ctx.framebuffer([self.tex])
        exe = _ffmpeg()
        nombre, ext, args, alfa = self.fmt
        self.alfa = alfa
        out = ruta
        if ext == ".png":
            base = os.path.splitext(ruta)[0]
            out = base + "_%05d.png"
        elif not ruta.lower().endswith(ext):
            out = os.path.splitext(ruta)[0] + ext
        self.salida = out
        cmd = [exe, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
               "-s", f"{res[0]}x{res[1]}", "-r", str(fps), "-i", "-"] + args + [out]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=SIN_VENTANA)
        self.error = None
        self.t0 = time.time()
        # frames go to ffmpeg from a thread: the next one is drawn while this one is being compressed
        self._cola = queue.Queue(maxsize=3)
        self._roto = False
        self._hilo = threading.Thread(target=self._escribe, daemon=True)
        self._hilo.start()

    def _escribe(self):
        while True:
            b = self._cola.get()
            if b is None:
                return
            if self._roto:
                continue                      # keep emptying the queue so the main thread never waits forever
            try:
                self.proc.stdin.write(b)
            except Exception:
                self._roto = True

    def progreso(self):
        """(done 0..1, text) for the status bar, warm-up included."""
        pre = self.rep.previos if self.rep is not None else 0
        hechos = self.rep.k if self.rep is not None else self.i
        seg = time.time() - self.t0
        resta = f"  {int(seg / hechos * (pre + self.total - hechos)) + 1} s left" if hechos > 5 else ""
        return hechos / (pre + self.total), (f"{self.i}/{self.total}" if self.i or not pre else "warming up") + resta

    def fuente(self):
        """The image being exported. Looked up by id every frame: a take plays on its own copy of the project, where
        a node can appear or go away halfway."""
        n = self.g.nodes.get(self.nodo.id) if self.nodo is not None else None
        if n is None:
            return self.g.out_tex()
        return self.g.tex_de(n) if n.TYPE == "top.salida" else n.input_tex(0)

    def paso(self, presupuesto=0.05):
        g = self.g
        t_end = time.time() + presupuesto
        while self.rep is not None and self.rep.k < self.rep.previos:       # the take's count-in: not in the video
            self.rep.paso()
            if time.time() >= t_end:
                return False
        while self.i < self.total and time.time() < t_end:
            if self.rep is not None:
                self.rep.paso()
            else:
                g.advance()
                g.cook_all()
            src = self.fuente()
            gpu = self.app.gpu
            gpu.run(gpu.program(CONV_SRC), self.fbo, [src or gpu.black], {"uAlfa": int(self.alfa)})
            if self._roto:
                self.error = self._stderr() or "ffmpeg closed"
                self.terminar(cancelar=True)
                return True
            self._cola.put(self.fbo.read(components=4))
            self.i += 1
        if self.i >= self.total:
            self.terminar()
            return True
        return False

    def _stderr(self):
        try:
            return self.proc.stderr.read().decode(errors="ignore")[-800:]
        except Exception:
            return ""

    def terminar(self, cancelar=False):
        if cancelar:
            self._roto = True
            try:
                self.proc.kill()              # don't wait for the frames still in line
            except Exception:
                pass
        self._cola.put(None)
        self._hilo.join(120.0)
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        rc = self.proc.wait()
        if cancelar and self.fmt[1] != ".png":
            try:
                os.remove(self.salida)        # half a video can't be opened
            except OSError:
                pass
        if rc != 0 and not cancelar and not self.error:
            self.error = self._stderr() or f"ffmpeg exited with code {rc}"
        if rc == 0 and not cancelar and not self.error and self.audio:
            try:
                self._mezclar_audio()
            except Exception as ex:
                self.error = f"The video is saved, but adding the song failed:\n{ex}"
        g = self.g
        if self.rep is not None:
            self.rep.cerrar()
            self.app.graph._last_real = None
        else:
            res, fps, t, playing = self.prev
            g.offline = False
            g.set_res(*res)
            g.fps = fps
            g.t = t
            g._last_real = None
        self.app.gpu.idle()
        self.fbo.release()
        self.tex.release()

    def _pista(self):
        """The project's sound during the export: every Audio File In mixed (None if there is none)."""
        import numpy as np
        nodos = [n for n in self.g.nodes.values()
                 if n.TYPE == "val.audio_archivo" and str(n.vals.get("archivo") or "")]
        if not nodos:
            return None, 44100
        sr = 44100
        mezcla = None
        for n in nodos:
            n.esperar_carga(120.0)
            if getattr(n, "_datos", None) is None:
                continue
            p = n.pista(self.t_audio, self.total / self.fps, sr)
            mezcla = p if mezcla is None else mezcla + p
        if mezcla is None:
            return None, sr
        return np.clip(mezcla, -1.0, 1.0), sr

    def _mezclar_audio(self):
        """Adds the song to the finished video (the video stream is copied, not re-encoded)."""
        import wave
        pista, sr = self._pista()
        if pista is None:
            return
        datos = (pista * 32767.0).astype("<i2").tobytes()
        ext = os.path.splitext(self.salida)[1].lower()
        if ext == ".png":                                # an image sequence: the song goes next to it
            wav = self.salida.split("_%05d")[0] + ".wav"
        else:
            wav = os.path.splitext(self.salida)[0] + "_audio_tmp.wav"
        with wave.open(wav, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(datos)
        if ext == ".png":
            self.audio_aviso = f"song saved next to the frames: {os.path.basename(wav)}"
            return
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            exe = "ffmpeg"
        codec = ["-c:a", "aac", "-b:a", "320k"] if ext == ".mp4" else ["-c:a", "pcm_s16le"]
        tmp = os.path.splitext(self.salida)[0] + "_con_audio_tmp" + ext
        cmd = [exe, "-y", "-hide_banner", "-loglevel", "error", "-i", self.salida, "-i", wav, "-map", "0:v:0",
               "-map", "1:a:0", "-c:v", "copy"] + codec + ["-shortest"]
        if ext == ".mp4":
            cmd += ["-movflags", "+faststart"]
        flags = 0x08000000 if sys.platform == "win32" else 0
        r = subprocess.run(cmd + [tmp], capture_output=True, creationflags=flags)
        try:
            if r.returncode != 0:
                raise RuntimeError((r.stderr or b"").decode(errors="ignore")[-400:] or "ffmpeg failed")
            os.replace(tmp, self.salida)
            self.audio_aviso = "with the song"
        finally:
            for f in (wav, tmp):
                if os.path.exists(f):
                    try:
                        os.remove(f)
                    except OSError:
                        pass


class ExportarMixin:
    def revisar_pedidos(self):
        """Render buttons of Movie File Out nodes (graph.pedido_export) and their messages (graph.mensaje)."""
        g = self.graph
        p = getattr(g, "pedido_export", None)
        if p is not None and self.export is None:
            g.pedido_export = None
            try:
                self.export = Exportacion(self, p["ruta"], p["fmt_i"], p["dur"], p["fps"], p["res"],
                                          p["reiniciar"], nodo=p["nodo"])
            except Exception as ex:
                self.export_msg = f"Could not start the render:\n{ex}"
        msg = getattr(g, "mensaje", None)
        if msg:
            self.export_msg = msg
            g.mensaje = None

    def guardar_imagen(self, n=None):
        """Save image...: pide dónde guardar y escribe la salida del nodo (o del visor si n es None)."""
        tex = self.graph.tex_de(n) if n is not None else self.tex_visor()
        if tex is None:
            self.aviso("Nothing to save: this node has no image yet")
            return
        nombre = n.name if n is not None else self.nombre_visor()
        ruta = self.dialogo_guardar("Save image", f"{nombre}.png",
                                    ["PNG", "*.png", "TIFF 16-bit", "*.tif *.tiff", "JPEG", "*.jpg *.jpeg"])
        if not ruta:
            return
        try:
            ruta = escribir_imagen(tex, ruta)
            self.aviso(f"Saved {os.path.basename(ruta)}  {tex.size[0]}x{tex.size[1]}")
        except Exception as ex:
            self.aviso(f"Could not save the image: {ex}")

    # ------------------------------------------------------------- exportar
    def abrir_exportar(self, n=None):
        """The Export window, for an Out (None = the one on the screen)."""
        n = n or self.graph.out_pantalla()
        self.exp_cfg["out"] = n.id if n is not None else None
        self._abrir_export = True

    def ventana_exportar(self):
        if getattr(self, "_abrir_export", False):
            imgui.open_popup("Export video")
            self._abrir_export = False
        imgui.set_next_window_size(ImVec2(520 * self.scale, 0))
        if imgui.begin_popup_modal("Export video", None, imgui.WindowFlags_.always_auto_resize)[0]:
            c = self.exp_cfg
            g = self.graph
            imgui.text_wrapped("Renders frame by frame (no dropped frames) at the resolution you choose, "
                               "even if your PC cannot reach that fps live.")
            imgui.separator()
            outs = g.outs()
            elegido = next((n for n in outs if n.id == c.get("out")), g.out_pantalla())
            if elegido is not None:
                vivo = g.out_pantalla()
                _, i = imgui.combo("Out", outs.index(elegido), [n.name + ("  (on the screen)" if n is vivo else "") for n in outs])
                elegido = outs[i]
                c["out"] = elegido.id
            _, c["dur"] = imgui.input_float("Duration (s)", c["dur"], 1, 10, "%.1f")
            c["dur"] = max(0.1, c["dur"])
            fps_ops = ["24", "25", "30", "60"]
            _, c["fps_i"] = imgui.combo("Frames per second", c["fps_i"], fps_ops)
            res_ops = [f"Project ({g.res[0]}x{g.res[1]})"] + [f"{w}x{h}" for w, h in RESOLUCIONES]
            _, c["res_i"] = imgui.combo("Resolution", c["res_i"], res_ops)
            _, c["fmt_i"] = imgui.combo("Format", c["fmt_i"], [f[0] for f in FORMATOS])
            imgui.set_next_item_width(380 * self.scale)
            _, c["ruta"] = imgui.input_text("##ruta", c["ruta"])
            imgui.same_line()
            if imgui.button("Browse..."):
                ext = FORMATOS[c["fmt_i"]][1]
                r = self.dialogo_guardar("Export to", "sulfur_export" + ext, ["Video", "*" + ext])
                if r:
                    c["ruta"] = r
            _, c["reiniciar"] = imgui.checkbox("Start from second 0", c["reiniciar"])
            canciones = [n.name for n in g.nodes.values()
                         if n.TYPE == "val.audio_archivo" and str(n.vals.get("archivo") or "")]
            if canciones:
                _, c["audio"] = imgui.checkbox(f"Include the song ({', '.join(canciones)})", c.get("audio", True))
            res = tuple(g.res) if c["res_i"] == 0 else RESOLUCIONES[c["res_i"] - 1]
            fps = int(fps_ops[c["fps_i"]])
            imgui.text_disabled(f"{int(c['dur'] * fps)} frames at {res[0]}x{res[1]}")
            imgui.separator()
            if imgui.button("Export", ImVec2(140 * self.scale, 0)):
                try:
                    os.makedirs(os.path.dirname(os.path.abspath(c["ruta"])), exist_ok=True)
                    self.export = Exportacion(self, c["ruta"], c["fmt_i"], c["dur"], fps, res, c["reiniciar"],
                                              nodo=elegido, audio=c.get("audio", True))
                    self.aviso("Exporting...")
                except Exception as ex:
                    self.export_msg = f"Could not start the export:\n{ex}"
                imgui.close_current_popup()
            imgui.same_line()
            if imgui.button("Cancel", ImVec2(140 * self.scale, 0)):
                imgui.close_current_popup()
            imgui.end_popup()
