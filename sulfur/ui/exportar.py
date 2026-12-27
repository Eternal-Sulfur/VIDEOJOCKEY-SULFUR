"""SULFUR - Offline frame-exact export through ffmpeg."""
import os, subprocess, sys, time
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


class Exportacion:
    def __init__(self, app, ruta, fmt_i, dur, fps, res, reiniciar, nodo=None, audio=True):
        """nodo: a Movie File Out node; its input is recorded instead of the Out node. audio: mux the sound of
        every Audio File In of the project into the file (exactly what the timeline plays during the export)."""
        self.app, self.ruta, self.fmt, self.nodo = app, ruta, FORMATOS[fmt_i], nodo
        self.total = max(1, int(round(dur * fps)))
        self.i, self.fps, self.res = 0, fps, res
        g = app.graph
        self.prev = (g.res, g.fps, g.t, g.playing)
        g.set_res(*res)
        g.fps = fps
        if reiniciar:
            g.t = 0.0
        g.offline = True
        self.audio = audio
        self.t_audio = float(g.t) + 1.0 / fps          # frame 0 shows the timeline after one advance()
        self.audio_aviso = ""
        ctx = app.ctx
        self.tex = ctx.texture(res, 4, dtype="f1")
        self.fbo = ctx.framebuffer([self.tex])
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            exe = "ffmpeg"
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
        flags = 0x08000000 if sys.platform == "win32" else 0  # sin ventana de consola
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags)
        self.error = None
        self.t0 = time.time()

    def paso(self, presupuesto=0.05):
        g = self.app.graph
        t_end = time.time() + presupuesto
        while self.i < self.total and time.time() < t_end:
            g.advance()
            g.cook_all()
            src = self.nodo.input_tex(0) if self.nodo is not None else g.out_tex()
            gpu = self.app.gpu
            gpu.run(gpu.program(CONV_SRC), self.fbo, [src or gpu.black], {"uAlfa": int(self.alfa)})
            try:
                self.proc.stdin.write(self.fbo.read(components=4))
            except Exception:
                self.error = self._stderr() or "ffmpeg closed"
                return True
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
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        rc = self.proc.wait()
        if rc != 0 and not cancelar and not self.error:
            self.error = self._stderr() or f"ffmpeg exited with code {rc}"
        if rc == 0 and not cancelar and not self.error and self.audio:
            try:
                self._mezclar_audio()
            except Exception as ex:
                self.error = f"The video is saved, but adding the song failed:\n{ex}"
        g = self.app.graph
        res, fps, t, playing = self.prev
        g.offline = False
        g.set_res(*res)
        g.fps = fps
        g.t = t
        g._last_real = None
        self.fbo.release()
        self.tex.release()


    def _pista(self):
        """The project's sound during the export: every Audio File In mixed (None if there is none)."""
        import numpy as np
        nodos = [n for n in self.app.graph.nodes.values()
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
                                              audio=c.get("audio", True))
                    self.aviso("Exporting...")
                except Exception as ex:
                    self.export_msg = f"Could not start the export:\n{ex}"
                imgui.close_current_popup()
            imgui.same_line()
            if imgui.button("Cancel", ImVec2(140 * self.scale, 0)):
                imgui.close_current_popup()
            imgui.end_popup()
