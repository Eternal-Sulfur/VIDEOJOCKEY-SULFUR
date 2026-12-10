"""SULFUR - Offline frame-exact export through ffmpeg."""
import os, subprocess, sys, time
from imgui_bundle import imgui
from .comun import CONV_SRC, FORMATOS, ImVec2, RESOLUCIONES


class Exportacion:
    def __init__(self, app, ruta, fmt_i, dur, fps, res, reiniciar):
        self.app, self.ruta, self.fmt = app, ruta, FORMATOS[fmt_i]
        self.total = max(1, int(round(dur * fps)))
        self.i, self.fps, self.res = 0, fps, res
        g = app.graph
        self.prev = (g.res, g.fps, g.t, g.playing)
        g.set_res(*res)
        g.fps = fps
        if reiniciar:
            g.t = 0.0
        g.offline = True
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
            src = g.out_tex()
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
        g = self.app.graph
        res, fps, t, playing = self.prev
        g.offline = False
        g.set_res(*res)
        g.fps = fps
        g.t = t
        g._last_real = None
        self.fbo.release()
        self.tex.release()


class ExportarMixin:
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
            res = tuple(g.res) if c["res_i"] == 0 else RESOLUCIONES[c["res_i"] - 1]
            fps = int(fps_ops[c["fps_i"]])
            imgui.text_disabled(f"{int(c['dur'] * fps)} frames at {res[0]}x{res[1]}")
            imgui.separator()
            if imgui.button("Export", ImVec2(140 * self.scale, 0)):
                try:
                    os.makedirs(os.path.dirname(os.path.abspath(c["ruta"])), exist_ok=True)
                    self.export = Exportacion(self, c["ruta"], c["fmt_i"], c["dur"], fps, res, c["reiniciar"])
                    self.aviso("Exporting...")
                except Exception as ex:
                    self.export_msg = f"Could not start the export:\n{ex}"
                imgui.close_current_popup()
            imgui.same_line()
            if imgui.button("Cancel", ImVec2(140 * self.scale, 0)):
                imgui.close_current_popup()
            imgui.end_popup()
