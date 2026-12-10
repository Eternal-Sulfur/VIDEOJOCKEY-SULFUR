"""SULFUR - Projector output: borderless fullscreen window per monitor (shared GL context)."""
import glfw
import moderngl
import numpy as np
import OpenGL.GL as gl
from .comun import OUT_FS, OUT_VS


class ProyectorMixin:
    # ------------------------------------------------------------- salida a proyector
    def abrir_salida(self, monitor=None):
        self.cerrar_salida()
        glfw.window_hint(glfw.MAXIMIZED, False)
        if monitor is not None:
            mode = glfw.get_video_mode(monitor)
            x, y = glfw.get_monitor_pos(monitor)
            w, h = mode.size.width, mode.size.height
            glfw.window_hint(glfw.DECORATED, False)
            glfw.window_hint(glfw.FLOATING, True)
            win = glfw.create_window(w, h, "SULFUR output", None, self.win)
            glfw.set_window_pos(win, x, y)
        else:
            glfw.window_hint(glfw.DECORATED, True)
            glfw.window_hint(glfw.FLOATING, False)
            win = glfw.create_window(960, 540, "SULFUR output", None, self.win)
        glfw.default_window_hints()
        if not win:
            self.aviso("Could not open the output window")
            return
        glfw.make_context_current(win)
        self.octx = moderngl.create_context()
        self.oprog = self.octx.program(vertex_shader=OUT_VS, fragment_shader=OUT_FS)
        vbo = self.octx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
        self.ovao = self.octx.vertex_array(self.oprog, [(vbo, "2f", "in_pos")])
        self.oext = {}
        glfw.swap_interval(1)
        glfw.make_context_current(self.win)
        glfw.swap_interval(0)
        self.out_win = win
        self.aviso("Output open. Close it from the Output menu or with Esc in that window.")

    def cerrar_salida(self):
        if self.out_win:
            glfw.destroy_window(self.out_win)
            self.out_win = None
            glfw.make_context_current(self.win)
            glfw.swap_interval(1)

    def dibujar_salida(self):
        w = self.out_win
        if not w:
            return
        if glfw.window_should_close(w) or glfw.get_key(w, glfw.KEY_ESCAPE) == glfw.PRESS:
            self.cerrar_salida()
            return
        tex = self.graph.out_tex()
        glfw.make_context_current(w)
        fbw, fbh = glfw.get_framebuffer_size(w)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        gl.glViewport(0, 0, fbw, fbh)
        gl.glClearColor(0, 0, 0, 1)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        if tex is not None and fbw > 0 and fbh > 0:
            key = (tex.glo, tex.size, tex.dtype)
            ext = self.oext.get(key)
            if ext is None:
                if len(self.oext) > 16:
                    self.oext.clear()
                ext = self.octx.external_texture(tex.glo, tex.size, tex.components, 0, tex.dtype)
                ext.filter = (moderngl.LINEAR, moderngl.LINEAR)
                self.oext[key] = ext
            ext.use(0)
            ta, wa = tex.size[0] / tex.size[1], fbw / fbh
            esc = (1.0, 1.0) if self.out_estirar else ((ta / wa, 1.0) if ta < wa else (1.0, wa / ta))
            self.oprog["uEsc"].value = esc
            self.oprog["uTex"].value = 0
            self.octx.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
            self.ovao.render(moderngl.TRIANGLE_STRIP)
        glfw.swap_buffers(w)
        glfw.make_context_current(self.win)
