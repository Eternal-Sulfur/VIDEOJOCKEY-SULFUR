"""SULFUR - Projector output: borderless fullscreen window per monitor (shared GL context)."""
import glfw
import moderngl
import numpy as np
import OpenGL.GL as gl
from imgui_bundle import imgui
from .comun import ImVec2, ImVec4, OUT_FS, OUT_VS


class ProyectorMixin:
    # ------------------------------------------------------------- which Out is on the screen
    def poner_en_pantalla(self, n):
        """Puts an Out on the screen. With the projector open it changes at once, without closing the window."""
        g = self.graph
        if g.out_pantalla() is not n or g.out_vivo is None:
            g.out_vivo = n.id
            g.dirty = True
        self.aviso(f"{n.name} is on the screen" if self.out_win else
                   f"{n.name} will go to the screen (open it in Output, or with F11)")

    def monitores(self):
        """[(monitor, "1: name (1920x1080)")]"""
        r = []
        for i, m in enumerate(glfw.get_monitors() or []):
            modo, nm = glfw.get_video_mode(m), glfw.get_monitor_name(m)
            nm = nm.decode(errors="ignore") if isinstance(nm, bytes) else str(nm)
            r.append((m, f"{i + 1}: {nm} ({modo.size.width}x{modo.size.height})"))
        return r

    def selector_pantalla(self):
        """Status bar: the Out on the screen, to switch while playing. Only with two or more."""
        g = self.graph
        outs, vivo = g.outs(), g.out_pantalla()
        if len(outs) < 2:
            return
        imgui.text_disabled("Screen:")
        imgui.same_line(0, 4 * self.scale)
        imgui.set_next_item_width(110 * self.scale)
        if imgui.begin_combo("##out_vivo", vivo.name):
            for n in outs:
                if imgui.selectable(f"{n.name}##v{n.id}", n is vivo)[0]:
                    self.poner_en_pantalla(n)
            imgui.end_combo()
        if imgui.is_item_hovered():
            imgui.set_tooltip("The Out the audience sees. Changing it switches the projector at once.")
        imgui.same_line()

    def panel_out(self, n):
        """An Out's buttons in the right panel: put it on the screen, open it full screen, export it."""
        g, s = self.graph, self.scale
        if g.out_pantalla() is n:
            imgui.text_colored(ImVec4(0.3, 0.9, 1.0, 1), "ON THE SCREEN" if self.out_win else "CHOSEN FOR THE SCREEN")
        elif imgui.button("Put on the screen", ImVec2(-1, 0)):
            self.poner_en_pantalla(n)
        imgui.spacing()
        for m, txt in self.monitores():
            if imgui.button(f"Full screen on {txt}", ImVec2(-1, 0)):
                self.poner_en_pantalla(n)
                self.abrir_salida(m)
        if self.out_win:
            if imgui.button("Close the screen (Esc / F11)", ImVec2(-1, 0)):
                self.cerrar_salida()
        elif imgui.button("Floating window", ImVec2(-1, 0)):
            self.poner_en_pantalla(n)
            self.abrir_salida(None)
        imgui.spacing()
        libre = self.export is None and self.grab is None
        imgui.begin_disabled(not libre)
        ancho = (imgui.get_content_region_avail().x - 8 * s) * 0.5
        if imgui.button("Export this Out...", ImVec2(ancho, 0)):
            self.abrir_exportar(n)
        imgui.same_line()
        if imgui.button("Take of this Out...", ImVec2(ancho, 0)):
            self.abrir_toma("grabar", n)
        imgui.end_disabled()
        imgui.separator()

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
