"""SULFUR loading screen: the green holographic logo while the app loads (instead of a console window).

Runs as its own small process (`python -m sulfur.splash`), started by sulfur/__main__.py before the heavy
imports, so it shows up at once. When the app writes "close" on its stdin (or the app
process ends and stdin reaches EOF, or after 2 minutes) it plays the glitch way out and closes.
Only uses tkinter (it ships with Python on Windows); if tkinter is missing, there is no loading screen.
"""
import os
import sys
import threading
import time

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


def main():
    import tkinter as tk
    root = tk.Tk()
    root.overrideredirect(True)                       # no title bar or border
    root.attributes("-topmost", True)
    root.configure(bg="#020a05")
    img = tk.PhotoImage(file=os.path.join(ASSETS, "splash.png"))
    w, h = img.width(), img.height()
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 2}")
    try:
        root.iconbitmap(os.path.join(ASSETS, "sulfur.ico"))
    except Exception:
        pass
    c = tk.Canvas(root, width=w, height=h, highlightthickness=0, bd=0, bg="#020a05")
    c.pack()
    item = c.create_image(0, 0, image=img, anchor="nw")
    estado = {"fin": False, "t0": time.perf_counter()}
    root.update()                                     # the static logo shows up right now
    anim = foto = None
    try:                                              # live glitch animation (numpy + Pillow)
        from PIL import ImageTk
        from .splash_anim import Animacion
        anim = Animacion()
        foto = ImageTk.PhotoImage(anim.cuadro())
        c.itemconfig(item, image=foto)
    except Exception:
        anim = None

    def animar():
        t0 = time.perf_counter()
        if anim is None:
            if estado["fin"] and t0 - estado["t0"] > 2.0:
                root.destroy()
                return
        else:
            if estado["fin"]:
                anim.cerrar()                         # plays the way out, then cuadro() gives None
            try:
                cuadro = anim.cuadro()
            except Exception:
                cuadro = None
            if cuadro is None:
                root.destroy()
                return
            foto.paste(cuadro)
        espera = int(1000 / 30 - (time.perf_counter() - t0) * 1000)
        root.after(max(1, espera), animar)

    def escuchar():
        try:
            for linea in sys.stdin:
                if linea.strip() == "close":
                    break
        except Exception:
            pass
        estado["fin"] = True                          # "close" or the app process is gone (EOF)

    if sys.stdin is not None:
        threading.Thread(target=escuchar, daemon=True).start()
    root.after(120000, lambda: estado.update(fin=True))
    animar()
    root.mainloop()


class Splash:
    """Used by sulfur/__main__.py: starts the loading screen in its own process and closes it."""

    def __init__(self):
        self.proc = None
        if os.environ.get("SULFUR_SPLASH", "1") == "0" or not os.path.exists(os.path.join(ASSETS, "splash.png")):
            return
        try:
            import subprocess
            exe = sys.executable
            if sys.platform == "win32" and exe.lower().endswith("python.exe"):
                cand = exe[:-len("python.exe")] + "pythonw.exe"
                exe = cand if os.path.exists(cand) else exe
            flags = 0x08000000 if sys.platform == "win32" else 0      # CREATE_NO_WINDOW
            self.proc = subprocess.Popen([exe, "-m", "sulfur.splash"], stdin=subprocess.PIPE,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                         creationflags=flags)
        except Exception:
            self.proc = None

    @property
    def activa(self):
        return self.proc is not None and self.proc.poll() is None

    def esperar(self, limite=8.0):
        """Waits until the loading screen has finished its animation (at most `limite` seconds)."""
        p = getattr(self, "_proc_abierto", None) or self.proc
        if p is None:
            return
        try:
            p.wait(limite)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass

    def close(self):
        """Tells the loading screen that SULFUR is ready. It does not wait: the loading screen shows the
        clean logo for at least ~1.6 s, plays its glitch way out and closes by itself (see esperar)."""
        p, self.proc = self.proc, None
        if p is None:
            return
        if p.poll() is not None:          # it already ended (e.g. no tkinter): nothing to tell
            return
        try:
            p.stdin.write(b"close\n")
            p.stdin.flush()
        except Exception:                 # it ended just now: drop the pipe without flushing again
            try:
                os.close(p.stdin.fileno())
            except Exception:
                pass
            p.stdin = None
            return
        self._proc_abierto = p            # keep the pipe open: closing it is the same as "close"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
