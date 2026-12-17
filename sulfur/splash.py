"""SULFUR loading screen: the green holographic logo while the app loads (instead of a console window).

Runs as its own small process (`python -m sulfur.splash`), started by sulfur/__main__.py before the heavy
imports, so it shows up at once. It closes when the app writes "close" on its stdin, when the app process
ends (stdin reaches EOF) or after 2 minutes. Only uses tkinter (it ships with Python on Windows); if
tkinter is missing, there is simply no loading screen.
"""
import os
import sys
import threading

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
    c.create_image(0, 0, image=img, anchor="nw")
    # thin loading bar: a green segment that sweeps along the bottom
    y = h - 34
    c.create_rectangle(120, y, w - 120, y + 3, fill="#0b2a16", outline="")
    barra = c.create_rectangle(120, y, 120, y + 3, fill="#3cff8c", outline="")
    estado = {"x": 0.0, "fin": False}

    def animar():
        if estado["fin"]:
            root.destroy()
            return
        estado["x"] = (estado["x"] + 0.012) % 1.3
        a = 120 + (w - 240) * max(0.0, estado["x"] - 0.3)
        b = 120 + (w - 240) * min(1.0, estado["x"])
        c.coords(barra, a, y, max(a, b), y + 3)
        root.after(16, animar)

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

    def close(self):
        p, self.proc = self.proc, None
        if p is None:
            return
        try:
            p.stdin.write(b"close\n")
            p.stdin.close()
        except Exception:
            pass
        try:
            p.wait(2)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
