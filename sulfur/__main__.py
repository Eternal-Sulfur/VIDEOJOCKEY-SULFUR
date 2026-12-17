"""SULFUR launcher:  python -m sulfur [project.sulfur]

On Windows it is started with pythonw (no console window): first the loading screen with the logo
(sulfur/splash.py), then the heavy imports and the app. If something fails it shows a message box
with the error and the path of the log, since there is no console to read it from.
"""
import sys, os, logging, traceback


def appdata():
    base = os.environ.get("APPDATA") or os.path.expanduser("~/.config")
    d = os.path.join(base, "SULFUR")
    os.makedirs(d, exist_ok=True)
    return d


def aviso_error(texto):
    """Message box (there is no console with pythonw)."""
    try:
        import tkinter as tk
        from tkinter import messagebox
        r = tk.Tk()
        r.withdraw()
        messagebox.showerror("SULFUR", texto)
        r.destroy()
    except Exception:
        pass


def main():
    from .splash import Splash
    splash = Splash()                     # starts at once, before the heavy imports
    logf = os.path.join(appdata(), "sulfur.log")
    handlers = [logging.FileHandler(logf, encoding="utf-8")]
    if sys.stdout is not None:            # pythonw has no console: sys.stdout is None
        handlers.append(logging.StreamHandler(sys.stdout))
    else:
        sys.stdout = sys.stderr = open(os.path.join(appdata(), "salida.txt"), "w", encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers)
    log = logging.getLogger("sulfur")
    log.info("SULFUR starting (log at %s)", logf)
    if sys.platform == "win32":
        try:                              # the taskbar shows SULFUR's icon, not Python's
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("EternalSulfur.SULFUR")
        except Exception:
            pass
    try:
        from .app import App
        app = App(sys.argv[1] if len(sys.argv) > 1 else None, visible=not splash.activa)
        splash.close()                    # SULFUR is ready: the loading screen plays its way out...
        splash.esperar()                  # ...and the window shows up when the old TV switches off
        app.mostrar()
        if sys.platform == "win32":
            from .acceso import actualizar_accesos
            actualizar_accesos()          # shortcuts with the current logo (in the background)
        app.run()
    except Exception:
        splash.close()
        log.error("Fatal error:\n%s", traceback.format_exc())
        aviso_error("SULFUR closed with an error:\n\n" + traceback.format_exc(limit=3)[-1500:] +
                    f"\n\nThe full log is in:\n{logf}")
        raise


if __name__ == "__main__":
    main()
