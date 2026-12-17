"""Keeps the SULFUR shortcuts (Windows) showing the current logo.

Windows caches shortcut icons by path, so after the logo changes the shortcut keeps the old picture.
To avoid that, the icon is copied to %APPDATA%/SULFUR/iconos/sulfur_<hash>.ico (a new name every time
the logo changes) and the shortcuts are rewritten to point there. It only does work when the logo
changed (a stamp file remembers the last one) and runs in the background with no window.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import threading

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ICO = os.path.join(RAIZ, "sulfur", "assets", "sulfur.ico")
PS1 = os.path.join(RAIZ, "herramientas", "crear_acceso.ps1")


def _appdata():
    d = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~/.config"), "SULFUR")
    os.makedirs(d, exist_ok=True)
    return d


def actualizar_accesos(forzar=False):
    if sys.platform != "win32" or not os.path.exists(ICO) or not os.path.exists(PS1):
        return
    try:
        with open(ICO, "rb") as f:
            h = hashlib.sha1(f.read()).hexdigest()[:10]
        sello = os.path.join(_appdata(), "acceso_icono.txt")
        previo = open(sello, encoding="utf-8").read().strip() if os.path.exists(sello) else ""
        if previo == h and not forzar:
            return
        carpeta = os.path.join(_appdata(), "iconos")
        os.makedirs(carpeta, exist_ok=True)
        destino = os.path.join(carpeta, f"sulfur_{h}.ico")
        if not os.path.exists(destino):
            shutil.copyfile(ICO, destino)
    except Exception:
        return

    def trabajo():
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", PS1,
                                RAIZ, "-Icono", destino, "-SoloExistentes"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60,
                               creationflags=0x08000000)      # CREATE_NO_WINDOW
            if r.returncode == 0:
                with open(sello, "w", encoding="utf-8") as f:
                    f.write(h)
                for viejo in os.listdir(carpeta):            # los íconos anteriores ya no se usan
                    if viejo != os.path.basename(destino):
                        try:
                            os.remove(os.path.join(carpeta, viejo))
                        except OSError:
                            pass
        except Exception:
            pass

    threading.Thread(target=trabajo, daemon=True).start()
