"""Hook for PreToolUse on Edit/Write/MultiEdit/NotebookEdit: blocks editing a file that another
person has claimed on the coordination server. Exit code 2 = blocked (the reason goes to Claude on
stderr). If the server cannot be reached, it lets the edit through: it must never stop work.
"""
import json
import os
import sys

from comun import ACTIVO, leer_json, pedir


def ruta_del_repo(ruta, raiz):
    """Repo-relative path with forward slashes, or None if the file is outside the repo."""
    if not ruta:
        return None
    absoluta = os.path.normcase(os.path.realpath(ruta if os.path.isabs(ruta) else os.path.join(raiz, ruta)))
    raiz = os.path.normcase(os.path.realpath(raiz))
    try:
        rel = os.path.relpath(absoluta, raiz)
    except ValueError:  # another drive on Windows
        return None
    if rel.startswith(".."):
        return None
    return rel.replace("\\", "/")


def main():
    if not ACTIVO:
        return 0
    try:
        datos = json.load(sys.stdin)
    except ValueError:
        return 0
    entrada = datos.get("tool_input") or {}
    raiz = os.environ.get("CLAUDE_PROJECT_DIR") or datos.get("cwd") or os.getcwd()
    rel = ruta_del_repo(entrada.get("file_path") or entrada.get("notebook_path"), raiz)
    if not rel:
        return 0
    try:
        estado, texto = pedir("/api/verificar", ruta=rel)
    except Exception:
        return 0
    r = leer_json(texto) if estado == 200 else {}
    if r.get("bloqueado"):
        print(f"Blocked by SULFUR coordination: {r['usuario']} has claimed {r['ruta']} "
              f"(\"{r.get('motivo') or 'no reason given'}\", until {r['expira']}). "
              f"Do not edit {rel} now. Tell the user, and coordinate with {r['usuario']} "
              "(proponer_funcion / GitHub issue) or work on something else.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
