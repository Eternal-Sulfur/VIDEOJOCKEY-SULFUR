"""Hook for SessionStart and UserPromptSubmit: prints the team's news, which Claude Code adds to the
context. Prints nothing when there is nothing new. Never blocks: always exits 0.

    correr.sh novedades --inicio    (SessionStart: also lists who has claimed what)
    correr.sh novedades             (UserPromptSubmit: only what is new)
"""
import sys

from comun import ACTIVO, pedir


def main():
    if not ACTIVO:
        return
    inicio = "--inicio" in sys.argv
    try:
        estado, texto = pedir("/api/novedades", **({"reclamos": "1"} if inicio else {}))
    except Exception as e:  # server down, no internet...
        if inicio:
            print(f"SULFUR coordination server is unreachable ({type(e).__name__}); "
                  "claims by others are not being checked in this session.")
        return
    if estado == 401:
        if inicio:
            print("SULFUR coordination: SULFUR_COORD_TOKEN was rejected by the server.")
        return
    if estado == 200 and texto.strip():
        print(texto.strip())


if __name__ == "__main__":
    main()
    sys.exit(0)
