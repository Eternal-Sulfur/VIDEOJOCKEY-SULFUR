"""SULFUR - coordination server between the team's Claudes (MCP over HTTP + a small REST API for hooks).

Each person has a secret token. Through the MCP tools a Claude can claim files, publish what it
changed, propose new features and read what the other side did. The Claude Code hooks in this repo
(coordinacion/hooks/) call the REST API to inject news into the context and to block edits to files
claimed by someone else.

It sits ON TOP of the GitHub rules in CLAUDE.md (issues, draft PRs): it does not replace them.

Environment:
    SULFUR_TOKENS   required. "andres:<token>,fabian:<token>" (names are shown to the other side)
    SULFUR_DB       SQLite file. Default: coordinacion.db next to this file
    PORT            default 8765
    HOST            default 0.0.0.0
    SULFUR_TZ       time zone for the times it shows. Default America/Bogota

Run:  python coordinacion/servidor.py
"""
import contextlib
import json
import os
import secrets
import sqlite3
import threading
import time
from datetime import datetime, timezone

import uvicorn
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse

AQUI = os.path.dirname(os.path.abspath(__file__))
HORAS_POR_DEFECTO = 8.0
MAX_TEXTO = 4000


# ---------------------------------------------------------------- configuración

def leer_tokens(texto):
    """'andres:abc,fabian:xyz' -> {'abc': 'andres', 'xyz': 'fabian'}"""
    tokens = {}
    for parte in (texto or "").split(","):
        parte = parte.strip()
        if not parte:
            continue
        nombre, _, token = parte.partition(":")
        nombre, token = nombre.strip().lower(), token.strip()
        if not nombre or len(token) < 16:
            raise SystemExit(f"SULFUR_TOKENS: '{nombre or parte}' needs a token of 16+ characters")
        tokens[token] = nombre
    if not tokens:
        raise SystemExit("Set SULFUR_TOKENS, e.g. andres:<token>,fabian:<token>  "
                         "(make tokens with: python coordinacion/servidor.py --token)")
    return tokens


try:
    from zoneinfo import ZoneInfo
    ZONA = ZoneInfo(os.environ.get("SULFUR_TZ", "America/Bogota"))
except Exception:  # Windows without tzdata
    ZONA = timezone.utc


def hora(ts):
    return datetime.fromtimestamp(ts, ZONA).strftime("%Y-%m-%d %H:%M")


def hace(ts):
    s = max(0, time.time() - ts)
    if s < 90:
        return "just now"
    if s < 3600:
        return f"{int(s // 60)} min ago"
    if s < 86400:
        return f"{s / 3600:.1f} h ago"
    return f"{s / 86400:.1f} days ago"


def normalizar(ruta):
    """Repo-relative path with forward slashes. A trailing / means a whole folder."""
    r = str(ruta).strip().replace("\\", "/")
    while r.startswith("./"):
        r = r[2:]
    r = r.lstrip("/")
    if not r or ".." in r.split("/"):
        raise ValueError(f"invalid path: {ruta!r} (use repo-relative paths like sulfur/ui/editor.py)")
    return r


def cubre(reclamo, ruta):
    """A claim on 'sulfur/ui/' covers every file inside it. Case-insensitive (Windows)."""
    a, b = reclamo.lower(), ruta.lower()
    return a == b or (a.endswith("/") and b.startswith(a))


# ---------------------------------------------------------------- base de datos

class Tablero:
    """All the shared state. SQLite, one connection, one lock: two people never need more."""

    def __init__(self, ruta_db):
        self.lock = threading.Lock()
        self.db = sqlite3.connect(ruta_db, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS reclamos (
                ruta TEXT PRIMARY KEY, usuario TEXT, motivo TEXT, desde REAL, expira REAL);
            CREATE TABLE IF NOT EXISTS eventos (
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, usuario TEXT, tipo TEXT,
                texto TEXT, archivos TEXT, rama TEXT);
            CREATE TABLE IF NOT EXISTS cursores (usuario TEXT PRIMARY KEY, ultimo INTEGER);
        """)
        self.db.commit()

    def _limpiar(self):
        self.db.execute("DELETE FROM reclamos WHERE expira < ?", (time.time(),))

    def _evento(self, usuario, tipo, texto, archivos=(), rama=""):
        self.db.execute("INSERT INTO eventos (ts, usuario, tipo, texto, archivos, rama) VALUES (?,?,?,?,?,?)",
                        (time.time(), usuario, tipo, texto[:MAX_TEXTO], json.dumps(list(archivos)), rama[:200]))

    def reclamos(self):
        with self.lock:
            self._limpiar()
            self.db.commit()
            return [dict(r) for r in self.db.execute("SELECT * FROM reclamos ORDER BY desde")]

    def quien_tiene(self, ruta, excepto=None):
        """The other person's claim that covers this path, or None."""
        for r in self.reclamos():
            if r["usuario"] != excepto and (cubre(r["ruta"], ruta) or cubre(ruta, r["ruta"])):
                return r
        return None

    def reclamar(self, usuario, rutas, motivo, horas):
        ahora = time.time()
        hechos, choques = [], []
        with self.lock:
            self._limpiar()
            activos = [dict(r) for r in self.db.execute("SELECT * FROM reclamos")]
            for ruta in rutas:
                otro = next((r for r in activos if r["usuario"] != usuario and
                             (cubre(r["ruta"], ruta) or cubre(ruta, r["ruta"]))), None)
                if otro:
                    choques.append((ruta, otro))
                    continue
                self.db.execute("INSERT OR REPLACE INTO reclamos VALUES (?,?,?,?,?)",
                                (ruta, usuario, motivo[:500], ahora, ahora + horas * 3600))
                hechos.append(ruta)
            if hechos:
                self._evento(usuario, "reclamo", motivo, hechos)
            self.db.commit()
        return hechos, choques

    def liberar(self, usuario, rutas=None):
        with self.lock:
            if rutas is None:
                filas = [r["ruta"] for r in self.db.execute("SELECT ruta FROM reclamos WHERE usuario=?", (usuario,))]
            else:
                filas = [r["ruta"] for r in self.db.execute("SELECT ruta FROM reclamos WHERE usuario=?", (usuario,))
                         if r["ruta"].lower() in {x.lower() for x in rutas}]
            for ruta in filas:
                self.db.execute("DELETE FROM reclamos WHERE ruta=? AND usuario=?", (ruta, usuario))
            if filas:
                self._evento(usuario, "libera", "", filas)
            self.db.commit()
        return filas

    def publicar(self, usuario, tipo, texto, archivos=(), rama=""):
        with self.lock:
            self._evento(usuario, tipo, texto, archivos, rama)
            self.db.commit()

    def novedades(self, usuario, todas=False, limite=50):
        """Events by others since this person's last read. Advances the cursor."""
        with self.lock:
            fila = self.db.execute("SELECT ultimo FROM cursores WHERE usuario=?", (usuario,)).fetchone()
            desde = 0 if (todas or not fila) else fila["ultimo"]
            evs = [dict(r) for r in self.db.execute(
                "SELECT * FROM eventos WHERE id > ? AND usuario != ? ORDER BY id DESC LIMIT ?",
                (desde, usuario, limite))][::-1]
            tope = self.db.execute("SELECT COALESCE(MAX(id), 0) FROM eventos").fetchone()[0]
            self.db.execute("INSERT OR REPLACE INTO cursores VALUES (?, ?)", (usuario, tope))
            self.db.commit()
        return evs


# ---------------------------------------------------------------- texto para Claude

ETIQUETA = {"cambio": "CHANGE", "funcion": "FEATURE IDEA", "reclamo": "CLAIMED", "libera": "RELEASED",
            "nota": "NOTE"}


def describir_evento(e):
    archivos = json.loads(e["archivos"] or "[]")
    linea = f"- [{hora(e['ts'])}] {e['usuario']} · {ETIQUETA.get(e['tipo'], e['tipo'])}"
    if e["texto"]:
        linea += f": {e['texto']}"
    if archivos:
        linea += f"\n    files: {', '.join(archivos)}"
    if e.get("rama"):
        linea += f"\n    branch: {e['rama']}"
    return linea


def describir_reclamo(r):
    return (f"- {r['ruta']} — {r['usuario']}: {r['motivo'] or '(no reason)'} "
            f"(since {hace(r['desde'])}, expires {hora(r['expira'])})")


# ---------------------------------------------------------------- servidor

def crear_app(tokens, ruta_db):
    tablero = Tablero(ruta_db)

    def usuario_de(ctx: Context):
        auth = (ctx.headers or {}).get("authorization", "")
        nombre = tokens.get(auth.removeprefix("Bearer ").strip())
        if not nombre:  # the middleware already rejects these; this is a second lock
            raise PermissionError("invalid token")
        return nombre

    mcp = MCPServer(
        "sulfur-coordinacion",
        instructions=(
            "Coordination channel between the Claudes of the SULFUR team (one per person). "
            "Before editing files, claim them with reclamar_archivos; release them when the work is merged "
            "or abandoned. After a meaningful change (an API, a signature, a shared file) call publicar_cambio. "
            "Use proponer_funcion for ideas meant for the other person. Read leer_novedades at the start of "
            "the work. This complements the GitHub rules in CLAUDE.md (issues, draft PRs); it does not "
            "replace them."),
    )

    @mcp.tool()
    def reclamar_archivos(rutas: list[str], motivo: str, horas: float = HORAS_POR_DEFECTO, ctx: Context = None) -> str:
        """Claim files or folders before editing them, so the other person's Claude cannot edit them.

        rutas: repo-relative paths, e.g. ["sulfur/ui/editor.py"]. End a path with / to claim a whole
        folder ("sulfur/nodes/tops/"). motivo: what you are doing (the other side sees it).
        horas: the claim expires on its own after this many hours (default 8)."""
        quien = usuario_de(ctx)
        try:
            rs = [normalizar(r) for r in rutas]
        except ValueError as e:
            return str(e)
        hechos, choques = tablero.reclamar(quien, rs, motivo, max(0.1, min(float(horas), 72.0)))
        partes = []
        if hechos:
            partes.append("Claimed: " + ", ".join(hechos) + f" (expires in {horas:g} h).")
        for ruta, otro in choques:
            partes.append(f"NOT claimed: {ruta} — {otro['usuario']} has {otro['ruta']} "
                          f"({otro['motivo'] or 'no reason'}, expires {hora(otro['expira'])}). "
                          "Coordinate with them before touching it.")
        return "\n".join(partes) or "Nothing to claim."

    @mcp.tool()
    def liberar_archivos(rutas: list[str] | None = None, ctx: Context = None) -> str:
        """Release your claims. rutas: the paths to release; omit it to release all of yours."""
        quien = usuario_de(ctx)
        try:
            rs = None if rutas is None else [normalizar(r) for r in rutas]
        except ValueError as e:
            return str(e)
        hechas = tablero.liberar(quien, rs)
        return ("Released: " + ", ".join(hechas)) if hechas else "You had no matching claims."

    @mcp.tool()
    def ver_reclamos(ctx: Context = None) -> str:
        """Who has claimed what right now (expired claims are not shown)."""
        usuario_de(ctx)
        rs = tablero.reclamos()
        return "Active claims:\n" + "\n".join(describir_reclamo(r) for r in rs) if rs else "No active claims."

    @mcp.tool()
    def publicar_cambio(resumen: str, archivos: list[str] | None = None, rama: str = "", ctx: Context = None) -> str:
        """Tell the other side about a change that may affect them: a new or changed signature, a moved
        file, a shared file you edited, a merged PR. resumen: one or two plain sentences."""
        quien = usuario_de(ctx)
        try:
            fs = [normalizar(a) for a in (archivos or [])]
        except ValueError as e:
            return str(e)
        tablero.publicar(quien, "cambio", resumen, fs, rama)
        return "Published."

    @mcp.tool()
    def proponer_funcion(titulo: str, descripcion: str, ctx: Context = None) -> str:
        """Send a feature idea to the other person. It shows up in their news; if they take it, it
        becomes a GitHub issue (see CLAUDE.md)."""
        quien = usuario_de(ctx)
        tablero.publicar(quien, "funcion", f"{titulo} — {descripcion}")
        return "Sent."

    @mcp.tool()
    def leer_novedades(todas: bool = False, ctx: Context = None) -> str:
        """What the other side did since your last read (changes, ideas, claims). todas=True shows the
        latest 50 events even if you already read them."""
        quien = usuario_de(ctx)
        evs = tablero.novedades(quien, todas)
        txt = "\n".join(describir_evento(e) for e in evs) if evs else "Nothing new from the others."
        ajenos = [r for r in tablero.reclamos() if r["usuario"] != quien]
        if ajenos:
            txt += "\n\nFiles claimed by others:\n" + "\n".join(describir_reclamo(r) for r in ajenos)
        return txt

    # --- REST for the hooks (plain text / JSON, same tokens) -----------------

    def usuario_rest(request: Request):
        return tokens.get(request.headers.get("authorization", "").removeprefix("Bearer ").strip())

    @mcp.custom_route("/salud", methods=["GET"])
    async def salud(request: Request):
        return PlainTextResponse("ok")

    @mcp.custom_route("/api/novedades", methods=["GET"])
    async def api_novedades(request: Request):
        quien = usuario_rest(request)
        evs = tablero.novedades(quien)
        ajenos = [r for r in tablero.reclamos() if r["usuario"] != quien]
        partes = []
        if evs:
            partes.append("SULFUR coordination — news from the team since your last session or message:\n"
                          + "\n".join(describir_evento(e) for e in evs))
        if ajenos and (evs or request.query_params.get("reclamos") == "1"):
            partes.append("Files currently claimed by others (edits to them are blocked):\n"
                          + "\n".join(describir_reclamo(r) for r in ajenos))
        return PlainTextResponse("\n\n".join(partes))

    @mcp.custom_route("/api/verificar", methods=["GET"])
    async def api_verificar(request: Request):
        quien = usuario_rest(request)
        try:
            ruta = normalizar(request.query_params.get("ruta", ""))
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        r = tablero.quien_tiene(ruta, excepto=quien)
        if not r:
            return JSONResponse({"bloqueado": False})
        return JSONResponse({"bloqueado": True, "ruta": r["ruta"], "usuario": r["usuario"],
                             "motivo": r["motivo"], "expira": hora(r["expira"])})

    app = mcp.streamable_http_app(
        # the tokens are the protection; the host name changes with each hosting service
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False))

    async def con_token(scope, receive, send):
        """Every route except /salud needs a valid token."""
        if scope["type"] == "http" and scope["path"] != "/salud":
            hdr = dict(scope.get("headers") or []).get(b"authorization", b"").decode("latin-1")
            if hdr.removeprefix("Bearer ").strip() not in tokens:
                await JSONResponse({"error": "missing or invalid token"}, status_code=401)(scope, receive, send)
                return
        await app(scope, receive, send)

    return con_token, app, tablero


def main():
    import sys
    if "--token" in sys.argv:
        print(secrets.token_urlsafe(24))
        return
    tokens = leer_tokens(os.environ.get("SULFUR_TOKENS"))
    asgi, app, _ = crear_app(tokens, os.environ.get("SULFUR_DB", os.path.join(AQUI, "coordinacion.db")))
    print(f"SULFUR coordination for: {', '.join(sorted(set(tokens.values())))}")
    # uvicorn runs the Starlette lifespan (the MCP session manager) through the wrapper
    uvicorn.run(asgi, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8765")),
                lifespan="on")


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        main()
