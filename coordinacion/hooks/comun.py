"""Shared bits of the coordination hooks. Standard library only (they run in any Python)."""
import json
import os
import urllib.error
import urllib.parse
import urllib.request

URL = os.environ.get("SULFUR_COORD_URL", "").rstrip("/")
TOKEN = os.environ.get("SULFUR_COORD_TOKEN", "")
ACTIVO = bool(URL and TOKEN)  # without both variables the hooks do nothing
ESPERA = 4  # seconds; a slow server must not freeze the session


def pedir(camino, **params):
    """GET to the coordination server. Returns (status, body text). Raises on network errors."""
    url = f"{URL}{camino}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {TOKEN}"})
    try:
        with urllib.request.urlopen(req, timeout=ESPERA) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def leer_json(texto):
    try:
        return json.loads(texto)
    except ValueError:
        return {}
