#!/usr/bin/env bash
# Runs a coordination hook with the first Python it finds (the project's .venv first).
# Claude Code runs hooks with bash (Git Bash on Windows). Usage: correr.sh <novedades|verificar> [args]
# If there is no Python, the hook does nothing: it must never stop anyone from working.
raiz="${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
script="$raiz/coordinacion/hooks/$1.py"
shift
for py in "$raiz/.venv/Scripts/python.exe" "$raiz/.venv/bin/python"; do
  if [ -x "$py" ]; then exec "$py" "$script" "$@"; fi
done
for py in python3 python; do
  if command -v "$py" >/dev/null 2>&1 && "$py" -c "" >/dev/null 2>&1; then exec "$py" "$script" "$@"; fi
done
if command -v py >/dev/null 2>&1; then exec py -3 "$script" "$@"; fi
exit 0
