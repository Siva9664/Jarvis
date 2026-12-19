#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
for cmd in uv npm curl; do
  command -v "$cmd" >/dev/null || { echo "Missing required command: $cmd" >&2; exit 1; }
done
export OLLAMA_BASE_URL="${JARVIS_OLLAMA_URL:-${OLLAMA_BASE_URL:-http://127.0.0.1:11434}}"
export JARVIS_OLLAMA_URL="$OLLAMA_BASE_URL"
if ! curl -fsS --max-time 5 "$OLLAMA_BASE_URL/api/version" >/dev/null; then
  echo "Ollama is unavailable. Start ollama serve in another terminal." >&2
else
  echo "Ollama is reachable."
  curl -fsS --max-time 5 "$OLLAMA_BASE_URL/api/tags" | python3 -c 'import json,sys; print("Available models:", ", ".join(m["name"] for m in json.load(sys.stdin).get("models", [])) or "None; run ollama pull qwen3:4b")'
fi
uv sync --extra dev
npm --prefix dashboard ci
npm --prefix dashboard run build
if [[ "${1:-}" == "--check" ]]; then
  uv run --no-sync ruff check .
  uv run --no-sync pytest -q -rs --tb=short
  exit 0
fi
exec uv run --no-sync python -m agent.jarvis_agent.desktop "$@"
