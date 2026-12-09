# Phase 13 — Clean-up and hardening

Prompt: `docs/prompts/phase-13-cleanup.md`.

## Where things moved

| Old | New |
| --- | --- |
| `jarvis/core/safety.py` | `shared/safety.py` |
| `jarvis/core/llm.py` | `backend/app/models/ollama_client.py` |
| `jarvis/core/agent.py` | `agent/jarvis_agent/core/local_agent.py` |
| `jarvis/config/settings.py` | `agent/jarvis_agent/core/settings.py` |
| `jarvis/tools/*` | `agent/jarvis_agent/tools/*` |
| `jarvis/coding/{fixer,runner}.py` | `agent/jarvis_agent/coding/{fixer,runner}.py` |
| `jarvis/voice/{stt,tts}.py` | `agent/jarvis_agent/voice/{stt,tts}.py` |
| `jarvis/memory/sqlite_memory.py` | `agent/jarvis_agent/memory/sqlite_memory.py` |
| `scratch_test_live_ollama.py` | `scripts/smoke_live_ollama.py` |
| `requirements.txt` | `pyproject.toml` |
| `jarvis/__init__.py`, `jarvis/config/__init__.py` | deleted |

## Decisions

- **Safety is fail-closed.** `shared.safety.SafetyManager` no longer prompts on the terminal. Without a
  `confirmation_hook`, anything needing confirmation is denied. The dev CLI passes a Rich prompt hook.
  It reuses `shared.constants.RiskLevel` (SAFE / CONFIRM / CONFIRM_PIN / BLOCKED).
- **The Ollama client is env-driven** and imports nothing from the hub config, so agents and the dev CLI can use
  it without hub secrets.
- **Secrets have no defaults.** The hub raises `ConfigError` before touching storage. Tests generate random
  secrets per run in `tests/conftest.py`, and CI generates them per run too.
- **CORS** comes only from `JARVIS_ALLOWED_ORIGINS`. `*` is rejected, and there are no origins by default.
- **The hub binds to `127.0.0.1` by default**, not `0.0.0.0`. Deployments set `JARVIS_HOST` to the Tailscale IP.
- **Tool registration uses side-effect imports** in `local_agent.py`. They are marked `noqa` and guarded by
  `tests/test_tools.py::test_dev_cli_registry_is_populated`.
- **Dashboard:** routes to four pages that were never written were removed, so the build passes.

## Known gaps carried forward

- `/ws/client` accepts any connection, and REST endpoints other than device registration are unauthenticated.
  Addressed by pairing and scopes in phase 14.
- `CONFIRM_PIN` has a PIN-check interface only (`backend/app/policy/pin.py`); the stub rejects every PIN,
  so CONFIRM_PIN approvals cannot pass yet. Approval resolution does not call it yet.
- `agent/` imports `backend.app.models.ollama_client`, as the prompt specified. Agents therefore ship the backend
  package. Revisit if agents should call the hub's model API instead of Ollama directly.
- Importing `agent.jarvis_agent.tools.system_tools` creates the dev-CLI SQLite DB at import time
  (`~/.jarvis` unless `JARVIS_DATA_DIR` is set). This was already the case before this phase.
