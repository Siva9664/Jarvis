# Phase 13 — Clean-up and hardening

Prompt: `docs/prompts/phase-13-cleanup.md`.

## Where things moved

| Old | New |
| --- | --- |
| `jarvis/core/safety.py` | `shared/safety.py` |
| `jarvis/core/llm.py` | `shared/llm/ollama_client.py` (first moved to `backend/app/models/`) |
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
- **The Ollama client lives in `shared/llm/`**, so `agent/` never imports `backend`.
  `tests/test_import_boundaries.py` fails if any file under `agent/` imports `backend`.
- **Secrets have no defaults.** The hub raises `ConfigError` before touching storage. Tests generate random
  secrets per run in `tests/conftest.py`, and CI generates them per run too.
- **CORS** comes only from `JARVIS_ALLOWED_ORIGINS`. `*` is rejected, and there are no origins by default.
- **The hub binds to `127.0.0.1` by default**, not `0.0.0.0`. Deployments set `JARVIS_HOST` to the Tailscale IP.
- **Tool registration uses side-effect imports** in `local_agent.py`. They are marked `noqa` and guarded by
  `tests/test_tools.py::test_dev_cli_registry_is_populated`.
- **Dashboard:** routes to four pages that were never written were removed, so the build passes.

## Follow-up (after PR #1)

- A rejected `approval.challenge` now sends the agent `{"type": "approval.rejected", "code", "reason"}`;
  dashboards still get `approval.resolved` with `approved: false`.
- Approvals store their `risk_level`; approving a CONFIRM_PIN approval needs a PIN (`pin` in the resolution body).
- `home_lock` and `home_camera` are CONFIRM_PIN operations.
- The import-boundary test is `tests/test_import_boundaries.py`.

## Known gaps carried forward

- `/ws/client` accepts any connection, and REST endpoints other than device registration are unauthenticated.
  Addressed by pairing and scopes in phase 14.
- `CONFIRM_PIN` has a PIN-check interface only (`backend/app/policy/pin.py`). Approval resolution calls it for
  CONFIRM_PIN approvals. The stub accepts only `JARVIS_DEV_PIN` (tests/dev, never set on machines) and otherwise
  rejects every PIN, so CONFIRM_PIN approvals cannot pass in production until a real verifier exists.
- Importing `agent.jarvis_agent.tools.system_tools` creates the dev-CLI SQLite DB at import time
  (`~/.jarvis` unless `JARVIS_DATA_DIR` is set). This was already the case before this phase.
