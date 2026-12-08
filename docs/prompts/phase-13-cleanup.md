# PHASE 13 — Clean-up and hardening
Read CLAUDE.md and the whole repo first.

## Tasks
1. Merge the old single-machine package `jarvis/` into `agent/` and `backend/`:
   - `jarvis/core/safety.py` → `shared/safety.py` (used by both brain and agents)
   - `jarvis/core/llm.py` → `backend/app/models/` (Ollama client)
   - `jarvis/tools`, `jarvis/coding`, `jarvis/voice`, `jarvis/memory` → matching places in `agent/jarvis_agent/`
   - keep `main.py` working as a dev CLI that imports from the new locations; delete `jarvis/` when nothing uses it
2. One `pyproject.toml` (Python 3.11+): packages backend, agent, shared; extras [voice], [gui], [browser], [dev].
   Replace `requirements.txt`.
3. Secrets: `backend/app/core/config.py` must refuse to start if `JARVIS_CLUSTER_SECRET` or `JARVIS_JWT_SECRET`
   is missing or shorter than 32 chars. Remove every default secret string from the repo, tests included
   (tests use a fixture that sets env vars).
4. CORS: allow only origins from env `JARVIS_ALLOWED_ORIGINS` (comma-separated). No "*" with credentials.
5. Add ruff config; fix all lint errors.
6. GitHub Actions (`.github/workflows/ci.yml`): ruff, pytest, `npm ci && npm run build` in `dashboard/`.
7. Exclude `android/` from CI for now (it will be replaced in phase 18). Add a note in `android/README.md`.
8. Write `README.md`: what JARVIS is, architecture summary, local dev setup (brain, agent, dashboard), env vars.
9. Delete `scratch_test_live_ollama.py` or move it to `scripts/` with a clear name.

## Done when
- `pytest` and `ruff check .` pass locally and in CI
- `grep -rn "jarvis-super-secure\|jwt-secret-key" .` returns nothing
- the brain starts with env vars set and refuses to start without them

## Finish
Report: files moved/deleted, how to run each part, test results, anything you could not finish.
