# JARVIS — project context

JARVIS is one installable app that unifies all of a user's devices and home devices under a personal AI agent.
A Hub (FastAPI Central Brain, `backend/`) runs on one always-on GPU machine. Other devices run agents (`agent/`).
UI = React dashboard (`dashboard/`), later wrapped in Tauri 2 for desktop + Android.

## Real deployment
- Owner + phone: Chennai. Machine A: Bangalore. Machine B: Coimbatore. Nobody is at the machines.
- Everything runs over Tailscale. Design for drop-outs, power cuts, high latency. Never assume LAN.

## Hero demo (north star)
Phone: "Hey Jarvis, en app-a build panni APK anuppu, apram light-a off pannu."
→ Whisper on Hub GPU → planner → build on GPU PC (1 phone approval) → live logs → APK to phone
→ Home Assistant light off → Tamil voice reply.

## Rules
- Never hard-code secrets. Config comes from env (`/etc/jarvis/jarvis.env` on machines).
- Every action passes scopes + risk levels (SAFE / CONFIRM / CONFIRM_PIN / BLOCKED) and the audit log.
- Reuse `shared/protocols.py` and `shared/constants.py` for all wire formats.
- Tests for every new module; keep the suite green; run ruff.
- Commits: `feat(phase-<N>): <what>`. One phase at a time; stop and report at the end of a phase.
- Phase plans go in `docs/phases/phase-<N>.md`.
- Phase prompts live in `docs/prompts/`.
- No Claude co-author lines in commits and no 'Generated with Claude Code' line in PR descriptions.
