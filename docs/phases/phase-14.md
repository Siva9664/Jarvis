# Phase 14 — Multi-city network, auth, pairing, unattended operation

Prompt: `docs/prompts/phase-14-network-pairing.md`. Phase 14 is delivered in milestones. **Milestone 1
(this branch) is secure single-owner access to the dashboard and the hub.** The owner narrowed the scope
to this on 2026-12-09.

## Milestone 1 — owner access (done on `feat/phase-14-owner-auth`)

### Starting point (verified against `main` @ 9249bcf)

- `/ws/client` accepted any connection and sent a full snapshot (devices, tasks, approvals) at once.
- Every REST route except agent registration was anonymous: device list, tasks, cancel, approval
  decisions, memory, chat, model switching.
- The dashboard called an absolute `http://localhost:8000` and ignored its own Vite proxy.
- Agents sent their JWT as `?token=` on `/ws/agent`, so uvicorn's access log recorded it.
- A `users` table existed but nothing used it. `core/auth.py` only handled device JWTs.

### Design

| Concern | Decision |
| --- | --- |
| Account | One owner (row `id=1` in `users`), set with `python -m backend.app.owner_cli set-password`. Password is read from the TTY or stdin, never from argv. |
| Password storage | `hashlib.scrypt` (n=2^15, r=8, p=1, 16-byte salt). No new dependency. |
| Session | Random 256-bit value in the `jarvis_session` cookie: `HttpOnly`, `SameSite=Strict`, `Secure` (`JARVIS_COOKIE_SECURE=0` only for plain-HTTP dev). The DB (`owner_sessions`) stores its SHA-256, its expiry and when it was revoked. TTL is `JARVIS_SESSION_TTL_HOURS` (12). |
| CSRF | Per-session token returned by login and session lookup, sent as `X-CSRF-Token` on every state change and kept in JS memory only. Any `Origin` sent on a state change, and on login, must be allowed. |
| Brute force | Sliding window: 5 failures per client and 30 in total per 15 min, then 429 with `Retry-After`. |
| Operator routes | `require_owner` dependency on the devices (all except `/register`), tasks, approvals, memory, chat and models routers, plus `/auth/session` and `/auth/logout`. Bearer tokens are ignored, so a device JWT can never act as an operator. |
| Dashboard socket | Origin must be allowed and the session valid **before** `accept()`, otherwise 403. Each socket is tied to its session. Logout closes the session's sockets at once. A 5 s watchdog, plus a check before every broadcast, closes sockets whose session expired or was revoked (code 4401). |
| Agent socket | JWT in `Authorization: Bearer`. URL tokens are refused. |
| Docs | `/docs` and `/openapi.json` are off unless `JARVIS_ENABLE_DOCS=1`. |
| Phone | The hub serves `dashboard/dist` itself (`JARVIS_DASHBOARD_DIR`), so page and API share one origin. It stays on 127.0.0.1 and `tailscale serve` provides tailnet-only HTTPS with a `*.ts.net` certificate. |
| Dashboard | `AuthGate` checks `/auth/session`. Signed-out users see `Login` at whatever URL they opened, so the intended page is restored after sign-in. A 401 or a 4401 close returns to sign-in and unmounts the app, which clears private state. Reconnects back off up to 30 s, run only while the session is valid, and stop for good once it ends. |

### Files

- Hub: `backend/app/core/owner_auth.py` (new), `backend/app/api/auth.py` (new), `backend/app/owner_cli.py`
  (new), `backend/app/api/{devices,tasks,approvals,memory,chat,models,ws}.py`, `backend/app/router/registry.py`,
  `backend/app/main.py`, `backend/app/core/config.py`, `backend/app/db/database.py`.
- Agent: `agent/jarvis_agent/core/client.py` (header token, re-register when the handshake is refused).
- Dashboard: `src/auth/AuthGate.tsx` (new), `src/pages/Login.tsx` (new), `src/services/api.ts`,
  `src/hooks/useJarvisStore.ts`, `src/App.tsx`, `vite.config.ts`.
- Tests: `tests/test_owner_auth.py` (new), `tests/conftest.py`, `tests/test_central_brain.py`, `tests/test_ws_policy.py`.
- Docs and scripts: `README.md`, this file, `scripts/smoke_dashboard_login.py`.

### Tests

`tests/test_owner_auth.py`:
- A route walker: every route outside the allow-list answers 401 when anonymous.
- Docs hidden; health public.
- Cookie flags.
- Hash-only storage.
- Invalid logins, rate limit, foreign-origin login.
- No secrets in logs.
- CSRF: missing, forged, cross-session and foreign origin.
- Logout plus cookie replay.
- Expiry.
- Password reset revokes sessions.
- Owner CLI.
- WebSocket: no session, bad or missing origin, agent token as cookie or bearer, logout closes the socket (4401), expiry closes the socket.
- Agent/operator separation both ways.
- An end-to-end flow on a real uvicorn server: the agent registers and connects, the operator sees the device online, gets the approval challenge live and resolves it (refused without CSRF), the agent receives the decision, and logout closes the dashboard socket.

### Risks and limits

- Behind `tailscale serve` every client is 127.0.0.1, so the per-client login limit is in effect global.
  An attacker on the tailnet could lock the owner out for 15 minutes. That is acceptable for a private
  tailnet; per-user limits would need the `Tailscale-User-Login` header.
- Sessions are absolute (12 h), with no sliding renewal.
- The CONFIRM_PIN check (Phase 13 follow-up, PR #2) is not on `main` yet, so this branch does not include it.

## Milestone 2 — device-confirmed per-task Stop (branch `feat/device-confirmed-cancellation`)

Base: `b9c31bc` (owner auth; not yet on `main`).

### Starting point (traced)

- The dashboard had no Stop button. The store's `cancelTask` set the task to CANCELLED locally.
- `POST /api/tasks/{id}/cancel` only wrote CANCELLED to SQLite. Nothing reached the device.
- `handle_agent_completion` overwrote any status, including a stopped one, and accepted results from any device.
- The agent ran shell tasks with a blocking `subprocess.run` inside its event loop, so it could not even
  receive a stop (or send heartbeats) while a command ran. Nothing tracked running work by task ID, and
  `active_workloads` counted pending approvals.
- Task types: `run_shell_command` is a subprocess and can be stopped. Every shell task first waits for
  approval. `run_and_fix_project` (LLM calls, file edits, nested commands) cannot be interrupted safely.

### Design

- **Protocol** (`shared/protocols.py`): `task.cancel {task_id, cancel_id}` from hub to agent, and
  `task.cancel_ack {task_id, cancel_id, outcome, detail, pids, success?, result?, error?}` back.
  The outcomes are `shared.constants.CancelOutcome`.
- **States**: `CANCELLING` ("Stopping…") and `CANCEL_UNCONFIRMED` ("Stop unconfirmed") are new.
  `CANCELLED` ("Stopped") is set only after the device confirms, or when the task never reached a device.
- **Hub** (`TaskService.request_cancel`):
  - Saves the stop (`cancel_requested_at`, status) before sending it, and rejects pending approvals.
  - Transitions are compare-and-set (`DBManager.transition_task`), so a stop, a completion and duplicate
    messages cannot overwrite each other. Terminal states never change.
  - An acknowledgement or result counts only from `assigned_device_id`; anything else is audited as
    `rejected_wrong_device`.
  - The stop becomes unconfirmed on disconnect, or after 30 s without an acknowledgement (5 s sweep).
  - On reconnect the hub re-sends pending stops and never re-dispatches the task.
- **Agent** (`agent/jarvis_agent/core/task_runner.py`):
  - `TaskTracker` holds work by task ID. Shell tasks are asyncio subprocesses with
    `start_new_session=True`, and their output is streamed.
  - A stop sends SIGTERM to the group and known descendants, allows 5 s, sends SIGKILL, and verifies exit
    with psutil. It reports STOPPED only once everything has exited, otherwise KILL_FAILED.
  - A stop during the approval wait ends the wait, and a late approval finds no waiter.
  - Duplicate stops share one operation. A known task ID is never started twice.
  - Recently finished results answer a stop that raced the finish (ALREADY_FINISHED).
  - Running groups go to a state file, so a restarted agent can still stop them.
  - Outgoing messages queue while offline and are flushed in order.
- **Dashboard**:
  - The Stop / Retry stop button is at least 44 px tall and full width on a phone, with one request at a time.
  - Labels come from `services/taskStatus.ts`, and `task.updated` events carry the full task. A reload
    shows the hub's state.
  - Device cards show "Running tasks: N" from the agent's tracked count.

### Tests

- `tests/test_task_runner.py` (13, real processes):
  - Normal stop, child processes, a child that ignores SIGTERM (SIGKILL after grace), a child that left
    the group (`setsid`).
  - Repeated stops, finish-before-stop, unknown and uninterruptible runners, no double start.
  - Stop during approval plus a late approval.
  - The offline outbox, timeouts, and stopping a restarted agent's orphan processes.
- `tests/test_task_cancel.py` (16, real uvicorn and WebSockets):
  - Confirmed stop, owner/CSRF, idempotent repeats.
  - Completion racing the stop, a result carried in the acknowledgement, a late completion after Stopped.
  - Wrong device, an acknowledgement nobody asked for, an uninterruptible runner.
  - Stop during approval with a 409 on a late approval, approval back to running.
  - Offline device then reconnect (no rerun), lost contact, acknowledgement timeout, never dispatched,
    terminal tasks unchanged.
- `tests/test_cancel_end_to_end.py`: the real agent daemon, owner approval, `sleep 60` with a child,
  Stop, both PIDs gone, the workload count going 1 → 0.

### Limits

- `run_and_fix_project` cannot be stopped mid-run; the UI says so (Stop unconfirmed) and it reports its real result.
- Processes that daemonize and re-parent away before the stop (double fork outside the group) cannot be
  found. Everything in the task's process group, and every descendant seen, is covered.
- If the agent restarts, output of the earlier run is lost; the stop itself still works through the state file.
- A shell task needs owner approval before it runs, and the dashboard has no approvals list yet, so the
  acceptance test approves through `scripts/start_test_task.py`.

## Later milestones (not started)

Device pairing (Ed25519 identities, one-time tokens, QR code and 6-digit code, 1 h JWT renewal, scopes, revoke).
Reconnect with buffered output and task resume (`WAITING_FOR_DEVICE`). Device-to-device resumable transfers.
Recovery watchdog (ping → Wake-on-LAN → Home Assistant plug). `deploy/` (install.sh, systemd units, CHECK.md).
