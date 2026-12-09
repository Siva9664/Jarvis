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

## Later milestones (not started)

Device pairing (Ed25519 identities, one-time tokens, QR code and 6-digit code, 1 h JWT renewal, scopes, revoke).
Reconnect with buffered output and task resume (`WAITING_FOR_DEVICE`). Device-to-device resumable transfers.
Recovery watchdog (ping → Wake-on-LAN → Home Assistant plug). `deploy/` (install.sh, systemd units, CHECK.md).
