# Phase 16 — Decentralized foundation

Branch: `phase-16-decentralized-foundation` (from `main` at `9249bcf`).

Goal: every JARVIS device is a full node with its own identity, its own model and its own
memory. Devices pair with each other directly, talk over authenticated encrypted channels,
delegate work to each other and keep working offline. The hub (FastAPI, `backend/`) remains
as an optional compatibility layer, never a dependency.

Status legend: **done** (implemented + tested), **partial**, **pending**.

## 1. Recovered state (commits 04ec630 … beb17ad)

Verified on 2026-12-17 by re-running the suite: `pytest` 120 passed, `ruff check .` clean.

| Commit | What it actually changed |
|---|---|
| `04ec630` | `security/`: Ed25519 + X25519 device identity (`identity.py`, id = hash of signing key, key file 0600), signed / ECIES-encrypted / replay-guarded envelopes (`envelope.py`), SQLite trust store with scopes and permanent revocation (`trust.py`), one-time pairing offers with HMAC proof, expiry and attempt limit (`pairing.py`), scopes (`scopes.py`), PIN verifier (`pin.py`). 117 lines of tests. |
| `346c9ed` | `intelligence/`: one `IntelligenceEngine` (bounded turns / tool calls / deadline, schema-validated tool args, fail-closed authoriser, untrusted framing of tool output and memory), `InferenceRouter` with fallbacks over Ollama / OpenAI-compatible (llama.cpp) / Transformers backends, native + text tool-call parsing, `HybridMemoryStore` (FTS5 + embeddings, corrections with history, sync export/import, secret scrubbing), hardware detection and hardware profiles with model selection. |
| `e5f8aba` | Local agent / dev CLI moved onto the shared engine; fixed conversation history order, SQLite connection leaks and LIKE escaping. |
| `a743703` | Hub: every endpoint authenticated, tasks and heartbeats bound to the registered device, PIN enforcement, approval expiry, WebSocket policy. 181 lines of hub security tests. |
| `beb17ad` | Device agent daemon: signed registration, jittered reconnect backoff, tool allowlist, async cancellable subprocesses with process-group kill, concurrency limit, duplicate-dispatch guard, approval futures, emergency stop / resume. 11 tests. |

## 2. Requirements vs implementation

Status as of 2026-12-18 (initial assessment in git history).

| Requirement | Status | Where / what is missing |
|---|---|---|
| Independent local device identity | done | `security/identity.py` |
| Secure peer-to-peer pairing | done | `security/pairing.py`, `mesh/node.py`: signed pair request, issuer confirmation MAC, 6-digit SAS |
| LAN / Wi-Fi discovery | done | `mesh/discovery.py`: signed UDP beacons + explicit Tailscale targets |
| Authenticated + encrypted peer channel | done | `mesh/node.py`: every frame is a sealed envelope, trust re-checked per frame |
| Trusted-device registry | done | `security/trust.py` (keys of a known peer cannot be replaced) |
| Capability exchange (device + model) | done | hello frame carries capabilities, scopes and e-stop state |
| Direct task delegation | done | `mesh/node.py` + `agent/jarvis_agent/core/executor.py` |
| Disconnect / reconnect handling | done | dial loop with backoff, outbox, re-dispatch on reconnect, executor dedupe |
| Independent offline operation | done | `agent/jarvis_agent/node.py` (`jarvis-node`), runtime falls back to local models |
| Distributed emergency stop + permissions | done | last-writer-wins e-stop gossip, APPROVE scope required |
| Hub optional | done | node runs without the hub; `--hub` runs the hub client in-process sharing executor and e-stop |
| Authorized memory sync | done | `memory.pull`/`memory.push` with memory scopes; shared, non-sensitive facts only; incoming records screened |
| Unified intelligence interface | done | `intelligence/runtime.py` used by hub, agent and node; task-aware routing; registry switching + rollback; GGUF via in-process binding or managed llama-server |
| Model packaging and deployment | done | GGUF Q4/Q5/Q8 packages with checksummed manifests; verified install; health-checked upgrade with automatic rollback |
| Continuous learning pipeline | done | `intelligence/learning.py` (contradictions, poisoning limits, no policy changes) + `model_lab/cycle.py` (resource-aware cycle, fixed benchmark, regression gate) |
| Model lab / training | partial | pipeline, masking (6 template families) and checkpoint resume verified; dataset v3 5,454 examples; real fine-tuning blocked on AC power |
| Android / desktop local inference | pending | no Android SDK on this machine; Tauri app is phase 18 |

## 3. Security, architecture and logic issues found

1. **Pairing MITM via the short code (high).** With the 8-character code flow the joiner learns the
   issuer's identity over the LAN. An attacker substituting its own identity receives
   `HMAC(code, joiner‖attacker_id)` and can brute-force the ~39-bit code offline within the 5-minute
   window. Fix: issuer must return a confirmation MAC proving it knows the code before the joiner
   trusts it, plus a short authentication string both screens show.
2. **No proof of key possession at pairing (medium).** A pair request is only an HMAC; it is not signed
   by the joiner's key. Fix: sign the pair request.
3. **Exchange key not bound to the signing key, and overwritten on re-pair (medium).** `TrustStore.add`
   updates `exchange_key` on conflict, so a later pairing can silently redirect encrypted traffic.
   Fix: refuse to change keys of an existing peer (unpair first).
4. **`ReplayGuard` evicts live nonces under flood (low).** When full it pops entries still inside the
   window, re-opening replay. Fix: refuse new messages instead of forgetting fresh nonces.
5. **Hub is mandatory for agents (architecture).** Fixed by the peer node in §4.
6. **Two intelligence stacks (architecture).** Hub chat and agent build separate routers / memory.
   Fixed by `intelligence.runtime` (one factory used by both).

## 4. Work plan for the rest of phase 16

Workstreams run in parallel; each lands only with green tests and ruff.

- **A. Decentralized networking (`mesh/`)** — peer node with WebSocket transport where every frame is
  an encrypted, signed envelope; signed UDP discovery beacons; network pairing with mutual
  confirmation; capability exchange; direct task delegation reusing the agent's task executor
  (allowlist, approvals, cancel, process-tree kill, dedupe, concurrency); reconnect with backoff;
  distributed emergency stop; scope checks on every request.
- **B. Model lab (`model_lab/`)** — hardware-aware configs, dataset tooling (validation, dedupe,
  provenance, splits), candidate registry with verified licences, benchmark harness, LoRA
  fine-tuning, checkpoints, evaluation, export, model registry with rollback.
- **C. Unified intelligence** — one runtime factory for hub, agent and peer node; model registry
  switching and rollback; hardware-aware selection.
- **D. Continuous learning** — feedback and corrections → validated, consented candidate examples →
  dataset → training → evaluation gate → upgrade, with sensitive-data and provenance filters.

Progress, results and blockers are tracked in `docs/phases/phase-16-progress.md`.
