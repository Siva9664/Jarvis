# Architecture gap report

Date: 2026-12-19. Code: `phase-16-decentralized-foundation` at `25bed5b`. No code was changed for this report.

**Scope note.** The target architecture document was not included in the request (the placeholder was still in
place). This report therefore compares the code with the ten sections named in the request and with the target
behaviour stated in the three follow-up tasks (policy gate, node communication, planning). Where a gap is measured
against one of those tasks it says so.

"Works" means covered by a test that was run for this report, on one machine. Mesh tests use real sockets and real
cryptography between nodes on 127.0.0.1. Nothing here was tested between two physical machines.

## Summary

| Section | State | Biggest gap |
|---|---|---|
| Node | Working | Its chat has no tools, so a typed request cannot start a task |
| Mesh | Working | Custom message encryption instead of mutual TLS; no mDNS; no versioned task schema |
| Security / pairing | Working | Approvals are not bound to the action and carry no PIN |
| Policy engine | **Hub only** | Nodes use a separate, weaker check; several paths have none |
| Intelligence runtime | Working | No trained JARVIS model yet |
| Model router | Partial | Chooses per route, not per step; no privacy flag or latency input |
| Memory | Working | No record of where projects live; changes such as "I migrated to Django" are not recognised |
| Learning / model_lab | Pipeline works, **no real training run yet** | Waiting for mains power |
| Voice | Stub | Dependencies not installed, no tests |
| Dashboard | Partial | No PIN entry for node approvals, no audit view, no UI tests |

## Direct answers

### 1. Is the permission check independent of the model?

**Where a check exists, yes. But it is not a single gate, and some paths have no check.**

The model can only propose a tool call. `IntelligenceEngine._run_tool` (`intelligence/core/engine.py`) calls an
`authorize` function that is ordinary code, defaults to refusing, and treats a crash as a refusal. Tasks from other
devices go through an allowlist, `SafetyManager` and owner approval in `TaskExecutor._execute_task`
(`agent/jarvis_agent/core/executor.py`). The model's text has no influence on either.

The problems, each confirmed by running it:

| Finding | Evidence |
|---|---|
| Two rule sets. The policy engine (`backend/app/policy/engine.py`) runs only in the hub. Nodes use `SafetyManager` (`shared/safety.py`), a list of patterns. | No import of the policy engine in `agent/`, `mesh/` or `intelligence/` |
| `ToolRegistry.execute` runs any tool, including shell commands, with no check. Safety depends on callers remembering to ask first. | `registry.execute("run_shell_command", …)` ran |
| `AutonomousFixer` writes model-generated patches and reruns the project without a check for each change. One approval covers everything. From the CLI there is no approval. | No safety or policy reference in `coding/fixer.py` |
| `read_file` is SAFE for every path, including private keys. | A fake `.ssh/id_test` was returned |
| `open_application` is SAFE for any program or path. | Rated SAFE for `/tmp/x.sh` |
| "Permissive" mode skips the blocked list. | `rm -rf /` rated SAFE |
| Nodes never require a PIN: `rm notes.txt` and `systemctl stop auditd` are only CONFIRM. | Rated CONFIRM |
| Nothing raises the risk when a request was prompted by a file, web page or tool output. The prompt asks the model to ignore such instructions, which is advice, not enforcement. | No origin field on tool calls |

### 2. How is memory synchronised, and how are conflicts resolved?

On request, between two paired devices, through `JarvisNode.sync_memory` → `memory.pull` / `memory.push`. There is no
automatic schedule.

- Only facts the owner marked shared, and that are not sensitive, leave a device. The other device needs the
  `memory_read` / `memory_write` scope. Incoming records are screened for secrets, injected instructions and policy
  changes (`screen_synced`).
- Each side sends only what changed since the last sync, tracked with the sender's own clock.
- **The same record edited on two devices:** the latest edit wins, by time, then version, then content, so both
  devices always settle on the same value. The other value is kept in that record's history. Deletions propagate.
- **Two different records that disagree:** both are kept and shown to the owner (`find_conflicts`,
  `GET /learning/conflicts`).

Weak point: "latest" relies on device clocks. The mesh rejects messages more than 120 seconds out, but a clock that
is off by less can still make an older edit win.

### 3. Is there an end-to-end path today?

**Yes, for an explicit command. No, for a request in words.**

`POST /delegate` on node A → encrypted frame → node B checks scope, allowlist and safety → approval → runs → output
streams back → result returns. `tests/test_node_integration.py` does this with two real processes and no hub, and
also kills node B mid-task to confirm the task is reported as interrupted and not run twice.

What is missing:

- **"Verified" only means exit code 0.** Nothing checks that the goal was achieved, for example that the APK exists.
- **No step from language to task.** The node's `/chat` creates an engine without tools, so "run my tests on the
  laptop" gets a text answer and nothing runs.
- Only two tools can be delegated: `run_shell_command` and `run_and_fix_project`.

### 4. What transport and encryption does mesh/ use, and how does pairing work?

**Transport:** plain WebSocket (`ws://`, port 47470). There is no TLS. Each message is protected on its own by
`security/envelope.py`: signed with Ed25519, encrypted with a fresh X25519 key, HKDF-SHA256 and ChaCha20-Poly1305,
with a time window and replay protection. The building blocks come from the `cryptography` library, but the way they
are combined is our own protocol. That is what "do not implement custom cryptography" asks to replace. It also has a
concrete weakness: the receiver's encryption key is long-lived, so someone who records traffic and later steals that
key can read the recorded messages. TLS 1.3 does not have this problem.

**Discovery:** signed UDP broadcasts plus configured Tailscale addresses (`mesh/discovery.py`). Not mDNS.

**Pairing** (`security/pairing.py`):

1. Device A shows an 8-character code, or a QR code that also contains its public key. Valid for 5 minutes, one use,
   5 attempts.
2. Device B sends its public keys with a proof that it knows the code, signed by its own key.
3. A checks both and stores B with the scopes the owner chose.
4. A proves that it knows the code too, so an impostor in the middle is detected before B trusts it.
5. Both screens can show the same six digits for the owner to compare.

Keys of a paired device cannot be silently replaced. Revoking closes open connections at once and is permanent.

## Section by section

### Node

- **Exists:** `agent/jarvis_agent/node.py` (`JarvisNode`, `build_control_app`), `core/executor.py` (`TaskExecutor`),
  `core/ledger.py` (`TaskLedger`), optional hub client `core/client.py`.
- **Works (19 tests):** identity, control API on 127.0.0.1 with a token, approvals, live output, restart recovery,
  running without a hub.
- **Missing:** task queue that survives a restart of the *requesting* device, scheduled tasks, multi-step tasks.
- **Risks:** `run_and_fix_project` runs in a thread. Cancel and emergency stop mark it as stopped, but the work
  continues in the background. `main.py --mode chat` crashes on start: it reads `agent.client`, which does not exist.

### Mesh

- **Exists:** `mesh/node.py` (`PeerNode`), `mesh/protocol.py`, `mesh/discovery.py`, `mesh/selection.py`.
- **Works (29 tests):** pairing, rejection of unpaired and revoked devices, delegation, reconnecting, expiry,
  duplicate protection, emergency stop that survives restarts, choosing a device by load, fallback for questions.
- **Missing:** mutual TLS, mDNS, a validated schema for task messages (they are plain dictionaries), project list
  and periodic refresh in the capability message, a notice to the user that a task was queued.
- **Risks:** messages waiting for an offline device are held in memory and lost if the sender restarts.

### Security / pairing

- **Exists:** `security/identity.py`, `envelope.py`, `trust.py`, `pairing.py`, `scopes.py`, `pin.py`.
- **Works (54 tests):** everything in answer 4, plus PIN checks with lockout (hub only).
- **Missing:** approvals bound to the exact action and PIN approval on nodes.
- **Risks:** a device with the `approve` scope can approve a task it requested itself. An approval names only an id,
  and the 300-second limit is longer than the 120 seconds requested.

### Policy engine

- **Exists:** `backend/app/policy/` (`evaluate`, `DEFAULT_POLICY`, models, mapping, PIN), `shared/safety.py`.
- **Works (16 tests):** the four risk levels, unknown operations blocked, approvals stored with a hash of the action.
- **Missing:** use outside the hub, rules in a config file, origin of the request, audit on nodes.
- **Risks:** see answer 1. The hub's audit table is an ordinary table: nothing detects edited or deleted rows.

### Intelligence runtime

- **Exists:** `intelligence/runtime.py` (`IntelligenceRuntime`), `core/engine.py`, `inference/` (Ollama,
  llama-server, OpenAI-compatible, Transformers), `registry.py`, `models.py`.
- **Works (43 tests with the next section):** offline use, fallback, verified install, upgrade with health check and
  rollback, a real quantized model through a real llama-server.
- **Skipped:** one test against a live Ollama model.
- **Missing:** a trained JARVIS model.
- **Risks:** if a model fails after a tool has run, the whole request fails. There is no resume from that point.

### Model router

- **Exists:** `intelligence/inference/router.py` (`InferenceRouter`), `IntelligenceRuntime.task_targets`,
  `profiles.py`.
- **Works:** order by memory budget, smaller fallbacks, measured scores for the tools and reasoning routes.
- **Missing:** request classification, choice per step, measured latency, privacy flag.
- **Risks:** every request with tools uses the "tools" route, so the reasoning route is never used when tools are
  offered. No benchmark results are registered yet, so measured routing has nothing to work with.

### Memory

- **Exists:** `intelligence/memory/store.py` (`HybridMemoryStore`), `embedder.py`, `scrub.py`,
  `intelligence/learning.py`.
- **Works (26 tests, including learning):** keyword and vector search, corrections with history, deletion, sync,
  contradiction detection.
- **Missing:** where each project lives (needed by a scheduler), automatic capture from conversation, recognising a
  change ("I migrated to Django"), expiry dates.
- **Risks:** three stores overlap: `HybridMemoryStore`, the CLI's `SQLiteMemory` and the hub database.

### Learning / model_lab

- **Exists:** `model_lab/` (dataset, `train/lora.py`, `evaluate/harness.py`, `pipeline.py`, `export.py`, `cycle.py`).
- **Works (62 tests; 9 more need the lab environment, where they pass):** dataset v3 (5,454 examples, counts
  checked), training that survives a hard kill, quantized export, approval before any user data is used.
- **Missing:** any real training run or fair benchmark. The run directory contains no losses. The pipeline is queued
  and waits for the charger.
- **Risks:** the v3 test split is lopsided: 1 coding, 2 security and 4 Tamil items out of 276. Scores for those areas
  will mean little until a balanced benchmark is added. 628 Tamil/Tanglish examples still need a native speaker.

### Voice

- **Exists:** `agent/jarvis_agent/voice/` (`SpeechToText`, `TextToSpeech`, `WakeWordDetector`), `main.py --mode voice`.
- **Works:** nothing verified. There are no tests, and faster-whisper, openWakeWord, sounddevice and Piper are not
  installed here.
- **Missing:** voice activity detection (it records fixed 5-second blocks), interruption, mute, microphone choice and
  indicator, Tamil (the default model is English-only).
- **Risks:** speech output fails silently when no engine is installed.

### Dashboard

- **Exists:** `dashboard/src/pages/` (`Node`, `Overview`, `Devices`, `Tasks`, `Chat`), `services/node.ts`.
- **Works:** type check and production build. The node page uses the real control API.
- **Missing:** PIN entry, audit view, task timeline, voice controls, any UI tests.
- **Risks:** the control token is kept in the browser's `localStorage`, so any script running on that page can read it.

## Smallest steps to one working end-to-end flow

Target flow: the owner types "run the tests of my timetable project" on the phone, the laptop runs them, and the
phone shows a checked result.

1. **One gate.** Make every tool run go through a shared policy check inside the executor and the tool registry, with
   rules in a config file. This comes first because the next steps add more ways to start work.
2. **Tie approvals to the action.** Include the task id and a hash of the action, sign it, expire after 120 seconds,
   allow one use, and add the PIN for CONFIRM_PIN.
3. **Task message schema.** `TaskRequest`, `TaskUpdate` and `TaskResult` in `shared/`, validated on arrival.
4. **Know where projects live.** Add a project list to the capability message.
5. **One task type in words.** Recognise `run_tests`, use a fixed sequence (find project → run tests → report) and
   choose the device that has the project.
6. **Check the result.** Read the test counts from the output and report only those.
7. **Try it on two real machines** over Tailscale.

Steps 1–3 and 5 match the follow-up tasks. Mutual TLS and mDNS are worth doing but do not block this flow.

Two small fixes should not wait: the crash in `main.py --mode chat`, and emergency stop not ending
`run_and_fix_project`.

## Tests run

`pytest`: 293 passed, 10 skipped, 0 failed. Of the skips, 9 need the lab environment and 1 needs a live Ollama model.
`ruff check .`: clean. Dashboard `tsc` and `vite build`: pass.
