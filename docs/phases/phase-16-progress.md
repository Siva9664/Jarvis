# Phase 16 — progress report

Last updated: 2026-12-17. Branch `phase-16-decentralized-foundation`. Plan and requirement status are in
[phase-16.md](phase-16.md).

## Summary

| Area | State |
|---|---|
| Decentralized foundation (identity, pairing, discovery, encrypted mesh, delegation, e-stop) | done, tested with two real processes and no hub |
| Unified intelligence runtime (hub, agent, node share one factory; registry switching + rollback) | done |
| Continuous learning (immediate retrieval, versioned records, owner-approved training candidates) | done |
| App integration (node control API + dashboard "This device" page) | done for desktop/web; Android pending |
| Model lab pipeline (dataset → validate → dedupe → split → LoRA → checkpoints → eval → export → registry) | done and exercised on real models |
| Real fine-tuning run | **not yet run** — blocked on AC power (see Blockers). No training result below is simulated. |
| Dataset | v2: 3,015 validated examples (target 5,000) |

## Code changes since the recovered state

| Commit | Change |
|---|---|
| `9b1a91a` | `mesh/`: hubless peer node over WebSocket where every frame is a sealed envelope, trust re-checked per frame, network pairing with issuer confirmation MAC + signed request + 6-digit SAS, signed UDP discovery, outbox and re-dispatch on reconnect, last-writer-wins e-stop gossip, scope checks per message type. `agent/.../executor.py`: one task executor for hub and mesh (allowlist, approvals, cancel, process-group kill, concurrency 2, dedupe with replayed completions). Security fixes 1–4 from phase-16.md §3. |
| `9aa93f1` | Safety policy now blocks `--no-preserve-root`, `rm -rf ~`/`$HOME`/`/*`, recursive chmod/chown on `/`, and `curl … \| sh`. |
| `cb6be6e` | `model_lab/`: candidates with verified licences, hardware-aware training planner, dataset schema/provenance/validation/MinHash dedupe/grouped splits/manifest, verifier-backed seed generators, eval harness, LoRA trainer with assistant-only loss, atomic SHA-256-verified checkpoints with resume, GGUF export, CLI. |
| `f5c2e7f` | `intelligence/runtime.py`: one runtime for hub, agent and node with hardware profiles, model ladder, registry-active model first, rollback. In-process llama.cpp backend. Ollama thinking-only model detection (qwen3:4b-2507 ignores `think=false`). |
| `cc7821f` | `intelligence/learning.py`: learn / correct / feedback → memory immediately; secrets and injected external content rejected; sensitive data stays in memory only; training candidates need owner approval and consent. |
| `c872d64` | `jarvis-node`: standalone node (identity, trust, mesh, discovery, executor, runtime) with a token-protected localhost control API; revoke closes live links. |
| `d3a7c25` | Dashboard "This device" page manages the local node (model, peers, approvals, memory, learning, e-stop); hub pages marked optional. |
| `7840759`, `6c130f9` | Verified distillation: a teacher paraphrases only user inputs (en/ta/Tanglish); targets stay verified; paraphrases with control tokens or missing slots are rejected; unreviewed non-English paraphrases are kept out of training. |
| `33caf68` | Exact loss masking for templates that rewrite history (Qwen3): assistant-turn marker spans with turn-count check; empty think blocks never trained; an example that cannot be masked exactly is skipped, never guessed. |
| `0cd2efa` | Grounded scenario generators: compositional multi-device requests, error-recovery matrix, retrieval with stale/conflicting notes, prompt injection inside tool results, secret exfiltration refusals, multi-turn context. Removed placeholder targets (`(output)`, `(snippet)`, `(file contents)`) from v1 templates. |

## Tests

- Baseline at recovery: 120 passed, ruff clean.
- Now: **209 passed, 3 skipped**, `ruff check .` clean, `npm run build` (dashboard) passes.
  Skips: one live-Ollama test and two tests that need locally downloaded tokenizers (they run in `.venv-lab`
  and pass there).
- Acceptance coverage:

| Acceptance criterion | Test |
|---|---|
| Two nodes communicate without a hub | `tests/test_node_integration.py` (two real `jarvis-node` processes), `tests/test_mesh.py` |
| Unauthorized devices blocked | `test_mesh.py`: unpaired, missing scope, revoked mid-session, idle revoke closes link, forged beacons |
| No duplicate execution | `test_mesh.py` dedupe replay, `test_agent_client.py` duplicate dispatch |
| E-stop and cancel | `test_mesh.py` (distributed, unauthorized, offline-then-reconnect), `test_agent_client.py` (cancel kills process group) |
| Offline local intelligence / unified inference | `tests/test_runtime.py` |
| New knowledge retrievable immediately | `tests/test_learning.py` |
| Failed upgrades roll back | `tests/test_runtime.py`, registry tests in `tests/test_model_lab.py` |
| Real recoverable checkpoints | `tests/test_model_lab.py`: atomic save, SHA-256 verify, corrupt checkpoint skipped; a real LoRA run on a tiny random model is cut after step 2 and resumed, reproducing the uninterrupted losses exactly (mutation-checked) |
| Existing functionality preserved | full suite; no existing test was weakened |

## Dataset

| Version | Generated | Duplicates removed | Kept | Train / val / test | Needs review |
|---|---|---|---|---|---|
| pilot-v1 | 745 | — | 335 | — | — |
| v1 | 2,010 | 1,483 | 527 | 472 / 15 / 40 | 138 |
| v2 | 10,099 | 7,084 | **3,015** | 2,709 / 122 / 184 | 461 |

v2 by category: personal_memory 647, device_control 487, reasoning_math 452, multi_device 378, coding 164, general 164, error_recovery 144, tool_calling 141, assistant 124, knowledge_retrieval 121, task_planning 96, security 79, research 18. By language: en 2,554, mixed 393, ta 68.

Every target is verified by construction: maths and budgets computed, code executed against tests, tool
calls validated against the catalog and the live safety policy, shell/file answers derived from the tool
result they summarise, device choices checked against capabilities. "Needs review" marks Tamil and Tanglish
text, which still needs a native speaker's pass.

The dataset lives in `~/.local/share/jarvis/model_lab/datasets/` (not committed).

## Benchmarks (measured)

| Model | Dataset / split | Pass rate | Tool name | Math | Refusal | Language | Median latency | Notes |
|---|---|---|---|---|---|---|---|---|
| Ollama qwen3:4b | v1 test (23 of 40) | 0.435 | 0.375 | 0.50 | 1.00 | 0.857 | 40.6 s | 9.2 tok/s. Unfair: run before the thinking-only fix and with a 384-token cap. Superseded by the re-run below. |

Re-run with the fix and a 2,048-token budget: see the table update when it completes.

## Training

No fine-tuning run has completed yet. What exists and was verified on real models:

- Lab environment `.venv-lab`: Python 3.12, torch 2.16.0+cpu, transformers 5.27.1, peft 0.22.0.
- Base weights downloaded and checksum-verified: SmolLM2-135M-Instruct, Qwen3-0.6B. Qwen3.5-0.8B download keeps
  dropping (resuming).
- Loss masking verified on both tokenizers: only assistant turns are trained; tool results and empty think blocks
  are never trained. On v2 with Qwen3 at 768 tokens: 0 skipped, 323 truncated of 2,586.
- Run configs: `runs/smoke-smollm2-135m.json` (30 steps, smoke), `runs/qwen3-0.6b-jarvis-v2.json`
  (240 steps, LoRA r=16, lr 2e-4, seq 768, grad-accum 8, checkpoints every 40 steps).
- The trainer refuses to start on battery or above 90 °C (`training_allowed`). A watcher starts the smoke run
  when AC power returns.

## Blockers and exact missing resources

| Blocker | Impact | What is needed |
|---|---|---|
| Laptop on battery | real training refused by policy | plug in the charger (the smoke run then starts automatically) |
| No CUDA GPU here (Intel iGPU, 15.6 GB RAM) | only ≤0.6B LoRA in fp32 on CPU; no QLoRA; 2B/4B infeasible | run the same configs on the GPU machine (RTX-class, ≥10 GB VRAM for 2B–4B QLoRA) |
| PyPI CDN unreachable from this network | new Python packages install only from the uv cache or the PyTorch index | a network that reaches files.pythonhosted.org, or a mirror |
| Gemma 3 / 3n and Llama 3.2 are gated | cannot download or evaluate them | owner accepts the licences on Hugging Face and provides a read token via env (`HF_TOKEN`) |
| No llama.cpp checkout | GGUF conversion step of export cannot run | clone llama.cpp and set `JARVIS_LLAMACPP_DIR` |
| No Android SDK | no Android build, no on-device inference app | Android SDK + NDK (phase 18 with Tauri) |
| Tamil / Tanglish review | 446 examples flagged needs_review | a native speaker reviews `needs_review` items |
| Dataset at 3,015 of 5,000 | — | run verified distillation (English paraphrases auto-verified) on the GPU machine; add authored research/assistant content |
