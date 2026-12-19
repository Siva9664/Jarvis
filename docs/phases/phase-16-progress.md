# Phase 16 — progress report

Last updated: 2026-12-19. Branch `main` (`phase-16-decentralized-foundation` is an archive). Plan and requirement status are in
[phase-16.md](phase-16.md).

No training or benchmark result in this report is simulated. Where a number is missing, the run has not happened yet,
and the reason is given.

## Status at a glance

### Completed

| Area | What exists and how it is verified |
|---|---|
| Decentralized foundation | Identity, network pairing (confirmation MAC, signed request, SAS), signed discovery, encrypted mesh, delegation, distributed e-stop, reconnect + outbox. Two real `jarvis-node` processes talk with no hub. |
| Hub as optional layer | `jarvis-node --hub` (or hub env vars) runs the hub client in-process with the **same** identity, executor, dedupe and e-stop; an unreachable hub only causes background retries. |
| Authorized memory sync | `memory.pull` / `memory.push` over the mesh, gated by `memory_read` / `memory_write` scopes; only facts the owner marked shared and that are not sensitive ever leave; incoming records are screened for secrets, prompt injection and policy changes. |
| Unified runtime | One `IntelligenceRuntime` for hub, agent and node: hardware profile, model ladder, registry-active model first, smaller fallbacks only, streaming, tool calling, history, memory, offline operation. |
| Task-aware routing | The `tools` and `reasoning` routes are led by a registered model that measured better than the active model on the same benchmark for that skill; unmeasured models never jump ahead. |
| Model packages | `model_lab export` / `export-base`: merge LoRA → GGUF f16 → Q4_K_M / Q5_K_M / Q8_0 with `manifest.json` (sha256 + size per file, base, adapter run, dataset, llama.cpp commit). |
| Install / upgrade / rollback | `ModelStore.install` verifies checksums through an atomic temp-dir rename and registers a *candidate* (never switches). `IntelligenceRuntime.upgrade` promotes (score-gated unless forced), health-checks live, and rolls back automatically on failure; a failed first model is demoted and cannot be resurrected by rollback. |
| GGUF without Python bindings | `LlamaServerBackend` manages one `llama-server` subprocess (127.0.0.1, free port, `--jinja`), restarts it on model switch, stops it on unload/exit. |
| llama.cpp toolchain | Pinned checkout `b13411` (commit `f48d38c`) in `~/.local/share/jarvis/toolchain/` (outside the repo), CPU build of `llama-quantize`, `llama-server`, `llama-cli`, `llama-bench`. Found automatically or via `JARVIS_LLAMACPP_DIR`. |
| Real quantized inference | SmolLM2-135M base exported and quantized for real; installed through the runtime; health-checked upgrade (0.35 s reply); answered through the JARVIS engine and streamed. Covered by a test that runs when the toolchain and package exist. |
| Continuous learning engine | learn / correct / feedback → memory immediately (RAG); versioned records with provenance; **contradiction detection** (both kept, flagged to the owner, contested facts never become training data); external content cannot override the owner; model-generated text is never stored as a fact; nothing learned can change security policy; duplicate candidates stored once; daily candidate cap. |
| Training cycle | `model_lab.cycle.run_cycle`: resource gate (AC, temperature, disk, RAM) → enough newly approved data → dataset with a **fixed benchmark** and leakage filter → train → evaluate → per-category regression gate → candidate or rejected. A failed cycle never touches the active model. |
| Loss masking | Exact assistant-only masking verified on six template families (SmolLM2, Qwen3, Qwen3.5, SmolLM3, Granite 4.0, Phi-4-mini): 0 of 2,709 examples skipped. A template probe found that Phi-4-mini and SmolLM3 silently drop assistant tool calls; they now get the text tool format instead of being trained to emit empty turns. |
| Checkpoint recovery | A real LoRA run on a tiny random model is cut after step 2 and resumed; it reproduces the uninterrupted losses exactly (mutation-checked). |
| Fair benchmarks | Benchmark ids bind the split file's hash, any `--limit` subset, the harness version and one token budget (2,048) for every backend; GGUF models evaluate through llama-server; peak RSS recorded. |
| Dataset v3 | **5,454 validated examples** (see below). |
| App integration | The device page manages its own node: models (install, upgrade, rollback, inventory), resources (RAM, temperature, battery, disk), training progress (step, loss curve, validation loss), memory with a "share with my devices" switch, conflicts to resolve, approvals, peers with per-device memory sync, e-stop. Builds with `tsc` + Vite. |

### Started, not finished

| Job | State |
|---|---|
| qwen3:4b baseline benchmark (v1 test split, 40 items, 2,048-token budget, thinking-model fix) | **Stopped by the battery guard at 8% (13:54)** before finishing; no partial result is reported. Re-run on AC (pending item 4). |
| Training chain (`model_lab/train_chain.sh`) | SmolLM2-135M smoke run **passed** (19 Dec). Qwen3-0.6B LoRA on v3 **did not finish**: stopped at step 43 of 240, see [below](#qwen3-06b-lora-on-v3). Nothing is running now. |

### Blocked

| Blocker | Impact | What is needed |
|---|---|---|
| Laptop on battery (8% at last check) | Training refused by the trainer's own power policy (kept, not bypassed); competing-model benchmarks postponed so they don't drain the battery or distort each other's latency | Connect the charger |
| No CUDA GPU here (Intel iGPU, 15.6 GB RAM) | Only ≤0.6B LoRA in fp32 on CPU; no QLoRA; 1.7B+ training infeasible | Run the same configs on the GPU machine |
| PyPI CDN unreachable | No `llama-cpp-python`; solved for inference with `llama-server` | A network that reaches files.pythonhosted.org, or a mirror |
| Gemma 3 / 3n, Llama 3.2 gated | Cannot evaluate | Only if wanted: owner accepts the licences on Hugging Face (no token is requested) |
| No Android SDK | No Android build; no claims of native Android functionality | Android SDK + NDK (phase 18, Tauri) |
| Tamil / Tanglish review | 628 v3 examples flagged `needs_review`; not represented as human-verified | A native speaker reviews them |

### Pending (next, in order)

1. **Waiting for the owner's go-ahead:** continue Qwen3-0.6B LoRA on v3 from step 40, on AC, with the settings [below](#settings-to-continue-within-16-gb).
2. Base-vs-fine-tuned comparison on the same benchmark id; export the fine-tune to Q4/Q5/Q8; measure each quant;
   register; upgrade through the health-checked path.
3. Benchmark SmolLM2-135M/360M, Qwen3-0.6B, Qwen3-1.7B, Qwen3.5-0.8B and qwen3:4b on the v3 test split with one
   token budget; record memory, latency and tokens/s; select per hardware profile from the measurements.
4. Repeat the qwen3:4b baseline on AC for clean latency numbers.

## Dataset

| Version | Generated | Duplicates removed | Kept | Train / val / test | Needs review |
|---|---|---|---|---|---|
| pilot-v1 | 745 | — | 335 | — | — |
| v1 | 2,010 | 1,483 | 527 | 472 / 15 / 40 | 138 |
| v2 | 10,099 | 7,084 | 3,015 | 2,709 / 122 / 184 | 461 |
| v3 | 15,299 | 9,845 | **5,454** | 4,988 / 190 / 276 | 628 |

v3 by category: reasoning_math 868, personal_memory 709, error_recovery 544, device_control 503,
tool_calling 422, knowledge_retrieval 422, research 413, assistant 394, multi_device 378, task_planning 347,
coding 190, general 164, security 100. By language: en 4,826, mixed (Tanglish) 424, ta 204.

New in v3: logic and calendar arithmetic, preference learning and application, scheduling with conflict detection,
proactive warnings from tool results, debugging with fixes executed against tests, chained and parallel tool
calls, permission boundaries, Tamil/Tanglish device control, reminders and arithmetic, household documents
(warranty, bills, recipe scaling), multi-source product comparison, test-failure triage, notification
summaries and scam screening. Every target is computed, executed or derived from the tool result it summarises;
tests re-verify the computations independently. Dedupe (MinHash, Jaccard 0.7) runs over all items before the
grouped split, so near-duplicates cannot straddle train and test.

## Measured results

| What | Result |
|---|---|
| SmolLM2-135M GGUF export (real) | F16 → Q4_K_M 105.5 MB, Q5_K_M 112.1 MB, Q8_0 144.8 MB in 16 s on CPU; checksums in manifest |
| Quantized inference through JARVIS (real) | Q4_K_M install verified; health check 0.35 s; "What is the capital of France?" → "The capital of France is Paris." |
| qwen3:4b, v1 test, before the thinking fix (unfair, superseded) | pass 0.435, tool name 0.375, math 0.50, refusal 1.00, language 0.857, median 40.6 s, 9.2 tok/s |
| SmolLM2-135M smoke run on v3 | killed on purpose at step 11, continued from step 10; validation loss 1.619 → 1.088; 4 of 4 answers without an error |
| Qwen3-0.6B LoRA on v3 | unfinished, 43 of 240 steps; validation loss 2.234 → 0.509 at step 40 (next section) |

### Qwen3-0.6B LoRA on v3

Checked on 19 Dec 2026. **The run is not complete, so there is no final loss and no fine-tuned model to use.**

| What | Value |
|---|---|
| Steps | 43 of 240 (18%), 76 minutes of training, about 100 s per step on the CPU |
| Why it stopped | At 11:06 the computer ran out of memory (15.6 GB, no swap) and Linux ended the training process, which held 3.8 GB. Parallel test runs and Docker containers were using memory at the same time. |
| Training loss | 1.768 at step 1; mean of steps 1–10: 1.526; mean of steps 31–40: 0.390; last recorded (step 43): 0.246. Single steps vary a lot (batch of 1 × 8). |
| Validation loss | 2.234 before training, 0.509 at step 40, on the same examples (at most 64). Nothing was measured after step 40. |
| Checkpoints | `~/.local/share/jarvis/model_lab/runs/qwen3-0.6b-v3/checkpoints/step-000020` and `step-000040`; `best/` is the same adapter as step 40. Steps 41–43 are lost. |
| Does it load? | Yes. All checksums of step 40 match its manifest; base model plus adapter (392 LoRA tensors) load on the CPU. |
| Does it answer? | Yes, 81 tokens in 13.9 s, but **the answer was wrong**. Asked why `mean(values)` raises `ZeroDivisionError`, it noticed that the list is empty, then proposed a "fix" that does not handle an empty list. The base model, asked the same, suggested checking for an empty list. One prompt is not a benchmark, but nothing here suggests the adapter is better than the base model. |

It is not exported, registered or active. `pipeline/phase16.json` still says `running`, because the pipeline was ended
together with the training.

### Settings to continue within 16 GB

**Not started. Training stays off on this laptop until the owner says go.**

| Setting | Stopped run | To continue | Why |
|---|---|---|---|
| `batch_size` × `grad_accum` | 1 × 8 | 1 × 8 | Already the smallest batch. Must not change, or the checkpoint is refused. |
| `gradient_checkpointing` | true | true | Already on. |
| `seq_len` | 768 | 512 | Less memory per step. **The trainer refuses this today, see below.** |
| `early_stop_patience` | 3 | 2 | Stop after two validations without a gain of 0.002. |
| `eval_every` | 40 | 20 | Notice overfitting sooner, and have a validated step after every checkpoint. |
| `save_every` | 20 | 10 | Lose at most 10 steps (about 17 minutes). |
| `min_ram_mb` | 1000 | 3000 | Pause before memory is tight. It is only checked every 10 steps, so it does not replace the next line. |
| Other programs | Docker, tests, editors | Docker containers and Ollama stopped, no test suites | The trainer used 3.8 GB. What ran out was the memory of the whole computer, and there is no swap. |
| Start from | – | `checkpoints/step-000040` | Found automatically, its checksums are verified first. |

**The shorter sequence length does not fit the step-40 checkpoint as the code stands.** `seq_len` is one of the settings
that identify an experiment (`IDENTITY_FIELDS` in `model_lab/train/lora.py`), so the trainer stops with "holds
checkpoints of a different experiment". The adapter itself does not depend on the length. There are two ways:

1. Keep `seq_len` 768 and continue in the same folder. Works today and stays one comparable experiment. The other
   settings in the table can all be changed.
2. Use `seq_len` 512 in a new output folder that starts from the step-40 adapter. This needs a small addition to the
   trainer (start from an adapter). Longer examples would be cut at 512 tokens, and validation losses could not be
   compared with the 0.509 above.

After the go-ahead, on AC: put the settings in `model_lab/configs/qwen3-0.6b-v3.json`, then run
`model_lab/train_chain.sh --max-wait-hours 12`

## Tests

- Baseline at recovery: 120 passed. Now **256 passed, 4 skipped**; `ruff check .` clean; dashboard `tsc` + `vite build` pass.
- Skips need assets that are absent in the plain environment: a live Ollama model, downloaded tokenizers and the
  llama.cpp toolchain. They run and pass in `.venv-lab` on this machine.

| Area | Tests |
|---|---|
| Two nodes without a hub, unauthorized devices, dedupe, e-stop, cancel | `test_mesh.py`, `test_node_integration.py`, `test_agent_client.py` |
| Hub optional, shared e-stop | `test_memory_sync.py::test_hub_is_optional…` |
| Memory sync (shared only, sensitive stays, injection refused, scope required) | `test_memory_sync.py` |
| Dataset validation, v3 recomputation, executed debugging fixes | `test_model_lab.py` |
| Loss masking incl. tool-dropping templates | `test_model_lab.py` |
| Checkpoint recovery | `test_model_lab.py::test_training_resumes…` |
| Real model inference, quantization/export, installation | `test_model_store.py` (real llama-server test + stand-in server process test) |
| Model selection, task routing, failed upgrade, rollback | `test_runtime.py`, `test_model_store.py` |
| Knowledge acquisition, corrections, contradictions, poisoning, policy tampering | `test_learning.py` |
| Training cycle: resource gate, leakage, regression gate, failure isolation | `test_training_cycle.py` |
| App control API (packages, training progress, conflicts) | `test_node_control.py` |

## Hardware used

i5-12450H (12 threads), 15.6 GB RAM, Intel iGPU only; on battery for this whole session. llama.cpp CPU build with
native flags. No GPU training was possible here.
