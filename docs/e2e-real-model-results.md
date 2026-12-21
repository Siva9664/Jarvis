# "Fix the failing tests", with a real local model

A phone asks a second device to fix the failing tests of a project. The model on that device writes the patch, JARVIS
applies it on a separate branch, reruns the tests, and keeps the branch only if they pass.

**Result of the first full set (19 Dec 2026): 4 of 6 runs fixed the project (67%).** Both failures were faults in JARVIS,
not wrong answers from the model. Both faults have been worked on since; see [Why runs failed](#why-runs-failed).

## Setup

| | |
|---|---|
| Computer | i5-12450H, 15.6 GB memory, no usable GPU, on battery during these runs |
| Model | `qwen3:4b` in Ollama (the "thinking" build, about 2.5 GB). It always reasons before it answers. |
| Devices | Two complete nodes on this one computer, with the real encrypted connection, policy gate and signed approvals. This does not test a real network. |
| Approvals | Granted and recorded automatically by the test script. JARVIS itself still asks the owner. |
| Script | `scripts/e2e_real_model.py`. The model is removed from memory before each run, so every run also loads it. |

The three projects are small: `one_wrong_operator` (one bug), `crash_on_empty_input` (two bugs in one file) and
`two_files` (one bug in each of two files).

## The six runs

Code version: `d8bddae`, with the old choice of file and thinking on. Raw record:
[2026-12-19-2-six-runs.json](e2e-traces/2026-12-19-2-six-runs.json).

| Project | Run | Result | Attempts | Total time | Model call | Tokens written | Tokens/s |
|---|---|---|---|---|---|---|---|
| one_wrong_operator | 1 | fixed | 1 | 99.4 s | 98.2 s | 872 | 10.2 |
| one_wrong_operator | 2 | fixed | 1 | 79.7 s | 78.7 s | 693 | 10.5 |
| crash_on_empty_input | 1 | fixed | 1 | 315.8 s | 314.7 s | 2,221 | 7.4 |
| crash_on_empty_input | 2 | fixed | 1 | 518.9 s | 517.8 s | 3,486 | 6.9 |
| two_files | 1 | **failed** | 2 | 512.0 s | 510.7 s | 3,199 | 6.4 |
| two_files | 2 | **failed** | 2 | 312.4 s | 311.4 s | 2,291 | 7.6 |

- **Almost all the time is the model.** Every other step (finding the project, branch, tests, applying) took under
  0.6 s. Most of the written tokens are reasoning, not the patch.
- **Invalid output: none.** All six answers were complete, valid Python files.
- **The owner's own folder was unchanged after every run.**

### What the patches changed

| Project | Change |
|---|---|
| one_wrong_operator | `a - b` became `a + b` (one line, same in both runs) |
| crash_on_empty_input | `mean` returns 0 for an empty list; `highest` no longer starts from 0, so negative numbers work |
| two_files | `price.py` was repaired correctly (`* (1 - discount)`); `slug.py` was never reached |

## Why runs failed

Both `two_files` runs stopped the same way. The first patch repaired `price.py`. The second attempt then hit two faults:

1. **JARVIS refused its own loaded model.** It counted the memory the model was already using as missing: "needs about
   3300 MB, 2582 MB free". Fixed in PR #11.
2. **It would have patched the wrong file again.** The second attempt picked `price.py`, the first imported file, although
   only the `slug.py` test still failed. Fixed in PR #17.

## Does thinking help? Three setups compared

One run per project and setup, all with the new choice of file.

- **(a) Thinking:** `qwen3:4b` as in the six runs above.
- **(b) Started answer:** the same model gets an empty, finished thought and an already opened code block, so it goes
  straight to the code. The empty thought alone is not enough: the model then reasons in its answer instead. A second
  try for the same file thinks as in (a).
- **(c) Instruct model:** Qwen3-4B-Instruct-2507, which does not think. File `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` from
  `unsloth/Qwen3-4B-Instruct-2507-GGUF` on Hugging Face (checksum verified), because the download from Ollama's own
  library kept stalling. It is another build than `qwen3:4b-instruct-2507-q4_K_M` there, and uses the prompt template
  inside the file.

| Project | (a) thinking | (b) started answer | (c) instruct |
|---|---|---|---|
| one_wrong_operator | fixed, 1 attempt, 162 s, 1,277 tokens | fixed, 1 attempt, 10 s, 25 tokens | fixed, 1 attempt, 15 s, 28 tokens |
| crash_on_empty_input | fixed, 2 attempts, 1,248 s, 7,129 tokens | fixed, 1 attempt, 16 s, 70 tokens | fixed, 1 attempt, 22 s, 80 tokens |
| two_files | **failed**, 3 attempts, 1,560 s, 9,615 tokens | **failed**, 3 attempts, 1,480 s, 8,243 tokens | **failed**, 3 attempts, 27 s, 64 tokens |
| two_files, with the whole test message | no result, see below | fixed, 2 attempts, 60 s, 413 tokens | fixed, 2 attempts, 23 s, 44 tokens |

The first three rows are version `a9e0169` with a limit of 4,096 tokens per answer. (a) and (b) ran on 19 Dec 2026 with
the charger plugged in; (c) and the last row ran on 21 Dec on battery. Raw records:
[(a)](e2e-traces/2026-12-19-3-compare-a-thinking.json), [(b)](e2e-traces/2026-12-19-3-compare-b-started-answer.json),
[(c)](e2e-traces/2026-12-21-1-compare-c-instruct.json), last row [(b)](e2e-traces/2026-12-21-2-two-files-b.json) and
[(c)](e2e-traces/2026-12-21-2-two-files-c.json).

- **All patches of fixed projects are correct.** The owner's folder was unchanged in all runs.
- **Four answers ran into the 4,096 limit**, two in each of (a) and (b). Each cost 12 to 13 minutes and gave nothing
  usable. (c) never came near it.
- **(a) had less free memory** than (b) (1.8 GB against 7.2 GB at the start) and small tests ran beside it, so its times
  are probably somewhat too long.

### Why all setups failed two_files at first

A fault in JARVIS. pytest shortens long lines to 80 columns, so the model was told
`assert 'blue_shoes' == 'blue...` and never saw the expected `'blue-shoes'`. Commands now run with 200 columns, and a test
checks that the whole expected value arrives. With that, (b) and (c) fixed both files.

**(a) has no result with the whole message.** Its run with 8,192 tokens was cut off twice, by a shutdown and by the end of
a session, and was not started again on battery.

An earlier run of (b) with the whole message is not counted: the test script had put the opening code marker in twice, so
correct answers could not be read. The script is repaired.

### What JARVIS does now

- **The instruct model writes the first patch** when one is installed that is as large as the best other model. (b) and
  (c) fixed the same projects; (c) is preferred because starting the answer for the model is fragile: in both runs of (b)
  with the whole message, the model still reasoned or repeated itself after the code.
- **The thinking model writes the second try for a file**, with up to 8,192 tokens. This retry has only been tested with
  stand-in models so far.
- **Never both in memory.** The first model is unloaded after its answer when another one would take the retry. Loading
  both took all 15.6 GB of the test computer, and Linux ended other programs. Ollama did not prevent it.
- **Realistic memory check.** A 4B model needs about 5.1 GB for a patch because of the long context; JARVIS counted 3.3 GB.
- **Without an instruct model** it works as before: one quick try with (b) when a single Python file is suspected, then
  thinking.

To install it: `ollama pull qwen3:4b-instruct-2507-q4_K_M` (2.5 GB). JARVIS recognises it by "instruct" in the name.

## Runs that are not in the 67%

| Run | What happened |
|---|---|
| First try, version `d8bddae` ([record](e2e-traces/2026-12-19-1-first-try.json)) | The model was not removed from memory between runs. The first run fixed `one_wrong_operator` in 190.4 s. The other five were refused within 0.1 s because of fault 1, so the model was never asked. Counting them, this set was 1 of 6. |
| `two_files` again, with fault 1 fixed but the old choice of file | Stopped by hand after 30 minutes without a result. At least one answer reached the limit of 4,096 tokens. The record was not saved, because the run was ended before the script wrote it. |

## Limits of these numbers

Two runs per project on three tiny projects show that the whole path works. They are too few to predict the success rate
on real projects.
