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
   only the `slug.py` test still failed. The fix comes with the choice of file in the next pull request.

## Runs that are not in the 67%

| Run | What happened |
|---|---|
| First try, version `d8bddae` ([record](e2e-traces/2026-12-19-1-first-try.json)) | The model was not removed from memory between runs. The first run fixed `one_wrong_operator` in 190.4 s. The other five were refused within 0.1 s because of fault 1, so the model was never asked. Counting them, this set was 1 of 6. |
| `two_files` again, with fault 1 fixed but the old choice of file | Stopped by hand after 30 minutes without a result. At least one answer reached the limit of 4,096 tokens. The record was not saved, because the run was ended before the script wrote it. |

## Limits of these numbers

Two runs per project on three tiny projects show that the whole path works. They are too few to predict the success rate
on real projects.
