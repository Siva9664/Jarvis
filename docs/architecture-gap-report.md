# Architecture gap report

Date: 2026-12-19. Code: `phase-16-decentralized-foundation` at `981de00`, after the policy gate, device links and
planning tasks. Target: [target-architecture.md](target-architecture.md). No code was changed for this report.

It replaces the first version, which was written without the target document and before those three tasks. That version
is in the git history (`7da4c52`).

"Works" means covered by an automated test. Tests with several devices run real nodes with real TLS on **one computer**.
Nothing has been tested between two physical machines.

## Summary

| Target section | State | Biggest gap |
|---|---|---|
| 1 Overall system | Partial | No home devices; results are not written back to memory |
| 2 Nodes | Laptop and PC work | No Android node |
| 3 Inside a device | Partial | No browser or API tools; learning is not fed by results |
| 4 Request flow | Works | Several requests in one message run in order; unsupported ones are named (`planning/requests.py`) |
| 5 Device communication | Works on one computer | Never tried on real networks |
| 6 Models | Partial | No small model for simple questions; no fine-tuned model in use |
| 7 Models working together | Works, different shape | The asking device runs the plan, not the laptop |
| 8 Memory | Partial | 4 of 8 memory types; facts you tell it are not used to find a device |
| 9 Learning | Partial | Nothing is recorded from completed tasks |
| 10 Security | Works | Hub dashboard approves only tasks the hub sent; no approval screen on Android |
| 11 Voice | Not working | Untested stubs, dependencies not installed |
| 12 Repository | Differs | `planning/` is new and missing from the document |
| 13 Roadmap | Differs | Phase 15 is missing from the document |

## Where Tasks 2–4 differ from the target

### Must be fixed: the behaviour is wrong or misleading

Found by giving the target document's own examples to the current code.

| # | Example from the document | What happens now | Target |
|---|---|---|---|
| 1 | "…check for errors, fix them **and run the application**" | **Fixed:** fix, test, then start from the fix branch. Before, the application was silently not started. | Steps 10–14: fix, test, then start |
| 2 | "Analyze my Python project … run the tests and report errors" | Only `run_tests`; the analysis is dropped without a word | Both |
| 3 | "Open VS Code" | Looks for an app called `vs` | Opens `code` |
| 4 | "**Hey Jarvis,** open my timetable scheduler and run the backend" | Treated as chat. Rules that expect the verb first do not allow for the name. | Starts the project |
| 5 | "Jarvis, en laptop la irukura AI Club project ah open panni errors check pannu" | Treated as chat. The project name must be given almost in full ("AI Club" does not match `AI_CLUB_WEBSITE`). | Checks the project |
| 6 | The Tamil "open the project on my laptop" | Asks which project, in English | Asks in Tamil, or opens it |
| 7 | "Continue yesterday's project, fix the **pending** errors" | Answers that there is no project called "pending" | Finds yesterday's project from history |
| 8 | "Remember that my AI Club website is hosted on my Ubuntu system", then "check my AI Club server" | The fact is stored. The second request is treated as chat. | The fact selects the device |
| 9 | "Is my timetable scheduler backend running at home?" | Treated as chat. No check for a running app exists. | Authorised status check |

### Design differences: a decision is needed

| Topic | Built | Target | Suggestion |
|---|---|---|---|
| Who runs the plan | The asking device runs each step on the target as a separate signed request | Section 7: the laptop receives one task and runs it all | Keep for now: approvals and progress stay with the owner. The weakness is that a plan stops if the phone loses its connection halfway. |
| Request format | `steps` with a tool name and arguments | `instructions` in words, such as "Run existing tests" | Keep `steps`. Words would have to be interpreted by a model on the target, which weakens the gate. Update the document. |
| Permission names | Policy operations: `file_read`, `project_run` | `project_read`, `run_tests` | Update the document |
| Small models | Under 2B only classifies. "What is the time?" is refused if only such a model is available. | Section 6: small models answer simple requests. Section 2: phone does "voice, communication and basic tasks". | The later task list says phones do wake word, intent and routing only, so the document should change. Answer time and date without a model. |
| Offline chat | On a phone with only a 0.6B model, Ask JARVIS gives no answers (the separate chat box does) | Section 5: "Local AI conversation: yes" | Same decision as above |
| Coordination of several devices | Fixed rules | "JARVIS fine-tuned model" | Keep the rules; update the document |
| Sensitive information | Keys and passwords: blocked. Other private files, such as `bank.pdf`: allowed on the owner's own request, confirmed if asked for by untrusted content. | "Restricted" | Define "restricted"; perhaps a list of private folders that need confirmation |
| After success | Nothing is remembered about the task | "Update memory" | Add with the memory task (episodic memory) |
| Retry | Only `fix_errors` retries, at most 3 times, and reading steps when contact is lost | Retry for any failed task | Keep. Repeating an action that may already have run is unsafe. |

### Matches the target

- **Task 2:** SAFE, CONFIRM, CONFIRM_PIN and BLOCKED; every row of the permission table except "restricted"; audit;
  emergency stop; the policy is code and a rules file, so no model can change it.
- **Task 3:** pairing once, direct encrypted links, local discovery, Tailscale addresses, revocation, tasks queued for
  offline devices, remote chat that cannot run anything.
- **Task 4:** device chosen by availability, project and load; model chosen by size, memory, speed and privacy; bounded
  retries; success is reported only from exit codes and test counts.

### Weak points in what was built

- **Fixing edits the working folder directly.** If all attempts fail, the changed files stay changed. Uncommitted work
  in the same file is mixed with the fix. This is step B of the current task list.
- **The planner has never been run with a real model writing the patch.** Step C.
- **CI has not run on the development branch.** Step D.
- **The hub dashboard only knows about hub tasks.** It has an approval screen for those (`docs/policy-gate.md`).
- A plan is kept in memory only. If the asking node restarts, the plan is lost, although queued tasks are not.

## Section by section

### 1–3. System, nodes and device internals

- **Exists:** `agent/jarvis_agent/node.py` (node), `assistant.py` (connects the planner), `core/executor.py`,
  `planning/`, `security/gate.py`, `mesh/`, `intelligence/`.
- **Works:** a node without a hub, with its own model, memory, policy, executor and audit log.
- **Missing:** Android node; home devices (no Home Assistant code); browser and API tools; file management as a
  request in words; calendar and reminders (needed for "what are my tasks today?").

### 4. Request flow

| Step in the document | State |
|---|---|
| 1–2 Wake word, speech to text | Not working |
| 3 Understand | Works for single requests in English; see the table above |
| 4–5 Memory, project and device | Project names reported by devices are remembered. Facts told by the owner are not used. |
| 6–9 Availability, model, plan, approval | Works |
| 10–13 Examine, test, correct, test again | Works with scripted model answers |
| 14 Start the application | Works alone, not as part of a longer request |
| 15 Report verified results | Works |
| 16 Store for future use | Missing |

### 5. Communication

Mutual TLS 1.3 with the paired keys, SPAKE2 pairing, mDNS, Tailscale addresses. All three modes are implemented. Only
the "same computer" case is tested. Memory sync is started by hand, not on reconnecting as the table in section 5 says.

### 6. Models

`planning/models.py` chooses per step, `intelligence/inference/router.py` falls back. Accuracy is used only for
the tools and reasoning routes, and no benchmark results are registered yet, so the "measured accuracy" input of
the target has no effect today.

### 8. Memory

| Type in the document | State |
|---|---|
| Short-term (conversation) | Exists, stored separately |
| Long-term, personal | Exist as "semantic" and "preference" |
| Project | Exists; used for where projects are |
| Procedural, episodic | Accepted by the store, nothing writes them |
| Device | Missing |
| Correction | Exists as history of a memory, not as its own type |

Conflict handling differs from the planned sync: today the latest edit wins by device clock and the other value goes
to the history. The planned event log with logical clocks and conflict records does not exist.

### 9. Learning

Level 1 works. Level 2 is missing: completed tasks, corrections and recoveries are not recorded. Level 3 exists as
code (training, evaluation, export, install, health check, rollback). One real run has finished: the 30-step
SmolLM2-135M smoke run, validation loss 1.62 → 1.09. It shows that the pipeline works, not that the model is useful.
The Qwen3-0.6B run is in progress. Activating a model does not yet need the owner's approval, and nothing watches for
errors after activation.

### 10. Security

See "Matches the target". Approvals can be given on any paired device with the `approve` scope and on the device
itself.

### 11. Voice

`agent/jarvis_agent/voice/` has untested classes. No voice package is installed. Voice activity detection, language
detection and Tamil speech are missing. The document contradicts itself: section 5 says offline voice is "planned",
section 11 describes it in full and then says it still needs implementation.

### 12–13. Repository and roadmap

- `planning/`, `security/policy.json` and `agent/jarvis_agent/assistant.py` are missing from the document's table.
- The roadmap jumps from Phase 14 to Phase 16. In this repository Phase 15 is the hero demo
  (`docs/prompts/phase-15-hero-demo.md`) and has not been built.
- Phase 14 work exists on `origin/feat/phase-14-owner-auth` and `origin/feat/device-confirmed-cancellation`. It is not
  merged here.
- The document's order starts with model training. The later task list starts with the end-to-end flow, which the
  findings above support: the stock model is enough to test it.

## Suggested next steps

1. Steps B to E of the current task list.
2. Requests with several parts ("analyze, test, fix and run"), the assistant's name at the start, common app names,
   and partial project names (findings 1–5). Until then, the reply should say which part was not done.
3. Use stored facts to choose the device (finding 8), together with the memory task.
4. Try two physical machines over Tailscale before building more on top.
