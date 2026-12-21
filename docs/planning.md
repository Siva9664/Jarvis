# From a request to a verified result

A request goes through five separate parts. Only the last two involve a model, and no model ever chooses the steps,
the tools, the device or the permissions.

| Part | File | Decides |
|---|---|---|
| Intent | `planning/intents.py` | What kind of request it is, and which project, app or device it names |
| Plan | `planning/plans.py` | The fixed steps for that kind of request |
| Scheduler | `planning/scheduler.py` | Which device does the work |
| Model choice | `planning/models.py` | Which model writes the content a step needs |
| Runner | `planning/runner.py` | Carries it out, retries within limits, reports |

`agent/jarvis_agent/assistant.py` connects them to a real node. The owner uses **Ask JARVIS** on the node page, or
`POST /assist` on the control API. Other devices cannot start the planner.

## Intent

Rules come first. If no rule matches and the message contains a command word, a small model may give a label. The
label is used only if it is one of the ten known types and the project it needs is named in the message. Otherwise
the message is treated as chat.

- "Hey Jarvis", "Jarvis," and similar are removed first. If a project is called `jarvis`, "jarvis tests run pannu" keeps
  the name, but "jarvis, ..." does not.
- Projects can be named in part or misspelt: "the AI club project" is `AI_CLUB_WEBSITE` (`planning/names.py`). Only names
  that a device has, or that are remembered from one that is offline, are considered.
- If several projects fit, JARVIS asks which one. The next message may just say it ("the website one"), or use the
  buttons on the node page. A weak resemblance is asked about as well.
- An unknown or missing project is asked about, not guessed. With exactly one known project and no other name in the
  message, that one is used.
- Tanglish wording for run, open, check, fix and test is in `planning/tanglish.py`. **It needs review by a native
  speaker**: `docs/tanglish-review.md` is the list to go through.
- "How do I run the tests?" and "don't run the tests" are chat.
- Messages over 300 characters are chat, so pasted text cannot start anything.

## Several requests in one message

`planning/requests.py` cuts the message at words such as "and", "then", "apram" or "panni" and at sentence ends. The
parts are carried out in order: "fix them and run the application" is `fix_errors`, then `run_app`.

- Every part has an entry in `run.parts` with its outcome, and the reply is built from that list. Parts that failed,
  were skipped, are waiting or cannot be done are quoted and listed again under "Not done:". The run is then `partial`
  or `failed`, never `done`.
- A part without a project name uses the one from the part before it. A name that is unknown is asked about.
- After a fix, "run the tests" and "run the application" use the fix branch, because the owner's folder still has the
  old code. The copy of the branch is removed when the app stops. The branch stays.
- An app is not started when the fix or the tests before it failed. Independent parts still run.
- Nothing starts when the message is unclear: "don't ... and ...", "remember ... and run ...", more than 6 requests, or
  a question to clear up in any part.
- A second verb without a joining word ("fix app-a run the app") is not carried out, and the reply says so. Chat answers
  to messages that contain a command end with "Nothing was carried out".

## Plans

| Request | Steps |
|---|---|
| `status_check` | collect_status → report |
| `app_status` | locate_project → check_app → report |
| `open_app` | open_app → report |
| `project_analysis` | locate_project → inspect_project → summarize → report |
| `run_tests` | locate_project → run_tests → report |
| `fix_errors` | locate_project → create_branch → run_tests → analyze_failures → propose_patch → **[CONFIRM] apply_patch** → rerun_tests → keep_or_remove_branch → report |
| `run_app` | locate_project → start_app → report |
| `memory_store` | store_memory → report |
| `memory_query` | search_memory → report |
| `chat` | answer → report |

`fix_errors` repeats analyze → rerun at most 3 times. It stops earlier if a patch is refused, no source file can be
identified, or no suitable model is left. An invalid, shortened or repeated proposal counts as an attempt and is never
shown for approval. Test files, and any other file whose own assertion failed, are never changed.

### Where a fix happens

Never in the owner's folder. The target makes a git worktree in `~/.cache/jarvis/worktrees/` on a new branch
`jarvis/fix-<time>-<id>`. Tests and patches run there (`agent/jarvis_agent/coding/workspace.py`). This also holds for
`run_and_fix_project`, used for queued tasks, the hub and `main.py`.

- **Success:** the changed files are committed on that branch and the worktree is removed. Nothing is merged. The target
  refuses to keep a branch unless the tests passed after the last change.
- **Failure, refusal or cancel:** worktree and branch are removed. The reply says whether the owner's files are exactly
  as before, which is checked by comparing them with the start.
- **Uncommitted changes:** the fix does not start unless the owner approves a request that lists the files. They are
  then copied to the fix branch as a separate first commit.
- **Not possible:** projects without git or without a commit, and projects that use `node_modules`.
- After a crash or a lost connection, leftovers are removed when the node starts again, or after two hours without use.

## Device

A device must be online, have the project and the tools, not be under an emergency stop, and not be below 20% battery
without power. Among suitable devices, free memory and GPU count for it; running tasks, battery use and delay count
against it. Opening an app prefers the device in front of the owner.

- If the owner names a device, no other one is used. Naming it also overrides the battery rule.
- If only an offline device has the project, the task is queued and the reply says that nothing has run yet. Where
  projects are is kept in memory, so this also works after a restart.
- `app_status` is never queued, because the answer would be about another time. It asks every device that has the
  project and names those that are offline.
- A queued `fix_errors` runs as one task (`run_and_fix_project`) with the model of that device.

## Model

| Work | Smallest model | May go to |
|---|---|---|
| classify (English; Tamil and Tanglish separately) | any | this device |
| chat | any | devices the owner approves from |
| summarize | 2B | those, and the device with the project |
| propose_patch | 4B | those, and the device with the project |

First of all, a model is only used for work it passed in the quick check on the device it runs on
([models.md](models.md)). It must also fit in the free RAM or free GPU memory and be fast enough, using its measured
speed. For patches and descriptions, a device that is below 20% battery without power comes last. Then the most capable
model wins, on whichever device it is; if no device can do the step, the reply says so and why. Content that contains a
credential never leaves the device that asked. The choice is made again for every attempt, because memory and batteries
change.

## After a restart or a lost connection

Every plan is kept in `<node data>/plans.db` on the device that was asked (`planning/journal.py`): the request, its
parts and steps, each call to a device with its result, the model answers, and which approvals were asked and given.
When the node starts again, unfinished plans continue by themselves.

The plan is run again from the top, but finished calls are answered from these notes, so it arrives at the step that
was under way. The device that had this step is asked what became of it (`task.state`):

| The device says | What happens |
|---|---|
| Finished | Its stored result is used |
| Still running, or waiting for approval | The plan waits for it; an open approval is shown again |
| Nobody answered the approval in time | Nothing ran, so the step starts again and asks for a new approval |
| Never received | The step starts now |
| Cut off in the middle, or it cannot tell | **The owner is asked:** "Run it again" or "Stop here" |

- Steps that only read, and model answers, are repeated without asking.
- An app that was started and no longer runs is not reported as running. The owner is asked whether to start it again.
- If a device goes away during a step, the plan waits up to 6 hours for it and then continues as above.
- The fix branch of an unfinished plan is kept when the node restarts. On another device it is removed after two hours
  without use; the plan then ends and says so. If that other device itself restarts, its fix branch is removed.
- Plans are not continued after more than a day, or while the emergency stop is active. They are then listed as failed
  with the steps that were finished.
- When a plan ends, its code, output and model answers are erased from the file. The request, the steps, the reply and
  the approvals stay, for the last 50 plans. The file is readable only by its owner's account, but not encrypted.

## What the reply may say

Sentences about work are built from recorded results: exit codes, test counts, approvals and file hashes. A test run
counts as passed only with exit code 0 and at least one test. If contact is lost, only reading steps are repeated; for
anything else the reply says it may or may not have run. If a chat answer claims to have done something, a note says
that nothing was carried out.

Every plan, device choice, model choice and end state is written to the audit log with its reason. The request and
the reply are not, because that log cannot be erased.

## Tools added for this

They take the name of a registered project, never a folder or a command: `run_project_command` (test or start),
`inspect_project`, `start_fix`, `read_project_file`, `write_project_file`, `finish_fix`. The target works out the real command, path and diff, and
that is what the policy gate checks and the owner sees. A file that changed after it was read is not overwritten.
`open_application` can now also be requested from another device.

`app_status` is SAFE and only looks: is the project's application running, since when, on which port
(`agent/jarvis_agent/coding/app_status.py`). A program in the project's folder counts if JARVIS started it, if it is the
project's start command, or if it listens on a port. Shells, editors and test runs do not count. If the owner asks for
the backend and only the frontend runs, the answer is no, with that remark.

## Limits

- `app_status` cannot see programs in containers, of other users, or started from a folder outside the project.
- Conditions such as "if not, start it" are not followed. JARVIS says so and starts nothing.

- The patch step was tested with scripted model answers, not yet with a real model.
- The Tamil and Tanglish rules were written by a developer and need review by a native speaker
  (`docs/tanglish-review.md`). Questions and replies are in English.
- Each test run and patch of a project asks for approval, unless the project's tests were allowed with the PIN.
- A fix branch contains only what git tracks, plus approved uncommitted files. A project that needs ignored files
  (a local `.env`, a virtual environment inside the folder) can fail its tests there for that reason.
- Project commands are isolated only on Linux with bubblewrap (see [policy-gate.md](policy-gate.md#project-commands)).
  Elsewhere a test that writes to an absolute path can still change files anywhere; the reply then says so.
- An app counts as started if it is still running after 8 seconds. It ends when the node stops.
- Speeds are estimated until a model has been used once since the node started.
