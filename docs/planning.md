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
label is used only if it is one of the nine known types and the project it needs is named in the message. Otherwise
the message is treated as chat.

- An unknown or missing project is asked about, not guessed. With exactly one known project, that one is used.
- "How do I run the tests?" and "don't run the tests" are chat.
- Messages over 300 characters are chat, so pasted text cannot start anything.

## Plans

| Request | Steps |
|---|---|
| `status_check` | collect_status → report |
| `open_app` | open_app → report |
| `project_analysis` | locate_project → inspect_project → summarize → report |
| `run_tests` | locate_project → run_tests → report |
| `fix_errors` | locate_project → run_tests → analyze_failures → propose_patch → **[CONFIRM] apply_patch** → rerun_tests → report |
| `run_app` | locate_project → start_app → report |
| `memory_store` | store_memory → report |
| `memory_query` | search_memory → report |
| `chat` | answer → report |

`fix_errors` repeats analyze → rerun at most 3 times. It stops earlier if a patch is refused, no source file can be
identified, or no suitable model is left. An invalid, shortened or repeated proposal counts as an attempt and is never
shown for approval. Test files are never changed.

## Device

A device must be online, have the project and the tools, not be under an emergency stop, and not be below 20% battery
without power. Among suitable devices, free memory and GPU count for it; running tasks, battery use and delay count
against it. Opening an app prefers the device in front of the owner.

- If the owner names a device, no other one is used. Naming it also overrides the battery rule.
- If only an offline device has the project, the task is queued and the reply says that nothing has run yet. Where
  projects are is kept in memory, so this also works after a restart.
- A queued `fix_errors` runs as one task (`run_and_fix_project`) with the model of that device.

## Model

| Work | Smallest model | May go to |
|---|---|---|
| classify | any | this device |
| chat | 2B | devices the owner approves from |
| summarize | 2B | those, and the device with the project |
| propose_patch | 4B | those, and the device with the project |

Models under 2B only classify. A model must also fit in free RAM or VRAM and be fast enough, using its measured speed
once there is one. Content that contains a credential never leaves the device that asked. The choice is made again for
every attempt, because memory and batteries change.

## What the reply may say

Sentences about work are built from recorded results: exit codes, test counts, approvals and file hashes. A test run
counts as passed only with exit code 0 and at least one test. If contact is lost, only reading steps are repeated; for
anything else the reply says it may or may not have run. If a chat answer claims to have done something, a note says
that nothing was carried out.

Every plan, device choice, model choice and end state is written to the audit log with its reason. The request and
the reply are not, because that log cannot be erased.

## Tools added for this

They take the name of a registered project, never a folder or a command: `run_project_command` (test or start),
`inspect_project`, `read_project_file`, `write_project_file`. The target works out the real command, path and diff, and
that is what the policy gate checks and the owner sees. A file that changed after it was read is not overwritten.
`open_application` can now also be requested from another device.

## Limits

- The patch step was tested with scripted model answers, not yet with a real model.
- The Tamil and Tanglish rules were written by a developer and need review by a native speaker.
- Each test run and patch of a project asks for approval, unless the project's tests were allowed with the PIN.
- If a fix fails, files that were changed stay changed. The reply names them.
- Runs are kept in memory (the last 50) and are lost when the node restarts. Queued tasks are not.
- An app counts as started if it is still running after 8 seconds. It ends when the node stops.
- Speeds are estimated until a model has been used once since the node started.
