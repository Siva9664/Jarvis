# Policy gate

Every action on a device goes through one gate in code (`security/gate.py`). The model can ask for an action but
has no say in whether it runs.

```
request ──> PolicyEngine (policy.json) ──> SAFE ───────────────────────> Grant ──> tool runs ──> result
               │                        └> CONFIRM / CONFIRM_PIN ─> owner approves on a screen ─┘
               └> BLOCKED: never runs                (every step is written to the audit log)
```

A `Grant` is valid once, for one exact action. Tools refuse to run without one.

## Levels

| Level | What happens | Examples |
|---|---|---|
| SAFE | Runs | CPU and battery status, listed apps, tests of a listed project |
| CONFIRM | Owner approves | Change source code, install software, send data out, any other shell command |
| CONFIRM_PIN | Owner approves and types the PIN | Delete files, change security settings or system files |
| BLOCKED | Never runs | Read passwords and keys, stop JARVIS or the audit log, change the policy, erase a disk |

Rules are in `security/policy.json`. A device can add its own in `<node data>/policy.local.json`: more safe apps and
projects, or `"raise"` to make an operation stricter. Local rules cannot make anything looser. A broken policy file
stops the node from starting. There is no mode that skips the policy.

## Content the owner did not write

Once a file, web page, tool result or another device's memory is in a conversation, every later request in that
conversation needs at least CONFIRM, even normally SAFE ones, and the approval says why. Code changes written by a
model are treated the same way. Tasks from a paired device without the `approve` scope count as untrusted too.

## Approvals

- Shown on every online paired device with the `approve` scope and on the device that runs the task.
- Show the exact command or diff, expire after 120 seconds and work once.
- Signed with the answering device's key and bound to the task and a hash of the action.
- The PIN is typed, never spoken, and is not logged. Five wrong tries lock it for a minute, then longer each time.
- With no PIN set, CONFIRM_PIN actions are refused.

Approving `run_and_fix_project` covers rerunning its one test command. Each code change needs its own approval.

## Audit log

`<node data>/audit.db` records each request, decision, approver and result. The database refuses changes and
deletions, and entries are chained by hash so that edits to the file show up. If an entry cannot be written, the
action does not run.

## Commands

```bash
jarvis-node stop-all      # cancel running and queued tasks on every reachable device
jarvis-node resume-all
```

`stop-all` prints what each device confirmed. Offline devices stop when they reconnect. Control API, on the device
itself: `POST /pin`, `POST /policy/projects`, `GET /policy`, `GET /audit`.

## Limits

- Pattern rules cannot recognise every harmful command. An unrecognised one is still CONFIRM with the full command
  shown, so the owner is the last check.
- Text the owner pastes into a chat counts as the owner's own.
- Someone with full control of a machine can replace the whole audit file or cut entries off its end.
- The optional hub authenticates the owner and checks the PIN itself. Its answers are not signed by a device key,
  and it can only answer for tasks it sent.
- The hub dashboard and the Android app have no approval screen. Use the node page of the dashboard.
