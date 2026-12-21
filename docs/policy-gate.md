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
- The PIN is typed, never spoken, and is not logged. Hub and devices store only its Argon2id hash and refuse to start
  with anything else in its place, including the scrypt hashes of earlier versions. Then set the PIN again: delete
  `pin.hash`, or make a new value with `python -m security.pin`.
- Five wrong PINs lock it for a minute, then twice as long each time, and the lock is written to the audit log. The hub
  counts for all clients together, a device for each approving device.
- Nothing is approved automatically. A hub, node or agent does not start when its environment or `policy.local.json`
  asks for that. Only `scripts/e2e_real_model.py` can, for its own throwaway nodes, and never a CONFIRM_PIN action.
- With no PIN set, CONFIRM_PIN actions are refused.

Approving `run_and_fix_project` covers rerunning its one test command. Each code change needs its own approval.

### On the hub dashboard

The page "Hub approvals" shows the action, the device, the diff with its line counts and the time left. Log in with
the cluster secret; the dashboard keeps only a token that expires, for that browser tab. Five wrong secrets lock login
and device registration for that address for 5 minutes, then twice as long each time. This is audited too.

The answer goes through the same check as one from a phone: the hub signs it with its own key, and the device
verifies signature, action, expiry and PIN in its policy gate. The device then tells the hub whether it accepted.
"Approved" is shown only after that. After a wrong PIN, or when the device does not reply, the request stays open.

- For CONFIRM_PIN the same PIN must be set on the hub (`JARVIS_OWNER_PIN_HASH`) and on the device (`POST /pin`, or
  the same variable for `jarvis-agent`).
- Devices keep the hub's key in `hubs.json`. After reinstalling the hub, remove its entry there, or the device
  refuses to connect.
- Hub and devices must be updated together: devices no longer accept the old unsigned answers.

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

## Project commands

Tests, starting an app and the fixer's own runs go through `agent/jarvis_agent/coding/sandbox.py`. Approving a project
therefore does not give its code the rest of the computer.

| | With bubblewrap (Linux) | Without it |
|---|---|---|
| Can change | the project folder; not its `.git` | everything you can change |
| Can see | the system and language tools; not the rest of your home folder | everything you can see |
| Network in tests | off, unless allowed for the project | on |
| Network for a started app | on, it has to be reachable | on |
| Credentials in the environment | removed | removed |
| Memory | half of the device's, 1 to 8 GB, unless set for the project | the same, if systemd is there; else per process |
| CPU time of tests | the time limit × the number of cores, per process | the same |

Install it with `sudo pacman -S bubblewrap` or `sudo apt install bubblewrap`. Ubuntu 24.04 and later also need an AppArmor
profile that lets `bwrap` create user namespaces. When it is missing or forbidden, commands still run, and the live
output and the reply carry a warning.

The owner changes the network and memory rules of a project on the node page, with the PIN. They are kept in
`project_rules.json` in the node's data folder, and every change or refused attempt is in the audit log.

Not covered: `run_shell_command` is not isolated; it always needs your approval. Started apps can use the network, so an
app can reach other services on this computer and in your network. Tests that need the network or Docker fail until the
network is allowed (Docker stays unavailable).

## Limits

- Pattern rules cannot recognise every harmful command. An unrecognised one is still CONFIRM with the full command
  shown, so the owner is the last check.
- Text the owner pastes into a chat counts as the owner's own.
- Someone with full control of a machine can replace the whole audit file or cut entries off its end.
- The hub can only answer for tasks it sent. Approvals for tasks between devices appear on the node page.
- The PIN typed on the hub dashboard goes through the hub to the device. Use the hub only over Tailscale, which
  encrypts both links; the hub itself speaks plain HTTP.
- The hub listens only on 127.0.0.1 or its Tailscale address (`JARVIS_HOST=tailscale`). `--unsafe-bind` lifts that.
  The nodes' own port for device-to-device links still listens on every network; it only accepts paired devices
  (mutual TLS) and pairing with a code.
- Lockouts are kept in memory: restarting the hub or a node ends them.
- A device remembers the hub's key on first contact. It cannot tell a false hub at that very first contact.
- The Android app has no approval screen yet.
