# How devices work together

Every device runs its own complete node: identity, model, memory, policy and executor. There is no server. Any
device can ask any paired device to do something, and the device that does the work decides whether it may.

```
 phone node ──── WebSocket over mutual TLS 1.3 ──── laptop node
     │                (LAN or Tailscale)                 │
 owner's screen                                  policy gate ─> tools
```

## Identity and pairing

Each device has a permanent Ed25519 key. Its device id and its TLS certificate are derived from that key.

1. One device shows an 8-character code (or a QR code). It works once, for 5 minutes and 5 attempts.
2. The other device connects, and both run SPAKE2 with the code as password. Listening reveals nothing about the
   code, and someone in the middle gets one guess per attempt.
3. Each stores the other's certificate and the permissions the owner chose.

Both screens can show the same six digits for an extra check. Revoking a device is permanent and cuts it off at once.

## Links

- TLS 1.3 only. Each side accepts exactly the certificates of paired devices. There is no certificate authority.
- Without a certificate, a connection can only start pairing.
- The trust store is checked again for every message.
- The same link is used on the LAN and over Tailscale. On the LAN, devices find each other with mDNS
  (`_jarvis._tcp`). Elsewhere, pair using the Tailscale IP or MagicDNS name, for example
  `gpu-pc.tail1234.ts.net:47470`. Discovery is only a hint; it gives no trust.

## Messages

Schemas are in `shared/protocols.py` and carry a version. Unknown versions and fields are refused.

| Message | Purpose |
|---|---|
| `TaskRequest` | Ask for work. Signed by the sender, for one target device, with an expiry and a list of permitted operations |
| `TaskUpdate` | Live output |
| `TaskResult` | The outcome |
| `ApprovalRequest` / `ApprovalResponse` | Ask the owner; signed answer ([policy gate](policy-gate.md)) |
| `CapabilityAdvert` | OS, CPU, RAM, GPU, battery, models, project names, online or stopped. Sent on connect and every minute, only to devices with the `status` scope |

**Only a signed `TaskRequest` can start work,** and every step still passes the policy gate on the target. Chat from
another device is answered by a model without tools, whatever the text says.

How a request becomes steps, a device and a model is described in [planning.md](planning.md).

## When a device is offline

A submitted task is stored on the sending device and the user is told: "gpu is offline. The task is waiting here…".
It is sent when the device reconnects, also after a restart of the sender. After 6 hours (adjustable, at most 7 days)
it expires and nothing runs. A task id runs at most once. If a device loses power during a task, the task is reported
as interrupted and is not repeated.

An emergency stop cancels waiting tasks as well.

Approval answers, cancellations and emergency stops are also stored (`mesh/control.py`, `control.db`) and sent again at
every reconnect until the device confirms them. Until then the node page and `GET /control` show them as "unconfirmed",
with the reason. Stops are sent before cancellations, and cancellations before approvals. An emergency stop withdraws
approvals that were still waiting.

- An approval answer is valid as long as the question, a cancellation or stop for 7 days. One that expires stays
  "unconfirmed": nobody knows whether the device did it.
- The receiving device remembers what it has done, so a repeated message has no second effect. It also refuses a
  cancelled task that arrives after its cancellation.
- A PIN is never stored. If this device restarts before such an answer arrives, the answer is withdrawn and has to be
  given again.
- A device with an older version of JARVIS obeys these messages but never confirms them, so they stay "unconfirmed".

## Moving from the previous version

Links used a custom encrypted message format before. Devices paired with it must be paired once more, because their
certificates were never exchanged.

## Limits

- Tested with several nodes on one computer. Not yet tested between two physical machines, over Tailscale, or with
  multicast blocked by a router.
- The short gap between revoking a device and its next connection attempt is handled after the TLS handshake: the
  handshake succeeds until the listener restarts, then the connection is closed before any message is processed.
- The `spake2` package is written in Python and does not run in constant time.
