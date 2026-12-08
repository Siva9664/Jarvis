# JARVIS build prompts

Run these in Claude Code (or Cursor) from the repo root, one at a time.
Start the next phase only after reading the previous phase's report.

| Order | File | Phase |
| --- | --- | --- |
| 1 | `phase-13-cleanup.md` | Clean-up and hardening |
| 2 | `phase-14-network-pairing.md` | Multi-city network, pairing, unattended operation |
| 3 | `phase-15-hero-demo.md` | Hero demo slice |

`CLAUDE.md` in the repo root holds the shared project context; Claude Code reads it automatically.

How to run a phase:

```
Read docs/prompts/phase-13-cleanup.md and execute it fully.
```

## Before Phase 14
- Reusable Tailscale auth key (Tailscale admin panel → Keys).
- BIOS on both machines: "Restore on AC power loss" = Power On.
- Check the routers in Bangalore and Coimbatore: delete any port forwards to the machines.

## Before Phase 15
- Android SDK installed on the GPU machine.
- Home Assistant running, with a long-lived access token and one light or smart plug.
