# PHASE 14 — Multi-city network, pairing, unattended operation
Read CLAUDE.md first. Phase 13 must be complete.

## A. Deployment scripts (deploy/)
1. `deploy/install.sh` — detects Ubuntu or EndeavourOS/Arch; args: `--role hub|agent`
   - install Tailscale; `tailscale up --ssh --authkey $TS_AUTHKEY`
   - ufw: default deny incoming; allow in on tailscale0
   - create `/etc/jarvis/jarvis.env` (chmod 600): generated secrets (hub) or hub URL + pairing token (agent);
     `JARVIS_HOST` = this machine's Tailscale IPv4
   - mask sleep/suspend/hibernate/hybrid-sleep targets
   - set `RuntimeWatchdogSec=30` in `/etc/systemd/system.conf`
   - install + enable services; ensure `ollama.service` is enabled on the hub
   - print a manual checklist: BIOS "Restore on AC power loss = On", auto-login + screen lock, UPS on PC and router,
     disable auto-updates on EndeavourOS, Tailscale key expiry off in admin panel
2. `deploy/systemd/jarvis-brain.service` and `jarvis-agent.service`:
   `Restart=always`, `RestartSec=5`, After/Wants=`network-online.target tailscaled.service`,
   `EnvironmentFile=/etc/jarvis/jarvis.env`
3. `deploy/CHECK.md`: verification commands (`ss -tulpn`, `ufw status`, `systemctl status`, `tailscale status`, hang test).

## B. Pairing and identity
1. Each agent generates an Ed25519 key pair on first run; private key stored via `keyring`
   (file fallback at `~/.config/jarvis/` with chmod 600 on headless machines).
2. Hub endpoint creates a one-time pairing token (5-min expiry) + returns a QR payload
   `{hub_url, token, hub_pubkey_fingerprint}`. Dashboard shows the QR and a 6-digit code.
3. Agent pairs with the token, sends its public key + capabilities; hub issues short-lived JWTs (1 h) that the
   agent renews by signing a challenge with its key.
4. Scopes per device chosen at pairing: status, files_read, files_write, shell, screen_input, home_*.
   Router and task dispatch must reject tasks outside a device's scopes.
5. Revoke endpoint + dashboard button: revoked keys fail immediately, open WebSocket is closed.

## C. Surviving drop-outs
1. Agent WebSocket reconnect with exponential backoff (1s → 60s, jitter); buffer task output while offline, flush on reconnect.
2. Tasks on a device that goes offline → `WAITING_FOR_DEVICE`; resume or restart when its heartbeat returns.
3. Direct device-to-device file transfer over Tailscale: chunked, SHA-256 checked, resumable. Hub only brokers.

## D. Self-healing watchdog (`backend/app/services/recovery.py`)
- Device missing heartbeat > 5 min → ping over Tailscale → Wake-on-LAN via configured helper device
  → power-cycle smart plug via Home Assistant REST (`HA_URL`, `HA_TOKEN` env)
- Max 2 power cycles per device per hour. Every step in the audit log. Notifier interface (log for now).
- Per-device config: `wol_mac`, `helper_device_id`, `ha_plug_entity_id`.

## Tests
Pairing (valid, expired, reused token), scope enforcement, revoke, reconnect/backoff, task resume,
file transfer resume after a cut, recovery state machine (mock ping + HA). Simulate latency and drops.

## Done when
- Phone browser in Chennai (over Tailscale) sees both machines online in the dashboard
- A running task survives unplugging the agent's network for 2 minutes
- Killing the agent process → systemd restarts it within 10 s → it reconnects by itself

## Finish
Report + exact commands to run `install.sh` on the Bangalore and Coimbatore machines.
