"""Start a harmless 60-second task on a device, for the per-task Stop acceptance test.

Signs in as the owner, creates a `sleep 60` task (with one child process) on the
chosen device and approves it, so it starts running. Then press Stop on the
Tasks page (e.g. from your phone) and watch it go "Stopping…" -> "Stopped".

    python scripts/start_test_task.py --hub https://jarvis-hub.tail1234.ts.net --device <device_id>

The password is asked for interactively (or read from stdin with --password-stdin);
it is never taken from the command line. Only standard library + httpx.
"""

import argparse
import getpass
import sys
import time

import httpx

COMMAND = "sleep 60 & sleep 60; wait"  # a shell with a child: both must be gone after Stop


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--hub", required=True, help="hub URL, e.g. https://jarvis-hub.tail1234.ts.net")
    parser.add_argument("--device", help="device_id of the agent to run on (omit to list devices)")
    parser.add_argument("--username", default="owner")
    parser.add_argument("--password-stdin", action="store_true")
    parser.add_argument("--origin", help="Origin header to send (default: the hub URL)")
    args = parser.parse_args()

    hub = args.hub.rstrip("/")
    password = sys.stdin.readline().rstrip("\n") if args.password_stdin else getpass.getpass("Owner password: ")
    http = httpx.Client(base_url=hub, headers={"origin": args.origin or hub}, timeout=15)
    login = http.post("/auth/login", json={"username": args.username, "password": password})
    if login.status_code != 200:
        print(f"Sign-in failed: {login.status_code} {login.text}", file=sys.stderr)
        return 1
    headers = {"X-CSRF-Token": login.json()["csrf_token"]}
    if not hub.startswith("https://"):  # Secure cookie is not sent over plain http: pass it explicitly
        headers["cookie"] = f"jarvis_session={login.cookies['jarvis_session']}"

    if not args.device:
        for dev in http.get("/api/devices", headers=headers).json():
            print(f"{dev['device_id']}\t{dev['name']}\t{dev['status']}\tconnected={dev['ws_connected']}")
        return 0

    task = http.post("/api/tasks", headers=headers, json={
        "title": "Acceptance test: sleep 60", "command": COMMAND, "target_device_id": args.device,
    }).json()
    task_id = task["task_id"]
    print(f"Task {task_id}: {task['status']} on {task.get('assigned_device_id')}")
    if task["status"] != "EXECUTING":
        print(f"Not dispatched: {task.get('error')}", file=sys.stderr)
        return 1

    deadline = time.time() + 20
    while time.time() < deadline:
        pending = [a for a in http.get("/api/approvals/pending", headers=headers).json() if a["task_id"] == task_id]
        if pending:
            approval_id = pending[0]["approval_id"]
            http.post(f"/api/approvals/{approval_id}/resolve", headers=headers,
                      json={"approval_id": approval_id, "approved": True}).raise_for_status()
            print(f"Approved {approval_id}. The command is running for 60 s: press Stop on the Tasks page now.")
            print(task_id)
            return 0
        time.sleep(0.3)
    print("No approval request arrived from the device within 20 s.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
