"""Smoke test for per-task Stop on a phone-sized browser, against a running hub + agent.

1. Starts a 60-second `sleep` task (with one child) on --device via scripts/start_test_task.py logic.
2. Records the shell and child PIDs under --agent-pid.
3. Signs in on a Pixel-7-sized headless Chrome, opens /tasks and taps Stop.
4. Records every status label shown, then checks the PIDs have exited and the API
   reports CANCELLED with outcome STOPPED (i.e. confirmed by the device).

Optional --freeze-agent: SIGSTOP the agent before tapping Stop to show
"Stop unconfirmed", then SIGCONT it and wait for the confirmed "Stopped".

    SMOKE_PW=... python scripts/smoke_task_stop.py --hub http://localhost:8777 --device <id> --agent-pid <pid>

Needs Playwright (`pip install playwright`) and Chrome at /usr/bin/google-chrome.
"""

import argparse
import os
import signal
import subprocess
import sys
import time

import httpx
import psutil
from playwright.sync_api import sync_playwright


def alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--agent-pid", type=int, required=True)
    ap.add_argument("--freeze-agent", action="store_true")
    args = ap.parse_args()
    password = os.environ["SMOKE_PW"]

    started = subprocess.run(
        [sys.executable, "scripts/start_test_task.py", "--hub", args.hub, "--device", args.device, "--password-stdin"],
        input=password + "\n", capture_output=True, text=True, check=True,
    )
    task_id = started.stdout.strip().splitlines()[-1]
    print(f"task {task_id} started and approved")

    deadline = time.time() + 15
    shell = None
    while time.time() < deadline and shell is None:
        for child in psutil.Process(args.agent_pid).children():
            if "sleep 60" in " ".join(child.cmdline()) and len(child.children()) >= 2:
                shell = child
        time.sleep(0.1)
    assert shell, "task process not found under the agent"
    pids = [shell.pid, *(c.pid for c in shell.children(recursive=True))]
    print(f"running: shell PID {shell.pid}, children {pids[1:]}")
    for pid in pids:
        print("  ", subprocess.run(["ps", "-o", "pid,ppid,pgid,etime,cmd", "-p", str(pid)],
                                   capture_output=True, text=True).stdout.strip().splitlines()[-1])

    labels = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True)
        ctx = browser.new_context(**p.devices["Pixel 7"])
        page = ctx.new_page()
        page.goto(f"{args.hub}/devices")
        page.fill("input[name=username]", "owner")
        page.fill("input[name=password]", password)
        page.click("button[type=submit]")
        page.wait_for_selector("text=Running tasks:", timeout=15000)
        page.wait_for_selector("[data-testid=device-workloads] >> text=1", timeout=15000)
        print("devices page: Running tasks: 1")

        page.goto(f"{args.hub}/tasks")
        card = page.locator(f"li[data-task-id='{task_id}']")
        status = card.locator("[data-testid=task-status]")
        status.filter(has_text="Running").wait_for(timeout=15000)
        button = card.get_by_role("button", name="Stop")
        box = button.bounding_box()
        print(f"Stop button: {box['width']:.0f}x{box['height']:.0f} px on a {ctx.pages[0].viewport_size} viewport")

        if args.freeze_agent:
            os.kill(args.agent_pid, signal.SIGSTOP)
            print("agent frozen (SIGSTOP)")
        t0 = time.time()
        button.tap()
        last = None
        final = "Stopped"
        deadline = time.time() + (60 if args.freeze_agent else 20)
        resumed = False
        while time.time() < deadline:
            text = status.inner_text()
            if text != last:
                labels.append((round(time.time() - t0, 2), text))
                last = text
            if args.freeze_agent and text == "Stop unconfirmed" and not resumed:
                os.kill(args.agent_pid, signal.SIGCONT)
                resumed = True
                print("agent resumed (SIGCONT)")
            if text == final:
                break
            time.sleep(0.05)
        print("status labels seen after tapping Stop:", labels)
        page.reload()
        page.locator(f"li[data-task-id='{task_id}'] [data-testid=task-status]").filter(has_text=final).wait_for()
        print("after reload:", final, "|", page.locator(f"li[data-task-id='{task_id}'] [data-testid=task-stop-detail]").inner_text())
        page.goto(f"{args.hub}/devices")
        page.wait_for_selector("[data-testid=device-workloads] >> text=0", timeout=15000)
        print("devices page: Running tasks: 0")
        browser.close()

    gone = {pid: not alive(pid) for pid in pids}
    print("PIDs exited:", gone)
    http = httpx.Client(base_url=args.hub, headers={"origin": args.hub}, timeout=10)
    login = http.post("/auth/login", json={"username": "owner", "password": password})
    cookie = {"cookie": f"jarvis_session={login.cookies['jarvis_session']}"}
    task = http.get(f"/api/tasks/{task_id}", headers=cookie).json()
    print("API:", {k: task[k] for k in ("status", "cancel_outcome", "cancel_detail", "completed_at")})
    ok = all(gone.values()) and task["status"] == "CANCELLED" and task["cancel_outcome"] == "STOPPED" \
        and labels and labels[-1][1] == "Stopped" and "Running" not in [lbl for _, lbl in labels[1:]]
    if args.freeze_agent:
        ok = ok and "Stop unconfirmed" in [lbl for _, lbl in labels]
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
