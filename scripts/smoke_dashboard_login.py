"""Browser smoke test for owner login/logout against a running hub.

Checks: login screen when signed out, invalid login, intended page restored after
login, live socket connects, nothing stored in browser storage, hardened cookie,
open page drops to login when the session is revoked, logout, no reconnect loop.

Needs Playwright (`pip install playwright`) and Chrome at /usr/bin/google-chrome.
Run it with the hub's environment loaded, from the repo root:

    SMOKE_BASE=http://localhost:3000 SMOKE_PW='<owner password>' python scripts/smoke_dashboard_login.py

It runs `python -m backend.app.owner_cli revoke-sessions` against the same data dir.
"""
import os
import subprocess
import sys
import time

from playwright.sync_api import sync_playwright

BASE = os.environ["SMOKE_BASE"]
PW = os.environ["SMOKE_PW"]
results = []


def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name, flush=True)


def sign_in(page, password):
    page.fill("input[name=username]", "owner")
    page.fill("input[name=password]", password)
    page.click("button[type=submit]")



with sync_playwright() as p:
    browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True)
    ctx = browser.new_context()
    page = ctx.new_page()
    page.goto(f"{BASE}/tasks")
    page.wait_for_selector("text=Sign in to JARVIS", timeout=10000)
    check("signed-out user sees login at /tasks", True)

    sign_in(page, "wrong-password-xyz")
    page.wait_for_selector("text=Invalid username or password.", timeout=10000)
    check("invalid login shows error", True)

    sign_in(page, PW)
    page.wait_for_selector("h1:has-text('Tasks')", timeout=10000)
    check("after login the intended page (/tasks) is shown", page.url.endswith("/tasks"))
    page.wait_for_selector("text=WS Connected", timeout=10000)
    check("live socket connected after login", True)

    storage = page.evaluate("() => JSON.stringify([Object.keys(localStorage), Object.keys(sessionStorage), document.cookie])")
    check(f"nothing in localStorage/sessionStorage/document.cookie ({storage})", storage == '[[],[],""]')
    cookies = {c["name"]: c for c in ctx.cookies()}
    sc = cookies.get("jarvis_session")
    check("session cookie is HttpOnly + Secure + SameSite=Strict", sc and sc["httpOnly"] and sc["secure"] and sc["sameSite"] == "Strict")
    check("no credentials in URL", "password" not in page.url and "token" not in page.url)

    # Session ended server-side while the page is open (what expiry / reset does).
    subprocess.run([sys.executable, "-m", "backend.app.owner_cli", "revoke-sessions"], check=True, capture_output=True)
    page.wait_for_selector("text=Your session ended. Please sign in again.", timeout=15000)
    check("open page drops to login when the session is revoked", True)

    sign_in(page, PW)
    page.wait_for_selector("text=WS Connected", timeout=10000)
    page.get_by_role("button", name="Sign out").click()
    page.wait_for_selector("text=Signed out.", timeout=10000)
    check("sign out returns to login", True)
    page.reload()
    page.wait_for_selector("text=Sign in to JARVIS", timeout=10000)
    check("after reload still signed out", True)
    status = page.evaluate("() => fetch('/api/devices', {credentials: 'include'}).then(r => r.status)")
    check(f"API refuses requests after logout ({status})", status == 401)
    # No endless reconnects: count websocket attempts over 5 s while signed out.
    attempts = []
    page.on("websocket", lambda ws: attempts.append(ws.url))
    time.sleep(5)
    check(f"no websocket reconnect attempts while signed out ({len(attempts)})", len(attempts) == 0)
    browser.close()

print(f"{sum(ok for _, ok in results)}/{len(results)} passed")
sys.exit(0 if all(ok for _, ok in results) else 1)
