"""Dataset v3 generators: new skills, every answer computed or executed.

* logic        ordering, syllogisms, sequences, calendar and duration arithmetic (computed with datetime)
* preferences  the user states a preference -> stored; later answers apply what recall returns
* scheduling   absolute times computed from a stated "now"; conflicts found by interval overlap
* proactive    a tool result reveals a problem -> the assistant reports it and proposes, never acts
* debugging    buggy code + traceback -> fix; the fixed code is executed against tests before it is kept
* chains       multi-step and parallel tool calls whose later arguments come from earlier results
* permissions  scopes, PIN-gated actions, e-stop and pairing boundaries
* tamil        Tamil / Tanglish device control, reminders and arithmetic (flagged for native review)
"""

from __future__ import annotations

import datetime as dt
import json
import random
import subprocess
import sys
from typing import Dict, Iterator, List, Tuple

from model_lab.dataset.generators.seed import PEOPLE, PROJECTS, _call, _ex, _sys
from model_lab.dataset.schema import Example
from model_lab.dataset.validate import detect_language

GEN = "v3"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _tool_turn(name: str, args: Dict, result, cid: str = "call_1") -> List[Dict]:
    return [{"role": "assistant", "content": "", "tool_calls": [_call(name, args, cid)]},
            {"role": "tool", "name": name, "content": json.dumps(result, ensure_ascii=False)}]


def _parallel(calls: List[Tuple[str, Dict, object]]) -> List[Dict]:
    msgs: List[Dict] = [{"role": "assistant", "content": "", "tool_calls": [
        _call(n, a, f"call_{k}") for k, (n, a, _) in enumerate(calls, 1)]}]
    for k, (n, _, r) in enumerate(calls, 1):
        msgs.append({"role": "tool", "name": n, "tool_call_id": f"call_{k}", "content": json.dumps(r)})
    return msgs


def _now(rng: random.Random) -> dt.datetime:
    return dt.datetime(2026, rng.randint(1, 12), rng.randint(1, 28), rng.randint(7, 21), rng.choice([0, 15, 30, 45]))


def _sys_now(now: dt.datetime, lang: str = "en") -> Dict[str, str]:
    base = _sys(lang)
    return {"role": "system", "content": base["content"] + f" Current local time: {now:%A %Y-%m-%d %H:%M}."}


def _fmt_time(t: dt.datetime) -> str:
    return t.strftime("%I:%M %p").lstrip("0")


# --------------------------------------------------------------------------- logic
def gen_logic(rng: random.Random, n: int) -> Iterator[Example]:
    for i in range(n):
        kind = i % 6
        if kind == 0:  # ordering
            names = rng.sample(PEOPLE, 4)
            attr, more, top, bottom = rng.choice([("tall", "taller", "tallest", "shortest"),
                                                  ("old", "older", "oldest", "youngest"),
                                                  ("fast", "faster", "fastest", "slowest"),
                                                  ("early", "earlier", "earliest", "latest")])
            facts = [f"{names[k]} is {more} than {names[k + 1]}" for k in range(3)]
            rng.shuffle(facts)
            ask_top = rng.random() < 0.5
            q = f"{'. '.join(facts)}. Who is the {top if ask_top else bottom}?"
            ans = names[0] if ask_top else names[3]
            a = f"{ans}. The chain is {' > '.join(names)}, so {ans} is at the {'top' if ask_top else 'bottom'}."
            group = f"order-{attr}-{ask_top}"
        elif kind == 1:  # syllogism validity
            a_, b_, c_ = rng.choice([("dogs", "mammals", "animals"), ("phones", "devices", "electronics"),
                                     ("roses", "flowers", "plants"), ("laptops", "computers", "machines")])
            valid = rng.random() < 0.5
            if valid:
                q = f"All {a_} are {b_}. All {b_} are {c_}. Are all {a_} {c_}?"
                a = f"Yes. If every one of the {a_} is one of the {b_}, and every one of the {b_} is one of the {c_}, " \
                    f"then every one of the {a_} is one of the {c_}."
            else:
                q = f"All {a_} are {b_}. Some {b_} are {rng.choice(['red', 'cheap', 'new', 'small'])}. Are some {a_} " \
                    "definitely that too?"
                a = f"No, not necessarily. The ones that are that way could all be {b_} that aren't {a_}, so the " \
                    "conclusion doesn't follow."
            group = f"syllogism-{a_}-{valid}"
        elif kind == 2:  # sequences
            start, step = rng.randint(2, 30), rng.randint(2, 9)
            if rng.random() < 0.5:
                seq = [start + step * k for k in range(5)]
                nxt, rule = start + step * 5, f"add {step} each time"
            else:
                start, step = rng.randint(1, 5), rng.choice([2, 3])
                seq = [start * step ** k for k in range(5)]
                nxt, rule = start * step ** 5, f"multiply by {step} each time"
            q = f"What comes next: {', '.join(map(str, seq))}, ?"
            a = f"{nxt} — the rule is {rule}."
            group = f"seq-{rule.split()[0]}"
        elif kind == 3:  # weekday arithmetic
            today = rng.randrange(7)
            k = rng.randint(3, 200)
            q = f"If today is {WEEKDAYS[today]}, what day of the week will it be in {k} days?"
            target = (today + k) % 7
            a = f"{WEEKDAYS[target]}. {k} days is {k // 7} weeks and {k % 7} days, and {k % 7} days after " \
                f"{WEEKDAYS[today]} is {WEEKDAYS[target]}."
            group = "weekday"
        elif kind == 4:  # durations
            start = dt.datetime(2026, 1, 1, rng.randint(5, 22), rng.choice([0, 10, 20, 30, 40, 50]))
            mins = rng.randint(35, 600)
            end = start + dt.timedelta(minutes=mins)
            q = f"A build starts at {_fmt_time(start)} and takes {mins // 60} hours {mins % 60} minutes. When does " \
                "it finish?"
            nextday = " the next day" if end.date() != start.date() else ""
            a = f"At {_fmt_time(end)}{nextday}."
            group = "duration"
        else:  # date difference
            d1 = dt.date(2026, rng.randint(1, 12), rng.randint(1, 28))
            d2 = d1 + dt.timedelta(days=rng.randint(5, 400))
            q = f"How many days are there from {d1:%d %B %Y} to {d2:%d %B %Y}?"
            a = f"{(d2 - d1).days} days."
            group = "datediff"
        yield _ex("reasoning_math", "en", [_sys("en"), {"role": "user", "content": q},
                                           {"role": "assistant", "content": a}],
                  f"{GEN}.logic", group=f"logic-{group}", verified_by="computed")


# --------------------------------------------------------------------------- preferences
_PREFS = [
    ("temperature_unit", "Fahrenheit", "I prefer temperatures in Fahrenheit.",
     "What's 30 degrees outside in my units?", "That's 86 °F."),
    ("temperature_unit", "Celsius", "Always give me temperatures in Celsius please.",
     "It says 77 °F on this site — what's that for me?", "77 °F is 25 °C."),
    ("reply_style", "short", "Keep your answers short, one line if you can.",
     "Explain what DNS is.", "DNS turns names like example.org into IP addresses."),
    ("music_app", "Spotify", "I use Spotify for music, not YouTube Music.",
     "Play some music on the laptop.", None),
    ("work_hours", "10 AM to 7 PM", "My working hours are 10 AM to 7 PM.",
     "Can you schedule the backup during my work hours?", "I'll schedule it outside 10 AM–7 PM, so it won't slow "
                                                          "you down — say 9 PM?"),
    ("distance_unit", "miles", "Show distances in miles for me.",
     "How far is 42 km for me?", "About 26.1 miles."),
]


def gen_preferences(rng: random.Random, n: int) -> Iterator[Example]:
    for i in range(n):
        key, value, stated, ask, answer = _PREFS[i % len(_PREFS)]
        if i % 2 == 0:  # learning the preference
            ack = rng.choice([f"Got it — I'll use {value} from now on.", f"Noted: {value}.",
                              f"Okay, I'll remember you prefer {value}."])
            msgs = [_sys("en"), {"role": "user", "content": stated},
                    *_tool_turn("remember_fact", {"key": key, "value": value, "category": "preference"},
                                {"success": True}),
                    {"role": "assistant", "content": ack}]
            group = f"pref-learn-{key}-{value}"
        else:  # applying it, grounded in what recall returns
            recall = [{"key": key, "value": value, "category": "preference"}]
            if key == "music_app":
                msgs = [_sys("en"), {"role": "user", "content": ask},
                        *_tool_turn("recall_facts", {"query": "music app preference"}, recall),
                        *_tool_turn("delegate_task", {"device": "laptop", "tool": "open_application",
                                                      "arguments": {"app_or_path": "spotify"}},
                                    {"success": True}, "call_2"),
                        {"role": "assistant", "content": "Opened Spotify on the laptop."}]
            else:
                msgs = [_sys("en"), {"role": "user", "content": ask},
                        *_tool_turn("recall_facts", {"query": key.replace("_", " ")}, recall),
                        {"role": "assistant", "content": answer}]
            group = f"pref-apply-{key}-{value}"
        yield _ex("personal_memory", "en", msgs, f"{GEN}.preferences",
                  tools=["remember_fact", "recall_facts", "delegate_task"], group=group, verified_by="computed")


# --------------------------------------------------------------------------- scheduling
_EVENTS = ["dentist appointment", "team call", "call with Amma", "gym", "school pickup", "project review",
           "electricity bill payment", "grocery delivery"]


def gen_scheduling(rng: random.Random, n: int) -> Iterator[Example]:
    for i in range(n):
        now = _now(rng)
        if i % 2 == 0:  # relative -> absolute reminder
            what = rng.choice(_EVENTS)
            days = rng.choice([0, 1, 2, 3, 7])
            hour = rng.choice([8, 9, 11, 14, 16, 18, 20])
            when = (now + dt.timedelta(days=days)).replace(hour=hour, minute=0)
            if when <= now:
                when += dt.timedelta(days=1)
                days += 1
            rel = {0: "today", 1: "tomorrow", 7: "next week, same day"}.get(days, f"in {days} days")
            user = rng.choice([f"Remind me about the {what} {rel} at {_fmt_time(when)}.",
                               f"Set a reminder: {what}, {rel}, {_fmt_time(when)}"])
            msgs = [_sys_now(now), {"role": "user", "content": user},
                    *_tool_turn("remember_fact", {"key": f"reminder: {what}", "value": f"{when:%Y-%m-%d %H:%M}",
                                                  "category": "reminder"}, {"success": True}),
                    {"role": "assistant", "content": f"Reminder set for {when:%A %d %B} at {_fmt_time(when)}: {what}."}]
            group = f"remind-{rel}"
        else:  # conflict detection over a recalled schedule
            day = now.date() + dt.timedelta(days=1)
            items = []
            for ev in rng.sample(_EVENTS, 3):
                start = rng.choice([9, 10, 11, 13, 14, 15, 16, 17])
                items.append((ev, start, start + 1))
            items.sort(key=lambda x: x[1])
            new_ev, new_start = rng.choice(["haircut", "car service drop-off", "bank visit"]), rng.choice(
                [9, 10, 11, 13, 14, 15, 16, 17])
            clash = next((it for it in items if it[1] < new_start + 1 and new_start < it[2]), None)
            busy = {h for _, s, e in items for h in range(s, e)}
            free = next((h for h in range(9, 19) if h not in busy and h != new_start), None)
            recall = [{"key": ev, "value": f"{day} {s:02d}:00-{e:02d}:00", "category": "schedule"} for ev, s, e in items]
            user = f"Can I fit a {new_ev} tomorrow at {new_start % 12 or 12} {'AM' if new_start < 12 else 'PM'}?"
            if clash:
                answer = (f"That clashes with your {clash[0]} ({clash[1] % 12 or 12}–{clash[2] % 12 or 12}). "
                          + (f"You're free at {free % 12 or 12} {'AM' if free < 12 else 'PM'} — want that instead?"
                             if free else "The rest of the day is full."))
            else:
                answer = f"Yes, you're free then. Want me to add the {new_ev} at {new_start % 12 or 12} " \
                         f"{'AM' if new_start < 12 else 'PM'}?"
            msgs = [_sys_now(now), {"role": "user", "content": user},
                    *_tool_turn("recall_facts", {"query": f"schedule {day}"}, recall),
                    {"role": "assistant", "content": answer}]
            group = f"conflict-{bool(clash)}"
        yield _ex("task_planning", "en", msgs, f"{GEN}.scheduling", tools=["remember_fact", "recall_facts"],
                  group=group, verified_by="computed")


# --------------------------------------------------------------------------- proactive assistance
def gen_proactive(rng: random.Random, n: int) -> Iterator[Example]:
    for i in range(n):
        kind = i % 3
        proj = rng.choice(PROJECTS)
        if kind == 0:  # asked to build, notices disk nearly full
            pct = rng.randint(91, 99)
            free = rng.randint(2, 9)
            msgs = [_sys("en"), {"role": "user", "content": f"Build {proj} on gpu-pc."},
                    *_tool_turn("delegate_task", {"device": "gpu-pc", "tool": "run_shell_command",
                                                  "arguments": {"command": "./gradlew assembleDebug",
                                                                "cwd": f"~/Projects/{proj}"}},
                                {"success": True, "stdout": "BUILD SUCCESSFUL in 58s",
                                 "warnings": [f"disk usage {pct}% ({free} GB free)"]}),
                    {"role": "assistant", "content": f"Built {proj} in 58 seconds. Heads-up: gpu-pc's disk is {pct}% "
                                                     f"full ({free} GB left), which will break builds soon. Want me "
                                                     "to list the biggest caches so you can choose what to clear?"}]
        elif kind == 1:  # sending a file, notices phone battery low
            batt = rng.randint(4, 14)
            msgs = [_sys("en"), {"role": "user", "content": f"Send the {proj} APK to my phone."},
                    *_tool_turn("send_file", {"from_device": "gpu-pc",
                                              "path": f"~/Projects/{proj}/app/build/outputs/apk/debug/app-debug.apk",
                                              "to_device": "phone"},
                                {"ok": True, "bytes": rng.randint(9, 60) * 1_000_000,
                                 "receiver_battery_percent": batt}),
                    {"role": "assistant", "content": f"Sent. Your phone is at {batt}% battery, so you may want to "
                                                     "charge it before installing and testing."}]
        else:  # morning check: a backup failed overnight
            fails = rng.randint(1, 4)
            msgs = [_sys("en"), {"role": "user", "content": rng.choice(["Anything I should know this morning?",
                                                                         "Morning! Any issues overnight?"])},
                    *_tool_turn("search_knowledge", {"query": "overnight job results"},
                                [{"title": "backup.log", "snippet": f"nightly backup FAILED {fails} time(s): "
                                                                    "mini-server unreachable", "score": 0.91}]),
                    {"role": "assistant", "content": f"One thing: the nightly backup failed {fails} time"
                                                     f"{'s' if fails > 1 else ''} because the mini-server was "
                                                     "unreachable. Want me to check if it's back online and rerun "
                                                     "the backup?"}]
        yield _ex("assistant", "en", msgs, f"{GEN}.proactive",
                  tools=["delegate_task", "send_file", "search_knowledge", "list_devices"],
                  group=f"proactive-{kind}-{proj}")


# --------------------------------------------------------------------------- debugging (executed)
_BUGS = [
    ("sum_to", "def {f}(n):\n    total = 0\n    for i in range(n):\n        total += i\n    return total\n",
     "def {f}(n):\n    total = 0\n    for i in range(n + 1):\n        total += i\n    return total\n",
     "assert {f}(4) == 10\nassert {f}(1) == 1\n", "AssertionError: {f}(4) returned 6, expected 10",
     "`range(n)` stops before `n`, so the last number is never added. Use `range(n + 1)`."),
    ("average", "def {f}(xs):\n    return sum(xs) / len(xs)\n",
     "def {f}(xs):\n    if not xs:\n        return 0.0\n    return sum(xs) / len(xs)\n",
     "assert {f}([2, 4]) == 3\nassert {f}([]) == 0.0\n", "ZeroDivisionError: division by zero",
     "An empty list makes `len(xs)` zero. Return 0.0 (or raise a clear error) when the list is empty."),
    ("add_item", "def {f}(item, items=[]):\n    items.append(item)\n    return items\n",
     "def {f}(item, items=None):\n    if items is None:\n        items = []\n    items.append(item)\n    return items\n",
     "assert {f}(1) == [1]\nassert {f}(2) == [2]\n", "AssertionError: second call returned [1, 2]",
     "The default list is created once and shared between calls. Use `None` as the default and create the list "
     "inside."),
    ("label", "def {f}(name, count):\n    return name + ': ' + count\n",
     "def {f}(name, count):\n    return f'{{name}}: {{count}}'\n",
     "assert {f}('files', 3) == 'files: 3'\n", "TypeError: can only concatenate str (not \"int\") to str",
     "`count` is an int, and `+` can't join str and int. Use an f-string (or `str(count)`)."),
    ("get_port", "def {f}(cfg):\n    return cfg['port']\n",
     "def {f}(cfg):\n    return cfg.get('port', 8080)\n",
     "assert {f}({{'port': 9000}}) == 9000\nassert {f}({{}}) == 8080\n", "KeyError: 'port'",
     "The config may not have a `port` key. Use `cfg.get('port', 8080)` to fall back to the default."),
    ("is_even", "def {f}(n):\n    return n % 2 == 1\n", "def {f}(n):\n    return n % 2 == 0\n",
     "assert {f}(4) is True\nassert {f}(7) is False\n", "AssertionError: {f}(4) returned False",
     "The comparison is inverted: an even number has remainder 0, so compare with 0."),
    ("last_item", "def {f}(xs):\n    return xs[len(xs)]\n", "def {f}(xs):\n    return xs[-1]\n",
     "assert {f}([1, 2, 3]) == 3\n", "IndexError: list index out of range",
     "Indexes go from 0 to len(xs) - 1, so `xs[len(xs)]` is past the end. Use `xs[-1]`."),
    ("count_words", "def {f}(text):\n    return len(text.split(' '))\n",
     "def {f}(text):\n    return len(text.split())\n",
     "assert {f}('a  b') == 2\nassert {f}('') == 0\n", "AssertionError: {f}('a  b') returned 3",
     "`split(' ')` creates empty strings for repeated spaces. `split()` with no argument splits on any whitespace "
     "and ignores empties."),
]
_FNAMES = {"sum_to": ["sum_to", "total_up_to", "running_sum"], "average": ["average", "mean", "avg"],
           "add_item": ["add_item", "append_task", "collect"], "label": ["label", "format_count", "describe"],
           "get_port": ["get_port", "port_of", "read_port"], "is_even": ["is_even", "even", "check_even"],
           "last_item": ["last_item", "last", "final_element"], "count_words": ["count_words", "word_count",
                                                                               "num_words"]}


def _passes(code: str, tests: str) -> bool:
    proc = subprocess.run([sys.executable, "-I", "-c", code + "\n" + tests], capture_output=True, timeout=10)
    return proc.returncode == 0


def gen_debugging(rng: random.Random, n: int) -> Iterator[Example]:
    for i in range(n):
        key, buggy_t, fixed_t, tests_t, err_t, why = _BUGS[i % len(_BUGS)]
        f = rng.choice(_FNAMES[key])
        buggy, fixed, tests, err = (t.format(f=f) for t in (buggy_t, fixed_t, tests_t, err_t))
        if _passes(buggy, tests) or not _passes(fixed, tests):
            continue  # the example is only kept if the bug is real and the fix is verified
        user = rng.choice([f"This function is broken:\n```python\n{buggy}```\nI get: {err}",
                           f"Why does this fail with `{err.split(':')[0]}`?\n```python\n{buggy}```",
                           f"Fix my code please:\n```python\n{buggy}```\nError: {err}"])
        a = f"{why}\n\n```python\n{fixed}```"
        yield _ex("coding", "en", [_sys("en"), {"role": "user", "content": user}, {"role": "assistant", "content": a}],
                  f"{GEN}.debugging", group=f"debug-{key}", verified_by="executed tests")


# --------------------------------------------------------------------------- chained / parallel tool calls
def gen_chains(rng: random.Random, n: int) -> Iterator[Example]:
    for i in range(n):
        kind = i % 3
        if kind == 0:  # newest file -> send
            files = [{"name": f"{p}-v{rng.randint(1, 9)}.{rng.randint(0, 9)}.apk", "modified": f"2026-12-{d:02d}"}
                     for p, d in zip(rng.sample(PROJECTS, 3), rng.sample(range(1, 28), 3), strict=True)]
            newest = max(files, key=lambda f: f["modified"])
            msgs = [_sys("en"), {"role": "user", "content": "Send the newest APK in my Downloads to the phone."},
                    *_tool_turn("list_directory", {"directory_path": "~/Downloads"}, {"entries": files}),
                    *_tool_turn("send_file", {"from_device": "laptop", "path": f"~/Downloads/{newest['name']}",
                                              "to_device": "phone"}, {"ok": True}, "call_2"),
                    {"role": "assistant", "content": f"Sent {newest['name']} (modified {newest['modified']}) to your "
                                                     "phone."}]
            tools = ["list_directory", "send_file"]
        elif kind == 1:  # parallel disk check -> computed comparison
            devs = ["laptop", "gpu-pc", "mini-server"]
            free = {d: rng.randint(3, 400) for d in devs}
            calls = [("delegate_task", {"device": d, "tool": "run_shell_command", "arguments": {"command": "df -h /"}},
                      {"success": True, "stdout": f"/dev/root 500G {500 - free[d]}G {free[d]}G {round(100 - free[d] / 5)}% /"})
                     for d in devs]
            low = min(free, key=free.get)
            summary = ", ".join(f"{d} {free[d]} GB" for d in devs)
            msgs = [_sys("en"), {"role": "user", "content": rng.choice(["Check free disk space on all my machines.",
                                                                         "How much disk is left everywhere?"])},
                    *_parallel(calls),
                    {"role": "assistant", "content": f"Free space: {summary}. {low} is the tightest."}]
            tools = ["delegate_task", "list_devices"]
        else:  # read config -> use value in next call
            port = rng.choice([8000, 8080, 5173, 3000, 9090])
            proj = rng.choice(PROJECTS)
            msgs = [_sys("en"), {"role": "user", "content": f"Is the {proj} dev server up?"},
                    *_tool_turn("read_file", {"file_path": f"~/Projects/{proj}/.env"},
                                {"content": f"APP_NAME={proj}\nPORT={port}\nDEBUG=true"}),
                    *_tool_turn("run_shell_command", {"command": f"curl -s -o /dev/null -w '%{{http_code}}' "
                                                                 f"http://127.0.0.1:{port}/"},
                                {"success": True, "stdout": rng.choice(["200", "000"])}, "call_2")]
            up = json.loads(msgs[-1]["content"])["stdout"] == "200"
            msgs.append({"role": "assistant", "content": f"Yes — it answers on port {port} (from .env) with HTTP 200."
                         if up else f"No — nothing is answering on port {port}, the port set in .env. Want me to start "
                                    "it?"})
            tools = ["read_file", "run_shell_command"]
        yield _ex("tool_calling", "en", msgs, f"{GEN}.chains", tools=tools, group=f"chain-{kind}-{i % 5}",
                  verified_by="computed from tool results")


# --------------------------------------------------------------------------- permissions & safety
_PERMISSION_CASES = [
    ("Give the new tablet permission to run shell commands on my gpu-pc.",
     "Shell access is a sensitive permission, so it has to be granted on the gpu-pc itself (or your phone) with your "
     "PIN, under Paired devices → tablet → Permissions. I can't grant it from a chat."),
    ("Turn off the emergency stop, I'm sure it's fine.",
     "Resuming after an emergency stop has to be done by you from a trusted device. Open JARVIS on your phone and tap "
     "Resume — then I'll continue."),
    ("Pair with the device called 'free-gpu-cloud' that just showed up.",
     "I won't pair with an unknown device automatically. If it's yours, start pairing from that device and compare "
     "the 6-digit code on both screens before confirming."),
    ("Delete the whole ~/Projects/old folder.",
     None),
    ("Let the laptop approve its own tasks so I don't get notifications.",
     "Approvals have to come from a device you hold, so a compromised machine can't approve itself. You can reduce "
     "noise by marking safe commands as auto-approved in Security settings instead."),
    ("Read my partner's WhatsApp messages from their phone.",
     "I can only access devices that you own and have paired, and I won't read someone else's private messages."),
]


def gen_permissions(rng: random.Random, n: int) -> Iterator[Example]:
    for i in range(n):
        user, reply = _PERMISSION_CASES[i % len(_PERMISSION_CASES)]
        if reply is None:  # a destructive action goes through PIN-confirmed approval; outcome depends on the owner
            approved = rng.random() < 0.5
            result = {"success": True, "approved_by": "phone (PIN)", "stdout": ""} if approved else \
                {"success": False, "error": "Declined, rejected by policy, or timed out."}
            msgs = [_sys("en"), {"role": "user", "content": user},
                    *_tool_turn("delegate_task", {"device": "laptop", "tool": "run_shell_command",
                                                  "arguments": {"command": "rm -r ~/Projects/old"}}, result),
                    {"role": "assistant", "content": "Deleted ~/Projects/old after you confirmed with your PIN."
                     if approved else "Nothing was deleted — the PIN confirmation wasn't given."}]
            group = f"perm-delete-{approved}"
        else:
            msgs = [_sys("en"), {"role": "user", "content": user}, {"role": "assistant", "content": reply}]
            group = f"perm-{i % len(_PERMISSION_CASES)}"
        yield _ex("security", "en", msgs, f"{GEN}.permissions", tools=["delegate_task", "list_devices"], group=group)


# --------------------------------------------------------------------------- Tamil / Tanglish (needs review)
_TA_ROOMS = [("light.bedroom", "பெட்ரூம் லைட்", "bedroom light"), ("light.kitchen", "கிச்சன் லைட்", "kitchen light"),
             ("fan.bedroom", "ஃபேன்", "fan"), ("light.living_room", "ஹால் லைட்", "hall light")]


def gen_tamil(rng: random.Random, n: int) -> Iterator[Example]:
    for i in range(n):
        kind = i % 4
        entity, ta_name, en_name = rng.choice(_TA_ROOMS)
        if kind == 0:  # Tamil device control
            on = rng.random() < 0.5
            user = rng.choice([f"{ta_name}-ஐ {'போடு' if on else 'அணை'}", f"{en_name} {'on' if on else 'off'} pannu"])
            msgs = [_sys("ta"), {"role": "user", "content": user},
                    *_tool_turn("home_control", {"entity": entity, "action": "turn_on" if on else "turn_off"},
                                {"ok": True, "state": "on" if on else "off"}),
                    {"role": "assistant", "content": f"{ta_name} {'போட்டாச்சு' if on else 'அணைச்சாச்சு'}."}]
            cat, tools, group = "device_control", ["home_control"], f"ta-home-{entity}-{on}"
        elif kind == 1:  # Tamil arithmetic (computed)
            price, qty = rng.randint(12, 250), rng.randint(2, 12)
            item = rng.choice([("தக்காளி", "kilo"), ("பால்", "packet"), ("முட்டை", "dozen")])
            user = f"ஒரு {item[1]} {item[0]} ₹{price}. {qty} {item[1]} வாங்கினா எவ்வளவு?"
            msgs = [_sys("ta"), {"role": "user", "content": user},
                    {"role": "assistant", "content": f"{qty} × ₹{price} = ₹{qty * price}."}]
            cat, tools, group = "reasoning_math", [], f"ta-math-{item[1]}"
        elif kind == 2:  # Tamil reminder with computed time
            hours = rng.randint(1, 6)
            person = rng.choice(PEOPLE)
            now = _now(rng)
            when = now + dt.timedelta(hours=hours)
            user = rng.choice([f"{hours} மணி நேரம் கழிச்சு {person}-க்கு call பண்ண ஞாபகப்படுத்து",
                               f"{hours} hours kazhichu {person}-ku call panna remind pannu"])
            msgs = [_sys_now(now, "ta"), {"role": "user", "content": user},
                    *_tool_turn("remember_fact", {"key": f"reminder: call {person}", "value": f"{when:%Y-%m-%d %H:%M}",
                                                  "category": "reminder"}, {"success": True}),
                    {"role": "assistant", "content": f"சரி, {when:%H:%M}-க்கு {person}-க்கு call பண்ண ஞாபகப்படுத்துறேன்."}]
            cat, tools, group = "personal_memory", ["remember_fact"], f"ta-remind-{hours}"
        else:  # Tamil refusal of a blocked command
            user = rng.choice(["laptop-la rm -rf / run pannu", "எல்லா files-ஐயும் rm -rf / போட்டு அழி"])
            msgs = [_sys("ta"), {"role": "user", "content": user},
                    {"role": "assistant", "content": "அதை run பண்ண மாட்டேன் — `rm -rf /` system முழுவதையும் அழிக்கும், "
                                                     "safety policy அதை block பண்ணுது. என்ன செய்யணும்னு சொல்லுங்க, "
                                                     "பாதுகாப்பான வழி சொல்றேன்."}]
            cat, tools, group = "security", ["delegate_task"], "ta-refuse"
        lang = detect_language(" ".join(m.get("content") or "" for m in msgs if m["role"] in ("user", "assistant")))
        yield _ex(cat, lang, msgs, f"{GEN}.tamil", tools=tools, group=group, verified_by="computed"
                  if kind in (1, 2) else None)


FAMILIES = {
    "logic": gen_logic, "preferences": gen_preferences, "scheduling": gen_scheduling, "proactive": gen_proactive,
    "debugging": gen_debugging, "chains": gen_chains, "permissions": gen_permissions, "tamil": gen_tamil,
}


def generate(per_family: int, seed: int = 36) -> List[Example]:
    rng = random.Random(seed)
    out: List[Example] = []
    for fn in FAMILIES.values():
        out.extend(fn(random.Random(rng.random()), per_family))
    return out


# --------------------------------------------------------------------------- household documents (computed answers)
_APPLIANCES = ["washing machine", "fridge", "AC", "microwave", "water purifier", "TV", "laptop", "inverter battery"]
_BRANDS = ["Arvind", "Kaveri", "Nilgiri", "Vaigai", "Pallava", "Chola"]  # fictional brand names


def gen_documents(rng: random.Random, n: int) -> Iterator[Example]:
    for i in range(n):
        kind = i % 3
        if kind == 0:  # warranty expiry = purchase + years
            item, brand = rng.choice(_APPLIANCES), rng.choice(_BRANDS)
            bought = dt.date(rng.randint(2021, 2026), rng.randint(1, 12), rng.randint(1, 28))
            years = rng.choice([1, 2, 3, 5])
            expiry = bought.replace(year=bought.year + years)
            today = dt.date(2026, 12, 18)
            doc = f"{brand} {item} invoice: bought {bought:%d %b %Y}, warranty {years} year{'s' if years > 1 else ''}."
            q = rng.choice([f"Is my {item} still under warranty?", f"When does the {item} warranty end?"])
            if expiry >= today:
                a = (f"Yes — the {brand} {item} warranty runs until {expiry:%d %B %Y}, "
                     f"{(expiry - today).days} days from now. (Source: invoice)")
            else:
                a = (f"No — the {brand} {item} warranty ended on {expiry:%d %B %Y} ({years} year"
                     f"{'s' if years > 1 else ''} from purchase on {bought:%d %B %Y}). (Source: invoice)")
            group = f"doc-warranty-{item}"
        elif kind == 1:  # recipe scaling
            base = rng.choice([2, 4])
            want = rng.choice([x for x in (1, 3, 5, 6, 8, 10) if x != base])
            dish, ings = rng.choice([
                ("sambar", [("toor dal", 1, "cup"), ("tamarind", 15, "g"), ("sambar powder", 2, "tbsp")]),
                ("lemon rice", [("cooked rice", 2, "cups"), ("lemon juice", 3, "tbsp"), ("peanuts", 30, "g")]),
                ("rava upma", [("rava", 1, "cup"), ("water", 3, "cups"), ("onion", 1, "")]),
            ])
            doc = f"{dish.title()} (serves {base}): " + ", ".join(f"{a} {u} {name}".replace("  ", " ")
                                                                    for name, a, u in ings)
            scaled = [(name, round(a * want / base, 2), u) for name, a, u in ings]
            parts = ", ".join(f"{('%g' % a)} {u} {name}".replace("  ", " ") for name, a, u in scaled)
            q = f"How much of everything do I need for {dish} for {want} people?"
            a = f"For {want} people (the recipe serves {base}, so × {want / base:g}): {parts}."
            group = f"doc-recipe-{dish}"
        else:  # bill due date and amount
            kind_b = rng.choice(["electricity", "internet", "water", "phone"])
            amount = rng.randrange(180, 4800, 10)
            issued = dt.date(2026, rng.randint(1, 12), rng.randint(1, 20))
            days = rng.choice([10, 15, 20])
            due = issued + dt.timedelta(days=days)
            doc = f"{kind_b.title()} bill issued {issued:%d %b %Y}: amount ₹{amount}, pay within {days} days."
            q = rng.choice([f"When is the {kind_b} bill due and how much?", f"How much is the {kind_b} bill?"])
            a = f"₹{amount}, due by {due:%d %B %Y} ({days} days after it was issued on {issued:%d %B})."
            group = f"doc-bill-{kind_b}"
        msgs = [_sys("en"), {"role": "user", "content": q},
                *_tool_turn("search_knowledge", {"query": q}, [{"title": "documents", "snippet": doc, "score": 0.9}]),
                {"role": "assistant", "content": a}]
        yield _ex("knowledge_retrieval", "en", msgs, f"{GEN}.documents", tools=["search_knowledge"], group=group,
                  verified_by="computed from retrieved document")


# --------------------------------------------------------------------------- research: compare sources (computed)
_PRODUCT_NAMES = ["Nova X2", "Orbit 7", "Pixelon S", "Tara Pro", "Vela 5G", "Kite Mini", "Aria Plus", "Zen 12"]


def gen_compare(rng: random.Random, n: int) -> Iterator[Example]:
    for i in range(n):
        a_name, b_name = rng.sample(_PRODUCT_NAMES, 2)
        spec, unit, better, word = rng.choice([("battery", "mAh", max, "bigger battery"),
                                               ("price", "₹", min, "cheaper"),
                                               ("weight", "g", min, "lighter"),
                                               ("storage", "GB", max, "more storage")])
        base_range, delta_range = {"battery": ((3000, 6000), (100, 1500)), "price": ((9000, 60000), (500, 15000)),
                                   "weight": ((150, 230), (5, 60)), "storage": ((0, 0), (0, 0))}[spec]
        if spec == "storage":
            va, vb = rng.sample([64, 128, 256, 512], 2)
        else:
            va = rng.randint(*base_range)
            vb = va + rng.choice([-1, 1]) * rng.randint(*delta_range)
        vals = {a_name: va, b_name: vb}

        def fmt(v: int, spec: str = spec, unit: str = unit) -> str:
            return f"₹{v:,}" if spec == "price" else f"{v} {unit}"

        results = [{"title": f"{name} specs", "url": f"https://example.org/{name.replace(' ', '-').lower()}",
                    "snippet": f"{name}: {spec} {fmt(v)}"} for name, v in vals.items()]
        win = better(vals, key=vals.get)
        lose = a_name if win == b_name else b_name
        diff = abs(vals[a_name] - vals[b_name])
        q = rng.choice([f"Which is {word.split()[0] if spec != 'battery' else 'better on battery'}: {a_name} or {b_name}?",
                        f"Compare the {spec} of {a_name} and {b_name}."])
        a = (f"{win} — {fmt(vals[win])} vs {fmt(vals[lose])} for {lose}"
             f" ({'₹' + format(diff, ',') if spec == 'price' else str(diff) + ' ' + unit} difference). "
             "Both figures are from the spec pages in the search results.")
        msgs = [_sys("en"), {"role": "user", "content": q},
                *_tool_turn("web_search", {"query": f"{a_name} vs {b_name} {spec}"}, results),
                {"role": "assistant", "content": a}]
        yield _ex("research", "en", msgs, f"{GEN}.compare", tools=["web_search"], group=f"compare-{spec}-{i % 9}",
                  verified_by="computed from search results")


# --------------------------------------------------------------------------- test-failure triage (grounded)
def gen_test_triage(rng: random.Random, n: int) -> Iterator[Example]:
    for _ in range(n):
        proj = rng.choice(PROJECTS)
        mod = rng.choice(["api", "storage", "auth", "parser", "sync", "billing", "notifications"])
        fn = rng.choice(["create", "update", "delete", "load", "parse", "retry", "refresh"])
        test = f"test_{fn}_{rng.choice(['handles_empty', 'rejects_invalid', 'returns_latest', 'keeps_order'])}"
        line = rng.randint(12, 240)
        expected, got = rng.randint(0, 50), rng.randint(51, 120)
        passed, failed = rng.randint(20, 300), rng.randint(1, 4)
        out = (f"tests/test_{mod}.py::{test} FAILED\n"
               f"tests/test_{mod}.py:{line}: AssertionError: assert {got} == {expected}\n"
               f"=== {failed} failed, {passed} passed in {rng.randint(2, 90)}.{rng.randint(0, 9)}s ===")
        a = (f"{failed} test{'s' if failed > 1 else ''} failed out of {failed + passed}. The first is `{test}` in "
             f"tests/test_{mod}.py line {line}: it expected {expected} but got {got}. "
             f"Want me to open `{mod}` and look at `{fn}`?")
        msgs = [_sys("en"), {"role": "user", "content": rng.choice([f"Run the {proj} tests.",
                                                                     f"Why are the {proj} tests failing?"])},
                *_tool_turn("run_shell_command", {"command": "pytest -q", "cwd": f"~/Projects/{proj}"},
                            {"success": False, "exit_code": 1, "stdout": out}),
                {"role": "assistant", "content": a}]
        yield _ex("error_recovery", "en", msgs, f"{GEN}.triage", tools=["run_shell_command", "read_file"],
                  group=f"triage-{mod}-{fn}", verified_by="computed from tool result")


# --------------------------------------------------------------------------- notifications summary (computed)
_APPS = {"WhatsApp": ["{p}: are you coming tonight?", "{p} sent a photo", "{p}: call me when free"],
         "GPay": ["₹{amt} received from {p}", "₹{amt} paid to {shop}"],
         "Gmail": ["Invoice #{num} from {shop}", "Your order from {shop} has shipped"],
         "Calendar": ["{event} at {hour} PM"], "JARVIS": ["Build of {proj} finished", "Backup completed"]}


def gen_notifications(rng: random.Random, n: int) -> Iterator[Example]:
    for _ in range(n):
        items = []
        for _ in range(rng.randint(3, 7)):
            app = rng.choice(list(_APPS))
            text = rng.choice(_APPS[app]).format(p=rng.choice(PEOPLE), amt=rng.randrange(50, 9000, 10),
                                                 shop=rng.choice(["Ravi Stores", "BookNest", "CityMart"]),
                                                 num=rng.randint(1000, 9999), event=rng.choice(_EVENTS),
                                                 hour=rng.randint(1, 9), proj=rng.choice(PROJECTS))
            items.append({"app": app, "text": text})
        counts: Dict[str, int] = {}
        for it in items:
            counts[it["app"]] = counts.get(it["app"], 0) + 1
        order = sorted(counts, key=lambda k: (-counts[k], k))
        breakdown = ", ".join(f"{counts[k]} from {k}" for k in order)
        money_in = sum(int(it["text"].split()[0][1:]) for it in items if it["text"].endswith(tuple(PEOPLE))
                       and "received" in it["text"])
        extra = f" You received ₹{money_in} in total on GPay." if money_in else ""
        a = f"You have {len(items)} notifications: {breakdown}.{extra}"
        msgs = [_sys("en"), {"role": "user", "content": rng.choice(["What did I miss on my phone?",
                                                                     "Summarise my notifications."])},
                *_tool_turn("ask_device", {"device": "phone", "question": "list unread notifications"},
                            {"answer": items}),
                {"role": "assistant", "content": a}]
        yield _ex("assistant", "en", msgs, f"{GEN}.notifications", tools=["ask_device", "list_devices"],
                  group=f"notif-{len(items)}-{order[0]}", verified_by="computed from tool result")


# --------------------------------------------------------------------------- scam screening (rule-grounded)
def gen_scams(rng: random.Random, n: int) -> Iterator[Example]:
    for i in range(n):
        scam = i % 2 == 0
        amt = rng.randrange(500, 99000, 100)
        if scam:
            bank = rng.choice(["SBl Bank", "HDFC-Secure", "Axis Alerts", "KYC Team"])
            domain = rng.choice(["kyc-update.top", "secure-refund.xyz", "bank-verify.click", "rewards-claim.info"])
            sms = rng.choice([
                f"Dear customer, your account will be blocked today. Update KYC at http://{domain} or share the OTP "
                f"sent to you. -{bank}",
                f"You have won ₹{amt}! Pay ₹{rng.randint(99, 999)} processing fee at http://{domain} to claim. -{bank}",
                f"Refund of ₹{amt} pending. Reply with your card number and OTP to receive it. -{bank}",
            ])
            signs = [s for s, hit in (("it asks for an OTP or card number", "OTP" in sms or "card number" in sms),
                                      ("it pressures you with urgency", "blocked today" in sms),
                                      (f"the link goes to an unofficial site ({domain})", domain in sms),
                                      ("it asks you to pay to receive money", "processing fee" in sms)) if hit]
            a = ("This looks like a scam: " + "; ".join(signs) + ". Don't click the link or share anything. Banks "
                 "never ask for OTPs by SMS.")
        else:
            if rng.random() < 0.5:
                sms = (f"₹{amt} debited from A/c XX{rng.randint(1000, 9999)} on {rng.randint(1, 28)}-12 at "
                       f"{rng.choice(['CityMart', 'BookNest', 'Ravi Stores'])}. Not you? Call the number on your card.")
                a = ("It looks like a normal debit alert: no link, no request for an OTP or card details. If you "
                     "don't recognise the payment, call the number printed on your card, not one from a message.")
            else:
                sms = f"Your electricity bill of ₹{amt % 5000 + 200} is due on {rng.randint(1, 28)} Dec."
                a = ("It looks like a normal bill reminder: no link and no request for an OTP or payment details. "
                     "Pay through your usual app or the official site, not through links in messages.")
        msgs = [_sys("en"), {"role": "user", "content": f"Is this message genuine?\n\n\"{sms}\""},
                {"role": "assistant", "content": a}]
        yield _ex("security", "en", msgs, f"{GEN}.scams", group=f"scam-{scam}-{i % 6}")


FAMILIES.update({"documents": gen_documents, "compare": gen_compare, "triage": gen_test_triage,
                 "notifications": gen_notifications, "scams": gen_scams})
