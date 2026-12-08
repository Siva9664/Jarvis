# PHASE 15 — Hero demo slice
Read CLAUDE.md first. Phase 14 must be complete.

## A. Phone client (PWA, no native app yet)
1. Make `dashboard/` an installable PWA (manifest, icons, service worker).
2. Serve it over HTTPS on the hub with `tailscale serve` (browser mic access needs HTTPS). Document the command.
3. New "Jarvis" screen: big push-to-talk button (MediaRecorder → `POST /api/voice`), live task timeline,
   approval cards (Approve / Reject), download card for files sent to the phone.

## B. Voice
1. Hub: faster-whisper (large-v3, CUDA) endpoint; language auto-detect, handle Tamil, Tanglish and English.
2. Reply voice: browser speechSynthesis with a ta-IN voice when the reply is Tamil, en-IN otherwise.
   Planner writes the reply text in the user's language.

## C. Planner
1. `backend/app/services/planner.py`: send transcript to Ollama (`JARVIS_REASONING_MODEL`) with tool schemas;
   output a validated list of steps (pydantic) with dependencies.
2. Tools for this phase:
   - `project.build(device_id?, project_path, command?)` — router picks a device with capabilities gpu + android_sdk
   - `file.send(from_device, to="owner_phone", path)` — phone receives a download card (served by hub over Tailscale)
   - `home.set(entity_id | room + device_type, state)` — Home Assistant REST, e.g. light.turn_off
3. Risk: project.build = CONFIRM (approval card on phone); home light = SAFE; file.send = SAFE.
4. Configurable project aliases in `/etc/jarvis/projects.yaml` ("en app" → path + build command).

## D. Build execution
Reuse the agent coding runner: run `./gradlew assembleDebug` (or the alias command), stream logs to the hub and phone,
locate the APK, hand off to `file.send`.

## E. Home Assistant
`backend/app/integrations/home_assistant.py`: list entities, call services; config `HA_URL`, `HA_TOKEN`.
Room/device name matching from HA areas.

## F. Demo tooling
- `scripts/demo_hero.md`: step-by-step demo script, setup checklist, fallback if a step fails.
- Timing logs for each step; print total overhead excluding build time.

## Tests
Planner parsing (Tamil, Tanglish, English samples), tool validation, approval flow, HA client (mocked), file.send.

## Done when
Saying "Hey Jarvis, en app-a build panni APK anuppu, apram light-a off pannu" on the phone in Chennai:
builds on the GPU machine after one approval, APK download appears on the phone, the light turns off,
and Jarvis replies in Tamil. Overhead excluding build time < 60 s.

## Finish
Report + demo script + measured timings.
