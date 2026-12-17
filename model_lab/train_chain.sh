#!/usr/bin/env bash
# Wait for AC power, run the smoke training, verify it, then run the main LoRA experiment.
# Logs hardware utilisation every 60 s. Never bypasses the trainer's own power/thermal checks.
# Usage: model_lab/train_chain.sh SMOKE_CONFIG MAIN_CONFIG [MAX_WAIT_HOURS]
set -u
SMOKE=$1; MAIN=$2; WAIT_H=${3:-12}
LAB=${JARVIS_LAB_DIR:-$HOME/.local/share/jarvis/model_lab}
LOG=$LAB/runs/hardware-$(date +%Y%m%d-%H%M%S).log
PY=${PYTHON:-.venv-lab/bin/python}
ac() { cat /sys/class/power_supply/A*/online 2>/dev/null | grep -q 1; }

deadline=$(( $(date +%s) + WAIT_H * 3600 ))
until ac; do
  [ "$(date +%s)" -gt "$deadline" ] && { echo "no AC power within ${WAIT_H}h"; exit 2; }
  sleep 30
done
echo "AC power at $(date +%T); hardware log: $LOG"
# Don't share the CPU with a running benchmark: it would distort its latency numbers and slow both.
while pgrep -f "model_lab eval" >/dev/null; do
  [ "$(date +%s)" -gt "$deadline" ] && { echo "benchmark still running at deadline"; exit 3; }
  sleep 60
done

( while true; do
    printf '%s ram_avail_mb=%s temp_c=%s ac=%s battery=%s disk_free_gb=%s load=%s\n' "$(date +%T)" \
      "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" \
      "$(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1 | awk '{print $1/1000}')" \
      "$(cat /sys/class/power_supply/A*/online 2>/dev/null | head -1)" \
      "$(cat /sys/class/power_supply/BAT*/capacity 2>/dev/null | head -1)" \
      "$(df -BG --output=avail "$LAB" | tail -1 | tr -dc 0-9)" "$(cut -d' ' -f1 /proc/loadavg)" >> "$LOG"
    sleep 60
  done ) &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT

echo "== smoke run"
"$PY" -m model_lab train "$SMOKE" 2>&1 | grep -v -i warning | tail -40
SMOKE_OUT=$("$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); print(c['output_dir'])" "$SMOKE")
if ! "$PY" - "$SMOKE_OUT/result.json" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1]))
ok = (r.get("status") == "completed" and r.get("checkpoint_verified")
      and r["last_losses"] and r["first_losses"] and sum(r["last_losses"]) / len(r["last_losses"])
      < sum(r["first_losses"]) / len(r["first_losses"]))
print("smoke check:", "PASS" if ok else "FAIL", {k: r.get(k) for k in ("status", "steps", "first_losses",
      "last_losses", "val_loss_before", "val_loss_after", "checkpoint_verified")})
sys.exit(0 if ok else 1)
PYEOF
then echo "smoke run did not pass; main run not started"; exit 1; fi

echo "== main run"
"$PY" -m model_lab train "$MAIN" 2>&1 | grep -v -i warning | tail -40
