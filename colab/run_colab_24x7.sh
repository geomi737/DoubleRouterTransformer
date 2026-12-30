#!/usr/bin/env bash
set -u
export PATH="$HOME/.local/bin:$PATH"
SESSION="double_router"
LOG="$HOME/DoubleRouterTransformer/colab_2.5b.log"

echo "[$(date -Is)] Starting 24/7 DoubleRouter 2.5B runner on session=$SESSION" | tee -a "$LOG"

for attempt in 1 2 3 4 5; do
    echo "[$(date -Is)] Launch attempt $attempt..." | tee -a "$LOG"
    cat << 'PY' | colab exec -s "$SESSION" --timeout 0 2>&1 | tee -a "$LOG"
import os, subprocess, sys
os.makedirs("/content/drive/MyDrive/DoubleRouter_2.5B", exist_ok=True)
cmd = [
    "python3", "-u", "/content/train_colab.py",
    "--preset", "economy_s",
    "--arch", "double_router",
    "--run-name", "economy_s_double_router",
    "--work-dir", "/content/drive/MyDrive/DoubleRouter_2.5B",
    "--steps", "19074",
    "--batch-size", "128",
    "--micro-batch-size", "16",
    "--lr", "6e-4",
    "--log-every", "50",
    "--eval-every", "500",
    "--save-every", "500",
    "--cross-domain-prob", "0.10",
    "--compile",
    "--resume",
]
env = os.environ.copy()
env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
env["PYTHONUNBUFFERED"] = "1"
log_file = open("/content/drive/MyDrive/DoubleRouter_2.5B/train.log", "a", buffering=1)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
for line in proc.stdout:
    sys.stdout.write(line)
    sys.stdout.flush()
    log_file.write(line)
proc.wait()
log_file.close()
print(f"[RUNNER] Process exited with code {proc.returncode}", flush=True)
if proc.returncode != 0:
    sys.exit(proc.returncode)
PY
    RC=${PIPESTATUS[1]}
    echo "[$(date -Is)] colab exec exited with code $RC" | tee -a "$LOG"
    if [ "$RC" -eq 0 ]; then
        echo "[$(date -Is)] Training completed cleanly! Stopping Colab VM to save CU..." | tee -a "$LOG"
        colab stop -s "$SESSION" 2>&1 | tee -a "$LOG"
        exit 0
    fi
    echo "[$(date -Is)] Reconnecting in 20s..." | tee -a "$LOG"
    sleep 20
done
echo "[$(date -Is)] Exhausted retries; check log and session status." | tee -a "$LOG"
