#!/bin/bash
# Start the lens design GUI on this computer (macOS or Linux). First run: makes a Python environment in gui/.venv and
# installs numpy and torch (needs the internet once; --no-torch skips torch). Then opens http://127.0.0.1:8765 in the browser. Ctrl-C (or close the
# window) stops it.  Options are passed on, e.g.:  ./start.sh --net ~/Downloads/net15.pt   (network edits, needs torch)
cd "$(dirname "$0")" || exit 1
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3 /usr/bin/python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' 2>/dev/null; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then echo "Python 3.8+ not found. Install it (macOS: run 'xcode-select --install' or get it from python.org), then run this again."; read -r -p "Press Return to close."; exit 1; fi
if [ ! -x .venv/bin/python ]; then
  echo "First run: making a Python environment in $(pwd)/.venv ..."
  "$PY" -m venv .venv || { echo "could not make the environment"; read -r -p "Press Return to close."; exit 1; }
  .venv/bin/python -m pip install -q --upgrade pip >/dev/null 2>&1
  .venv/bin/python -m pip install -q numpy || { echo "numpy install failed (internet?)"; read -r -p "Press Return to close."; exit 1; }
fi
ARGS=(); WANT_TORCH=1; HAVE_NET=0
for a in "$@"; do
  case "$a" in --no-torch) WANT_TORCH=0 ;; --torch) ;; --net) HAVE_NET=1; ARGS+=("$a") ;; *) ARGS+=("$a") ;; esac
done
# torch: the package's own bar check (lj17), the aimed edit search and the network. One time, ~200 MB; skip with --no-torch.
if [ "$WANT_TORCH" = 1 ] && ! .venv/bin/python -c 'import torch' 2>/dev/null; then
  echo "Installing torch (one time, ~200 MB) for Bar check, aimed moves and the network ..."
  .venv/bin/python -m pip install -q torch || echo "torch install failed: the GUI runs without it (exact search, built-in lj17 numbers)."
fi
# the Job B network checkpoint, if it sits next to the GUI or in Downloads
if [ "$HAVE_NET" = 0 ]; then
  for f in net15.pt net.pt "$HOME/Downloads/net15.pt" "$HOME/Downloads/net.pt"; do
    if [ -f "$f" ]; then ARGS+=(--net "$f"); echo "Network checkpoint: $f"; break; fi
  done
fi
# an older copy of this GUI still running (e.g. its Terminal window left open): stop it, so the new one gets the port
PORT=8765; prev=""; for a in "${ARGS[@]}"; do [ "$prev" = "--port" ] && PORT="$a"; prev="$a"; done
if command -v lsof >/dev/null 2>&1; then
  for pid in $(lsof -ti "tcp:$PORT" -sTCP:LISTEN 2>/dev/null); do
    if ps -o command= -p "$pid" 2>/dev/null | grep -q "server.py"; then echo "Stopping the lens GUI that was already running (pid $pid) ..."; kill "$pid" 2>/dev/null; sleep 1; fi
  done
fi
exec .venv/bin/python server.py "${ARGS[@]}"
