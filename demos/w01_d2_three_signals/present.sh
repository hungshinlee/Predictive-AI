#!/usr/bin/env bash
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
# W1 Demo 2 (slides p52–p55): three signals, three shapes of e(h). Only the double pendulum is computed live.
# MuJoCo on the laptop CPU; no network, no GPU.
#
#   ./present.sh inspect        before class: versions, the pendulum, is there a rehearsal, is the window available
#   ./present.sh test           eight checks that need no screen (a few seconds)
#   ./present.sh rehearse       the two curves, the pendulum from every starting gap, the walk-through
#                               -> runs/rehearsal/ (about half a minute)
#   ./present.sh check          the rehearsal against the numbers written on the slides
#   ./present.sh show           in class: the MuJoCo window; type the keys in THIS terminal
#   ./present.sh terminal       in class, if the window fails: the same loop, terminal only
#   ./present.sh replay         if everything fails: step through the rehearsal with Enter
#   ./present.sh fetch          get the arm model if it is not on this machine (only `rehearse` needs it)
#
# Keys in `show`: c curves / pendulum · space release / pause · r back to the start
#                 , starting gap ten times smaller · . ten times larger · 2-6 gap 10^-n · [ ] tolerance · q quit
#
# macOS ships bash 3.2: no ${var,,}; always write ${var} before non-ASCII text.
set -euo pipefail
cd "$(dirname "$0")"
PY="../.venv/bin/python"
MJPY="../.venv/bin/mjpython"      # macOS needs this launcher for the live window; it comes with mujoco
[[ -x "${PY}" ]] || { echo "No shared environment yet: run ../setup.sh first." >&2; exit 1; }

cmd="${1:-show}"; shift || true
case "${cmd}" in
  inspect|test|rehearse|check|replay|fetch|snapshot)
    exec "${PY}" demo.py "${cmd}" "$@" ;;
  show)
    if [[ "$(uname -s)" == "Darwin" ]]; then
      [[ -x "${MJPY}" ]] || { echo "mjpython is missing from the environment: run ../setup.sh again." >&2; exit 1; }
      exec "${MJPY}" demo.py show "$@"
    fi
    exec "${PY}" demo.py show "$@" ;;
  terminal)
    exec "${PY}" demo.py show --no-viewer "$@" ;;
  *) echo "unknown command: ${cmd}" >&2; sed -n '2,17p' "$0" >&2; exit 2 ;;
esac
