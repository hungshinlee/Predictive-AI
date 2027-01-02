#!/usr/bin/env bash
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
# W1 Demo 1 (slides p14–p17): tracking a moving target through a delay. Simulated SO-101, base joint only.
# MuJoCo on the laptop CPU; no network, no GPU.
#
#   ./present.sh inspect        before class: versions, which model file, is the window available
#   ./present.sh test           seven checks that need no screen (a second)
#   ./present.sh rehearse       every setting and the walk-through -> runs/rehearsal/ (a few seconds)
#   ./present.sh check          the rehearsal against the numbers the slides were drawn from
#   ./present.sh show           in class: the MuJoCo window; type the keys in THIS terminal
#   ./present.sh terminal       in class, if the window fails: the same loop, terminal only
#   ./present.sh replay         if everything fails: step through the rehearsal with Enter
#   ./present.sh record         two short videos of the walk-through (needs ffmpeg)
#   ./present.sh fetch          get the arm model if it is not on this machine
#
# Keys in `show`: 1-5 delay 0/40/100/200/300 ms · s speed · n noise · p prediction · space pause · q quit
#
# macOS ships bash 3.2: no ${var,,}; always write ${var} before non-ASCII text.
set -euo pipefail
cd "$(dirname "$0")"
PY="../.venv/bin/python"
MJPY="../.venv/bin/mjpython"      # macOS needs this launcher for the live window; it comes with mujoco
[[ -x "${PY}" ]] || { echo "No shared environment yet: run ../setup.sh first." >&2; exit 1; }

cmd="${1:-show}"; shift || true
case "${cmd}" in
  inspect|test|rehearse|check|replay|record|fetch)
    exec "${PY}" demo.py "${cmd}" "$@" ;;
  show)
    if [[ "$(uname -s)" == "Darwin" ]]; then
      [[ -x "${MJPY}" ]] || { echo "mjpython is missing from the environment: run ../setup.sh again." >&2; exit 1; }
      exec "${MJPY}" demo.py show "$@"
    fi
    exec "${PY}" demo.py show "$@" ;;
  terminal)
    exec "${PY}" demo.py show --no-viewer "$@" ;;
  *) echo "unknown command: ${cmd}" >&2; sed -n '2,15p' "$0" >&2; exit 2 ;;
esac
