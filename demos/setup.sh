#!/usr/bin/env bash
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
# The environment shared by every demo of this course. Built and used on Apple-silicon macOS;
# it also builds on Linux, where the live window has been tried less.
#
#   ./setup.sh               build (or update) the shared .venv with the pinned versions, and fetch the arm model
#   ./setup.sh --no-fetch    build the environment only
#
# Versions are pinned only after they have run on the instructor's machine.
#   - mujoco 4.2.0, numpy 2.5.5: run there since 2026-12-25.
#   - matplotlib 3.10.9: the version the slide figures are drawn with. The demos do not import it;
#     `record` and `snapshot` use the pillow it brings in.
#   - the arm model: MuJoCo Menagerie at a pinned commit (the same one the lab notebooks use),
#     written in each demo's demo_config.toml.
# macOS ships bash 3.2: always write ${var}, never $var directly before non-ASCII text.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON_VERSION="3.12"
MUJOCO_VERSION="4.2.0"
NUMPY_VERSION="2.5.5"
MATPLOTLIB_VERSION="3.10.9"

FETCH=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-fetch) FETCH=0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

command -v uv >/dev/null || { echo "uv is needed: brew install uv" >&2; exit 1; }

[[ -x .venv/bin/python ]] || uv venv --python "${PYTHON_VERSION}" .venv
uv pip install --python .venv/bin/python \
  "mujoco==${MUJOCO_VERSION}" \
  "numpy==${NUMPY_VERSION}" \
  "matplotlib==${MATPLOTLIB_VERSION}"

uv pip freeze --python .venv/bin/python > requirements.lock.txt
{
  echo "# Written by demos/setup.sh. To change a version, edit the numbers at the top of setup.sh and run it again."
  echo "PYTHON=$(.venv/bin/python -c 'import sys; print(sys.version.split()[0])')"
  echo "MUJOCO=$(.venv/bin/python -c 'import mujoco; print(mujoco.__version__)')"
  echo "NUMPY=$(.venv/bin/python -c 'import numpy; print(numpy.__version__)')"
  echo "MATPLOTLIB=$(.venv/bin/python -c 'import matplotlib; print(matplotlib.__version__)')"
} > versions.lock.tmp
if [[ -f versions.lock ]] && cmp -s versions.lock versions.lock.tmp; then
  rm versions.lock.tmp                       # unchanged: leave the file alone
else
  mv versions.lock.tmp versions.lock
fi

if [[ "$(uname -s)" == "Darwin" && ! -x .venv/bin/mjpython ]]; then
  echo "Note: .venv/bin/mjpython is missing. On macOS the live window needs it (it is installed with mujoco)." >&2
fi

if [[ "${FETCH}" == "1" ]]; then
  for d in w*_d*/; do
    [[ -f "${d}demo.py" ]] || continue
    if grep -q '"fetch"' "${d}demo.py"; then
      ( cd "${d}" && ../.venv/bin/python demo.py fetch )
    fi
  done
fi

echo
cat versions.lock
echo "Done. Next: cd w01_d1_delay_tracking && ./present.sh inspect"
