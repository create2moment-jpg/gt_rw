#!/usr/bin/env sh
# Bring this workspace up to date, then restart the workbench so the next page load has every change:
#   1. lists local changes; they stay (a local config edit is fine). Git refuses the pull only when an incoming change
#      touches a file you edited: then UPDATE_STASH=1 pulls with --autostash (your edits are put back afterwards)
#   2. git pull --ff-only (never merges or rewrites history; on a diverged branch it stops and says so)
#   3. cleans what an update can leave stale: Python caches (__pycache__, *.pyc, .pytest_cache, .ruff_cache) of the
#      code folders; never artifacts/, data, run folders, settings or env.local.sh
#   4. uv sync (the workspace .venv from uv.lock; the model environment with torch is not touched)
#   5. restarts the workbench when it runs detached (started from an SSH terminal or with 70_session.sh; also an older
#      tmux session of 70_session.sh) with the same arguments (UPDATE_RESTART=0 skips); runs started from Run Control
#      are separate processes and keep running (background jobs resume)
# Run it from a terminal (not from Run Control: it restarts the workbench itself):
#   sh commands/05_update.sh
WS="$(cd "$(dirname "$0")/.." && pwd)"
cd "$WS" || exit 1
if [ -f "$WS/commands/env.local.sh" ]; then . "$WS/commands/env.local.sh"; fi
say() { printf '\n== %s\n' "$*"; }
fail() { printf 'update stopped: %s\n' "$*" >&2; exit 2; }

command -v git >/dev/null 2>&1 || fail "git is not installed"
git rev-parse --is-inside-work-tree >/dev/null 2>&1 || fail "$WS is not a git checkout"

say "1/5 local changes"
_dirty="$(git status --porcelain --untracked-files=no)"
_pull_opts="--ff-only"
if [ -n "$_dirty" ]; then
  echo "$_dirty"
  if [ "${UPDATE_STASH:-0}" = "1" ]; then
    _pull_opts="--ff-only --autostash"
    echo "kept: stashed for the pull and put back afterwards (--autostash)"
  else
    echo "kept as they are (the pull only stops if an update touches one of these files)"
  fi
else
  echo "none"
fi

say "2/5 git pull"
_branch="$(git rev-parse --abbrev-ref HEAD)"
_old="$(git rev-parse --short HEAD)"
git fetch --prune || fail "git fetch failed (network? credentials?)"
git rev-parse --abbrev-ref --symbolic-full-name '@{u}' >/dev/null 2>&1 || fail "branch $_branch has no upstream (git branch -u origin/$_branch)"
# shellcheck disable=SC2086
if ! _out="$(LC_ALL=C git pull $_pull_opts 2>&1)"; then
  printf '%s\n' "$_out"
  case "$_out" in
    *"would be overwritten"*|*"Please commit your changes or stash them"*)
      fail "an update changes a file you edited locally (listed above); nothing was changed. Run again with
UPDATE_STASH=1 sh commands/05_update.sh   (your edits are put back after the pull; on a conflict git says where)" ;;
    *"Not possible to fast-forward"*|*"diverge"*)
      fail "the branch has diverged from its upstream; nothing was changed. Look at: git log --oneline --graph -20 --all" ;;
    *) fail "git pull failed (see above)" ;;
  esac
fi
printf '%s\n' "$_out" | tail -3
_new="$(git rev-parse --short HEAD)"
if [ "$_old" = "$_new" ]; then
  echo "already up to date ($_new on $_branch)"
else
  echo "updated $_old -> $_new on $_branch:"
  git log --oneline --no-decorate "$_old..$_new" | head -30
fi

say "3/5 clean caches"
_n=0
for _d in backend integrations adapters tools tests frontend commands; do
  [ -d "$WS/$_d" ] || continue
  for _c in $(find "$WS/$_d" -type d \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache \) -prune -print 2>/dev/null); do
    rm -rf "$_c" && _n=$((_n + 1))
  done
  find "$WS/$_d" -type f -name '*.pyc' -delete 2>/dev/null
done
for _c in "$WS/.pytest_cache" "$WS/.ruff_cache"; do
  if [ -d "$_c" ]; then rm -rf "$_c" && _n=$((_n + 1)); fi
done
echo "removed $_n cache folder(s); data, runs and settings untouched"

say "4/5 uv sync"
if [ ! -f "$WS/pyproject.toml" ]; then
  echo "no pyproject.toml here: skipped"
elif command -v uv >/dev/null 2>&1; then
  # only when the libraries changed (or an earlier sync did not get through): it needs the network and can hang for minutes
  _pending="$WS/.venv/.gtwb_sync_pending"
  if [ -d "$WS/.venv" ] && [ ! -e "$_pending" ] && git diff --quiet "$_old" "$_new" -- uv.lock pyproject.toml backend/pyproject.toml integrations/pyproject.toml; then
    echo "the libraries did not change: nothing to sync"
  elif uv sync; then
    rm -f "$_pending"
  else
    [ -d "$WS/.venv" ] && : > "$_pending"
    fail "the code is updated ($_new), the libraries are not: uv sync failed (see above; often the network). Restart the
workbench: it usually works with the old libraries. The next update tries the libraries again."
  fi
else
  echo "uv not found: skipped. Install it (https://docs.astral.sh/uv/) or keep using the existing .venv"
fi

say "5/5 workbench"
_name="${GTWB_SESSION:-gtwb}"
_restarted=0
if [ "${GTWB_LAUNCHED_BY:-}" = "workbench" ]; then
  echo "started from the workbench: it restarts itself (Settings > Software Update > Restart workbench)"
  UPDATE_RESTART=0
  _restarted=2
fi
if [ "${UPDATE_RESTART:-1}" = "1" ]; then
  if [ -x "$WS/.venv/bin/python" ]; then _gpy="$WS/.venv/bin/python"; else _gpy="$(command -v python3 || echo python3)"; fi
  if "$_gpy" -I -B "$WS/tools/session/gtsession.py" status workbench >/dev/null 2>&1; then
    # the detached workbench (tools/session/gtsession.py): stop it and start it with the same arguments
    "$_gpy" -I -B "$WS/tools/session/gtsession.py" restart workbench && _restarted=1
  elif command -v tmux >/dev/null 2>&1 && tmux has-session -t "$_name" 2>/dev/null \
     && tmux list-windows -t "$_name" -F '#W' 2>/dev/null | grep -qx workbench; then
    # an older tmux session of 70_session.sh: move the workbench out of it into the detached form
    tmux kill-window -t "$_name:workbench" && sleep 1
    sh "$WS/commands/70_session.sh" workbench && _restarted=1
  fi
fi
if [ "$_restarted" = "1" ]; then
  echo "workbench restarted with the new code; reload the browser page (its output: sh commands/70_session.sh attach workbench)"
elif [ "$_restarted" = "0" ] && [ "${UPDATE_RESTART:-1}" = "1" ]; then
  echo "no detached workbench here. Start it: sh commands/60_workbench.sh"
  echo "(one running in a terminal of its own, e.g. GTWB_DETACH=0: stop it with Ctrl-C and start it again)"
fi
say "done: $(git rev-parse --short HEAD) on $_branch"
