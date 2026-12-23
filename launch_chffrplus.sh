#!/usr/bin/env bash

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null && pwd )"

source "$DIR/launch_env.sh"
export LITE=1
# dp - feature launch hooks.
#
# A feature ships ONE file, dragonpilot/launch/NN_<name>.sh, containing its
# function(s) and appending the entry point to DP_LAUNCH_HOOKS:
#
#     set_lite_hw() { ... }
#     DP_LAUNCH_HOOKS="$DP_LAUNCH_HOOKS set_lite_hw"
#
# The NN prefix sets run order, which matters: set_tici_hw exports TICI_DOS/TICI_TRES
# that later hooks depend on. Order used to be implicit in merge order - the same
# class of bug the DPFlags bit numbering had. Reserve 00-49 for hardware detection,
# 50-99 for anything that depends on it.
#
# Features never edit this file, so they cannot collide here. Previously each one
# appended a function body AND a call at two shared anchors, and a bad resolution
# could leave a function unterminated - swallowing the next definition with no
# syntax error.
DP_LAUNCH_HOOKS=""
for _dp_hook in "$DIR"/dragonpilot/launch/*.sh; do
  [ -f "$_dp_hook" ] && source "$_dp_hook"
done
unset _dp_hook

function dp_run_launch_hooks {
  local _fn
  for _fn in $DP_LAUNCH_HOOKS; do
    if command -v "$_fn" >/dev/null 2>&1; then
      "$_fn"
    else
      echo "dp: launch hook '$_fn' declared but not defined; skipping"
    fi
  done
}

function agnos_init {
  # TODO: move this to agnos
  sudo rm -f /data/etc/NetworkManager/system-connections/*.nmmeta
  rm -f /data/scons_cache/config.lock

  # set success flag for current boot slot
  sudo abctl --set_success

  # Check if AGNOS update is required
  if [ "$(< /VERSION)" != "$AGNOS_VERSION" ]; then
    AGNOS_PY="$DIR/openpilot/common/hardware/comma/agnos.py"
    MANIFEST="$DIR/openpilot/system/hardware/comma/agnos.json"
    if "$AGNOS_PY" --verify "$MANIFEST"; then
      sudo reboot
    fi
    while true; do
      "$DIR/openpilot/common/hardware/comma/updater" "$AGNOS_PY" "$MANIFEST"
    done
  fi
}

# dp - skip build.py when nothing it depends on changed since the last successful build (idea from
# dp0111nodm). The stamp lives inside $DIR, not in /data: a reinstall or an update starts without
# build output, so it must start without a stamp too.
DP_BUILD_STAMP="$DIR/.dp_build_stamp"

# what the build output depends on: commit, uncommitted changes to tracked files, AGNOS (toolchain,
# libraries) and the panda type (SConstruct picks the pandad library by TICI_DOS).
# Prints nothing when git can't answer, which means "build". GIT_OPTIONAL_LOCKS=0 keeps git from
# rewriting .git/index: a .git newer than .overlay_init blocks the overlay update.
function dp_build_state {
  local commit changes
  commit=$(git -C "$DIR" rev-parse HEAD 2>/dev/null) || return 0
  changes=$(set -o pipefail; GIT_OPTIONAL_LOCKS=0 git -C "$DIR" diff HEAD --no-ext-diff --full-index 2>/dev/null | sha1sum) || return 0
  echo "$commit ${changes%% *} agnos=$(cat /VERSION 2>/dev/null) dos=${TICI_DOS:-0} tres=${TICI_TRES:-0}"
}

function dp_build_outputs_present {
  local f pandad="openpilot/selfdrive/pandad/pandad"
  [ -n "$TICI_DOS" ] && pandad="dragonpilot/selfdrive/pandad_tici/pandad"
  for f in "$pandad" panda/board/obj/panda_h7.bin.signed panda_tici/board/obj/panda.bin.signed \
      openpilot/system/loggerd/loggerd openpilot/system/camerad/camerad \
      openpilot/selfdrive/modeld/models/driving_tinygrad.pkl; do
    [ -s "$DIR/$f" ] || return 1
  done
}

# runs in openpilot/system/manager
function dp_build_if_needed {
  local state
  state=$(dp_build_state)
  if [ -n "$state" ] && [ "$state" = "$(cat "$DP_BUILD_STAMP" 2>/dev/null)" ] && dp_build_outputs_present; then
    echo "dp: nothing changed since the last build, skipping build.py"
    return 0
  fi

  # gone while building, so an interrupted or failed build is never skipped next time
  rm -f "$DP_BUILD_STAMP"
  if ./build.py && [ -n "$state" ]; then
    echo "$state" > "$DP_BUILD_STAMP"
  fi
}

function launch {
  # Remove orphaned git lock if it exists on boot
  [ -f "$DIR/.git/index.lock" ] && rm -f "$DIR/.git/index.lock"

  # Check to see if there's a valid overlay-based update available. Conditions
  # are as follows:
  #
  # 1. The DIR init file has to exist, with a newer modtime than anything in
  #    the DIR Git repo. This checks for local development work or the user
  #    switching branches/forks, which should not be overwritten.
  # 2. The FINALIZED consistent file has to exist, indicating there's an update
  #    that completed successfully and synced to disk.

  if [ -f "${DIR}/.overlay_init" ]; then
    find "${DIR}/.git" -newer "${DIR}/.overlay_init" | grep -q '.' 2> /dev/null
    if [ $? -eq 0 ]; then
      echo "${DIR} has been modified, skipping overlay update installation"
    else
      if [ -f "${STAGING_ROOT}/finalized/.overlay_consistent" ]; then
        if [ ! -d /data/safe_staging/old_openpilot ]; then
          echo "Valid overlay update found, installing"
          LAUNCHER_LOCATION="${BASH_SOURCE[0]}"

          mv "$DIR" /data/safe_staging/old_openpilot
          mv "${STAGING_ROOT}/finalized" "$DIR"
          cd "$DIR"
          # releases before the openpilot/ move can't swap AGNOS on newer AGNOS, use ours
          [ ! -L system/hardware/tici/agnos.json ] && /data/safe_staging/old_openpilot/openpilot/common/hardware/comma/agnos.py --verify system/hardware/tici/agnos.json && sudo reboot

          echo "Restarting launch script ${LAUNCHER_LOCATION}"
          unset AGNOS_VERSION
          exec "${LAUNCHER_LOCATION}"
        else
          echo "openpilot backup found, not updating"
          # TODO: restore backup? This means the updater didn't start after swapping
        fi
      fi
    fi
  fi

  # handle pythonpath
  ln -sfn "$(pwd)" /data/pythonpath
  export PYTHONPATH="$PWD"

  # submodule package symlinks for PYTHONPATH imports on device.
  # on PC these come from editable installs via pyproject.toml / uv.
  ln -sfn msgq_repo/msgq msgq
  ln -sfn opendbc_repo/opendbc opendbc
  ln -sfn rednose_repo/rednose rednose
  ln -sfn teleoprtc_repo/teleoprtc teleoprtc
  ln -sfn tinygrad_repo/tinygrad tinygrad

  # hardware specific init
  if [ -f /AGNOS ]; then
    # dp - feature hooks run before agnos_init so hardware detection (TICI_DOS/
    # TICI_TRES) is available to everything after it. Relative order among hooks
    # comes from the NN_ filename prefix in dragonpilot/launch/.
    dp_run_launch_hooks
    agnos_init
  fi

  # write tmux scrollback to a file
  tmux capture-pane -pq -S-1000 > /tmp/launch_log

  # start manager
  cd openpilot/system/manager
  if [ ! -f "$DIR/prebuilt" ]; then
    dp_build_if_needed
  fi
  ./manager.py

  # if broken, keep on screen error
  while true; do sleep 1; done
}

launch
