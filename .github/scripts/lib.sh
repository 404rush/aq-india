#!/usr/bin/env bash
# Shared helpers for the workflow scripts. ﹏𓊝﹏

# Prints "yes" or "no". Stops the script on any other outcome (network or
# auth trouble), so that a failed check is never mistaken for "no branch".
branch_exists() {
  local rc=0
  git ls-remote --exit-code --heads origin "$1" > /dev/null || rc=$?
  case "$rc" in
    0) echo yes ;;
    2) echo no ;;
    *) echo "could not check branch $1 (git exit code $rc)" >&2; exit 1 ;;
  esac
}
