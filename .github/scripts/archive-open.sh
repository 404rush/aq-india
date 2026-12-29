#!/usr/bin/env bash
# Opens the cpcb-archive branch in a folder.
#   write: for adding new files without downloading the old ones (hourly job)
#   read:  checks out only the current and previous month (daily job)
# ﹏𓊝﹏
set -euo pipefail
source "$(dirname "$0")/lib.sh"
mode=$1
dir=$2
branch=cpcb-archive
exists=$(branch_exists "$branch")
if [ "$exists" = yes ]; then
  git fetch --depth 1 --filter=blob:none origin "$branch:refs/remotes/origin/$branch"
  if [ "$mode" = write ]; then
    git worktree add --no-checkout -B "$branch" "$dir" "origin/$branch"
    git -C "$dir" read-tree HEAD
  else
    git worktree add --no-checkout --detach "$dir" "origin/$branch"
    this=$(date -u +%Y-%m)
    last=$(date -u -d "$(date -u +%Y-%m-01) -1 day" +%Y-%m)
    git -C "$dir" sparse-checkout set --no-cone "/cpcb_live/$this/" "/cpcb_live/$last/"
    git -C "$dir" checkout --quiet
  fi
elif [ "$mode" = write ]; then
  git worktree add --orphan -b "$branch" "$dir"
else
  mkdir -p "$dir"
fi
