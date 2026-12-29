#!/usr/bin/env bash
# The store and bulletins live on the "data" branch, which is replaced by a
# single new commit each day, so the code branch and its history stay small.
#   restore: copy store/ and bulletins/ from the branch into the repo folder
#   save:    replace the branch with one commit holding store/ and bulletins/
# Safeguards: save only runs after a restore that either restored the branch
# or confirmed it does not exist yet, and the previous tip is kept as
# "data-prev" before the branch is replaced.
# ﹏𓊝﹏
set -euo pipefail
source "$(dirname "$0")/lib.sh"
branch=data
marker=.data-restore-result
case "$1" in
  restore)
    rm -f "$marker"
    exists=$(branch_exists "$branch") # stops the script if the check itself fails
    if [ "$exists" = yes ]; then
      git fetch --depth 1 origin "$branch:refs/remotes/origin/$branch"
      git worktree add --detach prev-data "origin/$branch"
      for d in store bulletins; do
        if [ -d "prev-data/$d" ]; then cp -r "prev-data/$d" .; fi
      done
      echo restored > "$marker"
    else
      echo new > "$marker"
    fi
    ;;
  save)
    result=$(cat "$marker" 2> /dev/null || true)
    if [ "$result" != restored ] && [ "$result" != new ]; then
      echo "refusing to replace the data branch: it was not restored first" >&2
      exit 1
    fi
    exists=$(branch_exists "$branch")
    if [ "$exists" = yes ]; then
      if [ "$result" = new ]; then
        echo "refusing to replace the data branch: it appeared after this run started" >&2
        exit 1
      fi
      git push --force --quiet origin "refs/remotes/origin/$branch:refs/heads/$branch-prev"
    fi
    git worktree add --orphan -b data-out out-data
    for d in store bulletins; do
      if [ -d "$d" ]; then cp -r "$d" out-data/; fi
    done
    cd out-data
    git add -A
    git commit --quiet -m "Data as of $(date -u +%F)"
    git push --force --quiet origin "HEAD:$branch"
    ;;
  *) echo "usage: $0 restore|save" >&2; exit 2 ;;
esac
