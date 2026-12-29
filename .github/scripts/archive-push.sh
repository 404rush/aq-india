#!/usr/bin/env bash
# Commits the new snapshot files in the archive folder and pushes them,
# trying again on top of the newest branch tip if the push is rejected.
# Only new files are added: the old ones are not in the folder at all.
# ﹏𓊝﹏
set -euo pipefail
cd "$1"
branch=cpcb-archive
new=$(git ls-files --others --exclude-standard)
[ -z "$new" ] && { echo "nothing new"; exit 0; }
for attempt in 1 2 3; do
  echo "$new" | xargs git add --
  git commit --quiet -m "CPCB feed $(date -u +%FT%H:%MZ)"
  if git push --quiet origin "HEAD:$branch"; then exit 0; fi
  echo "push rejected; retrying on the newest tip"
  sleep $((attempt * 10))
  git fetch --depth 1 --filter=blob:none origin "$branch"
  git reset --quiet --mixed FETCH_HEAD
done
echo "could not push the snapshot" >&2
exit 1
