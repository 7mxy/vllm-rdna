#!/usr/bin/env bash
set -euo pipefail

repo="${REPO:-/opt/deepseek-v41/historical-projects/deepseek-v4-v620-llamacpp}"
remote="${REMOTE:-gitea}"
branch="${BRANCH:-main}"
lock_file="$repo/.git/nightly-gitea-backup.lock"

exec 9>"$lock_file"
flock -n 9 || exit 0

cd "$repo"

if [[ "$(git rev-parse --show-toplevel)" != "$repo" ]]; then
  echo "Refusing to back up unexpected repository" >&2
  exit 1
fi

git add -A

if ! git diff --cached --quiet; then
  git commit -m "Nightly V620 kernel lab backup $(date -u +%F)"
fi

git push "$remote" "$branch"

