#!/usr/bin/env bash
set -euo pipefail

repo="${REPO:-/opt/deepseek-v41/historical-projects/deepseek-v4-v620-llamacpp}"
remote="${REMOTE:-gitea}"
branch="${BRANCH:-main}"
today="$(date -u +%F)"
since="${SINCE:-$(date -u -d '1 day ago' +%F)}"
report_dir="$repo/docs/upstream-watch"
report="$report_dir/$today.md"
lock_file="$repo/.git/daily-upstream-watch.lock"
github_api="${GITHUB_API:-https://api.github.com}"

watched_prs=(
  "ggml-org/llama.cpp#26490"
  "ggml-org/llama.cpp#26592"
  "ggml-org/llama.cpp#26756"
  "ggml-org/llama.cpp#25952"
  "ggml-org/llama.cpp#26968"
  "ggml-org/llama.cpp#26827"
  "ggml-org/llama.cpp#26977"
  "ggml-org/llama.cpp#27008"
)

watched_issues=(
  "ggml-org/llama.cpp#27155"
)

queries=(
  "repo:ggml-org/llama.cpp is:pr is:open updated:>=$since DeepSeek OR DSV4 OR DFlash OR DSpark OR MTP"
  "repo:ggml-org/llama.cpp is:pr is:open updated:>=$since HIP OR ROCm OR hipCUB OR TOP_K OR ARGSORT"
  "repo:ggml-org/llama.cpp is:pr is:open updated:>=$since lightning OR indexer OR MMQ OR MoE OR allreduce OR sparse"
  "repo:ROCm/TheRock is:pr updated:>=$since gfx1030 OR RDNA2 OR hipBLASLt OR rocBLAS OR RCCL OR HIP"
  "repo:ROCm/ATOM is:pr updated:>=$since DeepSeek OR DSV4 OR DSpark OR GLM OR gfx1030 OR RDNA OR AITER"
  "repo:ROCm/aiter is:pr updated:>=$since DeepSeek OR DSV4 OR DSpark OR gfx1030 OR RDNA OR MLA OR MoE OR comm"
  "repo:vllm-project/vllm is:pr updated:>=$since ROCm OR gfx1030 OR DeepSeek OR AITER"
  "repo:sgl-project/sglang is:pr updated:>=$since ROCm OR gfx1030 OR DeepSeek OR AITER"
)

issue_queries=(
  "repo:ggml-org/llama.cpp is:issue is:open updated:>=$since DeepSeek OR DSV4 OR DFlash OR DSpark OR MTP OR leak OR VRAM"
)

exec 9>"$lock_file"
flock -n 9 || exit 0

cd "$repo"

if [[ "$(git rev-parse --show-toplevel)" != "$repo" ]]; then
  echo "Refusing to run outside expected repository: $repo" >&2
  exit 1
fi

mkdir -p "$report_dir"
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT

github_curl() {
  local url="$1"
  local -a headers=(-H "Accept: application/vnd.github+json" -H "X-GitHub-Api-Version: 2022-11-28")
  if [[ -n "${GITHUB_TOKEN:-}" ]]; then
    headers+=(-H "Authorization: Bearer ${GITHUB_TOKEN}")
  fi
  curl -fsSL "${headers[@]}" "$url"
}

urlencode() {
  jq -rn --arg value "$1" '$value | @uri'
}

pr_url() {
  local repo_name="$1"
  local number="$2"
  printf '%s/repos/%s/pulls/%s' "$github_api" "$repo_name" "$number"
}

issue_url() {
  local repo_name="$1"
  local number="$2"
  printf '%s/repos/%s/issues/%s' "$github_api" "$repo_name" "$number"
}

search_url() {
  local query="$1"
  printf '%s/search/issues?q=%s&sort=updated&order=desc&per_page=20' "$github_api" "$(urlencode "$query")"
}

{
  echo "# Upstream Watch $today"
  echo
  echo "Scope: non-disruptive source scan only. This task does not build images, start containers, load models, or touch GPUs."
  echo
  echo "Lookback: PRs updated since $since UTC."
  echo
  echo "## Watched PRs"
  echo
  echo "| PR | State | Updated | Head | Mergeable | Title |"
  echo "| --- | --- | --- | --- | --- | --- |"

  for item in "${watched_prs[@]}"; do
    repo_name="${item%%#*}"
    number="${item##*#}"
    if json="$(github_curl "$(pr_url "$repo_name" "$number")" 2>/dev/null)"; then
      jq -r --arg repo "$repo_name" '
        [
          ("[\($repo)#\(.number)](\(.html_url))"),
          .state,
          .updated_at,
          "\(.head.repo.full_name):\(.head.ref)@\(.head.sha[0:12])",
          ((.mergeable // "unknown") | tostring),
          (.title | gsub("\\|"; "\\|"))
        ] | @tsv
      ' <<<"$json" | awk -F '\t' '{ printf "| %s | %s | %s | `%s` | %s | %s |\n", $1, $2, $3, $4, $5, $6 }'
    else
      printf '| %s | error | unknown | unknown | unknown | GitHub request failed |\n' "$item"
    fi
  done

  echo
  echo "## Watched Issues"
  echo
  echo "| Issue | State | Updated | Labels | Title |"
  echo "| --- | --- | --- | --- | --- |"

  for item in "${watched_issues[@]}"; do
    repo_name="${item%%#*}"
    number="${item##*#}"
    if json="$(github_curl "$(issue_url "$repo_name" "$number")" 2>/dev/null)"; then
      jq -r --arg repo "$repo_name" '
        [
          ("[\($repo)#\(.number)](\(.html_url))"),
          .state,
          .updated_at,
          ((.labels // []) | map(.name) | join(",")),
          (.title | gsub("\\|"; "\\|"))
        ] | @tsv
      ' <<<"$json" | awk -F '\t' '{ printf "| %s | %s | %s | `%s` | %s |\n", $1, $2, $3, $4, $5 }'
    else
      printf '| %s | error | unknown | unknown | GitHub request failed |\n' "$item"
    fi
  done

  echo
  echo "## Keyword Scans"

  for query in "${queries[@]}"; do
    echo
    echo "### \`$query\`"
    echo
    if json="$(github_curl "$(search_url "$query")" 2>/dev/null)"; then
      count="$(jq -r '.total_count // 0' <<<"$json")"
      echo "Total matches: $count"
      echo
      if [[ "$count" == "0" ]]; then
        echo "No matching updated PRs."
      else
        echo "| PR | Updated | Title |"
        echo "| --- | --- | --- |"
        jq -r '
          .items[] |
          [
            ("[\(.repository_url | split("/repos/")[1])#\(.number)](\(.html_url))"),
            .updated_at,
            (.title | gsub("\\|"; "\\|"))
          ] | @tsv
        ' <<<"$json" | awk -F '\t' '{ printf "| %s | %s | %s |\n", $1, $2, $3 }'
      fi
    else
      echo "GitHub search failed."
    fi
  done

  echo
  echo "## Issue Scans"

  for query in "${issue_queries[@]}"; do
    echo
    echo "### \`$query\`"
    echo
    if json="$(github_curl "$(search_url "$query")" 2>/dev/null)"; then
      count="$(jq -r '.total_count // 0' <<<"$json")"
      echo "Total matches: $count"
      echo
      if [[ "$count" == "0" ]]; then
        echo "No matching updated issues."
      else
        echo "| Issue | Updated | Title |"
        echo "| --- | --- | --- |"
        jq -r '
          .items[] |
          [
            ("[\(.repository_url | split("/repos/")[1])#\(.number)](\(.html_url))"),
            .updated_at,
            (.title | gsub("\\|"; "\\|"))
          ] | @tsv
        ' <<<"$json" | awk -F '\t' '{ printf "| %s | %s | %s |\n", $1, $2, $3 }'
      fi
    else
      echo "GitHub issue search failed."
    fi
  done

  echo
  echo "## Triage Notes"
  echo
  echo "- Promote nothing from this report automatically."
  printf '%s\n' '- Next human/Codex pass should compare any interesting PR diff against `patch-bank/lane-map.tsv` and `patch-bank/manifest.tsv`.'
  echo "- GPU benchmark windows remain explicit; this cron is source-watch only."
} > "$tmp"

if [[ ! -f "$report" ]] || ! cmp -s "$tmp" "$report"; then
  mv "$tmp" "$report"
else
  rm -f "$tmp"
fi

git add "$report_dir" >/dev/null

if ! git diff --cached --quiet; then
  git commit -m "Daily upstream watch $today"
fi

git push "$remote" "$branch"
